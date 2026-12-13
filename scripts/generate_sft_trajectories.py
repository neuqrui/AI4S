"""Plug-and-play multi-sample SFT trajectory generator for GLM-5.3 / OpenAI-compatible / vLLM teachers.

Features:
- Pure autonomous BridgeAgent rollouts (no guided hints, no reward filtering during collection).
- Samples k independent attempts per query (--k, default 4), flattened across workers for max throughput.
- Automatic C++ bridge simulator compilation (no official train.jsonl/test.jsonl required).
- Fine-grained (task_id, attempt) checkpoint/resume & multi-machine sharding (--start / --limit).
- Saves every trajectory with full messages (including reasoning_content), tools, real C++ score, and stats.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsijudge import Env
from agent import AgentConfig, BridgeAgent


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def ensure_engine_dir(engine_dir: Path) -> Path:
    """Create a standalone engine data directory so rsijudge compiles the C++ simulator automatically."""
    engine_dir.mkdir(parents=True, exist_ok=True)
    ver_file = engine_dir / "VERSION"
    if not ver_file.exists():
        ver_file.write_text("1.0.0\n", encoding="utf-8")
    return engine_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sample k multi-turn trajectories per query using GLM-5.3 or any OpenAI-compatible API."
    )
    parser.add_argument("--levels", type=Path, default=ROOT / "data/sft_levels.jsonl", help="Input JSONL of bridge levels")
    parser.add_argument("--engine-dir", type=Path, default=ROOT / "data/bridge_engine", help="Directory for compiled C++ simulator")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/sft_glm53", help="Output directory (supports resume)")
    parser.add_argument("--base-url", type=str, default=os.environ.get("LLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"))
    parser.add_argument("--base-urls", type=str, default="", help="Optional comma-separated endpoints for multi-replica routing")
    parser.add_argument("--api-key", type=str, default=os.environ.get("LLM_API_KEY", os.environ.get("ZHIPU_API_KEY", "EMPTY")))
    parser.add_argument("--model", type=str, default=os.environ.get("LLM_MODEL", "glm-5.3"))
    parser.add_argument(
        "--provider",
        type=str,
        choices=["openai", "glm", "vllm_qwen"],
        default="glm",
        help="API dialect preset: 'glm' (Zhipu GLM-5.3), 'openai' (standard/proxy), 'vllm_qwen' (vLLM Qwen)",
    )
    parser.add_argument("--extra-body-json", type=str, default="", help="Optional JSON dict merged into extra_body")
    parser.add_argument("-k", "--k", type=int, default=4, help="Number of independent samples per query (default: 4)")
    parser.add_argument("--workers", type=int, default=12, help="Concurrent API workers")
    parser.add_argument("--max-turns", type=int, default=32)
    parser.add_argument("--max-model-len", type=int, default=131072)
    parser.add_argument("--max-tokens", type=int, default=0, help="0 = unlimited (omit max_tokens); >0 = explicit cap")
    parser.add_argument("--compress-threshold", type=int, default=96000, help="Context compression trigger (default: 96000)")
    parser.add_argument("--hard-max-prompt-tokens", type=int, default=116000)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--reasoning-effort", type=str, default="", help="Only for vllm_qwen: low|medium|xhigh")
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--enable-skills", action="store_true", help="Optional: enable legacy load_skill tool (off by default)")
    parser.add_argument("--difficulty", type=str, default="", help="Optional filter, e.g. '难度 2' or '难度 3'")
    parser.add_argument("--start", type=int, default=0, help="Start index slice (for sharding across machines)")
    parser.add_argument("--limit", type=int, default=0, help="Max number of levels to process (0 = all)")
    args = parser.parse_args()

    endpoints = [u.strip() for u in args.base_urls.split(",") if u.strip()] if args.base_urls else [args.base_url]
    extra_body = json.loads(args.extra_body_json) if args.extra_body_json.strip() else {}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    traj_path = args.out_dir / "trajectories.jsonl"
    summary_path = args.out_dir / "summary.json"

    rows = load_jsonl(args.levels)
    if args.difficulty:
        rows = [r for r in rows if r["level"]["name"] == args.difficulty]
    if args.start > 0:
        rows = rows[args.start :]
    if args.limit > 0:
        rows = rows[: args.limit]

    engine_dir = ensure_engine_dir(args.engine_dir)
    env = Env("bridge", mode="train", data_dir=engine_dir, record=False)

    base_cfg = AgentConfig(
        base_url=endpoints[0],
        api_key=args.api_key,
        model=args.model,
        provider=args.provider,
        temperature=args.temperature,
        top_p=args.top_p,
        max_model_len=args.max_model_len,
        max_tokens=(args.max_tokens if args.max_tokens > 0 else None),
        max_turns=args.max_turns,
        enable_skills=args.enable_skills,
        enable_thinking=not args.no_thinking,
        reasoning_effort=args.reasoning_effort or None,
        extra_body=extra_body,
        compress_threshold_tokens=args.compress_threshold,
        hard_max_prompt_tokens=args.hard_max_prompt_tokens,
    )

    # Fine-grained resume by (task_id, attempt)
    done_keys: Set[Tuple[str, int]] = set()
    existing_records: List[Dict[str, Any]] = []
    if traj_path.exists():
        for rec in load_jsonl(traj_path):
            key = (rec["task_id"], int(rec["attempt"]))
            if key not in done_keys:
                done_keys.add(key)
                existing_records.append(rec)

    work_items: List[Tuple[Dict[str, Any], int, str]] = []
    idx = 0
    for row in rows:
        for att in range(args.k):
            if (row["task_id"], att) not in done_keys:
                ep = endpoints[idx % len(endpoints)]
                work_items.append((row, att, ep))
                idx += 1

    total_expected = len(rows) * args.k
    print(
        f"[sft_gen] levels={args.levels.name} queries={len(rows)} k={args.k} "
        f"total={total_expected} done={len(done_keys)} todo={len(work_items)} "
        f"provider={args.provider} model={args.model} workers={args.workers} "
        f"max_tokens={base_cfg.max_tokens} temp={args.temperature}",
        flush=True,
    )

    write_lock = threading.Lock()
    all_meta: List[Dict[str, Any]] = [
        {
            "task_id": r["task_id"],
            "attempt": r["attempt"],
            "difficulty": r["difficulty"],
            "score": r["score"],
            "submitted": bool(r.get("stats", {}).get("submitted", False)),
            "passed": bool(r.get("stats", {}).get("best_passed_cost") is not None),
        }
        for r in existing_records
    ]

    def run_one(row: Dict[str, Any], att: int, ep: str) -> Dict[str, Any]:
        cfg = dataclasses.replace(base_cfg, base_url=ep)
        agent = BridgeAgent(cfg)
        task = env.task(
            {"level": row["level"]},
            answer={"level": row["level"], "ref_cost": row["ref_cost"]},
            task_id=row["task_id"],
        )
        task.attempt = att

        err_str = None
        try:
            stats = agent.solve(task)
        except Exception as e:
            err_str = f"{type(e).__name__}: {e}"
            stats = {
                "task_id": row["task_id"],
                "attempt": att,
                "submitted": bool(task.submitted),
                "error": err_str,
            }

        score = float(task.score()) if task.submitted else 0.0
        record = {
            "topic": "bridge",
            "round_id": None,
            "task_id": task.task_id,
            "attempt": task.attempt,
            "difficulty": row["level"]["name"],
            "teacher_model": cfg.model,
            "score": round(score, 4),
            "ref_cost": row["ref_cost"],
            "error": err_str,
            "input": task.input,
            "versions": env.versions,
            "model_id": cfg.model,
            "meta": {"model_id": cfg.model, "sampling": cfg.sampling_meta()},
            "tools": getattr(task, "_record_tools", None),
            "messages": getattr(task, "_messages", []),
            "segments": agent.last_segments,
            "official_tool_calls": getattr(task, "_official_calls", []),
            "submission": getattr(task, "_answer", None),
            "stats": stats,
            "started_at": task.started_at,
            "finished_at": task.finished_at,
        }

        with write_lock:
            with traj_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        return {
            "task_id": task.task_id,
            "attempt": att,
            "difficulty": row["level"]["name"],
            "score": round(score, 4),
            "submitted": bool(task.submitted),
            "passed": bool(stats.get("best_passed_cost") is not None),
            "turns": stats.get("turns", 0),
            "chk": stats.get("check_calls", 0),
            "run": stats.get("run_calls", 0),
            "elapsed_s": stats.get("elapsed_s", 0),
            "error": err_str,
        }

    t0 = time.time()
    completed = len(done_keys)
    if work_items:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(run_one, row, att, ep): (row["task_id"], att) for row, att, ep in work_items}
            for fut in as_completed(futs):
                m = fut.result()
                all_meta.append(m)
                completed += 1
                err_s = f" ERR={m['error']}" if m.get("error") else ""
                print(
                    f"[{completed:4d}/{total_expected}] {m['task_id']}#{m['attempt']} ({m['difficulty']}) "
                    f"score={m['score']:.3f} sub={m['submitted']} turns={m['turns']} "
                    f"chk={m['chk']} run={m['run']} t={m['elapsed_s']}s{err_s}",
                    flush=True,
                )

    # Aggregate summary (all samples kept; report mean, best@k, submit rate by difficulty)
    by_task: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for m in all_meta:
        by_task[m["task_id"]].append(m)

    by_diff: Dict[str, List[Tuple[float, float, bool]]] = collections.defaultdict(list)
    for row in rows:
        tid = row["task_id"]
        ms = by_task.get(tid, [])
        if not ms:
            continue
        mean_sc = sum(x["score"] for x in ms) / len(ms)
        best_sc = max(x["score"] for x in ms)
        any_pass = any(x["passed"] and x["submitted"] for x in ms)
        by_diff[row["level"]["name"]].append((mean_sc, best_sc, any_pass))

    summary = {
        "levels_file": str(args.levels),
        "model": args.model,
        "provider": args.provider,
        "k": args.k,
        "total_queries": len(rows),
        "total_trajectories": len(all_meta),
        "submit_rate": round(sum(1 for x in all_meta if x["submitted"]) / max(1, len(all_meta)), 4),
        "mean_score_all": round(sum(x["score"] for x in all_meta) / max(1, len(all_meta)), 4),
        "by_difficulty": {
            d: {
                "queries": len(v),
                "mean_score": round(sum(x[0] for x in v) / len(v), 4),
                "best_of_k_mean_score": round(sum(x[1] for x in v) / len(v), 4),
                "pass_at_k_rate": round(sum(1 for x in v if x[2]) / len(v), 4),
            }
            for d, v in sorted(by_diff.items())
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== SAMPLING SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
