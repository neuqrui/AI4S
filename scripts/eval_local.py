"""Local parallel evaluator on val_15.jsonl (or any bridge split) using rsijudge Env."""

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
    engine_dir.mkdir(parents=True, exist_ok=True)
    ver_file = engine_dir / "VERSION"
    if not ver_file.exists():
        ver_file.write_text("1.0.0\n", encoding="utf-8")
    return engine_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BridgeAgent on a local split.")
    parser.add_argument("--split", type=Path, default=ROOT / "data/val_15.jsonl")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/bridge_engine")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--base-url", type=str, default=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8061/v1"))
    parser.add_argument("--base-urls", type=str, default="", help="Comma-separated vLLM endpoints for sticky DP routing")
    parser.add_argument("--api-key", type=str, default=os.environ.get("LLM_API_KEY", "EMPTY"))
    parser.add_argument("--model", type=str, default=os.environ.get("LLM_MODEL", "Qwen3.5-4B"))
    parser.add_argument("--provider", type=str, choices=["openai", "glm", "vllm_qwen"], default="vllm_qwen")
    parser.add_argument("--extra-body-json", type=str, default="")
    parser.add_argument("--attempts", type=int, default=2, help="Independent attempts per level (official=8)")
    parser.add_argument("--workers", type=int, default=12, help="Concurrent evaluation workers")
    parser.add_argument("--max-turns", type=int, default=36)
    parser.add_argument("--max-model-len", type=int, default=131072)
    parser.add_argument("--max-tokens", type=int, default=0, help="0 = unlimited; >0 = explicit per-turn cap")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--reasoning-effort", type=str, default="", help="Optional for vllm_qwen: low | medium | xhigh")
    parser.add_argument("--compress-threshold", type=int, default=96000)
    parser.add_argument("--hard-max-prompt-tokens", type=int, default=116000)
    parser.add_argument("--enable-skills", action="store_true", help="Optional: enable legacy load_skill tool (off by default)")
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of tasks")
    args = parser.parse_args()

    endpoints = [u.strip() for u in args.base_urls.split(",") if u.strip()] if args.base_urls else [args.base_url]
    extra_body = json.loads(args.extra_body_json) if args.extra_body_json.strip() else {}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.out_dir / "results.jsonl"
    traj_path = args.out_dir / "trajectories.jsonl"
    summary_path = args.out_dir / "summary.json"

    rows = load_jsonl(args.split)
    if args.limit > 0:
        rows = rows[: args.limit]

    base_cfg = AgentConfig(
        base_url=endpoints[0],
        api_key=args.api_key,
        model=args.model,
        provider=args.provider,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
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

    engine_dir = ensure_engine_dir(args.data_dir)
    env = Env("bridge", mode="train", data_dir=engine_dir, record=False)

    done_keys: Set[Tuple[str, int]] = set()
    existing_results: List[Dict[str, Any]] = []
    if results_path.exists():
        for rec in load_jsonl(results_path):
            done_keys.add((rec["task_id"], int(rec["attempt"])))
            existing_results.append(rec)

    work_items = []
    idx = 0
    for row in rows:
        for att in range(args.attempts):
            if (row["task_id"], att) not in done_keys:
                ep = endpoints[idx % len(endpoints)]
                work_items.append((row, att, ep))
                idx += 1

    total_expected = len(rows) * args.attempts
    print(
        f"[eval_local] split={args.split.name} tasks={len(rows)} attempts={args.attempts} "
        f"total={total_expected} todo={len(work_items)} workers={args.workers} "
        f"endpoints={len(endpoints)} provider={base_cfg.provider} model={base_cfg.model} "
        f"ctx={base_cfg.max_model_len} max_tok={base_cfg.max_tokens} effort={base_cfg.reasoning_effort}",
        flush=True,
    )

    write_lock = threading.Lock()
    all_results: List[Dict[str, Any]] = list(existing_results)

    def run_one(row: Dict[str, Any], att: int, endpoint: str) -> Dict[str, Any]:
        cfg = dataclasses.replace(base_cfg, base_url=endpoint)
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
        rec = {
            **stats,
            "endpoint": endpoint,
            "difficulty": row["level"]["name"],
            "ref_cost": row["ref_cost"],
            "budget": row["level"]["budget"],
            "score": round(score, 4),
            "passed_and_submitted": bool(task.submitted and score > 0 and stats.get("best_passed_cost") is not None),
        }
        if err_str:
            rec["error"] = err_str

        traj = {
            "topic": "bridge",
            "round_id": None,
            "task_id": task.task_id,
            "attempt": task.attempt,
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
            with results_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            with traj_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(traj, ensure_ascii=False) + "\n")

        return rec

    t_start = time.time()
    completed = len(existing_results)
    if work_items:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(run_one, row, att, ep): (row["task_id"], att) for row, att, ep in work_items}
            for fut in as_completed(futs):
                rec = fut.result()
                all_results.append(rec)
                completed += 1
                print(
                    f"[{completed:3d}/{total_expected}] {rec['task_id']}#{rec['attempt']} "
                    f"({rec['difficulty']}) score={rec['score']:.3f} sub={rec.get('submitted')} "
                    f"turns={rec.get('turns', 0)} chk={rec.get('check_calls', 0)} "
                    f"run={rec.get('run_calls', 0)} sk={rec.get('skill_calls', 0)} "
                    f"cmp={rec.get('compressions', 0)} best_cost={rec.get('best_passed_cost')} "
                    f"ref={rec['ref_cost']:.0f} t={rec.get('elapsed_s', 0)}s"
                    + (f" ERR={rec['error']}" if rec.get("error") else ""),
                    flush=True,
                )

    by_task: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in all_results:
        by_task[r["task_id"]].append(r)

    task_summaries = []
    by_diff: Dict[str, List[float]] = collections.defaultdict(list)
    for row in rows:
        tid = row["task_id"]
        atts = by_task.get(tid, [])
        mean_score = sum(x["score"] for x in atts) / len(atts) if atts else 0.0
        sub_rate = sum(1 for x in atts if x.get("submitted")) / len(atts) if atts else 0.0
        pass_rate = sum(1 for x in atts if x.get("best_passed_cost") is not None) / len(atts) if atts else 0.0
        diff = row["level"]["name"]
        by_diff[diff].append(mean_score)
        task_summaries.append(
            {
                "task_id": tid,
                "difficulty": diff,
                "ref_cost": row["ref_cost"],
                "attempts": len(atts),
                "mean_score": round(mean_score, 4),
                "scores": [x["score"] for x in sorted(atts, key=lambda z: z["attempt"])],
                "submit_rate": round(sub_rate, 3),
                "any_passed_rate": round(pass_rate, 3),
            }
        )

    total_score = sum(t["mean_score"] for t in task_summaries)
    mean_per_task = total_score / len(task_summaries) if task_summaries else 0.0
    projected_30 = mean_per_task * 30.0

    summary = {
        "split": str(args.split),
        "model": base_cfg.model,
        "endpoints": endpoints,
        "config": base_cfg.sampling_meta(),
        "tasks": len(rows),
        "attempts_per_task": args.attempts,
        "total_attempts": len(all_results),
        "total_score": round(total_score, 4),
        "max_possible_score": round(len(rows) * 1.5, 2),
        "mean_score_per_task": round(mean_per_task, 4),
        "projected_30_task_score": round(projected_30, 4),
        "by_difficulty": {
            d: {
                "count": len(vals),
                "sum_score": round(sum(vals), 4),
                "mean_score": round(sum(vals) / len(vals), 4),
            }
            for d, vals in sorted(by_diff.items())
        },
        "overall_submit_rate": round(
            sum(1 for x in all_results if x.get("submitted")) / max(1, len(all_results)), 4
        ),
        "overall_any_passed_rate": round(
            sum(1 for x in all_results if x.get("best_passed_cost") is not None) / max(1, len(all_results)), 4
        ),
        "avg_turns": round(sum(x.get("turns", 0) for x in all_results) / max(1, len(all_results)), 2),
        "avg_check_calls": round(sum(x.get("check_calls", 0) for x in all_results) / max(1, len(all_results)), 2),
        "avg_run_calls": round(sum(x.get("run_calls", 0) for x in all_results) / max(1, len(all_results)), 2),
        "avg_skill_calls": round(sum(x.get("skill_calls", 0) for x in all_results) / max(1, len(all_results)), 2),
        "total_compressions": sum(x.get("compressions", 0) for x in all_results),
        "max_prompt_tokens_seen": max((x.get("max_prompt_tokens", 0) for x in all_results), default=0),
        "elapsed_s": round(time.time() - t_start, 2),
        "per_task": task_summaries,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"SUMMARY ({base_cfg.model}) | {len(rows)} tasks x {args.attempts} attempts")
    print(f"  Total Score       : {summary['total_score']:.4f} / {summary['max_possible_score']:.1f}  (mean/task = {summary['mean_score_per_task']:.4f})")
    print(f"  Projected Test(30): {summary['projected_30_task_score']:.4f} / 45.0")
    for d, info in summary["by_difficulty"].items():
        print(f"    - {d}: mean={info['mean_score']:.4f} (sum={info['sum_score']:.4f}, n={info['count']})")
    print(
        f"  Submit rate={summary['overall_submit_rate']*100:.1f}% | "
        f"Any-passed rate={summary['overall_any_passed_rate']*100:.1f}% | "
        f"avg turns={summary['avg_turns']} | chk={summary['avg_check_calls']} | "
        f"run={summary['avg_run_calls']} | skill={summary['avg_skill_calls']} | "
        f"max_prompt_tok={summary['max_prompt_tokens_seen']} | compressions={summary['total_compressions']}"
    )
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
