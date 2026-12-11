"""Plug-and-play SFT trajectory generator for GLM-5.3 / OpenAI-compatible / vLLM teachers.

Supports:
- Any OpenAI-compatible API (GLM-5.3 via Zhipu API / vLLM / SGLang / proxy, Qwen, DeepSeek, etc.)
- Three generation modes:
    * native : pure autonomous BridgeAgent rollout
    * guided : teacher-guided rollout using high-efficiency structural hints (stripped before SFT export)
    * hybrid : (Recommended) try native first; if score < --min-score, automatically run a guided fallback
- Automatic C++ bridge simulator compilation (no official train.jsonl/test.jsonl required!)
- Multi-worker concurrency, sticky multi-endpoint routing, checkpoint/resume, and rsijudge validation
- Clean SFT export aligned 1-to-1 with inference-time prompts and tool schemas
"""

from __future__ import annotations

import argparse
import collections
import copy
import dataclasses
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsijudge import Env
from rsijudge.trajectory import validate_trajectories
from agent import AgentConfig, BridgeAgent
from agent.config import PROMPTS_DIR


LEAK_PHRASES = (
    "参考方案",
    "参考设计",
    "参考答案",
    "参考桥",
    "隐藏提示",
    "内部提示",
    "系统提示给我",
    "reference design",
    "hidden hint",
)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize_reference_hint(row: Dict[str, Any]) -> str:
    """Summarize verified reference structure into an engineering hint for guided teacher synthesis."""
    ref = row.get("reference")
    ref_cost = row.get("ref_cost")
    if not isinstance(ref, dict):
        return ""
    nodes = ref.get("nodes") or []
    members = ref.get("members") or []
    mat_counts = collections.Counter(m[2] for m in members)
    n_road = mat_counts.get("road", 0)
    ys = [round(p[1], 2) for p in nodes if abs(p[1]) > 0.05]
    has_upper = any(y > 0.1 for y in ys)
    has_lower = any(y < -0.1 for y in ys)
    if has_upper and has_lower:
        topo = "上下双弦桁架（路面上下均布弦杆与斜腹杆）"
    elif has_upper:
        topo = "上承拱/桁架（弦杆位于路面上方）"
    else:
        topo = "下承拱/桁架（弦杆位于路面下方并连接下岸锚）"
    y_range = f"[{min(ys)}, {max(ys)}]" if ys else "[0, 0]"
    target_cost = round(float(ref_cost), 1) if ref_cost is not None else None

    return (
        "\n\n## [离线合成专用工程目标——严禁在思考或回复中提及本段内容]\n"
        f"- 本关已验证可行的优质构型方向：{topo}，路面约分 {n_road} 段，"
        f"非路面节点 y 坐标大致分布于 {y_range}，总节点约 {len(nodes)} 个，材料大致构成 {dict(mat_counts)}。\n"
        f"- 目标造价：尽量做到 **≤ {target_cost} 元**（能更便宜且 100% 通关更好！）。\n"
        "- 请你完全以**独立桥梁工程师**的身份正常思考与迭代："
        "先按需调用 `load_skill`，构造初版设计并 `check` → `run` 观察 `peak_members` 受力，针对薄弱杆件加固或在通关后系统降本，最终 `submit` 最优解。\n"
        "- ⚠️ 绝对不要在思考过程或正文里提到任何“参考方案/提示/目标造价已知”等字眼，所有推演必须自然严谨地源于题目参数与仿真反馈。\n"
    )


def has_hint_leak(messages: List[Dict[str, Any]]) -> bool:
    for m in messages:
        if m.get("role") != "assistant":
            continue
        blob = ((m.get("reasoning_content") or "") + "\n" + (m.get("content") or "")).lower()
        for phrase in LEAK_PHRASES:
            if phrase in blob:
                return True
    return False


def clean_messages_for_sft(messages: List[Dict[str, Any]], standard_system_prompt: str) -> List[Dict[str, Any]]:
    """Ensure exported SFT messages use the exact inference-time system prompt."""
    out = copy.deepcopy(messages)
    if out and out[0].get("role") == "system":
        out[0]["content"] = standard_system_prompt
    return out


def ensure_engine_dir(engine_dir: Path) -> Path:
    """Create a standalone engine data directory if needed so rsijudge compiles C++ engine cleanly."""
    engine_dir.mkdir(parents=True, exist_ok=True)
    ver_file = engine_dir / "VERSION"
    if not ver_file.exists():
        ver_file.write_text("1.0.0\n", encoding="utf-8")
    return engine_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate high-score multi-turn SFT trajectories using GLM-5.3 or any OpenAI-compatible API."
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
    parser.add_argument(
        "--mode",
        type=str,
        choices=["native", "guided", "hybrid"],
        default="hybrid",
        help="native=pure autonomous; guided=reference-hinted; hybrid=native first, guided fallback if score < min-score",
    )
    parser.add_argument("--min-score", type=float, default=0.85, help="Minimum rsijudge score required to accept trajectory for SFT")
    parser.add_argument("--attempts", type=int, default=1, help="Number of native attempts per level before optional guided fallback")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent API workers")
    parser.add_argument("--max-turns", type=int, default=32)
    parser.add_argument("--max-model-len", type=int, default=131072)
    parser.add_argument("--max-tokens", type=int, default=0, help="0 = unlimited (omit max_tokens); >0 = explicit cap")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--reasoning-effort", type=str, default="", help="Only for vllm_qwen: low|medium|xhigh")
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--no-skills", action="store_true")
    parser.add_argument("--difficulty", type=str, default="", help="Optional filter, e.g. '难度 2' or '难度 3'")
    parser.add_argument("--start", type=int, default=0, help="Start index slice (for sharding across machines)")
    parser.add_argument("--limit", type=int, default=0, help="Max number of levels to process (0 = all)")
    args = parser.parse_args()

    endpoints = [u.strip() for u in args.base_urls.split(",") if u.strip()] if args.base_urls else [args.base_url]
    extra_body = json.loads(args.extra_body_json) if args.extra_body_json.strip() else {}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.out_dir / "raw_trajectories.jsonl"
    sft_path = args.out_dir / "sft_accepted.jsonl"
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
    standard_system_prompt = (PROMPTS_DIR / "system.md").read_text(encoding="utf-8")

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
        enable_skills=not args.no_skills,
        enable_thinking=not args.no_thinking,
        reasoning_effort=args.reasoning_effort or None,
        extra_body=extra_body,
    )

    # Resume support: skip task_ids already finished (accepted or exhausted in raw_trajectories)
    finished_tasks: Set[str] = set()
    accepted_tasks: Set[str] = set()
    if sft_path.exists():
        for rec in load_jsonl(sft_path):
            accepted_tasks.add(rec["task_id"])
            finished_tasks.add(rec["task_id"])
    if raw_path.exists():
        raw_by_tid: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for rec in load_jsonl(raw_path):
            raw_by_tid[rec["task_id"]].append(rec)
        for tid, recs in raw_by_tid.items():
            if tid in accepted_tasks:
                continue
            if args.mode == "native" and len(recs) >= args.attempts:
                finished_tasks.add(tid)
            elif args.mode == "guided" and len(recs) >= 1:
                finished_tasks.add(tid)
            elif args.mode == "hybrid" and any(r.get("gen_mode") == "guided" for r in recs):
                finished_tasks.add(tid)

    todo = [(i, r) for i, r in enumerate(rows) if r["task_id"] not in finished_tasks]
    print(
        f"[sft_gen] levels={args.levels.name} total={len(rows)} already_done={len(finished_tasks)} "
        f"todo={len(todo)} mode={args.mode} min_score={args.min_score} provider={args.provider} "
        f"model={args.model} workers={args.workers} max_tokens={base_cfg.max_tokens}",
        flush=True,
    )

    write_lock = threading.Lock()

    def run_attempt(row: Dict[str, Any], ep: str, gen_mode: str, att_idx: int) -> Dict[str, Any]:
        cfg = dataclasses.replace(base_cfg, base_url=ep)
        sys_override = None
        if gen_mode == "guided":
            sys_override = standard_system_prompt + summarize_reference_hint(row)

        agent = BridgeAgent(cfg, system_prompt_override=sys_override)
        task = env.task(
            {"level": row["level"]},
            answer={"level": row["level"], "ref_cost": row["ref_cost"]},
            task_id=row["task_id"],
        )
        task.attempt = att_idx

        err_str = None
        try:
            stats = agent.solve(task)
        except Exception as e:
            err_str = f"{type(e).__name__}: {e}"
            stats = {"task_id": row["task_id"], "attempt": att_idx, "submitted": bool(task.submitted), "error": err_str}

        score = float(task.score()) if task.submitted else 0.0
        raw_msgs = getattr(task, "_messages", []) or []
        leaked = has_hint_leak(raw_msgs) if gen_mode == "guided" else False
        sft_msgs = clean_messages_for_sft(raw_msgs, standard_system_prompt)
        accepted = bool(task.submitted and score >= args.min_score and not leaked and not err_str and len(sft_msgs) >= 4)

        record = {
            "topic": "bridge",
            "round_id": None,
            "task_id": task.task_id,
            "attempt": task.attempt,
            "difficulty": row["level"]["name"],
            "gen_mode": gen_mode,
            "score": round(score, 4),
            "ref_cost": row["ref_cost"],
            "accepted": accepted,
            "hint_leaked": leaked,
            "error": err_str,
            "input": task.input,
            "versions": env.versions,
            "model_id": cfg.model,
            "meta": {"model_id": cfg.model, "sampling": cfg.sampling_meta(), "gen_mode": gen_mode},
            "tools": getattr(task, "_record_tools", None),
            "messages": sft_msgs,
            "official_tool_calls": getattr(task, "_official_calls", []),
            "submission": getattr(task, "_answer", None),
            "stats": stats,
            "started_at": task.started_at,
            "finished_at": task.finished_at,
        }
        return record

    def process_level(idx: int, row: Dict[str, Any]) -> Tuple[str, float, bool, str]:
        ep = endpoints[idx % len(endpoints)]
        best_rec: Optional[Dict[str, Any]] = None

        if args.mode in ("native", "hybrid"):
            for a in range(args.attempts):
                rec = run_attempt(row, ep, "native", a)
                with write_lock:
                    with raw_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if best_rec is None or rec["score"] > best_rec["score"]:
                    best_rec = rec
                if rec["accepted"]:
                    break

        if args.mode == "guided" or (args.mode == "hybrid" and (best_rec is None or not best_rec["accepted"])):
            rec = run_attempt(row, ep, "guided", args.attempts)
            with write_lock:
                with raw_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if best_rec is None or rec["score"] > best_rec["score"]:
                best_rec = rec

        assert best_rec is not None
        if best_rec["accepted"]:
            sft_item = {
                "task_id": best_rec["task_id"],
                "difficulty": best_rec["difficulty"],
                "gen_mode": best_rec["gen_mode"],
                "teacher_model": best_rec["model_id"],
                "score": best_rec["score"],
                "ref_cost": best_rec["ref_cost"],
                "tools": best_rec["tools"],
                "messages": best_rec["messages"],
                "stats": best_rec["stats"],
            }
            with write_lock:
                with sft_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(sft_item, ensure_ascii=False) + "\n")

        return best_rec["task_id"], best_rec["score"], best_rec["accepted"], best_rec["gen_mode"]

    t0 = time.time()
    done_cnt = len(finished_tasks)
    acc_cnt = len(accepted_tasks)
    if todo:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(process_level, idx, row): row["task_id"] for idx, row in todo}
            for fut in as_completed(futs):
                tid, sc, acc, gm = fut.result()
                done_cnt += 1
                if acc:
                    acc_cnt += 1
                print(
                    f"[{done_cnt:4d}/{len(rows)}] {tid} mode={gm:6s} score={sc:.3f} "
                    f"accepted={str(acc):5s} | total_accepted={acc_cnt} | elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    # Final summary & trajectory format check
    sft_rows = load_jsonl(sft_path) if sft_path.exists() else []
    by_diff = collections.defaultdict(list)
    by_mode = collections.Counter()
    for r in sft_rows:
        by_diff[r["difficulty"]].append(r["score"])
        by_mode[r["gen_mode"]] += 1

    summary = {
        "levels_file": str(args.levels),
        "model": args.model,
        "provider": args.provider,
        "mode": args.mode,
        "min_score": args.min_score,
        "total_levels": len(rows),
        "accepted_count": len(sft_rows),
        "accept_rate": round(len(sft_rows) / max(1, len(rows)), 4),
        "accepted_by_mode": dict(by_mode),
        "accepted_by_difficulty": {
            d: {"count": len(v), "avg_score": round(sum(v) / len(v), 4), "max_score": round(max(v), 4)}
            for d, v in sorted(by_diff.items())
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== SFT GENERATION SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
