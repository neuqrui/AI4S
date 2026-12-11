"""Stateful segment-aware context manager.

Preserves:
1. Full verbatim chronological messages (`saved_messages`) for rsijudge compliance.
2. Exact training-aligned `segments`: whenever working context crosses `compress_threshold_tokens`
   (default 96K), closes the current segment, compacts ONCE into a fresh prefix
   `[system, user, summary, recent_turns]`, and starts a new segment with `trainable_start_idx`
   marking where newly generated turns begin (no prompt-target mismatch, no double-loss on
   carried-over turns, and 100% KV prefix-cache reuse between compactions).
"""

from __future__ import annotations

import copy
import json
from typing import Any, Dict, List, Optional, Set, Tuple


ALL_MATERIALS = ("road", "wood", "steel", "cable")


def format_level_prompt(level: Dict[str, Any]) -> str:
    """Format a bridge level cleanly and losslessly without bloated JSON whitespace."""
    anchors = level.get("anchors", [])
    anchor_str = ", ".join(f'"A{i}": {pt}' for i, pt in enumerate(anchors))
    xs = [pt[0] for pt in anchors] if anchors else [0, 0]
    span = round(max(xs) - min(xs), 4)

    banned = set(level.get("banned") or [])
    usable = [m for m in ALL_MATERIALS if m not in banned]
    extra_banned = sorted(m for m in banned if m in ALL_MATERIALS)

    solids = level.get("solid") or []
    rock_lines = []
    if len(solids) > 2:
        for idx, poly in enumerate(solids[2:], start=2):
            rock_lines.append(f"  - solid[{idx}] (礁石禁止放节点区域): {json.dumps(poly)}")
    rock_block = (
        "\n".join(rock_lines)
        if rock_lines
        else "  - 无河中礁石（仅左右两岸 solid[0], solid[1]）"
    )

    scenario_lines = []
    for i, sc in enumerate(level.get("scenarios") or [], start=1):
        veh_parts = []
        for v in sc.get("vehicles", []):
            vtype = v.get("type")
            vfrom = v.get("from")
            vt = v.get("t")
            vmass = v.get("mass")
            mass_s = f", mass={vmass}kg" if vmass is not None else ""
            veh_parts.append(f"{vtype}({vfrom}, t={vt}s{mass_s})")
        sc_name = sc.get("name", f"场景{i}")
        scenario_lines.append(f"  {i}. {sc_name}: " + ", ".join(veh_parts))

    desc = level.get("desc", "")
    budget = level.get("budget")
    tmax = level.get("tmax")
    water_y = level.get("water_y")
    kill_y = level.get("kill_y")
    build_area_s = json.dumps(level.get("build_area"), ensure_ascii=False)
    finish_s = json.dumps(level.get("finish"), ensure_ascii=False)
    banned_note = f"（⚠️ 禁用常规材料：{extra_banned}！）" if extra_banned else "（4种常规材料均可用）"

    lines = [
        f"请为以下关卡设计桥梁（河宽 {span}m）：",
        f"- 关卡说明：{desc}",
        f"- 预算 budget：{budget} 元 | 时限 tmax：{tmax} s | 水面 water_y：{water_y} | 坠落线 kill_y：{kill_y}",
        f"- 可用材料：{usable}{banned_note}",
        f"- 可建造范围 build_area：{build_area_s}",
        f"- 锚点 anchors：{anchor_str}",
        f"- 终点 finish：{finish_s}",
        "- 河中障碍物：",
        rock_block,
        "- 车辆场景 scenarios：",
        *scenario_lines,
        "",
        "用 check 校验合法性，合法后立刻 run 仿真迭代优化，最后务必调用 submit 提交最佳设计。",
    ]
    return "\n".join(lines)


def estimate_messages_tokens(messages: List[Dict[str, Any]]) -> int:
    """Conservative token estimator (JSON coordinates are dense: ~1.6-1.8 chars/token)."""
    total_chars = 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            total_chars += len(c)
        elif c is not None:
            total_chars += len(json.dumps(c, ensure_ascii=False))
        tcs = m.get("tool_calls")
        if tcs:
            total_chars += len(json.dumps(tcs, ensure_ascii=False))
    return int(total_chars / 1.7) + len(messages) * 12


def _strip_reasoning(msg: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in msg.items() if k not in ("reasoning_content", "reasoning")}


def _group_turns(tail_messages: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    turns: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    for m in tail_messages:
        if m.get("role") == "assistant":
            if cur:
                turns.append(cur)
            cur = [m]
        else:
            if not cur:
                cur = [m]
            else:
                cur.append(m)
    if cur:
        turns.append(cur)
    return turns


class ContextManager:
    """Stateful segment-aware context manager for 128K multi-turn inference and SFT logging."""

    def __init__(
        self,
        initial_messages: Optional[List[Dict[str, Any]]] = None,
        compress_threshold_tokens: int = 96000,
        hard_max_prompt_tokens: int = 116000,
        keep_recent_turns: int = 4,
    ):
        self.compress_threshold_tokens = compress_threshold_tokens
        self.hard_max_prompt_tokens = hard_max_prompt_tokens
        self.keep_recent_turns = keep_recent_turns

        self.history: List[Dict[str, Any]] = []
        self.loaded_skills: List[str] = []
        self.active_loaded_skills: Set[str] = set()
        self.best_passed: Optional[Tuple[float, Dict[str, Any], int]] = None
        self.best_partial: Optional[Tuple[int, float, Dict[str, Any], int]] = None
        self.compression_count: int = 0
        self.last_actual_prompt_tokens: int = 0

        # Active working segment state
        init = copy.deepcopy(initial_messages) if initial_messages else []
        self._header: List[Dict[str, Any]] = copy.deepcopy(init[:2])
        self._active_messages: List[Dict[str, Any]] = init
        self._seg_start_turn: int = 1
        self._seg_last_turn: int = 0
        self._seg_trainable_start_idx: int = len(init)
        self._seg_compressed_before: bool = False
        self._completed_segments: List[Dict[str, Any]] = []

    def append_message(self, msg: Dict[str, Any], turn: Optional[int] = None) -> None:
        """Append a newly generated message (assistant/tool/user) to the current active segment."""
        self._active_messages.append(copy.deepcopy(msg))
        if turn is not None:
            self._seg_last_turn = max(self._seg_last_turn, turn)

    def record_tool_outcome(
        self,
        tool_name: str,
        raw_args: Any,
        raw_result: str,
    ) -> None:
        parsed_args: Optional[Dict[str, Any]] = None
        if isinstance(raw_args, dict):
            parsed_args = raw_args
        elif isinstance(raw_args, str):
            try:
                val = json.loads(raw_args)
                if isinstance(val, dict):
                    parsed_args = val
            except Exception:
                parsed_args = None

        try:
            res = json.loads(raw_result)
        except Exception:
            res = {}

        if tool_name == "load_skill":
            sk = res.get("skill")
            if sk:
                if sk not in self.loaded_skills:
                    self.loaded_skills.append(sk)
                if "content" in res:
                    self.active_loaded_skills.add(sk)
            return

        if tool_name not in ("check", "run"):
            return

        design = parsed_args.get("design") if isinstance(parsed_args, dict) else None
        n_nodes = len(design.get("nodes", [])) if isinstance(design, dict) and isinstance(design.get("nodes"), list) else None
        n_mems = len(design.get("members", [])) if isinstance(design, dict) and isinstance(design.get("members"), list) else None

        idx = len(self.history) + 1
        entry: Dict[str, Any] = {
            "idx": idx,
            "tool": tool_name,
            "nodes": n_nodes,
            "members": n_mems,
        }

        if "error" in res:
            err_code = res["error"].get("code")
            entry["status"] = f"error:{err_code}"
            self.history.append(entry)
            return

        if res.get("legal") is False:
            errs = res.get("errors") or []
            entry["legal"] = False
            entry["errors"] = errs[:3]
            self.history.append(entry)
            return

        entry["legal"] = True
        cost = res.get("cost")
        entry["cost"] = round(cost, 1) if isinstance(cost, (int, float)) else cost

        if tool_name == "run":
            passed = bool(res.get("passed"))
            arrived = int(res.get("arrived", 0))
            total = int(res.get("total", 0))
            scenarios = res.get("scenarios") or []
            broken = sum(int(s.get("broken_members", 0)) for s in scenarios)
            max_lr = 0.0
            anomalies = [s.get("anomaly") for s in scenarios if s.get("anomaly")]
            for s in scenarios:
                for pm in s.get("peak_members") or []:
                    lr = pm.get("load_ratio")
                    if isinstance(lr, (int, float)) and lr > max_lr:
                        max_lr = lr
            entry.update(
                {
                    "passed": passed,
                    "arrived": f"{arrived}/{total}",
                    "broken": broken,
                    "max_lr": round(max_lr, 2) if max_lr > 0 else None,
                }
            )
            if anomalies:
                entry["anomaly"] = anomalies[0]

            if isinstance(design, dict) and isinstance(cost, (int, float)):
                if passed:
                    if self.best_passed is None or cost < self.best_passed[0]:
                        self.best_passed = (float(cost), copy.deepcopy(design), idx)
                else:
                    cand = (arrived, -float(cost))
                    if self.best_partial is None or cand > (self.best_partial[0], self.best_partial[1]):
                        self.best_partial = (arrived, -float(cost), copy.deepcopy(design), idx)

        self.history.append(entry)

    def _build_compacted_summary(self, omitted_turn_count: int) -> str:
        lines = [
            f"[上下文压缩摘要：已省略较早的 {omitted_turn_count} 轮完整消息以节省上下文空间，保留关键记录如下]",
        ]
        if self.loaded_skills:
            lines.append(f"- 已查阅过的技能：{self.loaded_skills}（若正文已被压缩移除，可按需重新加载）")
        lines.append("- 历史 check/run 尝试记录：")
        for h in self.history[-25:]:
            h_idx = h["idx"]
            h_nodes = h.get("nodes")
            h_mems = h.get("members")
            h_cost = h.get("cost")
            if h.get("tool") == "check":
                if h.get("legal"):
                    lines.append(
                        f"  #{h_idx} check: legal=True, nodes={h_nodes}, members={h_mems}, cost={h_cost}"
                    )
                else:
                    err_info = h.get("errors", h.get("status"))
                    lines.append(f"  #{h_idx} check: legal=False, errors={err_info}")
            else:
                if h.get("legal"):
                    h_anom = h.get("anomaly")
                    anom_s = f", anomaly={h_anom}" if h_anom else ""
                    lines.append(
                        f"  #{h_idx} run: passed={h.get('passed')}, arrived={h.get('arrived')}, "
                        f"cost={h_cost}, broken={h.get('broken')}, max_lr={h.get('max_lr')}{anom_s}"
                    )
                else:
                    err_info = h.get("errors", h.get("status"))
                    lines.append(f"  #{h_idx} run: legal=False, errors={err_info}")

        if self.best_passed is not None:
            cost, design, idx = self.best_passed
            lines.append(f"\n- 当前历史最优【已通关】设计（来自 #{idx}，造价 {cost:.1f}，可直接 submit 或继续降本）：")
            lines.append(json.dumps(design, ensure_ascii=False))
        elif self.best_partial is not None:
            arrived, neg_cost, design, idx = self.best_partial
            lines.append(
                f"\n- 当前历史最佳【部分到达】设计（来自 #{idx}，到达 {arrived} 辆，造价 {-neg_cost:.1f}）："
            )
            lines.append(json.dumps(design, ensure_ascii=False))

        lines.append("\n请基于以上最优记录和最近几轮反馈继续迭代或调用 submit。")
        return "\n".join(lines)

    def _refresh_active_skills(self, messages: List[Dict[str, Any]]) -> None:
        self.active_loaded_skills.clear()
        for msg in messages:
            if msg.get("role") == "tool" and msg.get("name") == "load_skill":
                try:
                    result = json.loads(msg.get("content") or "{}")
                except (TypeError, ValueError):
                    continue
                if isinstance(result, dict) and result.get("content") and isinstance(result.get("skill"), str):
                    self.active_loaded_skills.add(result["skill"])

    def _compact_active_and_split_segment(self, next_turn: int) -> None:
        """Close the current segment, compact active_messages ONCE, and start a new segment."""
        # Close current segment only if it actually generated at least one new message
        if len(self._active_messages) > self._seg_trainable_start_idx:
            self._completed_segments.append(
                {
                    "segment_id": len(self._completed_segments),
                    "compressed_before": self._seg_compressed_before,
                    "start_turn": self._seg_start_turn,
                    "end_turn": self._seg_last_turn,
                    "trainable_start_idx": self._seg_trainable_start_idx,
                    "messages": copy.deepcopy(self._active_messages),
                }
            )

        # Build compacted prefix from stripped active messages
        stripped = [_strip_reasoning(m) for m in self._active_messages]
        header = copy.deepcopy(self._header) if self._header else stripped[:2]
        # Skip header (and any prior summary user msg) when grouping assistant turns
        tail_start = 2
        if len(stripped) > 2 and stripped[2].get("role") == "user" and "[上下文压缩摘要" in str(stripped[2].get("content", "")):
            tail_start = 3
        turns = _group_turns(stripped[tail_start:])
        if len(turns) <= 1:
            return

        self.compression_count += 1
        new_prefix = stripped
        for keep in (self.keep_recent_turns, 3, 2, 1):
            if len(turns) <= keep:
                continue
            omitted = len(turns) - keep
            summary_msg = {
                "role": "user",
                "content": self._build_compacted_summary(omitted),
            }
            recent_msgs = [m for t in turns[-keep:] for m in t]
            candidate = header + [summary_msg] + recent_msgs
            if estimate_messages_tokens(candidate) <= self.hard_max_prompt_tokens or keep == 1:
                new_prefix = candidate
                break

        self._active_messages = new_prefix
        self._seg_start_turn = next_turn
        self._seg_last_turn = next_turn - 1
        self._seg_trainable_start_idx = len(new_prefix)
        self._seg_compressed_before = True
        # Reset server token tracker so we don't immediately re-compact on the next turn
        self.last_actual_prompt_tokens = 0

    def build_llm_messages(self, next_turn: int = 1) -> List[Dict[str, Any]]:
        """Build message list for the next LLM call with reasoning stripped and stateful compaction."""
        stripped = [_strip_reasoning(m) for m in self._active_messages]
        if len(stripped) > 2:
            est = max(estimate_messages_tokens(stripped), self.last_actual_prompt_tokens)
            if est > self.compress_threshold_tokens:
                self._compact_active_and_split_segment(next_turn=next_turn)
                stripped = [_strip_reasoning(m) for m in self._active_messages]

        self._refresh_active_skills(stripped)
        return stripped

    def finalize_segments(self) -> List[Dict[str, Any]]:
        """Return all segments (each is an exact, context-faithful SFT multi-turn sequence)."""
        segments = copy.deepcopy(self._completed_segments)
        if len(self._active_messages) > self._seg_trainable_start_idx:
            segments.append(
                {
                    "segment_id": len(segments),
                    "compressed_before": self._seg_compressed_before,
                    "start_turn": self._seg_start_turn,
                    "end_turn": self._seg_last_turn,
                    "trainable_start_idx": self._seg_trainable_start_idx,
                    "messages": copy.deepcopy(self._active_messages),
                }
            )
        return segments
