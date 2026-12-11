"""BridgeAgent: compliant multi-turn inference loop compatible with rsijudge Env & GLM/OpenAI/vLLM."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from openai import OpenAI

from .config import AgentConfig, PROMPTS_DIR
from .context import ContextManager, estimate_messages_tokens, format_level_prompt
from .skill_tool import execute_load_skill, skill_tool_schema


def _extract_reasoning(message: Any) -> Optional[str]:
    rc = getattr(message, "reasoning_content", None)
    if rc is None:
        rc = getattr(message, "reasoning", None)
    if rc is None and hasattr(message, "model_extra") and isinstance(message.model_extra, dict):
        rc = message.model_extra.get("reasoning_content") or message.model_extra.get("reasoning")
    return rc


class BridgeAgent:
    def __init__(self, config: AgentConfig, system_prompt_override: Optional[str] = None):
        self.config = config
        self.system_prompt = (
            system_prompt_override
            if system_prompt_override is not None
            else (PROMPTS_DIR / "system.md").read_text(encoding="utf-8")
        )
        self.client = OpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            timeout=config.request_timeout,
        )

    def _build_request_kwargs(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "tools": tools,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
        }

        if self.config.max_tokens is not None and self.config.max_tokens > 0:
            est_in = estimate_messages_tokens(messages)
            safe_max_tokens = self.config.max_tokens
            headroom = self.config.max_model_len - est_in - 2048
            if headroom < safe_max_tokens:
                safe_max_tokens = max(2048, headroom)
            kwargs["max_tokens"] = safe_max_tokens

        extra_body: Dict[str, Any] = {}
        if self.config.provider == "vllm_qwen":
            if self.config.top_k is not None:
                extra_body["top_k"] = self.config.top_k
            ctk: Dict[str, Any] = {"enable_thinking": self.config.enable_thinking}
            if self.config.reasoning_effort:
                ctk["reasoning_effort"] = self.config.reasoning_effort
            extra_body["chat_template_kwargs"] = ctk
        elif self.config.provider == "glm":
            extra_body["thinking"] = {"type": "enabled" if self.config.enable_thinking else "disabled"}
        if self.config.extra_body:
            extra_body.update(self.config.extra_body)
        if extra_body:
            kwargs["extra_body"] = extra_body

        return kwargs

    def _chat_completion(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
    ) -> Any:
        kwargs = self._build_request_kwargs(messages, tools)
        last_err: Optional[Exception] = None
        for attempt in range(self.config.max_api_retries):
            try:
                return self.client.chat.completions.create(**kwargs)
            except Exception as e:
                last_err = e
                if attempt + 1 < self.config.max_api_retries:
                    time.sleep(min(30.0, 2.0 * (2 ** attempt)))
                else:
                    raise last_err

    def solve(self, task: Any) -> Dict[str, Any]:
        """Run one independent attempt on a rsijudge Task. Returns telemetry dict."""
        t0 = time.time()
        level = task.input["level"]

        tools: List[Dict[str, Any]] = list(task.tool_schemas)
        if self.config.enable_skills:
            tools.append(skill_tool_schema())

        saved_messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": format_level_prompt(level)},
        ]

        ctx = ContextManager(
            compress_threshold_tokens=self.config.compress_threshold_tokens,
            hard_max_prompt_tokens=self.config.hard_max_prompt_tokens,
            keep_recent_turns=self.config.keep_recent_turns,
        )

        stats: Dict[str, Any] = {
            "task_id": task.task_id,
            "attempt": task.attempt,
            "turns": 0,
            "check_calls": 0,
            "run_calls": 0,
            "skill_calls": 0,
            "submit_attempts": 0,
            "no_tool_turns": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "max_prompt_tokens": 0,
            "runs_left": 30,
        }

        no_tool_streak = 0
        try:
            for turn in range(1, self.config.max_turns + 1):
                if task.submitted:
                    break

                llm_messages = ctx.build_llm_messages(saved_messages)
                resp = self._chat_completion(llm_messages, tools)
                stats["turns"] = turn

                usage = getattr(resp, "usage", None)
                if usage is not None:
                    pt = int(getattr(usage, "prompt_tokens", 0) or 0)
                    ct = int(getattr(usage, "completion_tokens", 0) or 0)
                    stats["prompt_tokens"] += pt
                    stats["completion_tokens"] += ct
                    ctx.last_actual_prompt_tokens = pt
                    if pt > stats["max_prompt_tokens"]:
                        stats["max_prompt_tokens"] = pt

                choice = resp.choices[0]
                msg = choice.message
                finish_reason = getattr(choice, "finish_reason", None)
                assistant_record: Dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.content if msg.content is not None else "",
                }
                reasoning = _extract_reasoning(msg)
                if reasoning is not None:
                    assistant_record["reasoning_content"] = reasoning

                tool_calls = list(msg.tool_calls or [])
                if tool_calls:
                    assistant_record["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ]
                saved_messages.append(assistant_record)

                if not tool_calls:
                    no_tool_streak += 1
                    stats["no_tool_turns"] += 1
                    if no_tool_streak >= 3:
                        break
                    turns_rem = self.config.max_turns - turn
                    skill_hint = " / load_skill" if self.config.enable_skills else ""
                    trunc_note = "上一轮输出被长度截断，请精简思考过程并尽快发出工具调用。" if finish_reason == "length" else ""
                    saved_messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"{trunc_note}请通过工具调用执行操作（check / run / submit{skill_hint}），"
                                f"不要只输出文字。当前剩余轮数 {turns_rem}，剩余 run 次数 {stats['runs_left']}。"
                            ),
                        }
                    )
                    continue

                no_tool_streak = 0
                for tc in tool_calls:
                    name = tc.function.name
                    raw_args = tc.function.arguments

                    if name == "load_skill" and self.config.enable_skills:
                        req_name = None
                        try:
                            parsed_sk = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                            if isinstance(parsed_sk, dict):
                                req_name = parsed_sk.get("name")
                        except Exception:
                            req_name = None
                        if req_name and req_name in ctx.loaded_skills:
                            result_str = json.dumps(
                                {"skill": req_name, "note": "该技能已在前文加载过，请直接参考前文内容，无需重复读取。"},
                                ensure_ascii=False,
                            )
                        else:
                            result_str = execute_load_skill(raw_args)
                        stats["skill_calls"] += 1
                        ctx.record_tool_outcome(name, raw_args, result_str)
                    else:
                        result_str = task.call_tool(name, raw_args)
                        if name == "check":
                            stats["check_calls"] += 1
                        elif name == "run":
                            stats["run_calls"] += 1
                            try:
                                rj = json.loads(result_str)
                                if isinstance(rj.get("runs_left"), int):
                                    stats["runs_left"] = rj["runs_left"]
                            except Exception:
                                pass
                        elif name == "submit":
                            stats["submit_attempts"] += 1
                        ctx.record_tool_outcome(name, raw_args, result_str)

                    saved_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": name,
                            "content": result_str,
                        }
                    )

                    if task.submitted:
                        break

                if task.submitted:
                    break

                turns_rem = self.config.max_turns - turn
                if stats["runs_left"] <= 1 or turns_rem <= 2:
                    best_hint = ""
                    if ctx.best_passed is not None:
                        b_cost, b_design, b_idx = ctx.best_passed
                        best_hint = (
                            f"你已有造价 {b_cost:.1f} 的已通关设计（#{b_idx}）："
                            f"{json.dumps(b_design, ensure_ascii=False)}。"
                        )
                    elif ctx.best_partial is not None:
                        b_arr, _, b_design, b_idx = ctx.best_partial
                        best_hint = (
                            f"你目前最好记录到达 {b_arr} 辆车（#{b_idx}）："
                            f"{json.dumps(b_design, ensure_ascii=False)}。"
                        )
                    saved_messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"⚠️ 预算提醒：剩余 run 次数 = {stats['runs_left']}，剩余交互轮数 = {turns_rem}。"
                                f"{best_hint}请立刻调用 submit 提交你当前最优的合法设计，避免超时得 0 分！"
                            ),
                        }
                    )
        finally:
            task.save_messages(saved_messages, tools=tools)

        stats["submitted"] = bool(task.submitted)
        stats["compressions"] = ctx.compression_count
        stats["loaded_skills"] = list(ctx.loaded_skills)
        stats["best_passed_cost"] = ctx.best_passed[0] if ctx.best_passed else None
        stats["elapsed_s"] = round(time.time() - t0, 2)
        return stats
