"""Compliant static skill loader tool (pure static markdown lookup with deduplication)."""

from __future__ import annotations

import json
from typing import Any, Collection, Dict, List, Optional

from .config import SKILLS_DIR

SKILL_DESCRIPTIONS: Dict[str, str] = {
    "bridge_blueprint": "节点编号与局部节间示例、杆长与屈曲、根据仿真反馈修桥和降本",
    "banned_and_heavy": "仅在禁用 steel/wood 或有 4.5-6 吨卡车关卡时按需加载的专项设计配方",
}

SKILL_NAMES: List[str] = list(SKILL_DESCRIPTIONS.keys())


def skill_tool_schema() -> Dict[str, Any]:
    desc_lines = [f"- {k}: {v}" for k, v in SKILL_DESCRIPTIONS.items()]
    return {
        "type": "function",
        "function": {
            "name": "load_skill",
            "description": (
                "按需读取桥梁结构设计的静态工程参考文档（仅返回静态文本，不消耗 check/run 次数；正文仍在上下文时直接参考；压缩移除正文后可按需重读）。"
                "可用技能：\n" + "\n".join(desc_lines)
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "enum": SKILL_NAMES,
                        "description": "要加载的静态技能名称",
                    }
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    }


def execute_load_skill(
    arguments: Any,
    already_loaded: Optional[Collection[str]] = None,
) -> str:
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError as e:
            return json.dumps(
                {"error": {"code": "INVALID_ARGUMENT", "message": f"JSON 解析失败: {e.msg}"}},
                ensure_ascii=False,
            )
    else:
        parsed = arguments
    if not isinstance(parsed, dict):
        return json.dumps(
            {"error": {"code": "INVALID_ARGUMENT", "message": "参数必须为 JSON 对象"}},
            ensure_ascii=False,
        )

    name = parsed.get("name")
    if not isinstance(name, str) or name not in SKILL_DESCRIPTIONS:
        return json.dumps(
            {
                "error": {
                    "code": "UNKNOWN_SKILL",
                    "message": f"未知技能 {name!r}，可用技能: {SKILL_NAMES}",
                }
            },
            ensure_ascii=False,
        )

    if already_loaded and name in already_loaded:
        return json.dumps(
            {
                "skill": name,
                "already_loaded": True,
                "message": "该技能内容已在当前上下文中加载过，无需重复读取。请直接构造或修改设计并调用 check / run / submit。",
            },
            ensure_ascii=False,
        )

    path = SKILLS_DIR / f"{name}.md"
    if not path.exists():
        return json.dumps(
            {"error": {"code": "SKILL_NOT_FOUND", "message": f"技能文件不存在: {name}.md"}},
            ensure_ascii=False,
        )
    content = path.read_text(encoding="utf-8")
    return json.dumps({"skill": name, "content": content}, ensure_ascii=False)
