from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

AGENT_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = AGENT_DIR / "prompts"
SKILLS_DIR = AGENT_DIR / "skills"


@dataclass
class AgentConfig:
    base_url: str = "http://127.0.0.1:8061/v1"
    api_key: str = "EMPTY"
    model: str = "Qwen3.5-4B"
    # Provider preset: "openai" (universal), "glm" (Zhipu/GLM-5.3), "vllm_qwen" (vLLM Qwen3/3.5/3.8)
    provider: str = "openai"
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: Optional[int] = 20
    max_model_len: int = 131072
    # None or <= 0 means do NOT send max_tokens (let server use full remaining context)
    max_tokens: Optional[int] = None
    max_turns: int = 36
    enable_skills: bool = False
    enable_thinking: bool = True
    reasoning_effort: Optional[str] = None
    extra_body: Dict[str, Any] = field(default_factory=dict)
    compress_threshold_tokens: int = 96000
    hard_max_prompt_tokens: int = 116000
    keep_recent_turns: int = 4
    request_timeout: float = 600.0
    max_api_retries: int = 5

    def sampling_meta(self) -> Dict[str, Any]:
        meta: Dict[str, Any] = {
            "provider": self.provider,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_model_len": self.max_model_len,
            "max_tokens": self.max_tokens,
            "enable_thinking": self.enable_thinking,
            "enable_skills": self.enable_skills,
            "max_turns": self.max_turns,
            "compress_threshold_tokens": self.compress_threshold_tokens,
            "hard_max_prompt_tokens": self.hard_max_prompt_tokens,
        }
        if self.provider == "vllm_qwen" and self.top_k is not None:
            meta["top_k"] = self.top_k
        if self.reasoning_effort:
            meta["reasoning_effort"] = self.reasoning_effort
        if self.extra_body:
            meta["extra_body"] = dict(self.extra_body)
        return meta
