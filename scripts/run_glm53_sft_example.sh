#!/usr/bin/env bash
# Example: Sample k trajectories per query with GLM-5.3 on another server.
# Supports fine-grained (task_id, attempt) resume — re-running continues unfinished samples.
set -euo pipefail

export LLM_BASE_URL="${LLM_BASE_URL:-https://open.bigmodel.cn/api/paas/v4}"
export LLM_API_KEY="${LLM_API_KEY:-YOUR_GLM_API_KEY}"
export LLM_MODEL="${LLM_MODEL:-glm-5.3}"

python3 scripts/generate_sft_trajectories.py \
  --levels data/sft_levels.jsonl \
  --out-dir outputs/sft_glm53_k4 \
  --base-url "${LLM_BASE_URL}" \
  --api-key "${LLM_API_KEY}" \
  --model "${LLM_MODEL}" \
  --provider glm \
  --k 4 \
  --workers 16 \
  --max-turns 32 \
  --max-tokens 0 \
  --temperature 0.7
