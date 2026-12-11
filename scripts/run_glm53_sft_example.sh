#!/usr/bin/env bash
# Example: Generate multi-turn SFT trajectories with GLM-5.3 on another server.
# Supports automatic resume — re-running the same command continues unfinished levels.
set -euo pipefail

export LLM_BASE_URL="${LLM_BASE_URL:-https://open.bigmodel.cn/api/paas/v4}"
export LLM_API_KEY="${LLM_API_KEY:-YOUR_GLM_API_KEY}"
export LLM_MODEL="${LLM_MODEL:-glm-5.3}"

python3 scripts/generate_sft_trajectories.py \
  --levels data/sft_levels.jsonl \
  --out-dir outputs/sft_glm53_hybrid \
  --base-url "${LLM_BASE_URL}" \
  --api-key "${LLM_API_KEY}" \
  --model "${LLM_MODEL}" \
  --provider glm \
  --mode hybrid \
  --min-score 0.85 \
  --attempts 1 \
  --workers 12 \
  --max-turns 32 \
  --max-tokens 0 \
  --temperature 0.6
