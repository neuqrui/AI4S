"""Official test evaluation runner (mode='test') using the exact same BridgeAgent."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsijudge import Env
from agent import AgentConfig, BridgeAgent


def main() -> None:
    parser = argparse.ArgumentParser(description="Run official rsijudge test round for bridge.")
    parser.add_argument("--model-id", type=str, required=True, help="PyTRiO model_id, e.g. trio://<run>/sampler_weights/<name>")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8055/v1")
    parser.add_argument("--api-key", type=str, default="EMPTY")
    parser.add_argument("--served-model", type=str, default="Qwen3.5-4B")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-turns", type=int, default=36)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--new-round", action="store_true")
    args = parser.parse_args()

    cfg = AgentConfig(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.served_model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_turns=args.max_turns,
    )
    env = Env(
        "bridge",
        mode="test",
        data_dir=ROOT / "data/bridge",
        output_dir=ROOT / "outputs",
        new_round=args.new_round,
        meta={"model_id": args.model_id, "sampling": cfg.sampling_meta()},
    )

    def solve(task):
        agent = BridgeAgent(cfg)
        agent.solve(task)

    summary = env.run(solve, workers=args.workers)
    print(summary)


if __name__ == "__main__":
    main()
