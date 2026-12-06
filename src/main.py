"""One-command CLI entrypoint for the Adversarial Market-Making Agent."""

from __future__ import annotations

import argparse
from typing import Sequence

from .benchmark import (
    run_all_benchmarks,
    run_head_to_head_tournament,
    run_isolated_multiseed_benchmark,
    run_throughput_stress,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Adversarial Market-Making Agent — Evaluation & Tournament CLI"
    )
    parser.add_argument(
        "--mode",
        choices=("all", "tournament", "isolated", "stress"),
        default="all",
        help="Execution mode (default: all)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    parser.add_argument("--steps", type=int, default=1200, help="Steps per scenario (default: 1200)")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="reports",
        help="Directory for JSON metrics and HTML telemetry dashboard",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode == "all":
        run_all_benchmarks(seed=args.seed, steps=args.steps, output_dir=args.output_dir)
    elif args.mode == "tournament":
        run_head_to_head_tournament(seed=args.seed, steps=args.steps)
    elif args.mode == "isolated":
        run_isolated_multiseed_benchmark(
            seeds=(args.seed, args.seed + 59, args.seed + 160, args.seed + 261, args.seed + 362),
            steps=args.steps,
        )
    elif args.mode == "stress":
        run_throughput_stress(steps=max(args.steps, 5000), seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
