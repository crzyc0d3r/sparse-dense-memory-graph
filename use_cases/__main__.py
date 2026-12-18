"""CLI runner for practical `sparse_dense_memory` use cases (`python -m use_cases`)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from . import (
    USE_CASE_RUNNERS,
    run_adaptive_support_calibration,
    run_all_use_cases,
    run_clinical_care_continuity,
    run_contract_compliance_audit,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="use_cases",
        description="Run practical offline use cases for sparse-dense-memory-graph.",
    )
    parser.add_argument(
        "--use-case",
        choices=tuple(USE_CASE_RUNNERS.keys()),
        default=None,
        help="Optional single use-case slug to execute (default: run all three).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic integer seed for repeatable execution (default: 42).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output to stdout.",
    )
    return parser


def _format_human(payload: dict[str, Any]) -> str:
    lines: list[str] = ["=== Practical Use Cases: sparse-dense-memory-graph ==="]
    for idx, entry in enumerate(payload["use_cases"], start=1):
        lines.append("")
        lines.append(f"{idx}. {entry['title']} [{entry['slug']}]")
        lines.append(f"   {entry['summary']}")
        metrics = entry["metrics"]
        for key, val in metrics.items():
            lines.append(f"   - {key}: {val}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.use_case is None:
            payload = run_all_use_cases(seed=args.seed)
        elif args.use_case == "contract_compliance_audit":
            payload = {"use_cases": [run_contract_compliance_audit(seed=args.seed)]}
        elif args.use_case == "clinical_care_continuity":
            payload = {"use_cases": [run_clinical_care_continuity(seed=args.seed)]}
        else:
            payload = {"use_cases": [run_adaptive_support_calibration()]}
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=False))
    else:
        print(_format_human(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
