"""Decide whether the CI smoke eval passed.

Usage: python scripts/ci_smoke_check.py smoke/ci-smoke.cases.jsonl [--max-errors 3]

Fails on pipeline problems (API errors other than quota, gold execution failures, crashes).
A run cut short by the provider's daily quota is a *warning*, not a failure: the code is
fine, there's just no quota left today. Accuracy is not gated here (that's P1's job).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

QUOTA_MARKERS = ("QuotaExhausted", "RESOURCE_EXHAUSTED", "quota")


def classify(errors: list[str]) -> tuple[int, int]:
    quota = sum(1 for e in errors if any(m in e for m in QUOTA_MARKERS))
    return quota, len(errors) - quota


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--max-errors", type=int, default=3)
    args = parser.parse_args(argv)
    rows = [json.loads(line) for line in args.cases.read_text().splitlines() if line.strip()]
    errors = [r["error"] for r in rows if r.get("error")]
    quota, other = classify(errors)
    print(f"{len(rows)} cases: {len(errors)} errors ({quota} quota, {other} other)")
    if other > args.max_errors:
        print(f"::error::{other} cases failed for reasons other than quota")
        for e in [e for e in errors if not any(m in e for m in QUOTA_MARKERS)][:5]:
            print(f"  {e[:300]}")
        return 1
    if quota:
        print(
            f"::warning::{quota} cases skipped: daily model quota exhausted; pipeline not fully "
            "exercised. Re-run after the quota resets (midnight Pacific)."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
