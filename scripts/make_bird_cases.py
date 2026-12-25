"""Build BIRD dev eval cases with frozen tune/test/reserve splits.

Usage: uv run python scripts/make_bird_cases.py [--regenerate]

- Split membership (question ids only) is committed in evals/datasets/bird_dev_splits.json, so
  the splits never change between runs or machines. Pass --regenerate to redraw them (don't,
  once numbers have been reported).
- The full cases (questions, evidence, gold SQL) are written to data/evals/bird_dev.jsonl,
  which is gitignored because BIRD is CC BY-SA 4.0 and is re-derived from the download.

Splits are stratified by (db_id, difficulty):
  tune    (200): prompt iteration, DSPy, thresholds, error analysis
  test    (400): reported numbers only
  reserve (rest): untouched; for a final confirmation run or a larger test set later
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from evalcore.cases import Case, write_cases

ROOT = Path(__file__).resolve().parents[1]
DEV_JSON = ROOT / "data" / "bird" / "dev" / "dev.json"
SPLITS_FILE = ROOT / "evals" / "datasets" / "bird_dev_splits.json"
OUT = ROOT / "data" / "evals" / "bird_dev.jsonl"
SIZES = {"tune": 200, "test": 400}
SEED = 20261226


def allocate(strata: dict[tuple[str, str], list[int]], total: int) -> dict[tuple[str, str], int]:
    """Proportional allocation with largest remainders, so sizes sum exactly to ``total``."""
    n = sum(len(v) for v in strata.values())
    exact = {k: len(v) * total / n for k, v in strata.items()}
    alloc = {k: int(x) for k, x in exact.items()}
    for k in sorted(exact, key=lambda k: exact[k] - alloc[k], reverse=True)[
        : total - sum(alloc.values())
    ]:
        alloc[k] += 1
    return alloc


def draw_splits(questions: list[dict]) -> dict[str, list[int]]:
    rng = random.Random(SEED)
    strata: dict[tuple[str, str], list[int]] = defaultdict(list)
    for q in questions:
        strata[(q["db_id"], q["difficulty"])].append(q["question_id"])
    remaining = {k: sorted(v) for k, v in sorted(strata.items())}
    splits: dict[str, list[int]] = {}
    for name, size in SIZES.items():
        alloc = allocate(remaining, size)
        chosen: list[int] = []
        for k, ids in remaining.items():
            picked = rng.sample(ids, alloc[k])
            chosen += picked
            remaining[k] = [i for i in ids if i not in set(picked)]
        splits[name] = sorted(chosen)
    splits["reserve"] = sorted(i for ids in remaining.values() for i in ids)
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args()

    questions = json.loads(DEV_JSON.read_text(encoding="utf-8"))
    if SPLITS_FILE.exists() and not args.regenerate:
        splits = json.loads(SPLITS_FILE.read_text())["splits"]
    else:
        splits = draw_splits(questions)
        SPLITS_FILE.parent.mkdir(parents=True, exist_ok=True)
        SPLITS_FILE.write_text(
            json.dumps(
                {
                    "source": "BIRD dev (bird-bench.github.io, CC BY-SA 4.0), question_id",
                    "seed": SEED,
                    "stratified_by": ["db_id", "difficulty"],
                    "splits": splits,
                },
                indent=1,
            )
            + "\n"
        )
    split_of = {qid: name for name, ids in splits.items() for qid in ids}
    if len(split_of) != len(questions):
        raise SystemExit("splits do not cover dev.json exactly; was dev.json updated?")

    cases = [
        Case(
            id=f"bird-dev-{q['question_id']}",
            input={
                "question": q["question"],
                "evidence": q["evidence"],
                "db_id": q["db_id"],
            },
            expected={"sql": q["SQL"]},
            tags=(f"db:{q['db_id']}", f"difficulty:{q['difficulty']}"),
            split=split_of[q["question_id"]],
        )
        for q in questions
    ]
    write_cases(OUT, cases)
    counts = {name: len(ids) for name, ids in splits.items()}
    print(f"wrote {len(cases)} cases to {OUT.relative_to(ROOT)}; splits {counts}")


if __name__ == "__main__":
    main()
