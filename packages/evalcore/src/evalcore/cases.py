from __future__ import annotations

import json
from collections.abc import Collection, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Case:
    id: str
    input: dict[str, Any]
    expected: dict[str, Any] = field(default_factory=dict)
    tags: tuple[str, ...] = ()
    split: str | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Case:
        return cls(
            id=str(d["id"]),
            input=dict(d["input"]),
            expected=dict(d.get("expected") or {}),
            tags=tuple(d.get("tags") or ()),
            split=d.get("split"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "input": self.input,
            "expected": self.expected,
            "tags": list(self.tags),
            "split": self.split,
        }


def iter_cases(path: str | Path) -> Iterator[Case]:
    with Path(path).open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield Case.from_dict(json.loads(line))
            except (KeyError, json.JSONDecodeError) as e:
                raise ValueError(f"{path}:{lineno}: invalid case: {e}") from e


def load_cases(
    path: str | Path,
    *,
    splits: Collection[str] | None = None,
    ids: Collection[str] | None = None,
    limit: int | None = None,
) -> list[Case]:
    """Load cases in file order. ``limit`` applies after filtering, so it is deterministic."""
    cases: list[Case] = []
    seen: set[str] = set()
    for case in iter_cases(path):
        if case.id in seen:
            raise ValueError(f"{path}: duplicate case id {case.id!r}")
        seen.add(case.id)
        if splits is not None and case.split not in splits:
            continue
        if ids is not None and case.id not in ids:
            continue
        cases.append(case)
    return cases[:limit] if limit is not None else cases


def write_cases(path: str | Path, cases: Collection[Case]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        for case in cases:
            f.write(json.dumps(case.to_dict(), ensure_ascii=False) + "\n")
