"""YAML run configs. The task and scorer are referenced by import path, so evalcore stays generic.

Example:
    name: bird-test-qwen1.5b-zeroshot
    dataset: data/evals/bird_dev.jsonl
    splits: [test]
    task: text2sql.eval_task:build_task
    task_params: {model: Qwen/Qwen2.5-Coder-1.5B-Instruct, base_url: "${LLM_BASE_URL}"}
    scorer: text2sql.eval_task:build_scorer
    scorer_params: {}
    metrics: [ex_bird, ex_strict]
    concurrency: 8

String values may reference environment variables as ${VAR}.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_HASHED_KEYS = ("dataset_sha256", "splits", "task", "task_params", "scorer", "scorer_params")
_ENV_REF = re.compile(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?")


@dataclass
class RunConfig:
    name: str
    dataset: str
    task: str
    scorer: str
    metrics: list[str]
    splits: list[str] | None = None
    limit: int | None = None
    task_params: dict[str, Any] = field(default_factory=dict)
    scorer_params: dict[str, Any] = field(default_factory=dict)
    concurrency: int = 8

    @classmethod
    def load(cls, path: str | Path, overrides: dict[str, Any] | None = None) -> RunConfig:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        for key, value in (overrides or {}).items():
            _set_dotted(data, key, value)
        expanded = _expand_env(data)
        unset = sorted(set(_ENV_REF.findall(json.dumps(expanded))))
        if unset:
            raise ValueError(f"{path}: environment variables not set: {', '.join(unset)}")
        return cls(**expanded)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dataset": self.dataset,
            "dataset_sha256": file_sha256(self.dataset),
            "splits": self.splits,
            "limit": self.limit,
            "task": self.task,
            "task_params": self.task_params,
            "scorer": self.scorer,
            "scorer_params": self.scorer_params,
            "metrics": self.metrics,
            "concurrency": self.concurrency,
        }

    def config_hash(self) -> str:
        """Hash of everything that changes results (not name, limit or concurrency)."""
        d = self.as_dict()
        canonical = json.dumps({k: d[k] for k in _HASHED_KEYS}, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def _set_dotted(data: dict[str, Any], dotted: str, value: Any) -> None:
    *parents, last = dotted.split(".")
    node = data
    for p in parents:
        node = node.setdefault(p, {})
    node[last] = value


def import_string(ref: str) -> Any:
    module_name, _, attr = ref.partition(":")
    if not attr:
        raise ValueError(f"expected 'module:attribute', got {ref!r}")
    obj: Any = importlib.import_module(module_name)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state() -> tuple[str | None, bool | None]:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
        return sha, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, None
