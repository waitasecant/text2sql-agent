import asyncio
import json
from pathlib import Path

import pytest
import yaml
from evalcore import Case, ResponseCache, TaskResult, run_eval
from evalcore.cases import load_cases, write_cases
from evalcore.cli import main
from evalcore.results import ResultsDB

TESTS_DIR = Path(__file__).parent


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    cases = [
        Case(id=f"c{i}", input={"x": x}, expected={"y": 2 * x}, tags=(f"g:{i % 2}",), split=s)
        for i, (x, s) in enumerate([(1, "test"), (2, "test"), (-1, "test"), (3, "tune")])
    ]
    path = tmp_path / "cases.jsonl"
    write_cases(path, cases)
    return path


def _config(tmp_path: Path, dataset: Path, **task_params) -> Path:
    cfg = {
        "name": "toy",
        "dataset": str(dataset),
        "splits": ["test"],
        "task": "toy_task:build_task",
        "task_params": task_params,
        "scorer": "toy_task:build_scorer",
        "metrics": ["correct"],
        "concurrency": 2,
    }
    path = tmp_path / f"cfg-{len(task_params)}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_load_cases_filters_and_rejects_duplicates(tmp_path: Path, dataset: Path) -> None:
    assert [c.id for c in load_cases(dataset, splits={"test"}, limit=2)] == ["c0", "c1"]
    dup = tmp_path / "dup.jsonl"
    dup.write_text('{"id": "a", "input": {}}\n{"id": "a", "input": {}}\n')
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(dup)


def test_runner_records_failures_as_zero_and_keeps_order() -> None:
    async def task(case: Case) -> TaskResult:
        await asyncio.sleep(0.01 * (3 - int(case.id)))
        if case.id == "1":
            raise RuntimeError("boom")
        return TaskResult(output=1)

    cases = [Case(id=str(i), input={}) for i in range(3)]
    results = asyncio.run(
        run_eval(cases, task, lambda c, o: {"m": 1.0}, metric_names=["m"], concurrency=3)
    )
    assert [r.case.id for r in results] == ["0", "1", "2"]
    assert [r.metrics["m"] for r in results] == [1.0, 0.0, 1.0]
    assert results[1].error is not None and "boom" in results[1].error


def test_response_cache_modes(tmp_path: Path) -> None:
    path = tmp_path / "cache.sqlite"
    cache = ResponseCache(path)
    req = {"model": "m", "messages": [{"role": "user", "content": "q"}], "temperature": 0}
    assert cache.get(req) is None
    cache.put(req, {"text": "a"})
    assert cache.get(dict(reversed(req.items()))) == {"text": "a"}
    assert cache.get({**req, "temperature": 1}) is None
    cache.close()
    refresh = ResponseCache(path, mode="refresh")
    assert refresh.get(req) is None
    refresh.put(req, {"text": "b"})
    refresh.close()
    assert ResponseCache(path).get(req) == {"text": "b"}


def test_task_reported_latency_overrides_wall_time() -> None:
    async def task(case: Case) -> TaskResult:
        await asyncio.sleep(0.05)
        return TaskResult(output=1, latency_ms=5.0)

    (r,) = asyncio.run(
        run_eval([Case(id="a", input={})], task, lambda c, o: {"m": 1.0}, metric_names=["m"])
    )
    assert r.latency_ms == 5.0


def test_resume_reruns_only_failed_cases(
    tmp_path: Path, dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(TESTS_DIR))
    db = str(tmp_path / "evals.duckdb")
    cfg = str(_config(tmp_path, dataset))
    monkeypatch.setenv("TOY_FAIL_IDS", "c1")
    assert main(["--db", db, "run", cfg]) == 0
    with ResultsDB(db) as rdb:
        run_id = rdb.resolve("toy")
        assert rdb.summary(run_id).errors == 2  # c1 (transient) + c2 (negative input)

    monkeypatch.delenv("TOY_FAIL_IDS")
    assert main(["--db", db, "run", cfg, "--resume", run_id]) == 0
    with ResultsDB(db) as rdb:
        s = rdb.summary(run_id)
        assert (s.n, s.errors) == (3, 1)
        assert s.metrics["correct"].mean == pytest.approx(2 / 3)
        assert len(rdb.list_runs()) == 1


def test_resume_refuses_a_different_config(
    tmp_path: Path, dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(TESTS_DIR))
    db = str(tmp_path / "evals.duckdb")
    assert main(["--db", db, "run", str(_config(tmp_path, dataset))]) == 0
    other = str(_config(tmp_path, dataset, factor=3))
    assert main(["--db", db, "run", other, "--resume", "toy"]) == 1


def test_cli_run_summary_compare_export(
    tmp_path: Path, dataset: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.syspath_prepend(str(TESTS_DIR))
    db = str(tmp_path / "evals.duckdb")
    assert main(["--db", db, "run", str(_config(tmp_path, dataset))]) == 0
    assert main(["--db", db, "run", str(_config(tmp_path, dataset, factor=3)), "--name", "b"]) == 0

    with ResultsDB(db) as rdb:
        a, b = rdb.resolve("toy"), rdb.resolve("b")
        s = rdb.summary(a)
        assert (s.n, s.errors) == (3, 1)
        assert s.metrics["correct"].mean == pytest.approx(2 / 3)
        # 2 successful cases x $0.001, spread over all 3 cases (failures count in the denominator)
        assert s.cost_per_1k_usd == pytest.approx(0.002 / 3 * 1000)
        c = rdb.compare(a, b, "correct")
        assert c.n_paired == 3
        assert c.mcnemar is not None and (c.mcnemar.only_a, c.mcnemar.only_b) == (2, 0)

    capsys.readouterr()
    assert main(["--db", db, "summary", "toy", "--by", "g:"]) == 0
    assert "g:0" in capsys.readouterr().out
    assert main(["--db", db, "export", "toy", "--out", str(tmp_path / "out")]) == 0
    meta = json.loads((tmp_path / "out" / "toy.summary.json").read_text())
    assert meta["run"]["config"]["splits"] == ["test"]
    rows = [json.loads(x) for x in (tmp_path / "out" / "toy.cases.jsonl").read_text().splitlines()]
    assert rows[0]["record"]["score_details"] == {"diff": 0}
    assert rows[0]["metrics"] == {"correct": 1.0}
