import asyncio
import json
import sqlite3
from pathlib import Path

import httpx2
import pytest
from evalcore import Case
from openai import AsyncOpenAI

from text2sql.engines import ExecResult, SQLiteEngine
from text2sql.eval_task import Text2SqlTask
from text2sql.llm import AsyncLoggedClient, Price, PriceTable
from text2sql.repair import column_hint, diagnose, fix_column_qualifier
from text2sql.semantic import SemanticLayer


@pytest.fixture
def clinic(tmp_path: Path) -> Path:
    path = tmp_path / "clinic" / "clinic.sqlite"
    path.parent.mkdir()
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE Patient (ID INTEGER PRIMARY KEY, SEX TEXT, Admission TEXT);
        CREATE TABLE Laboratory (ID INTEGER REFERENCES Patient(ID), WBC REAL, Date TEXT);
        CREATE TABLE Examination (ID INTEGER REFERENCES Patient(ID), Diagnosis TEXT, Date TEXT);
        INSERT INTO Patient VALUES (1, 'F', '+'), (2, 'M', '-');
        INSERT INTO Laboratory VALUES (1, 4.5, '1991-01-01'), (2, 9.1, '1992-01-01');
        INSERT INTO Examination VALUES (1, 'SLE', '1991-02-01');
        """
    )
    con.commit()
    con.close()
    return path


@pytest.fixture
def layer(clinic: Path) -> SemanticLayer:
    return SemanticLayer.from_engine(SQLiteEngine(str(clinic)), "clinic")


WRONG_ALIAS = "SELECT T1.WBC FROM Patient AS T1 JOIN Laboratory AS T2 ON T1.ID = T2.ID"


def test_fix_column_qualifier_repoints_alias(clinic: Path, layer: SemanticLayer) -> None:
    engine = SQLiteEngine(str(clinic))
    error = engine.execute(WRONG_ALIAS, timeout_s=5, max_rows=10).error or ""
    assert "no such column" in error
    fixed = fix_column_qualifier(WRONG_ALIAS, error, layer, "sqlite")
    assert fixed == "SELECT T2.WBC FROM Patient AS T1 JOIN Laboratory AS T2 ON T1.ID = T2.ID"
    assert engine.execute(fixed, timeout_s=5, max_rows=10).ok


def test_fix_column_qualifier_handles_quoting(layer: SemanticLayer) -> None:
    sql = "SELECT `T1`.`WBC` FROM Patient AS T1 JOIN Laboratory AS T2 ON T1.ID = T2.ID"
    fixed = fix_column_qualifier(sql, "no such column: T1.WBC", layer, "sqlite")
    assert fixed is not None and "`T2`.`WBC`" in fixed


@pytest.mark.parametrize(
    ("sql", "error"),
    [
        # Date is on both Laboratory and Examination: ambiguous, leave it to the model.
        (
            "SELECT T1.Date FROM Patient T1 JOIN Laboratory T2 ON T1.ID = T2.ID"
            " JOIN Examination T3 ON T1.ID = T3.ID",
            "no such column: T1.Date",
        ),
        # Unqualified: the owning table isn't in the query, a join is needed.
        ("SELECT WBC FROM Patient", "no such column: WBC"),
        # The column exists nowhere.
        ("SELECT T1.Height FROM Patient T1", "no such column: T1.Height"),
    ],
)
def test_fix_column_qualifier_declines_when_not_unambiguous(
    layer: SemanticLayer, sql: str, error: str
) -> None:
    assert fix_column_qualifier(sql, error, layer, "sqlite") is None


def test_column_hint_names_owner_alias_and_join(layer: SemanticLayer) -> None:
    hint = column_hint(WRONG_ALIAS, "no such column: T1.WBC", layer, "sqlite") or ""
    assert "`Laboratory` (in your query as `T2`)" in hint
    assert "`T1` refers to `patient`" in hint
    missing_table = column_hint("SELECT WBC FROM Patient", "no such column: WBC", layer, "sqlite")
    assert missing_table is not None
    assert (
        "not in your query yet" in missing_table and "Laboratory.ID = Patient.ID" in missing_table
    )


def test_column_hint_suggests_similar_names(layer: SemanticLayer) -> None:
    hint = column_hint("SELECT Admision FROM Patient", "no such column: Admision", layer, "sqlite")
    assert hint is not None and "`Patient.Admission`" in hint


@pytest.mark.parametrize(
    ("pred", "checks", "kind"),
    [
        (ExecResult(error="no such column: x"), ("error",), "error"),
        (ExecResult(error="no such column: x"), ("empty",), None),
        (ExecResult(columns=["a"], rows=[]), ("error", "empty"), "empty"),
        (ExecResult(columns=["a"], rows=[(None,), (None,)]), ("all_null",), "all_null"),
        (ExecResult(columns=["a"], rows=[(1,)]), ("error", "empty", "all_null"), None),
    ],
)
def test_diagnose(pred: ExecResult, checks: tuple, kind: str | None) -> None:
    issue = diagnose(pred, checks)
    assert (issue.kind if issue else None) == kind


def _scripted_client(replies: list[str], calls: list[dict]) -> AsyncLoggedClient:
    def handler(req: httpx2.Request) -> httpx2.Response:
        calls.append(json.loads(req.content))
        reply = replies[min(len(calls), len(replies)) - 1]
        return httpx2.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"```sql\n{reply}\n```"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
            },
        )

    client = AsyncOpenAI(
        api_key="x",
        base_url="http://llm.test/v1",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )
    return AsyncLoggedClient(client, PriceTable({"m": Price(1.0, 2.0)}), "/dev/null")


def _run(clinic: Path, tmp_path: Path, replies: list[str], calls: list[dict], **params):
    task = Text2SqlTask(
        {
            "engine": "sqlite",
            "db_path": str(clinic.parent.parent / "{db_id}" / "{db_id}.sqlite"),
            "model": "m",
            "cache_path": str(tmp_path / "llm.sqlite"),
            **params,
        },
        client=_scripted_client(replies, calls),
    )
    case = Case(id="q", input={"question": "WBC of each patient?", "db_id": "clinic"}, expected={})
    try:
        return asyncio.run(task(case))
    finally:
        task.close()


def test_deterministic_fix_needs_no_model_call(clinic: Path, tmp_path: Path) -> None:
    calls: list[dict] = []
    result = _run(clinic, tmp_path, [WRONG_ALIAS], calls, repair_deterministic=True)
    assert len(calls) == 1
    assert result.record["sql"].startswith("SELECT T2.WBC")
    assert result.record["pred_ok"] is True
    assert result.record["repair"][0]["method"] == "deterministic"
    assert result.record["initial"]["ok"] is False


def test_model_repair_gets_db_error_and_schema_hint(clinic: Path, tmp_path: Path) -> None:
    calls: list[dict] = []
    fixed = "SELECT T2.WBC FROM Patient T1 JOIN Laboratory T2 ON T1.ID = T2.ID"
    result = _run(
        clinic, tmp_path, ["SELECT WBC FROM Patient", fixed], calls, repair_checks=["error"]
    )
    assert len(calls) == 2
    feedback = calls[1]["messages"][-1]["content"]
    assert "no such column: WBC" in feedback and "Laboratory.ID = Patient.ID" in feedback
    assert calls[1]["messages"][-2]["role"] == "assistant"
    assert result.record["sql"] == fixed and result.record["pred_ok"] is True
    assert result.usage.input_tokens == 200


def test_repair_keeps_better_result_when_repair_makes_it_worse(
    clinic: Path, tmp_path: Path
) -> None:
    calls: list[dict] = []
    empty = "SELECT ID FROM Patient WHERE SEX = 'X'"
    result = _run(
        clinic,
        tmp_path,
        [empty, "SELECT nope FROM Patient"],
        calls,
        repair_checks=["empty"],
        repair_max_rounds=1,
    )
    assert len(calls) == 2
    assert result.record["sql"] == empty
    assert result.record["repair"][0]["ok"] is False


def test_repair_off_by_default_keeps_original_record(clinic: Path, tmp_path: Path) -> None:
    calls: list[dict] = []
    result = _run(clinic, tmp_path, [WRONG_ALIAS], calls)
    assert len(calls) == 1
    assert "repair" not in result.record and result.record["pred_ok"] is False
