import importlib.util
import json
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "ci_smoke_check", Path(__file__).parents[1] / "scripts" / "ci_smoke_check.py"
)
assert _spec and _spec.loader
ci_smoke_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ci_smoke_check)

QUOTA = "QuotaExhausted: skipped: daily quota exhausted: Error code: 429"


def _write(tmp_path: Path, errors: list[str | None]) -> Path:
    path = tmp_path / "cases.jsonl"
    path.write_text(
        "\n".join(json.dumps({"case_id": str(i), "error": e}) for i, e in enumerate(errors))
    )
    return path


@pytest.mark.parametrize(
    ("errors", "code"),
    [
        pytest.param([None] * 30, 0, id="clean"),
        pytest.param([None] * 4 + [QUOTA] * 26, 0, id="quota-only-is-a-warning"),
        pytest.param([None] * 26 + ["GoldError: gold SQL failed"] * 4, 1, id="real-errors-fail"),
        pytest.param(
            [None] * 24 + [QUOTA] * 4 + ["RuntimeError: boom"] * 2, 0, id="few-real-errors"
        ),
    ],
)
def test_smoke_check(tmp_path: Path, errors: list[str | None], code: int, capsys) -> None:
    assert ci_smoke_check.main([str(_write(tmp_path, errors))]) == code
    out = capsys.readouterr().out
    if any(e == QUOTA for e in errors):
        assert "::warning::" in out
