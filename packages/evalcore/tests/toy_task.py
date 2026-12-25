"""A toy task/scorer used by the CLI tests: doubles input x; fails when x < 0."""

from typing import Any

from evalcore import Case, Score, TaskResult, Usage


def build_task(params: dict[str, Any]):
    async def task(case: Case) -> TaskResult:
        x = case.input["x"]
        if x < 0:
            raise ValueError("negative input")
        out = x * params.get("factor", 2)
        return TaskResult(
            output=out,
            record={"out": out},
            usage=Usage(input_tokens=10, output_tokens=2, cost_usd=0.001),
        )

    return task


def build_scorer(params: dict[str, Any]):
    def scorer(case: Case, output: int) -> Score:
        return Score(
            {"correct": float(output == case.expected["y"])}, {"diff": output - case.expected["y"]}
        )

    return scorer
