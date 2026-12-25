# evalcore

Generic eval core used by the portfolio projects. It knows nothing about any one project: a project plugs in a **task** (case → output) and a **scorer** (case, output → metrics) by import path in a YAML config.

- `cases.py`: JSONL cases `{id, input, expected, tags, split}`.
- `runner.py`: async runner with a concurrency limit; failures are recorded, not raised.
- `cache.py`: SQLite response cache keyed by a hash of the full request, so re-runs are cheap and deterministic.
- `results.py`: DuckDB store (`runs`, `results`, `metrics` tables) tagged with git SHA and config hash.
- `stats.py`: bootstrap CIs, paired bootstrap difference, exact McNemar test.
- `cli.py`: `evalcore run | runs | summary | compare | export`.

Lives inside the P2 repo for now; it moves to the P1 harness repo later (see the roadmap). It must never import project code; this is enforced by import-linter in CI.
