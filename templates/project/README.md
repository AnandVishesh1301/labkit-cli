# {{project}}

Research code. Python 3.12 + uv.

```bash
uv sync                                   # create the environment
uv run pytest tests/unit -q               # unit tests
PYTHONPATH=src:. uv run python -m scripts.smoke_generate --cell <cell.yaml>   # one cell locally
```

Layout: pure domain modules and `*_io.py` in `src/{{package}}/`, one `run(cfg)` per file in
`pipelines/`, thin CLIs in `scripts/`, configs in `configs/`, tests in `tests/`.
Outputs never go in the repo — see `docs/DATA_LAYOUT.md`.
