# Architecture — {{project}}

## Layers

| Layer | Path | Rule |
|---|---|---|
| Domain | `src/{{package}}/*.py` (not `*_io.py`) | pure logic + frozen dataclasses; no torch/HF/disk (enforced by `tests/unit/test_layering.py`) |
| IO | `src/{{package}}/*_io.py` | models, Hub, disk, GPU; returns domain dataclasses |
| Workflow | `pipelines/<name>.py` | one `run(cfg)`; resumable; manifest written last |
| Access | `scripts/<name>.py` | `--cell` -> `load_config()` -> `pipelines.<name>.run(cfg)`; exit 2 on contract errors |

Config: `config.load_config()` is the only YAML reader (`configs/base.yaml` + the cell's
`cell.yaml`). Models are pinned by Hub commit `revision`.

## Modules

- `textstats.py` — example pure metrics (`distinct_n`, `mean`).
- `generation_io.py` — load a causal LM at a pinned revision; chat sampling.
- `utils/run_io.py` — manifest, done-check, `run_identity` drift gate.
- `pipelines/smoke_generate.py`, `pipelines/smoke_verify.py` — end-to-end smoke.
