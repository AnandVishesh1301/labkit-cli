# Research design contracts

Conventions for projects whose code runs as labkit run-sets: layering, the output tree,
cell manifests, resume, and the exit codes the runner acts on. `templates/project/`
(`lab init-project`) is a project that follows them.

## 1. Inverted layers

The domain layer depends on nothing; IO imports the domain. Domain code tests on CPU with
no GPU, Hub or disk.

| Layer | Where | Rule |
|---|---|---|
| Domain | `src/<pkg>/**` pure modules (math, samplers, statistics, layouts, config dataclasses, registries) | No `torch`/`transformers`/disk/network unless the module *is* tensor math (then tested numerically). Frozen dataclasses are the layer boundary. Enforced by `tests/unit/test_layering.py`. |
| IO | `*_io.py` | The only place for torch models, Hub, disk, W&B, GPU. Returns domain dataclasses. |
| Workflow | `pipelines/<name>.py` | Exactly one `run(cfg)` per file: orders steps for one cell; resumable; writes the manifest last. |
| Access | `scripts/<name>.py` | ~15 lines: parse `--cell`/`--config` -> `load_config()` -> one `pipelines.<name>.run(cfg)`. |

Config: YAML is read **only** by `config.load_config()` into frozen dataclasses (paths,
models with pinned revisions, training/eval HPs, experiment). No constants inline in
scripts or pipelines; fixed enums are `Enum`s.

## 2. Output tree and run-set ids

```
~/labdata/<project>/runs/<run_set_id>/              # NFS, light, backed up
  run_set.json  spec.yaml
  <stage>/<cell_id>/{cell.yaml, manifest.json, metrics.json, results/, logs/}
<local>/<project>/runs/<run_set_id>/<stage>/<cell_id>/      # node-local, heavy
  checkpoints/  generations/  ...
~/labdata/<project>/smoke/<run_set_id>/...          # smoke run-sets (`smoke: true`):
<local>/<project>/smoke/<run_set_id>/...             #   same layout, never results
```

`<local>` is the node's `local` directory in the fleet file. A job gets its cell's two
directories as `LAB_CELL_DIR_NFS` and `LAB_CELL_DIR_LOCAL` (empty on a node without
`local` or with `heavy_outputs: false`).

- `run_set_id = {YYYYMMDD}_{purpose-slug}[_{scale}]` (validated by labkit). A smoke
  run-set (`smoke: true`) must name itself one (`..._smoke<N>`); its jobs get
  `LAB_SMOKE=1`.
- `cell_id` is derived deterministically from the grid point (`a-1_b-x`).
- A run-set is filled by one or more `lab submit` launches of one spec; the card
  (`run_set.json`) records `code_sha`, `uv_lock_sha256`, `spec_sha256`, launches
  and `sha_advances` (audited re-pins).
- Heavy artifacts never go into the HF cache, the repo, or another project's tree.
- Formats: JSONL for record streams, JSON for single blobs, CSV for tables; figures in
  `<cell>/results/`. Store percentages as ratios.

## 3. Cell manifest (provenance envelope)

Each cell writes `manifest.json` atomically (temp + fsync + `os.replace`) **after** its
outputs:

- Envelope: `schema_version`, `project`, `run_set_id`, `stage`, `cell_id`, `code_sha`
  (`LAB_CODE_PIN_SHA`), `uv_lock_sha256`, `node`, `created_at`.
- `inputs`: every model/dataset with its Hub **revision**, every input file with sha256.
- `outputs`: relative path, location (`nfs` or `local:<node>`), sha256, size.
- `run_identity`: everything that changes the result (HPs, seeds, input hashes, model
  revisions, prompt/template hashes) — also HPs already encoded in the cell path.

## 4. Resume and staleness

- **Cell done** = manifest present **and** every declared output present (with hash).
  A partial save is not done; the cell re-runs.
- **Identity gate**: on a done cell, recompute `run_identity`; equal -> skip; different
  -> **raise** (never silently reuse or overwrite).
- **Long cells** checkpoint periodically and resume from the last valid checkpoint.
- **Time limit, cancel and yield**: on a time limit (`time_limit_h` of the stage), a
  cancel or a yield (a `borrow` job giving its GPUs back, or `lab pause --now`) the
  job gets SIGTERM and 60 s to save, then SIGKILL. Trap SIGTERM and save. Exit code
  124 means time limit: the attempt counts, and the retry resumes from the
  checkpoint. A yield uses no attempt; the job starts again later and resumes from
  the checkpoint, so a job that may yield checkpoints often and atomically (write,
  then rename or mark complete) and resumes only from a complete checkpoint.
- **Run-set level**: `lab submit` refuses to mix a launch whose code SHA, uv.lock, spec or
  project differ from the stored card; re-pin only via `lab reconcile --new-sha`
  (audited, affects not-yet-started jobs only). Never retrain finished cells by
  accident — use a new `run_set_id` for a new experiment.
- **Code staleness**: jobs run from `.code_pins/<sha>`; the workspace may move freely.
- **Data staleness**: inputs are referenced by sha256 / Hub revision; staging copies are
  create-only and re-hashed.

## 5. Exit-code contract (labkit runner)

| rc | meaning | labkit action |
|---|---|---|
| 0 | done | dependents may start |
| 2 | gate / contract failure (bad input, failed check) | final; dependents blocked; alert |
| 75 | temporary (GPU contended, transient IO) | requeue without consuming an attempt |
| -10 | set by the runner: the job yielded (whatever it exited with) | pending again at once; no attempt used |
| 124 | set by the runner: the attempt reached the stage's `time_limit_h` | as `other` |
| 137 | set by labd or `lab takeover`: the runner died or its node went down | as `other` |
| other | failure | retry up to `max_attempts` with backoff, then final + alert |

Pipelines raise on contract violations and let the script map them to exit code 2.
