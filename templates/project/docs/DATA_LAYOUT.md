# Data layout and run contract — {{project}}

Outputs never live in the repo.

| What | Where |
|---|---|
| light results (manifest, metrics, small JSONL, logs) | `~/labdata/{{project}}/runs/<run_set_id>/<stage>/<cell_id>/` |
| heavy artifacts (checkpoints, big generations) | `$LAB_CELL_DIR_LOCAL` = `<local>/{{project}}/runs/<run_set_id>/<stage>/<cell_id>/`, where `<local>` is the node's `local` directory in the labkit fleet file (empty when the node has none) |
| smoke run-sets (`smoke: true`, id `YYYYMMDD_<purpose>_smoke<N>`) | `~/labdata/{{project}}/smoke/<run_set_id>/...` and `<local>/{{project}}/smoke/<run_set_id>/...` (same layout; never read as results) |
| interactive debug scratch | `$TMPDIR/{{project}}/debug/` (overwrite / delete freely) |
| HF cache | `$HF_HOME` (per node) |

## Contract with the runner (labkit, or a manual local run)

- Invocation: `python -m scripts.<name> --cell <cell.yaml>` from the repo (or code pin) root,
  `PYTHONPATH=src:.`.
- Env set by labkit: `LAB_CELL_DIR_NFS`, `LAB_CELL_DIR_LOCAL`, `LAB_CODE_PIN_SHA`,
  `LAB_UV_LOCK_SHA256`, `LAB_RUN_SET_ID`, `LAB_STAGE`, `LAB_CELL_ID`, `LAB_NODE`,
  `LAB_ATTEMPT`, `CUDA_VISIBLE_DEVICES`, and `LAB_SMOKE=1` for smoke run-sets. Without
  labkit, `load_config` falls back to the cell.yaml directory for light outputs and no
  heavy dir.
- Exit codes: 0 done; 2 contract/gate failure (not retried); 75 temporary (retried);
  anything else = failure (retried up to `max_attempts`).
- Each cell writes `manifest.json` last (`utils/run_io.write_manifest`); a done cell with
  the same `run_identity` is skipped, a different one raises.
