# labkit

A single-user GPU job scheduler for Linux servers that share a home directory over NFS:
the `lab` CLI plus one `labd` daemon per node, coordinating through files in `~/.lab/`.
No root, no server, no database. That design is the point; keep it.

Read before changing behaviour:

- `README.md`: usage, the run-set spec, the commands.
- `docs/FLEET_PROTOCOLS.md`: the spec of how nodes coordinate (bus layout, job
  lifecycle, scheduling, holds, events, races). Update it in the same change as the code.
- `docs/RESEARCH_DESIGN_CONTRACTS.md`: what a job may expect (output tree, manifest,
  exit codes).

## Commands

- `uv sync`: the environment (Python 3.12 only; PyTorch comes from the CUDA 12.6 index
  in `pyproject.toml`).
- `uv run ruff check`: lint (line length 80).
- `bin/lab <command>`: run the CLI from this checkout; it re-syncs its environment when
  `uv.lock` changes.
- On a real fleet, end to end: `lab submit examples/selftest.yaml --no-tests`, then
  `lab wait 20260101_selftest_smoke1` (exit 0 = every job passed).

`labd` re-executes itself when the checkout it runs from moves to a new commit, so a
commit there reaches every node within about 30 s. Develop in another clone or a
worktree, not in the checkout the nodes run from.

## Layers

`src/labkit/`: `domain` <- `io` <- `workflows`, `daemon` <- `cli`.

- `domain/`: pure decisions (scheduling, allocation, leases, specs, events). Standard
  library and `domain` imports only; no files, processes, GPUs or clocks. New policy
  logic goes here as functions over frozen dataclasses.
- `io/`: the bus, queue, git pins, `nvidia-smi`, processes.
- `workflows/` (what `lab` commands do) and `daemon/` (`labd`, runner, holder) import
  `domain` and `io`, not each other. `cli/lab.py` parses arguments, calls them and
  prints.

## Rules the code depends on

- Coordination only through atomic file operations: `mkdir` (claims, cap slots),
  create-only files (`create_only_json`, a hard link) and atomic replace
  (`atomic_write_json`), all in `io/atomic_io.py`. Decide from the outcome of those
  calls, never from `stat` or a listing that NFS may cache.
- Timeouts, TTLs and backoff use the NFS server's time (`Bus.server_now()`), not the
  local clock.
- Single writer: under `~/.lab/nodes/<host>/` only that host writes (every process on
  it may append to `events.jsonl`). Results and requests are create-only; a result
  always wins.
- A failed read is "unknown", never "empty": do not turn an IO error into "no jobs" or
  "free GPU".
- Only the user's own processes are ever signalled. Signal through `io/proc_io.py`
  (`signal_group`, `kill_tree`), which check ownership. Identify a process by PID,
  start time and boot id together.
- Read commands (`status`, `ps`, `runs`, `holds`, `events`, `logs`, `wait`) change no
  job or node state.
- Runners and holders are detached and must keep working across a `labd` restart.
- GPU choice for jobs, holds and pending holds goes through `allocate()` in
  `domain/allocate.py` (`gpus`, `forbidden`, `max_gpus`, sharing, packing). Extend
  it rather than adding a separate check elsewhere.
- The fleet file is read key by key in `build_fleet()` (`domain/fleet.py`); a key it
  does not read is ignored. A new fleet key needs a field there, a check where it
  applies, and a line in `config/nodes.example.yaml`.

## Interfaces others depend on

Scripts and coding agents drive `lab`. Change these only on purpose, with the docs:

- `--json` output of `status`, `runs`, `ps`, `holds` and `events`, and the JSON that
  `submit` and `reconcile` print.
- `lab wait` exit codes: 0 all passed, 1 failed or blocked, 124 timeout, 2 no queue.
- The job exit-code contract: 0 done, 2 final, 75 requeue without using an attempt,
  anything else retried (`docs/RESEARCH_DESIGN_CONTRACTS.md` section 5).
- Event kinds: `EventKind` in `domain/events.py`; a new kind also goes in the events
  table of `docs/FLEET_PROTOCOLS.md`.
- Run-set spec and fleet file keys, and the `LAB_*` variables a job receives.

## Adding a command

Add a subparser in `build_parser()` (`cli/lab.py`) with `set_defaults(fn=cmd_<name>)`,
put the work in `workflows/` (or `domain/` for a pure decision), print machine-readable
results with `_print`, and add the command to the table in `README.md`.

## Conventions

- Type hints and Google-style docstrings on public functions; comments only for a
  reason the code cannot show.
- No new runtime dependency without a clear need.
- Examples and docs use placeholder names (`node-a`, `demo`), never real hosts, users
  or paths.
- Fail loudly: raise with a clear message on bad config or state; never fall back to a
  guess.
