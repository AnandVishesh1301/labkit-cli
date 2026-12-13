# labkit

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A small job scheduler for running experiments on GPU servers you share with other
people, with no Slurm and no root.

![lab status on a three-node fleet: three jobs on node-a, a held GPU on node-c and other people's jobs on GPUs marked X](docs/images/lab-status.svg)

## Why

If you share a few GPU servers with your lab, you probably know the drill: there's no
cluster scheduler, nobody has admin rights, and everyone starts jobs on whatever GPU
looks free. Running a sweep means watching `nvidia-smi`, picking GPUs by hand,
restarting whatever crashed and keeping notes on what ran where.

I built labkit to do that part for me. You describe a run in one YAML file: stages (say,
train and then eval), each a grid of parameters. labkit queues the jobs, starts each one
on the first node with a GPU that's free enough, retries failures and logs what
happened. It only manages your own jobs. It never touches anyone else's processes; it
just treats them as part of the machines' state.

The usual tools don't fit this setup well. Queues like pueue run on one machine, and
cluster schedulers like Slurm need an admin to set them up for everyone. labkit only
needs a home directory that every node mounts over NFS: the nodes coordinate through
files in it, with no server or database.

It's a command-line tool, `lab`, plus a small daemon, `labd`, on each node, kept running
by cron.

## What you get

- **Runs as YAML.** Stages, each a parameter grid; every grid point is a job. A stage
  can wait for earlier ones (train, then eval).
- **Jobs go where there's room.** Each job starts on the first node with a GPU that's
  free enough, or, with `share: true`, on a GPU someone else is using that still has
  enough memory free. One-GPU jobs that state their memory need are packed: several
  share one GPU while its memory lasts.
- **Failures handled.** Retries with backoff, per-stage time limits (SIGTERM, then
  SIGKILL 60 s later) and an event when a job's log goes quiet.
- **Ordering.** Priorities, caps on how many jobs run at once, and run-sets that wait
  for other run-sets.
- **Reproducible launches.** `lab submit` pins your code to a commit, builds the
  environment from `uv.lock` and runs your unit tests before anything is queued.
- **GPU holds.** Keep a GPU for a later stage and hand it to the job when it's ready,
  or wait for one to free up.
- **Borrowed GPUs.** Use GPUs kept for other people while nobody is on them. A
  borrowing job steps aside as soon as someone starts there, and picks up again once
  the GPU is free.
- **One log for everything.** `lab events` merges every node's events. `status`, `ps`,
  `runs`, `holds` and `events` print JSON and `lab wait` blocks until a run-set ends,
  so scripts and coding agents can drive it.

## Requirements

- Linux on every node, with `/proc`, `/dev/shm`, `nvidia-smi`, `cron` (`crontab`),
  `git` and GNU coreutils (`readlink -f`, `sha256sum`).
- One home directory shared by all nodes over NFS. It may be mounted at different
  paths on different nodes if the directories holding it have different names (say
  `/home` and `/users`): labkit keeps one environment per name.
- [uv](https://docs.astral.sh/uv/) on every node's `PATH`. Python 3.12 is installed by
  uv.
- No root access is needed.
- PyTorch is a normal dependency: the holder and the self-test job allocate GPU memory
  with it. `pyproject.toml` takes it from the PyTorch CUDA 12.6 wheel index; change the
  index there if your drivers need another build.
- Projects you submit must be git repositories under the home directory with a
  `uv.lock` and unit tests in `tests/unit`.

labkit runs from a checkout; it is not installed from a package index.

## Setup on a new fleet

1. Clone the repository anywhere under the shared home, for example `~/labkit`:
   `git clone https://github.com/AnandVishesh1301/labkit-cli ~/labkit`.
2. Write the fleet file. Copy `config/nodes.example.yaml` to `~/.config/lab/nodes.yaml`
   and describe your nodes: names (`hostname -s`), usable GPU indices, GPUs never to
   touch, an optional cap per node, the node-local data directory (an existing
   directory, or `null`). The comments in the example explain every key.
3. Write the environment script. Copy `config/env.example.sh` to
   `~/.config/lab/env.sh`, set `LAB_ROOT` to the checkout and `LAB_LOCAL` to your
   node-local directory, and source it from `~/.bashrc` or `~/.zshrc`:
   `. ~/.config/lab/env.sh`. Open a new shell.
4. On every node, run `<checkout>/bin/lab bootstrap-local`. The first call builds
   labkit's environment (`uv sync`, which downloads PyTorch). The command links
   `~/.local/bin/lab` to the checkout's `bin/lab`, installs two crontab entries that
   start `labd` every 5 minutes and at reboot, and starts `labd`. A link at
   `~/.local/bin/lab` to another checkout's launcher, or a broken one, is replaced; if
   anything else is there, it stops and tells you to move it away.
5. On every node, run `lab doctor`. It checks the node's entry in the fleet file, the
   environment variables, the node-local directory, the clock against the NFS server,
   `labd`, the crontab entry and `nvidia-smi`.
6. `lab status` now shows every node and its GPUs.

Where the two files are looked up:

| File | First of |
|---|---|
| fleet file | `$LAB_CONFIG`, `~/.config/lab/nodes.yaml`, `<checkout>/config/nodes.yaml` |
| environment script | `$LAB_ENV`, `~/.config/lab/env.sh`, `<checkout>/config/env.sh` |

Set `LAB_CONFIG` inside the environment script, so that `labd` started by cron sees it.
`LAB_ENV` has to be set where your shell starts; `lab bootstrap-local` copies it into
the crontab entries.

`bin/lab` syncs labkit's environment again whenever `uv.lock` has changed, so after
`git pull` nothing has to be reinstalled.

## A first run

To check a new fleet, submit the self-test from the labkit checkout:

```bash
cd ~/labkit
lab submit examples/selftest.yaml --no-tests
lab wait 20260101_selftest_smoke1
lab ps 20260101_selftest_smoke1
```

It runs `labkit.selftest`: three GPU jobs of a few seconds each, one job that fails
on its first attempt and passes on the retry, and a CPU job that checks the others'
`metrics.json`. `lab ps` shows the node each job ran on. `--no-tests` skips the
unit-test step of `lab submit`. To run it again, copy the spec to a new file, change
`run_set_id` in the copy and submit that.

A project of your own:

```bash
lab init-project ~/demo --name demo    # a small project from templates/project
cd ~/demo
uv lock
git init && git add -A && git commit -m "Start from the labkit template"
lab submit configs/runsets/<date>_smoke.yaml
lab wait <date>_smoke
lab events --run-set <date>_smoke
lab ps <date>_smoke
```

`lab init-project` names the spec after today's date. The spec has four GPU jobs (one
GPU with at least 8 GB each) that generate text with a 0.5B model, which they download
from the Hugging Face Hub, and one CPU job that checks their outputs after they have
all finished. The spec says `smoke: true`, so results are written to
`~/labdata/demo/smoke/<date>_smoke/`.

`lab submit` refuses uncommitted changes (use `--dev` to run the working tree) and,
if the repository has an `origin` remote, a commit that is not pushed.

## Run-set spec

```yaml
run_set_id: 20260115_lr-sweep        # YYYYMMDD_purpose[_scale]
project: demo                        # lowercase letters, digits, dashes
max_attempts: 3                      # attempts per job (default 3)
priority: 0                          # higher run-sets start first (default 0)
max_running: 4                       # most jobs running at once, all nodes (default: no cap)
smoke: false                         # true: outputs go to smoke/ instead of runs/
stages:
  - name: train
    module: scripts.train            # run as: python -m scripts.train --cell <cell.yaml>
    grid: {lr: [0.0001, 0.0003], seed: [0, 1]}   # one job per combination
    params: {epochs: 3}              # passed to every job of the stage
    max_running: 2                   # cap for this stage
    time_limit_h: 12                 # SIGTERM after 12 h, SIGKILL 60 s later, exit code 124
    stall_after_min: 30              # event job_stalled when the log is quiet this long
    requirements: {gpus: 1, min_vram_gb: 40, cpus: 4}
  - name: eval
    module: scripts.eval
    after: [train]                   # waits until every train job ended with exit code 0
    requirements: {gpus: 0, cpus: 2}
```

`requirements` fields:

| Field | Default | Meaning |
|---|---|---|
| `gpus` | 0 | GPU count; several GPUs are contiguous indices on one node |
| `min_vram_gb` | 0 | least memory per GPU (the node's `vram_gb`) |
| `gpu_models` | any | allowed `gpu_model` values of the fleet file |
| `nodes` | any | allowed node names |
| `cpus` | 1 | CPU threads; sets `OMP_NUM_THREADS`. A CPU-only job waits while the node's `max_cpu_threads` are in use |
| `mem_gb` | 4 | host RAM estimate; recorded, not enforced |
| `heavy` | false | needs a node with a `local` directory and `heavy_outputs` |
| `share` | false | may start on a GPU another user occupies when `gpu_mem_gb` plus the reserve is unused |
| `gpu_mem_gb` | 0 | GPU memory the job needs per GPU; required with `share`; passed to the job as `LAB_GPU_MEM_GB`. A one-GPU job that sets it may be packed with other such jobs of yours on one GPU (`max_jobs_per_gpu` in the fleet file); without it the job gets whole GPUs |
| `use_held` | false | may take over GPUs you hold on that node |
| `hold_label` | any | with `use_held`: only holds with this label |
| `rehold` | false | give the GPUs back to the hold when the job ends |
| `explicit_gpus` | none | exact GPU indices, as many as `gpus`; needs exactly one entry in `nodes` |
| `allow_forbidden` | false | may use GPUs the fleet file lists as `forbidden` |
| `borrow` | false | runs only on the fleet file's `lendable` GPUs while no other user is on them, and gives them back when one arrives (see Borrowing GPUs) |

A job runs from the code pin with `PYTHONPATH=<pin>/src:<pin>` and gets its cell as
`cell.yaml` (grid point and `params`). The pin holds the committed files only, plus
links to two untracked files of the project checkout when they exist: `.env` and
`configs/paths/local.yaml`. The runner sets `CUDA_VISIBLE_DEVICES`,
`LAB_CELL_DIR_NFS`, `LAB_CELL_DIR_LOCAL`, `LAB_RUN_SET_ID`, `LAB_STAGE`, `LAB_CELL_ID`,
`LAB_NODE`, `LAB_ATTEMPT` and `LAB_CODE_PIN_SHA`. Exit codes: 0 done; 2 failed for
good; 75 try again later without using an attempt (the 20th exit with 75 is final);
anything else is retried with backoff up to `max_attempts`.
`docs/RESEARCH_DESIGN_CONTRACTS.md` describes the output tree, the manifest each job
should write and how a job resumes.

## Commands

| Command | What it does |
|---|---|
| `lab status [--node N] [--runs] [--mem] [--json]` | nodes, GPUs, holds and running jobs |
| `lab submit SPEC [--dev] [--no-tests] [--dry-run] [--after RUN_SET[:any]] [--code-sha SHA]` | pin the code, run unit tests, enqueue the jobs; `--after` waits for another run-set; `--code-sha` pins that pushed commit instead of the checkout's HEAD |
| `lab runs [--json] [--archived]` | job counts per run-set (`--archived`: the archived ones) |
| `lab ps RUN_SET [--json] [--archived]` | the jobs of a run-set with state, node, attempt |
| `lab logs RUN_SET JOB [--tail N]` | newest log of a job |
| `lab wait RUN_SET [--timeout S] [--interval S]` | block until the run-set has ended; exit 0 ok, 1 failed or blocked, 124 timeout, 2 no queue |
| `lab events [--run-set R] [--node N] [--kind K ...] [--level L] [--since T] [--follow] [--json]` | all nodes' events in time order |
| `lab pause RUN_SET [--reason TEXT] [--resume] [--now]` | stop starting jobs of a run-set (`ALL` for every run-set); running jobs finish, or with `--now` stop and are queued again without using an attempt |
| `lab priority RUN_SET N` | change a queued run-set's priority |
| `lab limit RUN_SET N [--stage S]` | change `max_running`; `0` or `none` removes the cap |
| `lab cancel RUN_SET [--jobkey JOB]` | end the jobs that have not started; stop running ones (SIGTERM, SIGKILL after 60 s) |
| `lab requeue RUN_SET [JOB ...]` | run the failed jobs, or the named ones, again |
| `lab archive RUN_SET` | move an ended run-set's queue to `~/.lab/archive/`, out of labd's pass; refused while a job is pending or running, a claim has no result, or a queued run-set waits for it |
| `lab reconcile RUN_SET --project P --new-sha SHA --reason TEXT [--dry-run]` | move the jobs that have not started to a new commit, recorded in the run-set card |
| `lab takeover NODE --reason TEXT [--run-set R] [--dry-run]` | requeue the jobs claimed by a node that has been silent for 10 minutes |
| `lab hold --node N (--gpus I,J \| --count K) --mem-gb G [--ttl-h H] [--label L] [--free-only] [--reserve-gb G] [--max-util P] [--pending-h H] [--allow-forbidden] [--wait-s S]` | hold GPUs on a node (next section) |
| `lab release --node N [--gpus I,J] [--hold-id ID] [--wait-s S]` | release holds and cancel pending hold requests |
| `lab holds [--json]` | all leases and pending hold requests |
| `lab doctor` | check this node |
| `lab bootstrap-local` | link the launcher, install the crontab entries, start `labd` |
| `lab daemon [--foreground] [--stop]` | start `labd` if it is not running; `--stop` ends it (cron starts it again) |
| `lab init-project PATH --name NAME [--package PKG]` | create a project from `templates/project` |

`lab <command> --help` prints the options of a command.

## Holds

A hold is a placeholder process of yours that allocates memory on a GPU and waits, so
that the GPU is still available when your pipeline reaches the stage that needs it. A
job with `use_held: true` takes the GPU over: `labd` stops the placeholder, waits until
it has left the GPU and starts the job there.

```bash
lab hold --node node-a --count 2 --mem-gb 40 --ttl-h 6 --label sweep
lab hold --node node-a --count 1 --mem-gb 40 --pending-h 12   # hold a GPU once one qualifies
lab holds
lab release --node node-a
```

A hold keeps other people from using memory that nothing is computing with. Whether
that is acceptable is decided by the people who share the machines, not by this tool.
Read the usage policy of your machines and ask the people you share them with; where
placeholder processes are not allowed, do not use `lab hold`. Queued jobs do not need
holds: a waiting job starts as soon as a GPU qualifies.

What labkit does to limit the cost of a hold to others:

- **Reserve.** A holder never takes the last `hold_share_reserve_gb` (default 8 GiB;
  `--reserve-gb`) of a GPU's memory, on an idle GPU too.
- **Shrinking.** The holder allocates in 1 GiB pieces and checks the GPU every second.
  When other processes grow into the reserve it frees pieces, so that they do not run
  out of memory because of it. It does not grow back.
- **Time limit.** A hold ends at its `--ttl-h` (default 6 hours, at most 24 hours; both
  set in the fleet file). A pending request ends after `--pending-h` (at most 72
  hours).
- **Labelled process.** The holder's process title is `<user>/<label>`, or
  `<user>/hold` without a label, so `ps` and `nvidia-smi` show who holds the GPU and
  why.
- **Policy from the fleet file.** Holds use only the GPUs listed in `gpus` (those in
  `forbidden` only with `--allow-forbidden`) and count toward `max_gpus`.

By default a hold may also go on a GPU that another user occupies, when the requested
memory plus the reserve is unused there; `--free-only` restricts it to idle GPUs.

## Borrowing GPUs

Some GPUs belong to other people but sit idle a lot of the time. List them as
`lendable` in the fleet file (they have to be `forbidden` too, so nothing else touches
them), and a stage with `borrow: true` runs there, and only there:

```yaml
requirements: {gpus: 2, borrow: true}
```

- **Start.** A borrowing job takes lendable GPUs that are free and on which `labd` saw
  no other user's process for the last 10 minutes. It keeps its GPUs to itself: no
  packing, sharing or holds.
- **Yield.** Every `labd` pass checks the GPUs of its borrowing jobs. When both
  samples of a pass show another user's process on one of them, the job gets SIGTERM
  and 60 s to save, and is killed if it is still there after that. A multi-GPU job
  stops when any of its GPUs is taken.
- **Back in the queue.** A yield is not a failure. The job is pending again without
  using an attempt or waiting for a backoff, and starts again, with as many GPUs as
  before, once they have had 10 quiet minutes. `lab ps` shows how often each job
  yielded, and `lab events --kind job_yielded` lists every yield with the GPUs taken.
- **Your side.** The job should save checkpoints as it goes and resume from the last
  one when it starts (`docs/RESEARCH_DESIGN_CONTRACTS.md`, section 4). Work since the
  last checkpoint is lost when it yields.

`lab pause RUN_SET --now` stops a run-set's running jobs the same way by hand, and
`lab pause RUN_SET --resume` lets them start again.

The check runs every 30 s, so another user waits up to about a minute and a half for
the GPU: one pass, the second sample and the 60 s to save.

## How it works

There is no server and no database. The nodes coordinate through files in `~/.lab/`
(the bus) on the shared home.

```mermaid
flowchart LR
    lab["lab<br>submit, hold,<br>status, events"]
    subgraph bus["~/.lab on the shared NFS home"]
        direction TB
        queue["queue<br>jobs, claims, results"]
        requests["requests<br>hold, release, cancel"]
        nodes["nodes<br>heartbeats, GPUs, events"]
        queue ~~~ requests ~~~ nodes
    end
    subgraph A["node-a"]
        direction TB
        labdA["labd"] --> jobA["runner: your job"]
    end
    subgraph B["node-b"]
        direction TB
        labdB["labd"] --> holdB["holder: a held GPU"]
    end
    lab --> bus
    bus <--> A
    bus <--> B
```

- **Run-sets and jobs.** A run-set is one YAML spec in your project's repository:
  stages, each a parameter grid. One grid point is one job. `lab submit` freezes the
  code at a commit (a git worktree under `.code_pins/<sha>`), builds an environment
  for its `uv.lock`, runs the project's unit tests and writes one create-only JSON file
  per job into `~/.lab/queue/<run_set>/jobs/`.
- **Claims.** A node takes a job with `mkdir ~/.lab/queue/<run_set>/claims/<job>`.
  `mkdir` is atomic on the NFS server, so of several nodes that try, one succeeds. The
  same operation enforces `max_running` caps (one slot directory per running job).
- **Job state is derived, not stored.** No claim and no result: pending. A claim:
  running. A result file: done or failed. A result always wins.
- **The pass.** Every 30 seconds each `labd` samples its GPUs twice, reconciles its
  GPU leases, handles requests addressed to its node (hold, release, cancel), cleans up
  after dead runners, marks ended run-sets, starts the waiting jobs it can run, serves
  pending hold requests, reports silent nodes and publishes its state. Under
  `~/.lab/nodes/`, a node writes only its own directory; `lab status` and the other
  read commands change no job or node state.
- **GPU leases.** For each of its GPUs that labkit uses, the node keeps a lease:
  `held` (a placeholder process holds memory), `handoff` (the placeholder is being
  stopped so a job can start), or `job`. A GPU without a lease is classified from
  `nvidia-smi`: free, used by a process of yours, used by another user, or unreadable.
- **Processes.** `labd` starts one runner per job attempt and one holder per held GPU.
  Both are detached and survive a `labd` restart. `labd` restarts itself when the
  checkout moves to a new commit.
- **Events.** Every node appends what happens to `~/.lab/nodes/<host>/events.jsonl`;
  `lab events` merges the nodes' logs in time order.

`docs/FLEET_PROTOCOLS.md` is the reference: bus layout, the single-writer rule, job
lifecycle, scheduling order, caps, chaining, holds and handoff, events.
Its table "Races and failure modes" lists each known race and what prevents it. The
central ones:

| Risk | What prevents it |
|---|---|
| Two nodes claim one job | atomic `mkdir` on the NFS server |
| Two of your jobs or holds on one GPU | node-local `flock` slot locks; `labd` is the only spawner on its node |
| NFS attribute caching shows stale state | decisions use the outcome of `mkdir` and `link`, not `stat`; writes are atomic renames |
| A PID is reused, or the node reboots | claims and leases record PID, process start time and boot id |
| Clocks differ between nodes | timeouts use the NFS server's time, read from a probe file's mtime |
| A node stays down with claimed jobs | `node_silent` alert; `lab takeover` by hand, refused while the node sends heartbeats |

## Limitations

- **One user.** Every person runs their own `labd` and bus. Two labkit users on the
  same nodes see each other only as "another user's process"; there is no shared queue
  and no fairness between users.
- **No preemption between your jobs.** A running job is never stopped or moved to make
  room for another job of yours; priorities only order the jobs that are waiting. Only
  a borrowing job stops by itself, to give its GPUs back to other users.
- **A dead node is handled by hand.** No node takes over another node's jobs by itself,
  because a slow NFS mount looks like a dead node. `lab takeover` requeues them after
  you have confirmed that the node is down.
- **It depends on NFS behaving.** Coordination relies on `mkdir`, `link` and `rename`
  being atomic on the server and on all nodes mounting the same home. Another node can
  see a change up to the attribute-cache time later (60 seconds by default), which
  delays decisions but does not duplicate claims.
- **GPU state is sampled.** A GPU counts as free after two `nvidia-smi` samples a few
  seconds apart. Another user can start a job on it a moment later; `share: true` jobs
  and packed jobs do not shrink, so set `gpu_mem_gb` to the real peak.
- **It runs from a checkout** under the shared home; `labd` follows the checkout's
  commit.

## When to use something else

On a single machine, [pueue](https://github.com/Nukesor/pueue) is simpler; if you can get
a cluster scheduler installed, use [Slurm](https://slurm.schedmd.com/).

## Issues

Bug reports and questions are welcome as
[GitHub issues](https://github.com/AnandVishesh1301/labkit-cli/issues).

## License

MIT, see `LICENSE`.
