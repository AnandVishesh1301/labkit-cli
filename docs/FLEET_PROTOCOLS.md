# Fleet protocols (how labkit coordinates nodes over the shared NFS home)

## Components

- **`labd`** (one per node, per user): started by cron every 5 min and at reboot
  (`lab bootstrap-local`), single instance via a flock in `/dev/shm/<user>-lab`. Every
  30 s: sample GPUs twice -> reconcile leases -> consume requests -> reap dead claims ->
  yield borrowed GPUs -> mark ended run-sets -> schedule -> serve pending holds ->
  report silent nodes -> publish node state. Runners and holders are detached and survive labd restarts.
  A pass in which `nvidia-smi` fails (`smi_failed`) does all of this except what
  needs GPU readings: hold requests wait, and no GPU job starts and no pending hold
  is granted.
  Code: `src/labkit/daemon/labd.py` (the pass), `holds.py` (leases, holds,
  handoff), `lifecycle.py` (runners: adopt, reap, cancel); the decisions they take are
  pure functions in `src/labkit/domain/schedule.py`.
- **runner** (one per job attempt): takes node-local GPU slot locks, ensures the venv for
  this path namespace, runs the job nice'd from the code pin, ends it at its time limit
  or when asked to yield, decides retry, writes the result or releases the claim.
- **holder** (one per held GPU): holds memory, shrinking when other processes grow into
  the reserve; exits on SIGTERM or TTL; holds the GPU slot lock.
- **`lab`** CLI: everything else; status commands change no job or node state.

## Bus layout (`~/.lab`, NFS) and the single-writer rule

```
nodes/<host>/{heartbeat,gpus,leases,jobs_running}.json, events.jsonl, labd.log, consumed/
nodes/<host>/hold_wants.json          open pending hold requests of the node
nodes/<host>/lendable.json            when each lendable GPU last had another user
nodes/<host>/yields.json              runners asked to yield, until they end
requests/<host>/<ts>_<id>.json        create-only; consumed by labd@<host>
queue/<run_set_id>/{jobs,claims,results,attempts,logs}/, repin.json
queue/<run_set_id>/meta.json          create-only at the first submit: submitted_at,
                                      priority, max_running, stage_max_running, after
queue/<run_set_id>/override.json      priority and caps changed later (lab priority, lab limit)
queue/<run_set_id>/slots/<scope>/<n>/<jobkey>   one running slot of a cap (mkdir = taken)
queue/<run_set_id>/DONE               create-only end marker: {"counts": {"done": n,
                                      "failed": n, "blocked": n}, "t": <server time>}
archive/<run_set_id>/                 an ended run-set's whole queue dir after `lab archive`
pause/<run_set_id|ALL>
clock/probe.<host>                    NFS server time
```

`nodes/<host>/` is written only by labd on `<host>`, except `events.jsonl`, which
every process on `<host>` appends to (see Events). Requests are create-only.
Queue job files are create-only; attempts/result files are written only by the current
claim owner (runner, or `lab cancel` for a job it claimed before the job started);
results are create-only (a result always wins). `meta.json` is create-only and written
before the first job file; `override.json` is written only by the `lab` CLI. A run-set
without `meta.json` counts as priority 0, submitted at time 0, no cap, no chain; its
next `lab submit` writes one.

`lab archive <rs>` renames `queue/<rs>/` to `archive/<rs>/` in one step, so labd's pass,
`lab runs` and `lab status --runs` stop reading it; `lab runs --archived` and
`lab ps <rs> --archived` read it there. It is refused unless the run-set has its `DONE`
marker, no job is pending or running when its job files are read again, no claim lacks a
result, and no queued run-set names it in `after`. A run-set id that is archived cannot be
submitted again, and commands that change a run-set see only queued ones.

## Jobs

1. `lab submit spec.yaml` (in the project's repo, on any node): pushed/committed SHA (or `--dev`;
   `--code-sha <sha>` pins that pushed commit instead of HEAD), code pin `.code_pins/<sha>`
   on NFS, venv per (uv.lock hash, namespace), `tests/unit` must pass, run-set card, one
   create-only job file per cell, `cell.yaml` per cell.
2. Any node's labd claims an eligible job (`mkdir claims/<key>`), writes `owner.json`
   (node, runner pid, start time, boot id), spawns the runner.
3. Runner exits: rc 0 / 2 / cancelled -> result; yielded (-10) -> pending again at
   once, no attempt used, no limit (see Borrowed GPUs); rc 75 -> requeue after 30 s
   (no attempt used; the 20th rc 75 of a job is its result); other (a time limit,
   rc 124, included) -> retry with backoff until `max_attempts`, then result + alert.
   After an rc 75 the node counts the attempt's GPUs as busy for 10 min, so the job
   does not go straight back to them.
4. Dependencies: `after:` stages wait for every job of the named stages to finish rc 0;
   a failed dependency marks dependents `blocked`.
5. Dead runner (pid gone or new boot id) -> labd on *that* node finalizes it as rc 137
   (as cancelled, never retried, if it died from a cancel). The job itself gets SIGTERM
   when its runner dies (`PR_SET_PDEATHSIG`, Linux), so it never runs on with nobody to
   record it.
   Claims without `owner.json` older than 5 min are removed. Claims of other nodes are
   never taken by a labd; `lab takeover` gives up those of a node that stays down (see
   A node that stays down).
6. Cancel: `lab cancel` first ends the jobs that have not started (pending, also when
   paused or waiting for a dependency, another run-set or a retry). It claims each with
   the `mkdir` a node uses to start it, so of the cancel and a node exactly one gets
   the job, writes its result with the cancel exit code (-15, state failed) and keeps
   the claim, as for any finished job. Then it asks every node's labd to cancel the
   running ones: labd SIGTERMs the runner (also one adopted after a labd re-exec, found
   via its job lease); a runner cancelled before spawning never starts the job. If it
   is still alive after `CANCEL_GRACE_S` (60 s), labd SIGKILLs its whole process tree
   (own processes only; alert "cancelled job ignored SIGTERM; killed"), so the GPU
   lease is freed on the next pass. A job that gives up its claim without a result
   after the cancel looked at it (an attempt that ended by itself and is retried, a
   handoff timeout) is pending again; cancel again. A cancelled job ends with exit
   code -15: `job_finished` and `job_cancelled` record it, `job_failed_final` does not.
7. Circuit breaker: 5 consecutive failures of a run-set on one node -> `pause/<rs>` +
   alert. An attempt that is retried counts as a failure; a requeue after rc 75, a
   cancel and a yield do not.
8. Big multi-GPU jobs waiting > 15 min get a node-local reservation of a contiguous
   window (small jobs are kept off it); borrowing jobs never do. The wait is counted
   per (run-set, job).

**Code pin.** `.code_pins/<sha>` is a detached git worktree of the project at the
submitted commit, so it holds the committed files only. Two files are linked into it
from the project checkout when they exist there and not in the pin: `.env` and
`configs/paths/local.yaml`. They are untracked, machine-local files (secrets, data
paths) that a job run from the pin would otherwise not find. They are symlinks, so
an edit of either reaches the jobs that start after it.

**Time limit and stall alert.** Two optional stage fields in the spec, both positive
numbers. `time_limit_h: H`: when an attempt of a job of the stage has run H hours, its
runner sends SIGTERM to the job's process group, waits `CANCEL_GRACE_S` (60 s, as for
a cancel) and then SIGKILLs what is left of the job's process tree (own processes
only). The attempt ends with exit code 124 (event `job_time_limit`), counts as an
attempt and is retried like any failure, so a job that resumes from its checkpoint
continues on the retry. `stall_after_min: M`: when the attempt's log has not grown for
M minutes the runner records `job_stalled`, once, and again only after the log has
grown; it never signals the job. Both are stored in the job file and left out of it
when unset.

**Ended run-sets.** When no job of a run-set can still run (each is done, failed for
good, or blocked, also by a run-set it waits for; a job waiting for a retry has not
ended), a labd pass creates `queue/<run_set>/DONE` with the outcome counts. The create
is create-only, so one node marks a run-set, and that node records `run_set_finished`.
From then on every pass skips the run-set after one existence check, and `lab runs`,
`lab wait` and the chain check of a waiting run-set read its counts from the marker.
`lab requeue` and `lab submit` remove the marker after they changed the queue, never
before, and labd reads the jobs once more after creating one, so a run-set with a job
that can run is not left marked. `lab requeue` also removes the markers of the
run-sets that wait for the requeued one, since they may have ended blocked by it.
Another node's NFS client can go on seeing a removed marker for up to its attribute
cache time (60 s by default); that only delays the start of the requeued jobs there.

**A node that stays down.** No labd takes over another node's claims by itself: a slow
NFS mount looks like a dead node, and a wrong guess runs a job twice. Instead:

- Every labd compares the other nodes' heartbeats (server time) with now. A node that
  has been silent for 10 min and owns unfinished claims is reported as `node_silent`,
  at most once an hour per reporting node.
- `lab takeover <node> --reason "..." [--run-set rs] [--dry-run]` gives up that
  node's unfinished claims. It refuses (exit code 1, no override) unless the node's
  last heartbeat is at least 10 min old. Each job loses the attempt that ran there,
  exactly as when its runner dies (exit code 137): pending again after the backoff if
  attempts remain, failed for good otherwise; its cap slots are freed. The command
  records `job_taken_over` per job in the event log of the host it runs on.
- Safety rule: a runner writes nothing (no result, attempts, slot or claim change)
  once its claim no longer names its node, PID and start time; it checks when its job
  ends. A labd kills (whole process tree, own processes only) a runner of its node
  that is still alive one pass after its claim stopped naming it or was finished by
  someone else, and records `runner_superseded`; the GPU lease is then freed by the
  normal lease reconcile. After a labd restart such runners are found through the
  node's last `jobs_running.json`. The same applies to `lab requeue` of a running job.
- What a takeover cannot prevent: if the node was only cut off, its job keeps running
  until that node's labd is back and kills it, so for that time the job may run twice
  and both copies may write to the cell directory. Take over only when the node is
  known to be down, or accept that. If the node returns in the same seconds in which
  the takeover runs, both can record the lost attempt.

**Scheduling order.** Each pass, a node orders the waiting jobs it could run, across
all run-sets that are not paused: higher `priority` first (spec field, default 0;
`lab priority` overrides it); then the run-set with fewer GPUs in use by its running
jobs on all nodes (a CPU-only job counts 0); then the earlier first submit; then more
GPUs first; then job name. The order is recomputed after every job the pass starts, so
run-sets of equal priority take turns and none waits for another to drain. A run-set
with a higher priority takes every GPU it can use before a lower one gets any.

**Caps.** `max_running: N` in a spec, for the run-set or for one stage, allows at most N
of those jobs to run at once on all nodes. A node that has claimed a job takes one slot
per cap that applies, `slots/<scope>/<n>/` with `<scope>` = `run_set` or
`stage.<name>` and `<n>` < N, by `mkdir`; of several nodes trying for the last slot
exactly one succeeds. A node that gets no slot gives back what it took and the claim,
and the job stays pending. The slots are listed in the claim's `owner.json` (`slots`)
and freed when the claim ends: final result, retry or requeue, dead runner, cancel,
handoff timeout. A slot whose job has no claim or already has a result is stale; any
node removes it once it is 5 min old. `lab limit` changes a cap (`0` or `none` removes
it). No job starts while as many or more are running, so a lowered cap takes effect as
running jobs end; none is stopped. Jobs started before a cap was set or lowered hold no
slot below it and are counted from their claim files, which another node's NFS client
can see late; the slots make a cap exact once it has stopped changing.

**Chaining.** `lab submit spec.yaml --after <run_set>[:any]` (repeatable) makes the new
run-set wait: its jobs stay pending until every job of each named run-set has ended.
If a named run-set has a failed or blocked job, every job of the waiting run-set that
has not started is `blocked`, so a failure carries along a chain A -> B -> C; with
`:any` only the end counts. The chain is stored in the new run-set's `meta.json`, not
in the spec, and is fixed at its first submit: a later submit may repeat `--after` or
leave it out, not change it. `lab submit` refuses a named run-set
that has no queue and a chain that leads back to the new run-set. Blocked is derived,
not stored: `lab requeue` of the failed jobs unblocks the waiting run-set.

## GPU holds and handoff

`free -> held -> handoff -> job -> held (rehold, TTL left) | free`.

**Where holds go.** `lab hold` takes idle GPUs and, unless `--free-only`, also *shares*
GPUs other users occupy or underuse (see "Holds" in the README for when that is
acceptable): a GPU qualifies when
(`--mem-gb` + reserve) of its memory is unused and its utilization is <= `--max-util`
(default 100). Free GPUs are filled first; `gpus`, `forbidden` and `max_gpus` apply as
always. The reserve (`hold_share_reserve_gb` = 8 GiB, or `--reserve-gb`) is memory a
holder never takes, on idle GPUs too (other users may arrive later): it holds memory in
1 GiB chunks, checks every second and frees chunks whenever other processes grow into the
reserve (event `hold_shrunk`; it does not grow back). `--reserve-gb 1` holds nearly
a whole idle GPU. `--label L` sets each holder's process title to `<user>/L`
(`<user>/hold` without a label), so `ps` and `nvidia-smi` show the owner and purpose.
Refusals of named GPUs say why per GPU (unused memory vs need, util, already yours,
forbidden).

**Pending holds.** `lab hold ... --pending-h H` (0 < H <= 72) holds nothing when it is
asked. labd checks the request, with the same options and meaning as a plain hold,
and refuses one that the node could not meet even with every GPU idle (a GPU outside
`gpus`, more GPUs than the node has or than `max_gpus`, `--ttl-h` above the maximum).
An accepted request is stored in `nodes/<host>/hold_wants.json` (event `hold_pending`;
the answer is `{"ok": true, "pending": true, "hold_id": ..., "deadline": ...}`) and is
reloaded when labd restarts. Every pass then serves the open requests, oldest first:

- *After the jobs.* The pass schedules jobs first, so a GPU that a waiting job of
  yours can start on in that pass goes to the job, and the window reserved for a
  long-waiting multi-GPU job (Jobs, item 8) is never held. A request only takes GPUs
  that no job took in that pass.
- *Debounce.* A GPU qualifies as for a plain hold: idle, or, unless `--free-only`,
  with (`--mem-gb` + reserve) unused and utilization <= `--max-util`. It is held only
  if it qualified on this pass and on the one before, so a short dip in another
  user's memory does not start a hold. This history is kept in memory: a labd
  restart, or a pass without GPU readings, starts it over.
- *GPU by GPU.* `--count N` takes qualifying GPUs in the order the allocator prefers
  a single GPU (`prefer` first, idle before shared, lowest index; not necessarily
  contiguous) until N were granted; `--gpus a,b` takes each named GPU when it
  qualifies. `max_gpus` is counted at each grant, over your holds and jobs then.
- *Grant.* Each GPU gets a normal hold lease under the request's hold id, and its
  `--ttl-h` starts at the grant. Events: the usual `hold_started`, and `hold_granted`
  per GPU.
- *End.* The request closes when all it wanted was granted (a hold that later
  expires, dies or is released is not replaced) or at its deadline
  (`hold_pending_expired`; GPUs already held stay until their own TTL).

`lab holds` lists the open requests after the leases, marked `pending` (in `--json`:
rows with `"state": "pending"`, `remaining`, the criteria and `left_h`).
`lab release --node n --hold-id id` cancels that request and releases the GPUs it
holds. A release without `--hold-id`, with or without `--gpus`, cancels every open
request of the node (`hold_pending_cancelled`): a request left open would hold the
released GPU again two passes later.

A granted hold is taken over by `use_held` jobs like any other; a job without
`use_held` cannot use a held GPU. So a job that could not start in the pass in which
the GPU came free (retry backoff, unmet dependency, paused run-set, a multi-GPU job
in its first 15 min of waiting) can find it held when it is ready: give jobs that
should share GPUs with a pending hold `use_held: true`.

**Handoff (a hold yields to a job).** A job with `use_held: true` (optional `hold_label`)
takes over held GPUs on its node, shared ones included: labd sets the lease to handoff,
SIGTERMs **only those holders** (PID + start time + boot id from the lease), waits up to
60 s until none of your processes is left on those GPUs (other users' processes stay),
spawns the runner with exactly those GPUs in `CUDA_VISIBLE_DEVICES` and records the lease
as job. Other holds keep holding with unchanged PIDs. With `rehold: true` the GPUs go
back to the hold (new holder PID) when the job ends, if the TTL has time left. If the
holder does not exit in time the job is requeued (alert "handoff timeout"). Holds expire
at their TTL (default 6 h, max 24 h) and count toward `max_gpus` where set.

**Packing (several of your jobs on one GPU).** A job is *packable* when it uses one GPU,
states its memory need (`gpu_mem_gb`) and does not take a held GPU (`use_held`). On a node
whose `max_jobs_per_gpu` is above 1, labd places a packable job on a GPU that already
carries only packed jobs of yours before it takes a fresh one, as long as fewer than
`max_jobs_per_gpu` jobs run there and its `gpu_mem_gb` is unused. Unused means the
GPU's free memory in the pass's last sample, less the `gpu_mem_gb` of each packed job
on it that started less than `pack_warmup_s` (default 300 s) ago: nvidia-smi shows a
job's memory only after it has loaded. Next to another user's processes a packed job
also needs `share: true` and leaves `hold_share_reserve_gb` unused, as a shared job
does. A fresh GPU is taken as for any job (idle, or shared with `share: true`). A job
without `gpu_mem_gb`, a multi-GPU job and any job on a node with `max_jobs_per_gpu` 1
keep their GPUs to themselves, and a GPU with packed jobs takes no hold, no handoff and
no such job. Packed jobs have one JOB lease each, kept apart from the other leases
(`packed` in `nodes/<host>/leases.json`, with `started_at`); a GPU is never in both.
`max_gpus` counts GPUs, so jobs packed on one GPU count once. The runner of a packed
job takes `gpu<g>.lock` shared plus one of `max_jobs_per_gpu` slot locks; a holder or a
whole-GPU job takes `gpu<g>.lock` exclusively, so neither can start next to packed
jobs. `lab status` shows `J3` for a GPU with three packed jobs (`--json`: `packed` per
node), `lab holds` lists packed leases with `"packed": true`, `lab ps --json` gives each
job's `gpus`, and `job_started` carries `packed`.

**Shared jobs.** Jobs with `share: true` and `gpu_mem_gb: X` may start directly on GPUs
where X + reserve is unused (no hold needed). They do not shrink, so set X to the job's
real peak. Any job with `gpu_mem_gb` gets it as `LAB_GPU_MEM_GB` in its env, so
preallocating engines (vLLM `--gpu-memory-utilization`) size themselves from it.

**PIDs.** The hold outcome returns the holder PID per GPU; `lab holds` prints the lease
PID and `<bus>/nodes/<host>/gpus.json` lists `pids_mine` per GPU (what nvidia-smi sees),
so lease and GPU can be cross-checked on every node. `gpus.json` is sampled at the start
of a pass, so right after a hold or handoff it lags the lease by one pass (30 s).

**Code rollout.** labd re-executes itself when the labkit checkout moves to a new commit
(checked every pass, 30 s), so a committed change reaches every node's labd within a
pass. Holders and runners are separate processes and load new code when spawned.

**Launcher, environment and configuration.** `bin/lab` finds its checkout from its own
resolved path, so it works through the `~/.local/bin/lab` symlink. When `LAB_ROOT` is
not set it sources the environment script: `$LAB_ENV`, else `~/.config/lab/env.sh`,
else `config/env.sh` of the checkout. It stops with exit code 2 when `LAB_ROOT` names
another checkout, because the environment `~/.cache/lab/venvs/labkit/$LAB_PATHNS`
serves one checkout. After a successful `uv sync` it writes the sha256 of `uv.lock`
to `.uv-lock-sha256` in that environment, and it syncs again whenever the two differ.
A dependency change therefore reaches an environment the next time `lab` runs on a
node that uses it; the cron entries run `lab daemon` every 5 min. labd re-executes
with the Python it already runs from, so a commit that adds a dependency should not be
followed by a hold or job that needs it until that has happened. The cron entries
call `bin/lab` of the checkout by path and carry `LAB_ENV` when it was set at
`lab bootstrap-local`. The fleet file is `$LAB_CONFIG`, else
`~/.config/lab/nodes.yaml`, else `config/nodes.yaml` of the checkout; set
`LAB_CONFIG` in the environment script, which cron-started processes source too.

## Borrowed GPUs

A node's `lendable` GPUs (fleet file; each must also be `forbidden`) are used only by
jobs whose stage sets `borrow: true`, and such jobs use nothing else. `borrow` excludes
`share`, `use_held`, `rehold` and `allow_forbidden`; a borrowing job is never packed.

- **Placement.** A borrowing job starts on lendable GPUs that are FREE (as for any job)
  and not cooling down. A lendable GPU cools down for `LEND_COOLDOWN_S` (600 s) after
  every pass in which another user's process was on it, so a job does not restart
  between the short runs of someone who is back a minute later. labd keeps the last
  such time per GPU in `nodes/<host>/lendable.json`, so a restart does not forget it.
  A borrowing job never reserves a window (Jobs, item 8): it waits for other users,
  not for your jobs, and must not take the reservation of a multi-GPU job.
- **Detection.** Every pass, after reaping, labd looks at the GPUs of its borrowing jobs
  (JOB leases with `borrow`). A job yields when both samples of the pass show at least
  one process of another user, or one not visible on the node, on any of its GPUs. A
  pass without GPU readings (`smi_failed`) asks no borrowing job to yield and starts
  nothing.
- **Yield.** labd sends SIGUSR1 to the runner (its own process only, ownership checked)
  and records `job_yielded` and the runner in `nodes/<host>/yields.json`, so a runner
  is asked once, also across a labd restart, and only while the job's claim names it
  (node, PID, start time, boot id) and has `can_yield` (runners started by a labd
  that knows yields; older ones would die of the signal), never after a cancel of the
  runner. The runner sends SIGTERM to the job's process group once and, if it is
  still there `CANCEL_GRACE_S` (60 s) later, kills its tree (own processes only). Whatever the job's exit code, the attempt ends as a yield
  (-10); its log gets the job's exit code and whether it was killed. A yield signal
  that reaches the runner after its job has exited changes nothing; one that arrives
  before the job started ends the attempt without starting it.
- **Accounting.** A yielded attempt uses no attempt and no tempfail, has no backoff
  (`not_before` = now) and no limit, and does not count for the circuit breaker; the
  job's `yields` counter in `attempts/<job>.json` goes up by one. A cancel during a
  yield wins and sends no second SIGTERM. A runner that dies while yielding is
  finalized as a yield; labd forgets it only after its reap.
- **Resume.** The job is pending again and starts, with the same GPU count, on any
  lendable GPUs that qualify; the job resumes from its own checkpoint
  (`docs/RESEARCH_DESIGN_CONTRACTS.md`, section 4).
- **By hand.** `lab pause <rs> --now` pauses the run-set and sends a `yield` request to
  every node; each labd asks the runners of that run-set to yield, as above, with
  cause `pause`, whether they borrow or not. Each labd then counts the run-set as
  paused for `PAUSE_SETTLE_S` (120 s), also while its NFS client does not show the new
  pause file yet, so the yielded jobs do not start again at once. `lab pause <rs>
  --resume` lets them start again, within 120 s of the `--now` once that has passed.

Another user waits at most one pass (30 s), the second sample (`sample_gap_s`) and the
grace (60 s) for a GPU a borrowing job is on, and meanwhile shares it with that job.
While labd is down nothing yields; cron starts it again within 5 min.

## Events

Every node has one append-only record of what happened on it,
`nodes/<host>/events.jsonl`: one JSON object per line, appended with a single write by
the process that saw it (labd, a runner, a holder, or `lab pause` or `lab cancel` run
on that host).
Each record has `t` (NFS server time), `host`, `level` (`INFO`, `WARN`, `ALERT`), `kind`,
`msg` (a short text for a person; not every kind has one) and the fields below. An
append that fails is logged by its writer and dropped; it never stops a pass or a job.

| Kind | Level | Written by | Fields |
|---|---|---|---|
| `job_started` | INFO | labd | `run_set`, `job`, `gpus`, `attempt`, `from_holds` (GPUs taken from holds), `shared` (GPUs shared with other users), `packed` (the job shares its GPU with other packed jobs of yours), `yields` (borrowing jobs only: earlier yields of the job) |
| `job_finished` | INFO | runner (labd for a dead runner, `lab takeover`) | `run_set`, `job`, `rc`, `attempt`, `duration_s`, `oom`, `final` (false when a retry or requeue follows), `killed` (yielded attempts only: the job was killed after the grace) |
| `job_yielded` | INFO | labd | `run_set`, `job`, `gpus`, `attempt`, `ran_s`, `cause` (`others`: other users joined its GPUs; `pause`: `lab pause --now`), `taken` (its GPUs with other users' processes), `others` (those processes) |
| `job_retry` | INFO | runner | `run_set`, `job`, `rc`, `attempt`, `delay_s`, `oom` |
| `job_requeued` | INFO | runner | `run_set`, `job`, `delay_s` (exit code 75) |
| `job_failed_final` | ALERT | runner | `run_set`, `job`, `rc`, `oom`, `attempt`, `log` |
| `job_oom_retry` | WARN | runner | `run_set`, `job`, `attempt`, `log` |
| `job_time_limit` | WARN | runner | `run_set`, `job`, `attempt`, `limit_h` |
| `job_stalled` | WARN | runner | `run_set`, `job`, `attempt`, `quiet_min`, `log` |
| `job_taken_over` | INFO | `lab takeover` | `run_set`, `job`, `from_node`, `reason` |
| `runner_superseded` | WARN | labd | `run_set`, `job`, `runner`, `killed` |
| `node_silent` | ALERT | labd (of another node) | `node`, `silent_min`, `claims` |
| `job_cancelled` | INFO | labd, `lab cancel` | `run_set`, `job` (labd: a cancel request signalled its runner; `lab cancel`: the job had not started) |
| `cancel_killed` | WARN | labd | `runner`, `killed` |
| `handoff_started` | INFO | labd | `run_set`, `job`, `gpus`, `holds` (hold id per GPU), `pids` (holder PID per GPU) |
| `handoff_done` | INFO | labd | `run_set`, `job`, `gpus`, `waited_s` |
| `handoff_timeout` | WARN | labd | `run_set`, `job`, `gpus` |
| `hold_started` | INFO | labd | `gpus`, `shared`, `hold`, `label`, `ttl_h` |
| `hold_shrunk` | WARN | holder | `gpu`, `hold`, `from_gb`, `to_gb` |
| `hold_released` | INFO | labd | `gpus`, `holds` (a release request) |
| `hold_expired` | INFO | labd | `gpu`, `hold` |
| `holder_died` | WARN | labd | `gpu`, `hold` |
| `hold_restored` | INFO | labd | `run_set`, `job`, `gpu`, `hold` (the job ended and the GPU went back to its hold) |
| `hold_pending` | INFO | labd | `hold`, `label`, `node`, `wanted` (GPU list, or a count), `criteria`, `deadline` (server time) |
| `hold_granted` | INFO | labd | `gpu`, `hold`, `label`, `waited_s` (since the request), `shared` |
| `hold_pending_expired` | INFO | labd | `hold`, `label`, `remaining` (GPU list, or a count) |
| `hold_pending_cancelled` | INFO | labd | `hold`, `label`, `remaining` (a release request) |
| `run_set_paused` | INFO | labd, `lab pause` | `run_set`, `reason` |
| `run_set_resumed` | INFO | `lab pause --resume` | `run_set`, `reason` |
| `run_set_finished` | INFO | labd | `run_set`, `counts` (jobs done, failed, blocked) |
| `breaker_paused` | ALERT | labd | `run_set`, `streak` |
| `low_disk` | WARN | labd | `path`, `free_gb` |
| `smi_failed` | ALERT | labd | `error` |

`run_set_finished` is written once, by the labd that creates the run-set's `DONE`
marker (see Ended run-sets), within a pass of the last result. A run-set that is
requeued and ends again is reported again.

`lab events` merges all nodes' logs in time order (ties by host, then log order) and
filters by `--run-set`, `--node`, `--kind`, `--level` (that level and the more severe
ones) and `--since` (seconds ago, or an ISO time); `--json` prints the records, one per
line; `--follow` keeps polling (with `--since 0`, only what happens from now on).
`lab wait <rs>` polls the queue until no job is pending or running and exits 0 if
every job ended with exit code 0, 1 if any failed or is blocked, 124 after `--timeout`
seconds and 2 if the run-set has no queue. A paused run-set with pending jobs has not
ended, so `lab wait` keeps waiting for it. `lab ps`, `lab runs`, `lab holds` and
`lab status` print JSON with `--json`. `lab runs` rows carry the `priority`,
`max_running` and `stage_max_running` in force; `lab ps` rows carry `max_running`
(run-set cap), `stage_max_running` (cap of the job's stage) and `note`, the reason a
job waits for or is blocked by another run-set (`after <run_set>: <counts>`), which
the text output appends to that job's line.

## Races and failure modes

| Risk | Mitigation |
|---|---|
| Two of your jobs or holds on one GPU (beyond packing) | node-local flock locks + lease state: a holder or whole-GPU job locks the GPU exclusively, packed jobs share it and take one of `max_jobs_per_gpu` slots; labd is the only spawner on its node |
| Packed jobs outgrow a GPU | each states `gpu_mem_gb`; a new one starts only while that much is unused after the memory of jobs started within `pack_warmup_s` |
| Two nodes claim one job | atomic `mkdir` on the NFS server |
| A cancel and a node want the same pending job | both `mkdir` its claim; a job the node got first is running when the cancel request, sent afterwards, reaches its labd |
| Two nodes start jobs past a cap | one `mkdir` slot per running job; the loser releases its claim |
| Two nodes report a run-set's end | create-only `DONE` marker; only its creator writes the event |
| Requeue or submit while a run-set is being marked | they remove the marker after changing the queue; labd re-reads the jobs after creating it |
| Requeue or submit while a run-set is being archived | `lab archive` checks the queue again after the rename and moves it back if a job reopened meanwhile; a requeue that runs after the rename finds no queue |
| A pending hold and a job of yours want the same freed GPU | the pass schedules jobs first; a request needs the GPU to qualify on two passes |
| Another user starts on a GPU a borrowing job is on | yield within one pass (both samples), SIGTERM, kill 60 s later; no job borrows that GPU until 10 min after the user's last process |
| A borrowing job ends as it is asked to yield | a signal after its job exited changes nothing; a job that exits during the grace, also with rc 0, is queued again (its done-check makes the next attempt short) |
| A node stays down with claimed jobs | `node_silent` alert; manual `lab takeover`, refused while the node sends heartbeats |
| A runner survives the takeover of its claim | it writes nothing once the claim does not name it; its labd kills it |
| NFS attribute caching | decisions use mkdir/link outcomes, not stat; atomic renames |
| NFS retransmit EEXIST on link | link-count check in `create_only_text` |
| Soft-mount EIO | `nfs_retry` with backoff; failed reads are "unknown", never "empty" |
| PID reuse / reboot | pid + start time + boot id in claims and leases |
| Clock skew | server time from probe mtime for TTLs and backoff (`lab doctor` checks skew) |
| The machine you work from sleeps or disconnects | nothing runs there: labd, runners and holders are detached processes on the nodes, and cron restarts labd |
| Stale code | immutable SHA pins; card invariants; audited `lab reconcile` |
| Another tool pins the same commit | labkit's pin locks live in `.code_pins/.lab-locks/`, apart from lock files another tool may keep in `.code_pins/.locks/`; a lock path that is not a directory is an error, never a wait; a pin the other tool created meanwhile is accepted when it is at the requested SHA |
| Stale data | sha256 + Hub revisions in `run_identity`; drift raises |
| Concurrent venv builds | NFS mkdir lock per venv + ready marker |
| Disk full | `min_free_disk_gb` guard (default 5 GB): below it labd admits no new jobs and alerts "low disk" |

## Operations

| Task | Command |
|---|---|
| fleet view | `lab status [--runs] [--json]`, `lab runs [--json]`, `lab holds [--json]` |
| launch | `lab submit configs/runsets/<id>.yaml [--dry-run]` |
| launch after another run-set | `lab submit <spec> --after <rs>[:any] [--after ...]` |
| run-set priority | `lab priority <rs> <n>` (higher first; default 0) |
| cap running jobs | `lab limit <rs> <n> [--stage s]` (`0` or `none` removes the cap) |
| watch alerts | `lab events --follow --level WARN --since 0` (`--level ALERT` for alerts only) |
| what happened | `lab events [--run-set rs] [--node n] [--kind k ...] [--level l] [--since s] [--follow] [--json]` |
| block until a run-set ends | `lab wait <rs> [--timeout s] [--interval s]` (exit 0 ok, 1 failed or blocked, 124 timeout, 2 no queue) |
| one run-set | `lab ps <rs> [--json]`, `lab logs <rs> <job>` |
| pause / resume | `lab pause <rs> --reason ...` / `lab pause <rs> --resume` |
| stop a run-set's running jobs now (queued again) | `lab pause <rs> --now` |
| cancel | `lab cancel <rs> [--jobkey k]` |
| retry failed | `lab requeue <rs>` |
| tidy ended run-sets | `lab archive <rs>`; read later with `lab runs --archived`, `lab ps <rs> --archived` |
| jobs of a node that is down | `lab takeover <node> --reason ... [--run-set rs] [--dry-run]` (exit 1 while the node sends heartbeats) |
| re-pin | `lab reconcile <rs> --project p --new-sha <sha> --reason ... --dry-run` |
| hold / release | `lab hold --node n --gpus 4,5 --mem-gb 70 [--ttl-h 6] [--label l]`, `lab release --node n [--gpus ..]` |
| hold when free enough | `lab hold --node n --count 2 --mem-gb 40 --pending-h 12` (open requests: `lab holds`) |
| cancel a pending hold | `lab release --node n --hold-id <id>` (without `--hold-id`: every pending hold of the node) |
| node health | `lab doctor` (on the node), `lab daemon --stop` (cron restarts it) |
| new node setup | on the node: `<checkout>/bin/lab bootstrap-local`, then `lab doctor`. It makes `~/.local/bin/lab` a symlink to the checkout's `bin/lab` (relative when the checkout is under the home, so it is valid on nodes that mount the home elsewhere), installs the cron entries and starts labd. A symlink there to `bin/lab` of a labkit checkout, or to nothing, is replaced; any other file or symlink is left alone and the command stops with exit code 1 before it changes the crontab |
