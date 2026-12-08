# Hparam Workflow Contract

This contract owns the `hparam_tune` protocol: search space, registration
preflight, launch and queue, execution snapshot, selection, and further rounds.
Authored and effective recipe inputs, consultation, and
task routing belong to [task_recipe.md](task_recipe.md); accepted fields belong
to the [task recipe schema](../../recipes/schemas/task_recipe.schema.md).
Workspace publication and finalization belong to
[experiment_workspace.md](experiment_workspace.md); canonical lifecycle and
scheduler evidence belong to [run_manifest.md](run_manifest.md).

## Contents

- [Search space](#search-space), [registration preflight](#registration-preflight), and [launch/queue](#launch-and-queue)
- [Execution snapshot and launch revalidation](#execution-snapshot-and-launch-revalidation)
- [Selection and selected-candidate consumers](#selection-and-selected-candidate-consumers)

## Ordinary hparam workflow

Search-space generation does not choose or revoke scientific test policy; read
[test-access policy](external_test_locking.md#selection-and-test-access-policy)
before selecting a search. The selection split, metric, and mode must come from
explicit user authorization, not an agent inference relabeled as `explicit_recipe`.

### Search space

- Search keys are explicit `runtime.<name>` fields or
  `yaml:/json/pointer/path` config overrides. Removed bare or `param.*` forms
  are rejected rather than translated. JSON Pointer escapes use only `~0` and
  `~1`. List indices use canonical non-negative integers (`0`, `1`, ...), with
  no leading zero, sign or whitespace aliases; numeric dictionary keys remain
  literal strings.
- An explicit search requires positive `search.max_runs` and uses `method: grid`.
  It declares exactly one of these mutually exclusive shapes:
  - `search.parameters`: a per-key candidate mapping expanded by Cartesian
    product, with axes in lexicographic full-key order and each candidate
    value list in its authored order;
  - `search.configurations`: complete joint configuration points expanded
    in their authored list order, one run per point. Mapping key order does
    not affect a point's run name or parameter summary.
- Both shapes use the same key rules and apply `[:max_runs]` prefix truncation
  after expansion. Reordering
  parameter mapping keys does not change run ids or the selected grid prefix. A
  concrete `hparam_search_space` decision replaces the authored search shape,
  including any configurations.
- For `sleep2vec`, `sleep2vec2`, `sleep2expert`, `sleep2world`, and `sex_age_baseline`,
  managed finetune runtime fields and explicit search keys include
  `lr_scheduler`, `lr_decay_floor`, `lr_decay_shape`, `lr_decay_ratio`,
  `lr_plateau_factor`, and `lr_plateau_patience` under `runtime`. They retain the training CLI meanings:
  `decay|wsd|plateau`, a per-group relative floor, `cosine|linear`, a WSD-only
  final decay fraction, and Plateau-only factor/patience. Use complete joint
  configurations with `null` resets for inapplicable fields when switching
  scheduler families. Candidate validation checks each effective combination
  before publishing a runnable plan; WSD's exact phase lengths additionally
  require the training runtime's optimizer-update count.
- A `yaml:/...` value may be a scalar or a complete mapping or list block. An
  override replaces the whole addressed value, so replacing `finetune.tuning`
  removes source `groups` overrides absent from the selected block. Every
  generated config still passes the canonical variant loader; a block value does
  not authorize arbitrary new fields inside it or bypass config semantics.

Planning validates the concrete points through canonical config and runtime
preflight before publication or launch. Coupled axes may have valid paired
points and invalid cross-pairs, so author a `parameters` grid only when its whole
Cartesian product is valid; otherwise use explicit `configurations`.

An ordinary tuning request uses a static `hparam_tune` plan. Existing authored
or frozen searches must not be rewritten. The agent authors either explicit
`search.configurations` (complete, unique points) or a `search.parameters` grid
after reviewing the effective source config, available prior results, useful
fixed/search axes and whether the incumbent sits at the edge of the searched
values; no compiler chooses the points. A
source value is not by itself a reason to freeze a technical axis, and a
concurrency cap does not fix epochs. See the
[result-to-proposal reasoning](../../skills/hyperparameter_tuning/SKILL.md#result-to-proposal-reasoning).

If the user did not specify a total budget, use the default search budget in
[`hparam_search_defaults`](../../agent_policies/consultation_policy.yaml) across
all rounds. It is an agent authoring default, not a parser fallback: write each
plan's explicit `search.max_runs` before consultation. Prefer explicit
`search.configurations` to spend each round on informative comparisons.
Templates are starting examples whose points must be adjusted to the actual
experiment.

A further round is a new ordinary plan with a fresh `--output-dir`; the frozen
plans of earlier rounds are never rewritten. Keep it in the same experiment and
step, so `hparam-select` ranks every round of the step together under one
selection policy. Author its own configurations or grid and keep the
cumulative run count within the total budget. Record the evidence for the round first with an `experiment-note` entry
that cites the prior results it relies on.

`inputs.ckpt_path` is final-evaluation-only, not a tuning backbone.

The tuning request alone does not authorize publication or launch. Publication
may carry the authorized scope through doctor and `plan`; launch follows the
plan/queue sequence once it is explicitly authorized. This does not authorize
test unlock, changed label/split/checkpoint/data, or expansion beyond the
authorized total budget. Report only the best observed candidate among the
searched configurations, metric, split and budget, never a global optimum.

### Full-model weights-only initialization

Optional `inputs.init_checkpoint_path` is supported for `sleep2vec2` finetune
and hparam recipes. Supply an absolute full finetune checkpoint path and publish
on its execution host, including for Slurm.
The plan freezes its SHA-256 in the resolved recipe and each run's input
snapshots; the leaf script verifies those bytes before training. Plan reads,
launch passes, `run-stop` and `hparam-select` do not read the file, so it may be
archived once no run of the plan will start again.
`inputs.ckpt_path` remains final-evaluation-only for hparam and is not passed
to training. Do not combine initialization with a pretrained-backbone input
or a direct runtime resume checkpoint. An explicit null pretrained-backbone
decision means no backbone-only initialization, not scratch training when this
full-model source is present.

`--init-checkpoint-path` loads the complete Lightning state dictionary strictly,
including backbone, trained head, LayerMix and buffers; missing/extra keys fail.
It requires the saved model configuration (including tokenizer semantics) and
task, LayerMix, loss, covariate and enabled LoRA configurations to match. Trainer epoch,
optimizer, scheduler and callbacks are not restored. The new trainability
policy and runtime schedule apply. Source checkpoint task metadata does not
prove arbitrary same-shaped label identity; the recipe author must retain the
authorized label. Structural model/head/LayerMix changes are unsupported; use an
explicit compatible search.
Doctor and registration do not construct the model or certify checkpoint
semantic compatibility; the runtime load performs that check.

### Registration preflight

New hparam plans are fully materialized in a
temporary directory on the final destination filesystem. Registration reads the
staged plan once, checking the recorded `recipe.resolved.yaml` digest and that
`plan.json` carries the same recipe; each final candidate config is then checked
with the recipe variant's canonical
`load_finetune_config` and `validate_model_config` in the planner's current Python
and code environment. This applies equally to explicit configurations and
parameter grids after all YAML overrides. Consultation checks captured input bytes; registration independently
checks the exact frozen candidate bytes. Launch does not reload candidate
configs; it relies on their frozen hashes, which are checked where the bytes are
used (see [launch verification](#execution-snapshot-and-launch-revalidation)).
Identical config bytes share one canonical load only within each validation
boundary, never across calls or rounds. These checks do not reread full sidecar
tables for each candidate. Runtime overrides remain CLI arguments, not YAML
model-config fields, and their per-combination checks are not deduplicated.

Registration commits only a staged plan that carries its execution-snapshot
binding from this preflight. It does not reread, recompile or re-probe the
plan; publication compares the staged tree hash before it moves the plan into
place. The common publication/registration boundary is
owned by [the workspace contract](experiment_workspace.md#publication-and-registration).

The tool also validates managed output topology on the frozen execution host
and inspects the target Python, repository commit, module origin, supported CLI
options, and every final argv. Only a complete pass permits atomic publication,
step registration, canonical run-row merge, and the `plan_created`
event.

`agent_tools plan --validate-only` exposes that exact staged path for an
ordinary `hparam_tune` recipe, then discards the staging directory. PASS, FAIL,
and `NEEDS_USER_INPUT` do not create a plan, workspace, question/event file,
step, or canonical run row. Other tasks are rejected because this first
validate-only contract is hparam-specific.

Every new hparam `plan.md` includes a human-readable registration-preflight
card. Target Python, runtime commit, module origin, and the argv digest come
from the frozen execution snapshot. The card separately reports target CLI
argv checks and planner-local final-config checks, including total runs and
unique config bytes. Target CLI preflight proves argument parsing, not config
execution on that target. Neither check proves model construction, checkpoint
compatibility, forward/backward, GPU execution, or complete candidate-specific
dataset validation; those operations are not performed.
The card shows the validated preflight host and the actual
Python executable/version reported by that target. Variant, runtime module,
actual config loader, architecture, and channels come from each final generated
config and are grouped with their run IDs. The card is a projection for audit;
it names the frozen scheduler and, for Slurm, the single-node task/GPU/rank
topology plus per-task resources. The topology is
derived from the same normalized scheduler request used by the launcher. The
frozen generated config bytes and hashes remain semantic authority. This
deterministic preflight does not inspect free bytes, estimate checkpoint storage,
or query the Slurm cluster.

Rendering this audit projection does not rescan data indexes or label sidecars;
consultation and final-evaluation validation remain separate gates.

### Launch and queue

The optional `execution` block configures the managed launcher.

- `execution.python` names one target Python executable without whitespace,
  arguments, or `~` shorthand. `execution.runtime_commit` names a full
  40-character planned/baseline Git commit ID; launch records the actual commit
  separately. Authored hexadecimal is case-insensitive and freezes lowercase.
- Conda wrapping belongs in `execution.conda_env`, not `execution.python`.
- Omitted `execution.scheduler` resolves to `{type: direct}`. Direct runs use
  the existing `gpu_pool` / `gpus_per_run` / `max_concurrent` process model.
- `execution.scheduler.type: slurm` runs Slurm client commands on the host where
  agent tools run and submits every frozen run as its own single-node allocation. It
  requires `partition`, `cpus_per_task`, `memory`, and `walltime`; optional scheduler
  fields are `nice` and `nodelist`, frozen as plain `sbatch` directives.
  `gpus_per_run` is a positive YAML integer,
  defaults to one, and becomes the allocation GPU count plus logical
  `runtime.devices=[0, ..., N-1]`. The frozen `job.sbatch` starts one foreground
  `srun` step containing exactly N tasks, one per GPU. `cpus_per_task` applies
  to each task, so the total CPU request is `N * cpus_per_task`; `memory` is
  the allocation's whole-node memory limit. `sex_age_baseline` uses the same
  allocation-local device contract for DDP training and inference.
  Registration preflight reports both each job's resources and the aggregate
  request across all actually planned allocations if active together. This
  deterministic plan report uses the frozen run count and does not query live
  node capacity. It does not change scheduler resources, and
  Slurm launch still submits every frozen leaf job for scheduler queuing.
  Slurm recipes reject `gpu_pool`, `max_concurrent`, `conda_env`, locally
  authored `runtime.devices`, unknown scheduler fields, and arbitrary sbatch
  arguments. They also reject `SLURM_*`, `RANK`, `LOCAL_RANK`, `WORLD_SIZE`,
  `MASTER_*`, and `CUDA_VISIBLE_DEVICES` entries in `execution.env` because
  allocation identity, distributed rank identity, and GPU isolation belong to
  the scheduler. The job script removes ambient generic distributed
  rank and rendezvous variables before starting `srun`, so Slurm task identity
  remains canonical.
- Only the canonical manager runtime—`REPO_ROOT` without a conda wrapper—may
  omit Python and commit identity. Planning then freezes the current manager
  interpreter and baseline repository HEAD. Separate workdirs and conda-wrapped
  targets must author both values explicitly.
- With direct scheduling, `hparam-run-queue --execute` starts one detached
  queue runner that keeps filling the plan's capacity (see
  [queue runner](#direct-queue-runner)). With Slurm, `hparam-run-queue --execute`
  makes one [submission pass](run_manifest.md#submission-and-adoption) over every
  launchable leaf job and returns without polling; host-global GPU capacity does
  not apply to scheduler allocations.
- Generated leaf scripts use only `execution.workdir` on `PYTHONPATH`;
  `execution.env.PYTHONPATH` is rejected rather than merged.

Preview with the `hparam-run-queue` dry run before execute and inspect frozen
identity, scheduler/resources, GPU assignment, W&B project/group, log and lifecycle
identity paths, and test policy. Dry-run is the default; `--execute` is the
launch action. The dry run prints each run's lifecycle status, prospective GPU
group and launch command to stdout; a direct command embeds the multi-line
launcher program, so the preview names the run script it starts instead. It
assigns a group to every launchable run, while `--execute` starts only as many
as capacity allows. No preview file is written: `run_manifest.tsv` stays the
only run record, and `launch_hparam_runs` returns the preview as the
`LaunchResult.launch_rows` of a dry run. It does not grant scientific or test-access decisions.
Python callers may pass `managed_scheduler.SchedulerHooks` to
`hparam_runtime.launch_hparam_runs` to replace only the execution snapshot
(the frozen file for a direct plan, the live probe at Slurm submission),
launch-command, and process-start effects; the CLI has no such option,
and manifest merges, events, and frozen-run validation are
unchanged.

Before calculating direct capacity, execute-mode launch refreshes observable
active blockers from other plans sharing the relevant GPU
pool, then commits their status transitions. The full queue fails if a
current-plan run or relevant cross-plan capacity blocker is `missing_pid`.
A queue with no eligible slot does not probe the execution snapshot.
Each queue round is one launch pass: it observes the plan's runs under the run
lock, commits their transitions, then fills capacity; the queue has no separate
monitor step. To observe without launching, run `experiment-monitor` on the
workspace; see [workspace command side effects](experiment_workspace.md#lifecycle-entrypoints).

#### Direct queue runner

For a direct plan, `hparam-run-queue --execute` validates the plan, fails at
once if another runner holds the plan's `queue_runner.lock`, and otherwise
starts `hparam-run-queue --execute --foreground` in a new session with stdin
from `/dev/null` and stdout/stderr appended to the plan's `queue_runner.log`.
It prints the runner PID and log path and returns, so the queue survives the
caller's terminal or SSH session. The runner holds a non-blocking exclusive
`flock` on `queue_runner.lock` for its whole loop, records its PID there for
display only, and releases the lock when it exits. That lock is taken outside,
and is distinct from, the workspace run lock. Queue errors end the runner and
land in the log; rerun `--execute` after inspecting it. `--foreground` runs the
same loop in the calling process under the same lock. A Slurm plan's
`--execute` submits every launchable run once and returns; it takes no runner
lock. `experiment-monitor` reports runner liveness from a
non-blocking shared-lock probe of `queue_runner.lock`, with the recorded PID
and log path, and never starts a runner; `experiment-status` reports
`ready_to_launch` only for a plan with launchable runs and no live runner.

`run-stop --run-id <id>` with a non-empty reason can cancel a canonical `planned` or
`pending` run before any execution identity is bound. It rereads the canonical
row under the same lock as launch, records `stopped`, the reason, and stop time,
then records the `run_stopped` event. This applies to
direct plans without process or scheduler probes. A Slurm plan first looks
the run's job name up in `squeue`, so a job submitted outside the canonical row
is still cancelled; see [stopping and lost runs](run_manifest.md#stopping-and-lost-runs).
Dry-run preview identity does not count; Slurm's plan-owned log path also does
not prove submission. Any partial or complete launch
identity, launch time, or existing stop request keeps the authenticated runtime
stop path mandatory. Already terminal runs still reject another stop request.
Post-commit publication failures propagate without rolling back the canonical
stop; `run-stop` does not resume publication for terminal runs.
Canceled runs retain their frozen artifacts and cannot be launched later.

### Execution snapshot and launch revalidation

Registration preflight records verified Python/version, host, repository and
commit, module origin, explicit-environment digest, normalized supported-option
digest, and exact validated argv digest in `execution_snapshot.json` before a
new hparam plan is published. The verified target records its current commit;
a difference from the planned/baseline commit is warning provenance, not a
publication blocker. The runtime identity check rejects tracked worktree changes,
including changes to importable tracked code hidden by Git index flags. It skips
enumeration of untracked and ignored paths at registration and launch.
The runtime module must resolve inside that repository, and every frozen argv
must pass its actual `argparse` implementation; rendered CLI text is not evidence.
The snapshot stores the explicit execution environment, normalized supported
options and digests, and every validated argv vector.

Each launch pass reads the registered plan under the workspace run lock: the
resolved-recipe digest, `plan.json`'s recipe against `recipe.resolved.yaml`
(the launch command is rebuilt from its `execution` block), the step that
registers the plan directory, and a canonical row for every plan run. The
scheduler then checks each run it starts against its canonical frozen row. A
direct launch does not re-probe the target from the manager: each run's launch
command carries the frozen `execution_snapshot.json`, and before the managed
child is spawned, one short lock covers the embedded launch verification
of Python/version, repository root, hostname, module origin, tracked worktree
changes, and frozen launch-script/config hashes,
then the frozen argv against the live parser, followed by HEAD capture and
`Popen`. A failure there commits `launch_failed` with the verifier's message in
`scheduler_reason` and is not retried. The lock is released after spawn;
this is a point-in-time launch observation, not a promise that checkout code
bytes remain unchanged throughout the job. Commit and derived CLI-option
inventory may advance with a rolling checkout; launch records the actual commit.
The registered plan and `execution_snapshot.json` bytes are never rewritten to
match a later checkout. Every launch pass, dry run included, first checks that
`execution_snapshot.json` still has the SHA-256 recorded in
`plan.json["execution_snapshot"]` and fails before any launch when it differs,
because every launch-time check compares the live target against that file.
The leaf launch script checks its frozen input
snapshots, such as an init checkpoint, before training.
Direct execution needs a capacity-eligible candidate and no missing-PID blocker;
Slurm needs launchable rows. Output topology is rechecked for the runs about to
start or be submitted. Apart from that snapshot digest, dry-run and monitor do
not probe, create or compare the execution snapshot and do not hash frozen
files, so a dry run does not report byte drift. External datasets, drivers, and environment outside explicit
`execution.env` remain operational dependencies rather than snapshot contents.
A Slurm job takes no lock: it writes
`git rev-parse HEAD` to `run_dir/runtime_commit` and checks its frozen config
and launch-script hashes before `srun`.
Target and leaf `PYTHONPATH` contain only `execution.workdir`; another manager
checkout cannot satisfy missing imports.

For Slurm execute, the submission pass re-hashes each launchable run's
`job.sbatch` and runs the live snapshot probe once from the submitting host.
The probe compares the frozen snapshot except the rolling commit, CLI-option
inventory and the probing host name, since a submission may come from another
login node than the plan's. The shared lifecycle owner defines the
[frozen job script](run_manifest.md#frozen-job-script),
[submission and adoption](run_manifest.md#submission-and-adoption),
the [monitor state table](run_manifest.md#monitor-state-table),
and [stopping and lost runs](run_manifest.md#stopping-and-lost-runs).

A direct plan launches only with the `execution_snapshot.json` its
registration froze; a plan without one fails at its first launch and must be
recreated. At a Slurm submission a missing snapshot can be established only
while every run is `planned` or `pending` with no committed execution target.
Plans lacking frozen Python/commit identity also require recreation. Removed
`trial_*` plans lack the resolved-recipe digest and the runs list, so the plan
reader rejects them.

### Selection and selected-candidate consumers

Run `hparam-select` only after every managed run is terminal; manifest,
checkpoint inventory, and physical hash evidence come only from successful
canonical runs. Compatible plans
in one step must agree on selection metric, mode, and split. Selection replaces
current-plan keys in shared `reports/ranking.csv`, reranks the complete step,
and writes deterministic `reports/hparam_selection.md`.
Once canonical selection rows bind checkpoint hashes,
selector re-entry may only reproduce the same score and checkpoint evidence.
Deleting `ranking.csv` does not authorize replacement from changed runtime
evidence; the projection may be rebuilt only from unchanged canonical selection.
Validation-selected tuning resolves a fixed epoch checkpoint rather than a
moving best/last alias. When no fixed checkpoint exists for the best epoch, for
example after early stopping before the first periodic save, a completed or
skipped-test run manifest binds the `best-epoch=` file it names; selection
freezes its SHA-256 like any other checkpoint.

Selection binds the winner checkpoint path/SHA-256 and the selection report's
path/hash in the canonical manifest. The report records metric/mode/split,
evaluated count, winner run/checkpoint/score, parameters, search overrides,
frozen config/script paths/hashes, and ranking path. Runtime evidence shape
remains owned by [the run manifest contract](run_manifest.md#runtime-artifact-evidence).
The test split is never a selection split; recipe validation rejects
`selection_split: test`.

The selected winner's frozen checkpoint path is the only selected-candidate
input to [final external-test evaluation](external_test_locking.md#final-external-test-boundary);
there is no other selected-candidate consumer.

Status validates the canonical ranking; finalization rehashes every ranked
checkpoint.
The detailed [status read-set](experiment_workspace.md#read-only-status)
and [final report acceptance](experiment_workspace.md#finalization) have one
workspace owner, including mixed/all-failed cases and historical completed-read
compatibility. Final test authorization belongs to
[external_test_locking.md](external_test_locking.md).
