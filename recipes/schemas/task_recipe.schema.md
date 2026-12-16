# Task Recipe Schema

Recipes are YAML mappings. This minimal skeleton shows the major sections; it is not a complete runnable recipe.

```yaml
name: unit_hparam
task: hparam_tune
variant: sleep2vec
experiment: {id: unit-experiment, title: Unit experiment, objective: Exercise tuning, root: artifacts/experiments/unit, baseline: {type: none, rationale: First run.}}
step: {id: tune, phase: train, purpose: Select a configuration on the frozen validation metric.}
inputs:
  config: configs/example.yaml
  label_name: ahi
evaluation_policy:
  selection_metric: val_ahi_pearson
  selection_split: val
  external_test_locked: true
  test_after_fit: false
  final_test_unlocked: false
search:
  method: grid
  max_runs: 2
  configurations:
    - runtime.lr: 1.0e-6
    - runtime.lr: 3.0e-6
```

An ordinary tuning request uses a static plan: the agent authors either explicit
`search.configurations` (complete, unique points) or a `search.parameters` grid
after reviewing source config, prior evidence and fixed axes, within the default
search budget in
[`hparam_search_defaults`](../../agent_policies/consultation_policy.yaml) when
the user names no total budget. Templates are starting examples. Existing
authored or frozen searches must not be rewritten; a further round is a new plan.
See [search-space guidance](../../doc/agent_contracts/hparam_workflow.md#search-space).

[`recipes/examples/tiny_fixture_hparam.yaml`](../examples/tiny_fixture_hparam.yaml)
is a complete static command-generation fixture; it does not select the default
tuning strategy.

Use `ASK_USER` when a recipe author intentionally wants the agent to stop and ask the user before generating commands.

```yaml
decisions:
  label_name:
    value: ASK_USER
    source: unresolved
    question: "Should the task use ahi, stage5, age, sex, or a custom metadata label?"
```

High-impact fields must not be silently inferred from filenames, nearby configs, or previous runs.

## Closed authored boundary

Authored recipes are closed mappings. Unknown fields, task-inapplicable fields, non-mapping sections, and authored top-level names beginning with `_` fail before config loading or experiment-workspace creation. Internal `_recipe_path`, `_base_recipe`, and `_local_recipe` values are added only by the trusted loader and may appear in frozen plan artifacts; they are not valid authored YAML fields.

For `hparam_tune`, the referenced base file is checked as a `finetune` recipe, the tuning file is checked as a hparam overlay, and the merged recipe is then checked semantically. An unknown base field cannot be hidden by replacing its section in the local overlay. Failure evidence identifies `base`, `local`, `effective`, or `user` as the source layer.

Every task accepts `name`, `task`, `variant`, `experiment`, `step`, and `decisions`. Its only additional top-level fields are:

| task | additional top-level fields |
| --- | --- |
| `preset_prepare` | `execution`, `inputs`, `preset` |
| `build_codebook`, `train_predictor` | `execution`, `inputs`, `runtime` |
| `finetune`, `infer` | `artifacts`, `evaluation_policy`, `execution`, `inputs`, `runtime` |
| `hparam_tune` | `artifacts`, `base_recipe`, `evaluation_policy`, `execution`, `inputs`, `runtime`, `search` |
| `sleep2stat` | `artifacts`, `evaluation_policy`, `execution`, `inputs`, `runtime` |

The closed section fields are:

- `experiment`: `id`, `title`, `objective`, `root`, `baseline`. `baseline` remains an opaque description rather than a deeply enumerated schema.
- Recipe `step`: `id`, `phase`, `purpose`.
- `inputs`:
  - `build_codebook` requires `config`, a non-null `pretrained_backbone_path`, and exactly one of `pretrain_preset_path`, `pretrain_data_index` or `features_dir`. The last points to a completed feature directory containing `manifest.json`.
    With the original preset or index, optional `reuse_parts_from` points to a previous features directory containing `progress.json`. It cannot accompany `features_dir`.
  - `train_predictor` requires `config`, a non-null `pretrained_backbone_path` and exactly one of `pretrain_preset_path` or `pretrain_data_index`. Supply `codebook_path` for `loss.name: codebook` and omit it for `smooth_l1`.
    The predictor YAML requires explicit `model.generation.mode` (`nar` or `ar`). Only `ar` uses and requires `model.generation.num_samples` (positive integer) and it requires the codebook loss.
  - `preset_prepare`: `config`, `dataset_name`, `index`.
  - `finetune`: `ckpt_path`, `config`, `data_backend`, `label_name`, `pretrained_backbone_path`, `init_checkpoint_path`.
  - `infer`: `ckpt_path`, `config`, `data_backend`, `eval_split`, `inference_preset_path`, `label_name`, `override_dataset_names`, `pretrained_backbone_path`.
  - `hparam_tune`: `ckpt_path`, `config`, `data_backend`, `final_eval_config_path`, `inference_preset_path`, `label_name`, `override_dataset_names`, `pretrained_backbone_path`, `init_checkpoint_path`. For hparam recipes, `ckpt_path` selects the final-evaluation checkpoint and is not passed to tuning runs. Optional `init_checkpoint_path` initializes full weights for `sleep2vec2` only; see the [initialization contract](../../doc/agent_contracts/hparam_workflow.md#full-model-weights-only-initialization).
  - `sleep2stat`: `config`, `split`.
- `runtime`:
  - `build_codebook` requires `output_dir` (fresh) and `seed` (integer). Optional fields are `device`, `devices` (positive integer count, default 1), `batch_size` and `num_workers`. A fit from `features_dir` requires a device count of 1.
  - `train_predictor` requires `output_dir` (fresh), `seed` (integer), `epochs`, `lr` and `batch_size`. Optional fields are `encoder_batch_size` (positive integer multiple of `batch_size` for frozen training encodes), `warmup_steps`, `weight_decay`, `num_workers`, `precision` (`32-true` or `bf16-mixed`), `wandb_project` and `wandb_mode` (`online`, `offline` or `disabled`). Each run uses one GPU.
  - `finetune`: `accumulate_grad_batches`, `batch_size`, `check_val_every_n_epoch`, `ckpt_every_n_epochs`, `device`, `devices`, `epochs`, `gradient_clip_val`, `lr`, `lr_scheduler`, `lr_decay_floor`, `lr_decay_shape`, `lr_decay_ratio`, `lr_plateau_factor`, `lr_plateau_patience`, `num_workers`, `patience`, `precision`, `warmup_steps`, `wandb_mode`, `weight_decay`.
  - `infer`: `accelerator`, `avg_ckpt_dir`, `avg_ckpts`, `batch_size`, `device`, `devices`, `lr`, `num_workers`, `precision`, `results_root`, `seed`, `wandb_mode`, `weight_decay`. Sleep2world also accepts the optional boolean `offline_head`.
  - `hparam_tune`: the union of finetune and inference runtime fields, excluding the standalone sleep2world inference option `offline_head`.
  - `sleep2stat`: `batch_size`, `device`, `dry_run`, `limit_records`, `num_workers`, `plot_adjust_covariates`, `plot_cohort_after_run`, `plot_group_column`, `plot_stage_source`, `summarize_after_run`.
- `infer` checkpoint averaging rejects AHI; `avg_ckpts` is a positive integer and `ckpt_path=best/last` requires `avg_ckpt_dir`, whose explicit directory is resolved from the runtime workdir.
- Checkpoint, pretrained-backbone, index, manifest, preset, and sidecar inputs are files. Kaldi finetune/inference additionally requires `kaldi_data_root` as a directory and rejects effective NPZ preset paths. NPZ runtime presets suppress label-sidecar reopening except for multilabel `disease_columns_index`, which names per-disease outputs; `preset_prepare` requires survival or multilabel sidecars to build them. Runtime-semantic input paths reject leading `~`; use an absolute or workdir-relative path.
- `artifacts`:
  - `finetune`: `results_csv_path`, `version_name`.
  - `hparam_tune`: `results_csv_path`.
  - `sleep2stat`: `run_dir`.
  - `build_codebook`, `train_predictor`, `infer` and `preset_prepare` have no `artifacts` section.
- `evaluation_policy`:
  - `finetune`: `external_test_locked`, `selection_metric`, `selection_mode`, `selection_split`, `test_after_fit`.
  - `infer`: `external_test_locked`, `final_test_unlocked`.
  - `hparam_tune`: `external_test_locked`, `final_eval_split`, `final_test_unlocked`, `require_manual_unlock_for_final_test`, `selection_metric`, `selection_mode`, `selection_split`, `test_after_fit`.
  - `sleep2stat`: `external_test_locked`.
  - For `finetune` and `hparam_tune`, omitted `test_after_fit` is materialized as `true` with source `policy_default` before consultation and frozen in the resolved recipe. Generated commands always render `--test-after-fit` or `--no-test-after-fit`; set `test_after_fit: false` explicitly to opt out.
  - `selection_split` is required and must be `val`: the test split is never a selection split, and recipe validation rejects `selection_split: test`.
  - Concrete `external_test_locked` values must be YAML booleans; strings and numbers are not coerced.
- Non-hparam `execution`: every non-hparam task accepts an absolute `workdir` used for cwd/PYTHONPATH. Agent tools run on the host that owns the files, so recipes have no execution target, host, or remote path context; `target`, `host`, `path_context`, and `path_validation` are rejected as unknown fields. Relative runtime-semantic paths are validated from that workdir, or `REPO_ROOT` when it is omitted; local relative `inputs.config` remains a planning-source locator under `REPO_ROOT`. `build_codebook`, `train_predictor`, `preset_prepare` and `infer` additionally accept `python` and `runtime_commit`; declaring either creates an all-or-none local runtime identity with `workdir`, where `python` is one executable name or path without whitespace, arguments, or `~` shorthand and `runtime_commit` is a full 40-character planned/baseline Git commit ID. Authored hexadecimal is case-insensitive and freezes lowercase. Only absolute Python paths are independent of launcher PATH. Other non-hparam tasks reject these two inert identity fields.
- New `preset_prepare` plans without authored Python/commit identity default to the current manager interpreter, baseline Git HEAD, and `REPO_ROOT` only at the exact manager checkout. Other workdirs require a complete explicit local identity. Missing manager Git identity fails before workspace creation. Partial identities fail instead of receiving defaults. Historical registered plans without identity keep their original commands without rebinding.
- Preset `execution.scheduler` accepts only `{type: direct}` and is materialized for new effective recipes. These plans use execution-host local `preset-launch` / `run-stop` and freeze script-owned terminal status; launch defaults to dry-run and requires `--execute` to start. No Slurm resource fields or alternate scheduler type is accepted. Historical plans without this declaration retain their original scripts and cannot be launched through the new entrypoint; see [managed preset preparation](../../doc/agent_contracts/task_recipe.md#managed-preset-preparation).
- Hparam `execution`: `conda_env`, `env`, `gpu_pool`, `gpus_per_run`, `max_concurrent`, `python`, `runtime_commit`, `scheduler`, `wandb_group`, `wandb_project`, `workdir`. `python` is one target executable name or path without whitespace, arguments, or `~` shorthand and `runtime_commit` is a full 40-character planned/baseline Git commit ID; authored hexadecimal is case-insensitive and freezes lowercase. Conda wrapping belongs in `conda_env`. They may be omitted only at `REPO_ROOT` without `conda_env`; planning then freezes the current manager interpreter and baseline manager repository HEAD. Separate workdirs and conda-wrapped targets require both fields explicitly. `env` has dynamic environment-variable names but may not duplicate `PYTHONPATH` or the explicit W&B fields. Local relative `final_eval_config_path` remains a planning-source locator under `REPO_ROOT` before it is frozen.
- Managed execution uses one existing checkout by default. `runtime-sync --workdir PATH` inspects `origin/main`; `--execute` fast-forwards that clean checkout in place and never clones or resets. Sync and launch share only a short critical-section lock. Managed direct launch orders embedded verification, HEAD capture, and child `Popen` inside that lock; a Slurm job takes no lock and writes `git rev-parse HEAD` to `run_dir/runtime_commit` when its allocation starts. The lock does not cover the child lifetime, so a process whose spawn boundary observed A may continue while the checkout advances to B and a later process observes B. The observed SHA does not guarantee stable checkout bytes for the whole job. Registered plan and execution-snapshot bytes stay immutable. Canonical rows first-fill immutable `planned_runtime_commit` and actual `runtime_commit`; a difference is warning provenance, not a scientific variable or launch blocker. `runtime-sync` always rejects tracked or importable-code dirt. Managed direct hparam launches retain stable Python/route/module-origin, live-argv, clean-code, and artifact-hash gates. Slurm runs the managed-scheduler gates before submission, and the job rechecks only its frozen config and launch-script hashes in the allocation. Direct preset launch retains its Python, clean-code, lifecycle-module, and frozen script/config/input-hash checks; it does not claim workload module-origin or live-argv gates. Explicit fixed-commit staging is supported only when separately requested.
- Hparam `execution.scheduler` is optional in authored recipes and is materialized as `{type: direct}` in resolved plans. `type: slurm` requires `partition`, positive `cpus_per_task`, Slurm `memory` such as `64G`, and `walltime` in `HH:MM:SS` or `D-HH:MM:SS` form; `nice` and `nodelist` are optional plain `sbatch` directives. Slurm submits one frozen single-node leaf job per run, named `{experiment_id}/{step_id}/{run_id}`. `gpus_per_run` must be a positive YAML integer when authored, defaults to one, derives logical `runtime.devices` as `[0, ..., N-1]`, and launches exactly N `srun` tasks against N allocated GPUs without explicit task-level GPU binding. `cpus_per_task` applies to every task, so a run requests `N * cpus_per_task` CPUs; `memory` is the whole-node allocation limit. Slurm `sex_age_baseline` recipes support multi-GPU DDP. Slurm recipes also reject `gpu_pool`, `max_concurrent`, `conda_env`, hparam-overlay `runtime.devices`, distributed-launcher variables (`SLURM_*`, `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_*`), `CUDA_VISIBLE_DEVICES` entries in `execution.env`, unknown scheduler keys, and arbitrary sbatch arguments. Slurm client commands run on the host where agent tools run.
- `preset`: `allow_missing_channels`, `batch_size`, `channels`, `dry_run`, `include_no_metadata`, `include_overlap_eval_splits`, `manifest_output`, `mask_rate`, `meta_data_names`, `min_channels`, `n_tokens`, `num_workers`, `output_template`, `shuffle`, `split`, `stride_tokens`, `write_sidecar_manifest`.
- `preset_prepare` outputs are single-use. `preset.output_template` is required, and plan publication fails when any preset pickle, sidecar manifest, or `manifest_output` file the generated command would write already exists; choose a fresh `output_template` instead. Generated commands never pass `--overwrite`.
- `search`: `method`, `max_runs`, `parameters`, `configurations`. An explicit search uses `method: grid`, a positive `max_runs`, and either `parameters` (a per-key candidate mapping expanded by Cartesian product) or `configurations` (a list of complete joint points expanded verbatim); the two are mutually exclusive. Selection means only the best observed candidate within the frozen search domain, metric, split, and budget. Explicit parameter names are `runtime.lr`, `runtime.weight_decay`, `runtime.batch_size`, `runtime.epochs`, `runtime.num_workers`, `runtime.precision`, `runtime.gradient_clip_val`, `runtime.accumulate_grad_batches`, `runtime.warmup_steps`, `runtime.lr_scheduler`, `runtime.lr_decay_floor`, `runtime.lr_decay_shape`, `runtime.lr_decay_ratio`, `runtime.lr_plateau_factor`, `runtime.lr_plateau_patience`, `runtime.patience`, `runtime.check_val_every_n_epoch`, `runtime.ckpt_every_n_epochs`, or `yaml:/json/pointer/path`; configuration-point keys follow the same rules. A `yaml:/...` value may be a complete mapping or list block; YAML overrides replace the whole addressed block and still pass the canonical variant config loader.
- `decisions`: names must be applicable to the current task in `agent_policies/consultation_policy.yaml` or an owner-local optional decision. A mapping entry accepts only `meaning`, `question`, `rationale`, `source`, and `value`; scalar shorthand remains valid.

Removed names such as `runtime.data_backend`, `inputs.preset_path`, `preset.regenerate`, `preset.overwrite`, `artifacts.overwrite`, `search.max_trials`, `search.profile`, `execution.gpus_per_trial`, and the `adaptive` block are rejected rather than translated. Use `inputs.data_backend`, `inputs.inference_preset_path`, `search.max_runs` and `execution.gpus_per_run` for the other replacements; a further tuning round is a new plan.

The supported task values are `build_codebook`, `train_predictor`, `preset_prepare`, `finetune`, `infer`, `hparam_tune`, and `sleep2stat`. Model tasks use `sleep2vec`, `sleep2vec2`, `sleep2expert`, `sleep2world`, or `sex_age_baseline` as applicable; `sleep2stat` omits `variant` or sets it to `null`. Only sleep2world supports `build_codebook` and [`train_predictor`](../../doc/agent_contracts/task_recipe.md#sleep2world-predictor-training). Both use its frozen pretraining EMA encoder. Sleep2world supports `finetune`, `infer`, and `hparam_tune` on whole nights, using `data.input_channels` for required sensors and the pretraining EMA teacher for optional backbone initialization.

Hparam `workdir`, GPU allocation, W&B settings, and optional environment/conda wrapping are consumed by the managed launcher on the host where agent tools run.

`pretrain` and `adapt` are not runnable task-recipe values because agent tools do not render those commands. Use the corresponding skill and direct variant runtime CLI instead.

Sleep2stat recipes use the existing `sleep2stat` CLI and do not use a model variant:

- `task`: must be `sleep2stat`.
- `variant`: must be omitted or `null`; `sleep2stat` is not a supported variant value.
- `inputs.config`: required sleep2stat YAML.
- `inputs.split`: optional CLI split override; when absent, `data.split` from the config is used.
- `runtime.device`, `runtime.num_workers`, `runtime.batch_size`, `runtime.limit_records`, and `runtime.dry_run`: optional `sleep2stat run` CLI knobs.
- `runtime.summarize_after_run`, `runtime.plot_cohort_after_run`, `runtime.plot_group_column`, and `runtime.plot_stage_source`: optional post-run command rendering controls; summarize and plot commands are skipped for `runtime.dry_run=true`; `plot_stage_source`, when present, is passed through to the CLI, so use a concrete analyzer name for a successful plot.
- `artifacts.run_dir`: optional, but if present it must exactly match config `run.output_dir`.
- `evaluation_policy.external_test_locked`: must be explicitly `true` when the effective split includes `test`.
- `decisions.sleep2stat_split_policy` and `decisions.sleep2stat_metric_use_policy`: explicit high-impact decisions.

The referenced sleep2stat YAML must pass `sleep2stat.config.load_config()` directly. Agent tools do not infer or translate sleep2stat config fields; required data fields, AHI postprocess fields, SpO2 desaturation fields, and YASA bandpower output modes belong in the YAML.
