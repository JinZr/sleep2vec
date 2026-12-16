# Reuse Guide

Use this guide to find the existing owner before adding a helper, wrapper, schema branch, or parallel artifact path. The named symbols are navigation anchors, not a frozen API inventory; verify them in current source.

## Default Rule

Change the narrowest owner that already handles the behavior. Reuse public facades at subsystem boundaries and edit responsibility-specific modules behind them. A new implementation is justified only when the existing owner cannot satisfy the requested contract without taking on an unrelated responsibility.

## Canonical Implementations

| Responsibility | Reuse | Do not duplicate in |
| --- | --- | --- |
| Load model and task YAML | `load_pretrain_config`, `load_finetune_config` in [`sleep2vec/config.py`](../../sleep2vec/config.py) | entrypoints or tests |
| Bind finetune/runtime state | `apply_finetune_config` and related binders in [`sleep2vec/common.py`](../../sleep2vec/common.py) | trainer modules |
| Decide which parameters a finetune run trains | the `finetune.tuning` block: `FinetuneTuningConfig` (`trains`, `lr_scale`) parsed in each variant's `config.py`, applied by `_apply_finetune_tuning_policy` in each variant's `sleep2vec_finetuning.py` | new freeze/insert flags, or a `requires_grad` branch in a model, entrypoint, or agent adapter |
| Persist run config and CLI state | `persist_run_config_and_args` in [`sleep2vec/common.py`](../../sleep2vec/common.py) | each entrypoint |
| Construct registered components | factories in [`sleep2vec/builders.py`](../../sleep2vec/builders.py) and [`sleep2vec/registry.py`](../../sleep2vec/registry.py) | name-based runtime branches |
| Build the pretrained feature path | `Sleep2vecPretrainModel` in [`sleep2vec/pretrain_model.py`](../../sleep2vec/pretrain_model.py) | downstream heads |
| Build downstream features and heads | `Sleep2vecDownstreamModel` and [`sleep2vec/downstreams/`](../../sleep2vec/downstreams/) | finetune/infer entrypoints |
| Temporal pooling | `build_temporal_aggregator` and `mean`, `attn`, `lstm` implementations in [`sleep2vec/downstreams/temporal_aggregation/`](../../sleep2vec/downstreams/temporal_aggregation/) | task-specific trainers |
| Validate preset samples | `filter_valid_sample_indices` in [`data/utils.py`](../../data/utils.py) | preprocessing scripts or samplers |
| Validate whole-night NPZ indexes and build embedding sample keys | `validate_whole_night_index` and `build_embedding_sample_key` in [`data/whole_night_index.py`](../../data/whole_night_index.py) | variant extractors |
| Select batch channels and collate | `DefaultDataset` in [`data/default_dataset.py`](../../data/default_dataset.py) | NPZ/Kaldi-specific collate functions |
| Pair-first and pair-eval scheduling | samplers in [`data/samplers.py`](../../data/samplers.py) | entrypoints or callbacks |
| Kaldi matrix access | `KaldiPSGDataset` and `KaldiReaderPool` in [`data/`](../../data/) | a second dataset stack |
| Ordinary metadata encoding | [`data/metadata.py`](../../data/metadata.py) | task heads |
| Survival sidecars | load, attach, and stack owners in [`data/survival.py`](../../data/survival.py) | preset, trainer, or inference-local parsers |
| Multilabel sidecars | load, attach, and stack owners in [`data/multilabel.py`](../../data/multilabel.py) | preset, trainer, or inference-local parsers |
| Pretrain/finetune loader assembly | `get_pretrain_dataloader`, `get_finetune_dataloaders` in [`sleep2vec/utils.py`](../../sleep2vec/utils.py) | CLI entrypoints |
| Checkpoint initialization and averaging | [`sleep2vec/checkpoints.py`](../../sleep2vec/checkpoints.py) | inference or variant scripts |
| Shared downstream metrics and event primitives | [`sleep2vec/metrics/core.py`](../../sleep2vec/metrics/core.py) | result writers or task-specific metrics |
| AHI event metrics and threshold protocol | [`sleep2vec/metrics/ahi.py`](../../sleep2vec/metrics/ahi.py) | finetune, inference, result writers, or plots |
| Arousal event metrics and threshold protocol | [`sleep2vec/metrics/arousal.py`](../../sleep2vec/metrics/arousal.py) | finetune, inference, result writers, or plots |
| Task-aware epoch reduction | `Sleep2vecFinetuning` in [`sleep2vec/sleep2vec_finetuning.py`](../../sleep2vec/sleep2vec_finetuning.py) | a separate inference evaluator |
| Result and inference artifact paths | [`sleep2vec/results.py`](../../sleep2vec/results.py) | task-specific CSV writers |
| Prediction row extraction | [`sleep2vec/sleep2vec_inference.py`](../../sleep2vec/sleep2vec_inference.py) | result serialization code |
| Split-mask truthiness | `normalize_mask_frame` in [`preprocess/split_index_by_dataset.py`](../../preprocess/split_index_by_dataset.py) | each preprocessing command |
| Preset generation | [`preprocess/save_dataset_presets.py`](../../preprocess/save_dataset_presets.py) | notebooks or runtime datasets |
| NPZ-to-Kaldi conversion | [`preprocess/convert_npz_to_kaldi.py`](../../preprocess/convert_npz_to_kaldi.py) | backend runtime code |
| Repository config policy | [`utils/check_configs.py`](../../utils/check_configs.py) | YAML loaders unless it is runtime semantics |
| Rolling checkout refresh | `runtime-sync` in [`agent_tools/runtime_sync.py`](../../agent_tools/runtime_sync.py), coordinated by [`agent_tools/runtime_lock.py`](../../agent_tools/runtime_lock.py) | clone-per-commit heartbeat logic, reset-based updaters, or launcher-local Git mutations |
| Authorized fixed-commit runtime preparation | [`utils/stage_git_runtime.py`](../../utils/stage_git_runtime.py), under the [runtime staging contract](../agent_contracts/experiment_workspace.md#fixed-commit-runtime-staging) | ad hoc clone/transfer chains or experiment lifecycle controllers |
| sleep2stat config | `load_config` in [`sleep2stat/config.py`](../../sleep2stat/config.py) | agent summaries or CLI-local validators |
| sleep2stat record discovery | `load_records` in [`sleep2stat/io/records.py`](../../sleep2stat/io/records.py) | analyzers |
| Stage-derived denominators | `StageSourceResolver` in [`sleep2stat/core/stage_sources.py`](../../sleep2stat/core/stage_sources.py) | individual analyzers/reducers |
| Model-derived AHI decoding | `decode_ahi_logits` in [`sleep2stat/analyzers/model_downstream.py`](../../sleep2stat/analyzers/model_downstream.py) | reducers or plotting |
| Analysis bundle output | `AnalysisBundleWriter` in [`sleep2stat/io/writers.py`](../../sleep2stat/io/writers.py) | analyzers or CLI branches |
| Analysis plotting | `plot_record`, `plot_cohort` in [`sleep2stat/plot.py`](../../sleep2stat/plot.py) | scripts that inspect analyzer internals |
| Static recipe structure | `recipe_structure_issues` in [`agent_tools/decision_rules.py`](../../agent_tools/decision_rules.py) for registered task/variant and section closure | planner- or status-local copies of recipe structure validation |
| Hparam selection and report | canonical selection fields in [`agent_tools/hparam_selection.py`](../../agent_tools/hparam_selection.py), with projection validation/rendering in [`agent_tools/experiment_tracking.py`](../../agent_tools/experiment_tracking.py) | event-, ranking-, status-, or finalizer-local selection logic |
| Frozen plan semantics | [`agent_tools/plan_contract.py`](../../agent_tools/plan_contract.py), `compile_plan_contract` adapter hooks, and hparam compilers in [`agent_tools/plan_hparam.py`](../../agent_tools/plan_hparam.py) for creator-host context, recipe-derived run matrices, configs, complete executable scripts, and final-evaluation requirements | writer/status copies, reader-host defaults, or validation derived from mutable manifests |
| Hparam candidate validation | planner-local canonical variant validation of final config bytes (`validate_hparam_run_configs`), managed output checks (`validate_hparam_output_paths`), and truthful config/argv provenance (`render_hparam_preflight_card`) in [`agent_tools/plan_hparam.py`](../../agent_tools/plan_hparam.py); output path checks in `experiment_io.validate_managed_output_paths` | proposal-specific model schemas, caller-local YAML summaries, or path checkers |
| Hparam plan registration | `preflight_hparam_plan` for staged bundle checks, the target probe, and the frozen execution snapshot, then `commit_hparam_plan` for run-manifest registration, both in [`agent_tools/run_artifacts.py`](../../agent_tools/run_artifacts.py) and called directly by `plans`; `HparamRegistrationPreflightError` marks a failure before any workspace write; target identity and argv evidence in `execution_snapshot.inspect_execution_target` | adapter registration hooks, argv parsers, or separate preflight state |
| Agent consultation and fillable decision projection | `evaluate_consultation_gates` and `user_decision_template` through [`agent_tools/decisions.py`](../../agent_tools/decisions.py) | command renderers, output writers, or duplicate task decision allowlists |
| Consultation issue vocabulary and status lattice | `DecisionIssue`, `DecisionReport`, `ResolvedDecision`, and `merge_status` in [`agent_tools/decision_models.py`](../../agent_tools/decision_models.py) | caller-local severity folding or parallel issue types |
| Recipe path, sidecar, runtime-resource, and execution-contract checks | `path_issues`, `validate_input_path`, `survival_sidecar_issue`, `multilabel_sidecar_issue`, `execution_contract_issues`, `managed_runtime_resource_issues`, and `managed_runtime_env_issues` in [`agent_tools/decision_paths.py`](../../agent_tools/decision_paths.py) | adapter hooks, planner-local path checks, or re-validation of values the canonical path already rejects |
| Hparam recipe and search-space gates | `hparam_recipe_contract_issues`, `hparam_search_issues`, and `hparam_tune_issues` in [`agent_tools/decision_hparam.py`](../../agent_tools/decision_hparam.py), evaluated before [`agent_tools/plan_hparam.py`](../../agent_tools/plan_hparam.py) materializes anything | materialization-time or adapter-local search validation |
| Decision-field to recipe/config path mapping | `RecipeField`, `ConfigField`, and `merged_write_targets` in [`agent_tools/schema_map.py`](../../agent_tools/schema_map.py); adapters contribute only `decision_recipe_targets` overrides | mirrored read/write tables in decisions, plans, or adapters |
| Consultation questions and report text | `questions_payload`, `questions_markdown`, and `report_text` in [`agent_tools/markdown.py`](../../agent_tools/markdown.py) | command-local renderers |
| Agent plan publication and doctor | `build_plan` and `preflight_plan` through [`agent_tools/plans.py`](../../agent_tools/plans.py); `doctor` is `preflight_plan` with `output_dir=None`, with the recipe-level config summary from `load_config_summary_for_recipe` in [`agent_tools/configs.py`](../../agent_tools/configs.py) and the plan-time index summary and plan Markdown in [`agent_tools/plan_context.py`](../../agent_tools/plan_context.py); `plan_tree_sha256` in [`agent_tools/run_artifacts.py`](../../agent_tools/run_artifacts.py) compares staged plans deterministically | skills or adapters, a separate doctor evaluation path, or re-validation passes inside one plan |
| Agent task extension | adapter protocol in [`agent_tools/adapters/base.py`](../../agent_tools/adapters/base.py) and registry in [`agent_tools/adapters/registry.py`](../../agent_tools/adapters/registry.py); the package re-exports neither | task-name branches in shared modules |
| Recipe loading and layer merge | `load_recipe_with_base` and `merge_recipe_layers` in [`agent_tools/recipes.py`](../../agent_tools/recipes.py) | individual commands or alternate base/local merge logic |
| Managed workspace identity and plan registration | canonical read/merge owners, the shared plan-registration lock, `managed_run_lock` (the run-manifest lock that launches and run scripts hold; registration/publication locks order first), and frozen-row recovery validation in [`agent_tools/experiment_workspace.py`](../../agent_tools/experiment_workspace.py), with semantic research-log validation and append publication in [`agent_tools/research_log.py`](../../agent_tools/research_log.py) | hparam, planning, or monitoring-local locks, lifecycle reducers, tables, manifest writers, or Markdown appenders |
| Managed I/O | [`agent_tools/experiment_io.py`](../../agent_tools/experiment_io.py): `atomic_replace`, `blocking_file_lock` + `lock_path_for` (per-file sidecar lock), `locked_append`, strict control-bundle reads, and output-path checks | each experiment command |
| Managed run key extraction | `experiment_workspace.managed_run_key` for optional identity; `validated_run_key` for rows already validated by the canonical reader or validator | caller-local identity tuples or repeated full-row validation |
| Managed direct process identity and stopping | [`agent_tools/run_evidence.py`](../../agent_tools/run_evidence.py), consumed by the hparam and preset launch/stop entrypoints | PID-only checks or caller-local signals |
| Managed log evidence | [`agent_tools/run_evidence.py`](../../agent_tools/run_evidence.py) owns bounded log tails and log-age reads, including Slurm health evidence | monitor-local log readers or cross-observation caches |
| Managed scheduler lifecycle | [`agent_tools/managed_scheduler.py`](../../agent_tools/managed_scheduler.py) with Slurm primitives in [`agent_tools/slurm.py`](../../agent_tools/slurm.py); one `squeue --me` snapshot serves a whole submission pass or monitor round; snapshot hooks distinguish missing from empty snapshots and request writes only for present snapshots | hparam-local capacity, scheduler commands, observation, adoption, snapshot, start, or stop implementations |
| GPU pool partitioning | `gpu_group_plan` in [`agent_tools/gpu_rules.py`](../../agent_tools/gpu_rules.py); live capacity and process placement stay in `managed_scheduler` | scheduler-, planner-, or adapter-local device arithmetic |
| Registered plan reads | `is_registered_blocked_plan` for exact nested blocked-plan envelopes and strict plan-owned artifacts in root-resident workspaces, `read_registered_plan` for a registered plan's binding to its step, workspace and canonical rows (no recompilation or frozen-byte rereads; frozen bytes are verified where they are used), and `read_hparam_plan` for the light hparam read that launch, stop and selection share (resolved-recipe digest, step registration and canonical rows, under the run lock that `hparam_plan_workspace` locates) in [`agent_tools/run_artifacts.py`](../../agent_tools/run_artifacts.py) | status- or launcher-specific parsing |
| Public hparam operations | [`agent_tools/hparam_runtime.py`](../../agent_tools/hparam_runtime.py) for launch, queue, and stop; [`agent_tools/hparam_selection.py`](../../agent_tools/hparam_selection.py) for selection; observation is `experiments.monitor_experiment` | direct private cross-module imports or a plan-local monitor |
| Checkpoint evidence validation | `validate_checkpoint_evidence_rows` in [`agent_tools/experiment_tracking.py`](../../agent_tools/experiment_tracking.py) for finalization and hparam selection | status-, selection-, or CLI-local checkpoint checks |
| Public experiment operations | [`agent_tools/experiments.py`](../../agent_tools/experiments.py) facade, including canonical-only `experiment_status`, with I/O/tracking owners behind it | skills or CLI handlers |
| Index/config/preset summaries | [`agent_tools/domain/`](../../agent_tools/domain/) through stable top-level facades | shell parsing templates |
| MoE routing and experts | [`sleep2expert/backbones/roformer/moe.py`](../../sleep2expert/backbones/roformer/moe.py) | trainer-local routing branches |
| MoE regularization | [`sleep2expert/losses/moe_regularization.py`](../../sleep2expert/losses/moe_regularization.py) | pretrain/finetune loops |
| Compact MoE artifacts | [`sleep2expert/export_subnetwork.py`](../../sleep2expert/export_subnetwork.py) | manual checkpoint surgery |

## Guidance By Change Type

### Config or task semantics

- Put structural and semantic validation in the package-local `config.py`.
- Put built-in label interpretation and CLI binding in `common.py`.
- Keep optimization/logging convenience defaults distinct from required model/data semantics.
- Validate checked-in recipe policy through `utils/check_configs.py`; do not turn repository naming conventions into runtime schema.

### Model construction or outputs

- Register and build components through existing registries and factories.
- Keep tokenization-to-encoder flow in the pretrain model and temporal/channel/head flow in the downstream model.
- In `sleep2vec`, `sleep2vec2`, and `sleep2expert`, the optional `model.head.channel_agg.kwargs.projection_dim` for `concat` sets the per-channel feature width before fusion. The shared trainable projection belongs to the downstream head and preserves the token grid.
- Keep layer mix and LoRA/DoRA insertion in downstream composition, not entrypoints.
- Keep loss and epoch-reduction semantics in Lightning modules and metric owners.

### Data, presets, or samplers

- In sleep2world, pretraining views and whole-night infill training share the block-mask sampler in [`data/views.py`](../../sleep2world/data/views.py). Each caller sets its minimum hidden-token count.
- Preserve `SampleIndex` plus the `DefaultDataset` batch contract across NPZ and Kaldi.
- Preserve `payload["available_channels"]` when missing-channel support is active.
- Use pair-first, sequential-pair, or available-channel bucket samplers according to their existing contracts.
- Keep sidecar column order, keys, and masks explicit; regenerate presets when attached semantic labels change.
- Keep storage differences behind dataset hooks instead of adding backend-specific collation.

### AHI, arousal, survival, or multilabel behavior

- Keep AHI event metrics and threshold fitting in the package-local `metrics/ahi.py`; finetuning owns only stage reduction and distributed coordination.
- For the sleep2world single-channel `arousal_coarse` task, [its package-local metrics module](../../sleep2world/metrics/arousal_coarse.py) owns duration filtering, threshold fitting, raster-derived indices and per-night decoding.
- In sleep2world, [modules/tokenizers.py](../../sleep2world/modules/tokenizers.py) owns the shared multiscale frame CNN and the ordered pooling tokenizer for standard whole-night pretraining.
- For sleep2world cross-modal pretraining, [data/views.py](../../sleep2world/data/views.py) pairs single channels on shared time masks, [pretrain_model.py](../../sleep2world/pretrain_model.py) encodes the streams independently, and the [shared predictor](../../sleep2world/modules/predictor.py) conditions on the target channel. [Pretraining](../../sleep2world/pretrain.py) controls W&B automatic plot visibility without filtering the logged scalars.
- The [dense CLS recipe](../../configs/sleep2world/sleep2world_dense_cls_10s_pretrain.yaml) pairs channels per local batch. [Pretrain model](../../sleep2world/pretrain_model.py) separates full contrastive views from truncated, same-channel forecast histories. [Losses](../../sleep2world/losses.py) computes symmetric InfoNCE across valid nights at each position. The [two-second recipe](../../configs/sleep2world/sleep2world_dense_cls_2s_pretrain.yaml) adds repeated night windows in [loaders](../../sleep2world/data/loaders.py), fixed numeric normalization and channel FiLM in the encoder, and local random feature prediction in the loss module.
- The [ten-second recipe](../../configs/sleep2world/sleep2world_cross_modal_10s_pretrain.yaml) keeps raw records and stage labels on the 30-second grid. [Collation](../../sleep2world/data/collate.py) splits signals for pretraining and downstream encoders. [Losses](../../sleep2world/losses.py) separate masked MSE, horizon-balanced future regression and local waveform reconstruction.
- The [ten-second CLS recipe](../../configs/sleep2world/sleep2world_cls_10s_pretrain.yaml) pairs synchronized local views independently of fused teacher targets. [Projection](../../sleep2world/modules/projection.py) owns read-only CLS pooling, [losses](../../sleep2world/losses.py) computes alignment and SIGReg, and [visualization/cls.py](../../sleep2world/visualization/cls.py) renders the distribution and temporal prediction diagnostics.
- For hierarchical sleep2world pretraining, [modules/hierarchy.py](../../sleep2world/modules/hierarchy.py) owns anchored observations, slot fusion and multi-slot temporal encoding. [pretrain_model.py](../../sleep2world/pretrain_model.py) selects the standard RoFormer for a single slot and applies local masks and decoders. [losses.py](../../sleep2world/losses.py) owns masked waveform supervision. [hierarchy_diagnostics.py](../../sleep2world/hierarchy_diagnostics.py) measures reconstruction quality, EMA slot statistics and shared tokenizer gradients for the [W&B plots](../../sleep2world/visualization/hierarchy.py).
- For sleep2world hierarchical alignment, [views.py](../../sleep2world/data/views.py) samples disjoint channel pairs separately from the prediction channels. [hierarchy_diagnostics.py](../../sleep2world/hierarchy_diagnostics.py) scores each channel in isolation. Both the isolated-channel and fused-history plots use [visualization/pair_acc.py](../../sleep2world/visualization/pair_acc.py).
- For sleep2world online monitoring, [config.py](../../sleep2world/config.py) resolves `probe.teacher.tasks` and `probe.predictor.tasks` into the labels to load. [probe.py](../../sleep2world/probe.py) fits staging and per-second event readouts and their feature planes. [forecast_probe.py](../../sleep2world/forecast_probe.py) compares matched future tokens and owns the cross-modal five-minute transition, onset, duration and burden probes. [The pretraining module](../../sleep2world/sleep2world_modelling.py) shares EMA inputs across probes and logs [event plots](../../sleep2world/visualization/events.py) and [forecast comparisons](../../sleep2world/visualization/forecast.py). [pretrain.py](../../sleep2world/pretrain.py) groups W&B panels by teacher and predictor.
- For a frozen sleep2world encoder, [train_predictor.py](../../sleep2world/train_predictor.py) encodes truncated histories and trains explicitly parallel or autoregressive [predictors](../../sleep2world/modules/predictor.py). [predictor_probe.py](../../sleep2world/predictor_probe.py) fits shared-across-lead readouts and aggregates matched window scores.
- Keep arousal event matching, window merging, threshold fitting, and ArI summaries in the package-local `metrics/arousal.py`; finetuning owns only stage reduction and distributed coordination.
- Keep survival and multilabel sidecar parsing in `data.survival` and `data.multilabel`.
- Survival/multilabel covariates are validated by `parse_covariate_fields` in the package `config.py` and encoded by the package-local `modules/covariates.py`. The signal packages preserve the original eight-field order and `covariate_normalization` behavior. `sleep2vec2` and `sex_age_baseline` also support prepared clinical metadata with an explicit `fold_preprocessing` block. See the [UKB clinical covariate contract](../ukb_clinical_covariates.md) for CSV/preset columns, strict validation, encoding, and checkpoint requirements.
- Covariate-only models use `sex_age_baseline`, which embeds covariates through `sleep2vec/modules/covariates.py` and reads the signal run's index, preset or Kaldi manifest through its metadata-only loader; reuse the production `ClassificationHead` dense builders and `sleep2vec.schedulers` rather than copying their math.
- Aggregate repeated windows by the configured subject key for subject-level loss/metrics.
- Keep prediction rows traceable to path/window and disease-column order.
- Apply shared contract changes deliberately to root, `sleep2vec2`, and `sleep2expert`.

### Runtime or artifacts

- Keep trainer, callback, phase, W&B, and test orchestration in the relevant entrypoint and Lightning module.
- Keep step-based LR curves in each variant's `schedulers.py`; finetune's `configure_optimizers` owns scheduler selection, and its validation hook advances Plateau before checkpoint saving. Reuse the package-local scheduler argument validator before run-directory preflight and for model-only callers. WSD adds a stable phase to the existing warmup/decay path, while parameter-group LR ratios and checkpoint continuation remain runtime contracts.
- Use checkpoint helpers for initialization, aliases, selection, and averaging.
- Full-model weights-only continuation is owned by `sleep2vec2.sleep2vec_finetuning`;
  managed `inputs.init_checkpoint_path` reuses frozen input snapshots. See the
  [initialization contract](../agent_contracts/hparam_workflow.md#full-model-weights-only-initialization)
  for its variant and semantic boundaries; do not substitute backbone-only loading or trainer resume.
- Channel `init_from` (finetune `model.channels[].init_from`) is applied inside
  `load_pretrain_init_weights(channel_init_from=...)`: it copies the named pretrained
  channel's tokenizer and `mask_embed` to a differently named channel before loading;
  source and target must share a tokenizer layout, and the target's `input_dim` and tokenizer
  block must equal the source channel's as serialized in the checkpoint, checked by
  `Sleep2vecDownstreamModel._check_init_from_tokenizer_semantics` before any weights load;
  `validate_init_from_sources` in
  `sleep2vec2/sleep2vec_finetuning.py` is the weight-source guard that
  `sleep2vec2.finetune.supervised` runs before the run directory is claimed; external checkpoint
  consumers such as the sleep2stat analyzer construct the module without it;
  `finetune_init_from_source_issue` in `agent_tools/decision_paths.py` is its direct-finetune
  consultation twin (a pending backbone is asked, an explicit scratch choice fails); for hparam
  recipes `plan_hparam.check_trial_init_from_sources` is the single owner, run on each materialized
  candidate in `hparam_yaml_override_issues` and `compile_hparam_run_contracts`, with the hparam
  `ckpt_path` excluded.
  Pretrain and adapt configs reject the field; do not pre-bake renamed-channel checkpoints.
- Use result owners for output directories, CSV schemas, prediction ids, and manifests.
- Use inference `--results-root` to isolate a managed attempt; consume its unique terminal manifest instead of scanning shared default outputs.
- Let analysis/export failures terminate instead of emitting partial-success bundles.

### Preprocessing

- Compose split, mask, preset, merge, and Kaldi conversion commands rather than creating an all-in-one alternate pipeline.
- Treat `preprocess/preprocess_pipeline.ipynb` as history, not reusable implementation.
- Keep standalone data utilities in `utils/` independent from the training runtime when they only prepare external cohorts or files.
- Mirror converter/preset behavior into a variant only when that package contract is intentionally standalone.
- Variants carry only the preprocessing modules their runtime imports (`save_dataset_presets.py`, `convert_npz_to_kaldi.py`, `split_index_by_dataset.py`); use the root `preprocess/` scripts for variant-agnostic steps (mask stats, preset merge, WatchPAT conversion). `tests/variants/test_sleep2vec2_namespace.py` pins those copies to root, allowing only the root-only preset manifest hunks.

### sleep2stat

- Validate all configs through `sleep2stat.config.load_config`.
- Let record loaders own discovery and analyzers own raw/model extraction.
- Reuse `StageSourceResolver` for sleep/stage denominators and onset-stage assignment.
- Let reducers consume analyzer results instead of reinterpreting logits or raw arrays.
- Let `AnalysisBundleWriter` enforce single-use output and terminal manifests.

### Agent tooling

- Treat `decisions.py`, `plans.py`, and `experiments.py` as public facades.
- Extend tasks through adapters and declarations, not sleep-specific branches in shared modules or a new
  runtime; use existing validators and package-local entrypoints. Follow
  [`ARCHITECTURE.md`](../../agent_tools/ARCHITECTURE.md) and its import-graph test.
- Keep task input checks in adapters and shared consultation in `decisions.py` / `plans.py`;
  [consultation and diagnostics](../agent_contracts/task_recipe.md#consultation-and-diagnostics)
  owns decision gates and per-call validation reuse.
- Reuse `plan_contract`, adapter compilation hooks, `plan_hparam`, and the
  `run_artifacts` registration phase for [search expansion](../agent_contracts/hparam_workflow.md#search-space) and
  [frozen candidate/registration checks](../agent_contracts/hparam_workflow.md#registration-preflight),
  not caller-local schemas or frozen-plan validators. Managed scheduler checks reuse the
  selected variant's argument validator through `plan_rendering`, including
  every effective hparam candidate before publication. The same bridge resolves
  built-in task flags when a frozen config omits an explicit task block.
- Keep manifest commits and step plan registration in `experiment_workspace`, and checkpoint evidence validation
  and projections/status in `experiment_tracking` behind `experiments`;
  see [canonical state](../agent_contracts/run_manifest.md#canonical-state-and-projections)
  and the [status read-set](../agent_contracts/experiment_workspace.md#read-only-status).
- Load YAML text with `yaml.load(text, Loader=models.YAML_SAFE_LOADER)` (libyaml); strict managed mappings go
  through `experiment_workspace.read_managed_yaml_mapping`.
- Spell decoded JSON values as `models.JsonValue`, not `Any`; `models.validate_json_value` owns narrowing to it
  at the freeze boundary, and `json_ready` is reserved for writing. Canonical run rows are the `dict[str, str]`
  that `read_run_manifest` and `merge_run_manifest` return; observations, in-flight launch rows and frozen
  plan runs are `dict[str, JsonValue]` or read-only `Mapping[str, JsonValue]`. `preflight_plan` returns the
  recipe broadly typed, because contract-blocked early returns precede the freeze check; `_build_plan`
  narrows it to `dict[str, JsonValue]` on its pass path, and the plan functions that write into the frozen
  recipe take that type, as do the `TaskAdapter` recipe hooks it calls (`bind_effective_recipe`,
  `frozen_commands`, `frozen_input_paths`, `configured_input_issues`, `task_issues`).
  Builder rows whose `rank`, `score` or `epoch` is consumed numerically stay `dict[str, Any]`, and
  `experiment_workspace.resolve_run_row` returns the caller's own row type.
- Reuse `hparam_selection` for
  [selection](../agent_contracts/hparam_workflow.md#selection-and-selected-candidate-consumers).
  Append semantic notes through `experiments.append_experiment_note` and `research_log`,
  not direct Markdown writes; see [research-log ownership](../agent_contracts/experiment_workspace.md#research-log).
- Reuse `managed_scheduler` for backend lifecycle and `slurm` for resource, `job.sbatch`, command,
  and state primitives; [run-manifest evidence](../agent_contracts/run_manifest.md#slurm-scheduler-evidence)
  owns their interpretation.
  Drive hparam launch tests through `launch_hparam_runs(..., hooks=SchedulerHooks(...))`, which replaces
  only the execution-snapshot, command, and process-start effects, not private launch helpers; entries
  without hooks (queue, `experiment-monitor`, stop) patch the public `managed_scheduler.start_process`.
- Reuse `runtime-sync` for a clean in-place `origin/main` fast-forward and the shared runtime lock for
  launch/update coordination. Keep the planned commit in frozen artifacts and record the actual start commit
  in the canonical run manifest; do not clone or rewrite a published plan to follow HEAD. Its remote path sends
  the manager's self-contained sync kernel, so it also bootstraps checkouts that predate the command. A
  Slurm job takes no lock: its frozen `job.sbatch` records HEAD in `run_dir/runtime_commit` and checks the
  frozen run-file hashes before `srun`.
- Reuse `python_programs.source` for embedded `python -c` programs; keep byte-preserving sources under
  `agent_tools/python_program_sources`, not inline copies. `agent_tools/process_identity.py` is the one source
  of the process start token and group liveness: `run_evidence` imports it and the launch wrapper embeds it.

### Standalone variants

- Keep imports, config loaders, data/preprocess modules, metrics, results, and runtime package-local.
- Use variant tests to distinguish required parity from intentional variant behavior.
- Route MoE schema to `sleep2expert.config`, execution to its RoFormer MoE modules, and export to routing/subnetwork owners.
- Use `sleep2expert.export_subnetwork` when a compact artifact is required; inference route filters do not compact a checkpoint.

## Non-Reuse Zones

- Notebooks and historical experiment scripts are context, not canonical libraries.
- Test helpers are scaffolding; reuse the product implementation they exercise.
- Generated configs, manifests, reports, and run directories are artifacts, not templates for new code.
- Git history preserves removed index detail; do not reintroduce historical aliases into the shared navigation layer.
