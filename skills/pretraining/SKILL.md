# Skill: pretraining

## When to use
Use for pretraining, sleep2world codebook fitting and predictor training.

## Required inputs
Supply config YAML, an explicit data source, and runtime settings. Pretraining uses a version name. Frozen-teacher runs require an EMA checkpoint, a fresh output directory and a seed.

## First information-gathering commands
- `python -m agent_tools config-summary --config <config> --json`
- `python utils/check_configs.py <config>`

## Decision checklist
Confirm backend, checkpoint initialization, missing-channel policy, runtime devices, and output naming.

## Stop-and-consult gates
The agent must stop and ask the user before continuing if any high-impact decision is missing, ambiguous, conflicting, or marked as `ASK_USER`.

## Canonical commands
Use the recipe `variant` to choose the module: `python -m sleep2vec.pretrain`, `python -m sleep2vec2.pretrain`, `python -m sleep2expert.pretrain`, or `python -m sleep2world.pretrain`. Run sleep2world pretraining directly with a whole-night index or preset. Downstream recipes select sensors through `data.input_channels` and can initialize the encoder from the resulting EMA teacher.

For a separate frozen-teacher codebook study, run `doctor` and `plan` on a
[`build_codebook` recipe](../../doc/agent_contracts/task_recipe.md#sleep2world-codebooks).
Confirm the EMA checkpoint, data source, grid, sampling seed and device count.
A completed extraction can supply `inputs.features_dir` for a later fit.
After an interruption, pair `inputs.reuse_parts_from` with the original
preset or index and use a fresh output directory.

For predictor training with a frozen sleep2world encoder, run `doctor` and
`plan` on a [`train_predictor` recipe](../../doc/agent_contracts/task_recipe.md#sleep2world-predictor-training).
Confirm the teacher checkpoint, train and val nights, history and prediction
lengths, objective and probe settings. Check the explicit `model.generation.mode`
in the YAML summary. Use `nar` for parallel forecasts or `ar` for autoregressive
state codes. Only `ar` requires a positive integer `model.generation.num_samples`
for probe trajectories. Include the fitted codebook file only when predicting
state codes. Each authorized run uses a fresh output directory and one allocated GPU.

## Expected artifacts
`log-pretrain/<run>/checkpoints/`, copied `config.yaml`, `cli_args.yaml`, and W&B logs if enabled. Predictor training writes `metrics.csv`, enabled probe images and per-epoch checkpoints under `runtime.output_dir`. Check `success.json` for successful completion.

## Validation gates
Run config checks. On variants that provide `--print-diagnostics`, an authorized smoke run is optional.

## Common failure modes
Missing preset, Kaldi manifest mismatch, missing channels, W&B auth, and GPU precision incompatibility.

## Relevant owners and index pages
Owners: `runtime-orchestrator`, `model-integration`, `agent-tooling-maintainer`. Index: pretrain workflow.
