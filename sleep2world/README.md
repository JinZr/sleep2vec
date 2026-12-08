# sleep2world

This standalone package trains a fused RoFormer encoder on whole nights. The downstream model can initialize the encoder from a pretraining checkpoint’s EMA teacher and use a configured subset of sensors. The [PPG stage-5 config](../configs/sleep2world/sleep2world_large_finetune_stage5_ppg.yaml) pairs PPG inputs with token-level stage labels. Finetuning and inference CLIs and `agent_tools` routing are pending.

## Paradigm

One sample represents one night, loaded once with all available channels and capped at the first `data.max_tokens` 30-second tokens. Each time step produces one encoder input. Masked attention pools the visible channels’ tokenizer outputs, using learned channel IDs in the keys, and a linear projection maps the result to the backbone width.

The teacher tracks the student’s parameters by exponential moving average. It encodes the entire night once per batch in eval mode with gradients disabled. Its detached final hidden states are the targets. The student sees a block-masked whole night and several contiguous crops, each with a subset of available channels. Only visible time steps are tokenized and encoded. A smaller RoFormer predictor combines these representations with mask tokens to predict hidden positions and, for crops, the immediately following block.

The prediction loss averages smooth L1 over target positions after scaling residuals by the teacher’s per-night, per-dimension standard deviation, with a configured floor. An auxiliary InfoNCE loss pairs projected outputs at the same visible time in two views, at least one of them a crop. Negatives are sampled from times outside the guard band in the same night and from other nights in the batch.

## Backbone change

The RoFormer accepts optional absolute `position_ids` of shape `[batch, length]`. Each row can retain different time steps while preserving their original rotary positions. Omitting the IDs uses the original consecutive positions.

## Configuration

The [large pretraining config](../configs/sleep2world/sleep2world_large_pretrain.yaml) specifies four blocks.

- `model` defines the RoFormer backbone, projection head, predictor, and ordered channels. All tokenizers have the same output width.
- `data` sets the night length cap and view sampling parameters, including channel groups and the validation seed.
- `loss` defines the prediction and contrastive terms, their weights, and the contrastive sampling budget.
- `model_averaging` enables the EMA teacher and sets its momentum schedule. The large config evaluates the live student against the teacher.

## Run pretraining

From the repository root, supply an index with train and val splits and choose a batch size that fits the whole nights and their student views on each device.

```bash
python -m sleep2world.pretrain \
  --config configs/sleep2world/sleep2world_large_pretrain.yaml \
  --pretrain-data-index /path/to/night_index.csv \
  --version-name whole-night --devices 0 --batch-size 2
```

Use `--pretrain-preset-path` for a whole-night preset. To initialize matching student weights from a pretrain checkpoint, use `--pretrained-backbone-path`. The teacher then starts from the initialized student. Use `--ckpt-path` to resume Lightning's full training state. W&B logs to `sleep2world-pretrain`, and checkpoints go to `log-pretrain/<run_name>/checkpoints`.

Checkpoint selection and early stopping maximize `val_pred_skill`. For each sampled future horizon, validation compares the predictor with a persistence baseline that copies the teacher state at the crop's last time step. Both losses use the same teacher, targets, and per-night scale. Skill is one minus the ratio of their loss sums across all validation targets and ranks for that horizon. The monitor averages the skills of horizons with observations. A positive skill means the predictor improves on persistence, a comparison that stays interpretable as the EMA target changes.

An unobserved horizon has undefined skill. If every horizon is unobserved, the monitor is NaN. When persistence has zero error, a tie scores zero and a positive prediction error scores below zero, using float32 machine epsilon for that denominator.
