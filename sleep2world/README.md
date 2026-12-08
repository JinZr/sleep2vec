# sleep2world

This standalone package provides the configuration, whole-night data loader, view generator, and RoFormer backbone for pretraining. The training model and CLI are planned for Stage 3. Finetuning, inference, downstream tasks for the fused encoder, and `agent_tools` routing are not implemented.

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
