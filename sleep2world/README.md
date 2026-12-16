# sleep2world

This standalone package trains a fused RoFormer encoder on whole nights. The downstream model can initialize the encoder from a pretraining checkpoint’s EMA teacher and use a configured subset of sensors. The [PPG stage-5 config](../configs/sleep2world/sleep2world_large_finetune_stage5_ppg.yaml) pairs PPG inputs with token-level stage labels. Pretraining, finetuning and inference have package-local CLIs. Set `variant: sleep2world` in managed finetuning, inference, and hyperparameter tuning recipes. Pretraining runs directly.

## Standard pretraining

One sample represents one night, loaded once with all available channels and capped at the first `data.max_tokens` 30-second tokens. Each time step produces one encoder input. Masked attention pools the visible channels’ tokenizer outputs, using learned channel IDs in the keys, and a linear projection maps the result to the backbone width.

For each channel present in the batch, `tokens[name]` concatenates the real float32 tokens of the nights that have it, in batch order, with shape `[total_tokens_for_channel, input_dim]`. The night lengths and channel availability mask locate each night's rows.

The teacher tracks the student’s parameters by exponential moving average. It encodes the entire night once per batch in eval mode with gradients disabled. Its detached final hidden states are the targets. The student sees a block-masked whole night and several contiguous crops, each with a subset of available channels. For each available channel, the student tokenizes the union of visible time steps once per night. Views gather those outputs at their visible positions, sharing tokenizer dropout at positions they have in common. A smaller RoFormer predictor combines these representations with mask tokens to predict hidden positions and, for crops, the immediately following block.

The prediction loss averages smooth L1 over target positions after scaling residuals by the teacher’s per-night, per-dimension standard deviation, with a configured floor. An auxiliary InfoNCE loss pairs projected outputs at the same visible time in two views, at least one of them a crop. Negatives are sampled from times outside the guard band in the same night and from other nights in the batch.

The [multiscale pretraining example](../configs/sleep2world/sleep2world_multiscale_pretrain.yaml) replaces Sundial2 with `multiscale_cnn_pool`. Its required tokenizer kwargs are `frames_per_token`, `local_dim` and `observation_tokens`. Within each 30-second token, filters spanning 2, 4 and 8 seconds process 120 frames. Learned pooling with a five-second stride produces six ordered 128-dimensional observations. Concatenation, linear projection and LayerNorm give one 768-dimensional vector for standard channel fusion. Neither the frame filters nor the pooling cross a 30-second boundary. The global RoFormer still advances by 30 seconds.

## Cross-modal pretraining

The [cross-modal example](../configs/sleep2world/sleep2world_cross_modal_pretrain.yaml) sets the optional `model.cross_modal` boolean to `true`. When omitted or false, the standard channel sampling and fusion rules apply. Paired training uses the flat backbone, omits `data.views.single_channel_view_ratio` and `channel_groups`, and requires at least two available channels per night. Adaptation and hierarchical training use their existing views.

Each night supplies two distinct channels A and B drawn uniformly without replacement. The two streams share crop boundaries, visible positions, hidden and future targets, and attention chunks. Each encoder processes the channels independently with shared weights. The EMA teacher sees each complete channel with full attention. The student reuses its visible states for both predictions.

| Student source | EMA target | Supervision |
| --- | --- | --- |
| A and B | A and B respectively | Same-channel completion and forecasting |
| A and B | B and A respectively | Cross-channel completion and forecasting |

One predictor adds the requested target channel’s embedding to each mask token. This adds 4,224 trainable parameters for 11 channels and a predictor width of 384. `pred_loss` averages `self_pred_loss` and `cross_pred_loss` equally. The supplied weights give each term 0.5 and InfoNCE 0.25. Positives use opposite channels at the same physical time, with at least one crop. The anchor budget applies once per night. The teacher scale, persistence and night mean all refer to the **target** channel. The horizon metrics average both prediction directions and both tasks.

With `model.cross_modal`, an enabled probe requires `probe.input_channels`. Each listed channel must be present in every probe night. The example fits independent offline and causal probes for `breath`, `heartbeat` and `eeg_original`. Its [five-minute forecast probes](#cross-modal-five-minute-probes) score all nine ordered routes, including three same-channel forecasts. Each source has its own Copy baseline. For downstream initialization use the encoder alone. The downstream forecast/infill predictors lack a target-channel input, and single-channel training leaves the channel attention keys untrained, so a fused downstream readout needs its own validation.

### Ten-second cross-modal training

The [10-second recipe](../configs/sleep2world/sleep2world_cross_modal_10s_pretrain.yaml) sets `model.backbone.token_seconds: 10`. Omitting this field keeps the 30-second model. The NPZ, preset, channel `input_dim` and `data.max_tokens` stay in 30-second units. Collation splits each signal row into three consecutive tokens. Each token goes through the CNN independently, with 40 frames and two ordered five-second observations. RoFormer advances by ten seconds. Its position capacity must cover three times `data.max_tokens`.

Training samples a random interval of `data.train_window_tokens` (1,080 tokens or three hours), aligned to a 30-second boundary, keeping shorter nights intact. Validation keeps the full capped night. The teacher uses full attention over the supplied interval. All view lengths, guard bands and attention chunks count model tokens. The four loss blocks below and the training window are required for this recipe.

| Term | Example weight | Supervision |
| --- | ---: | --- |
| `masked` | 0.25 | Hide 15–20% of the reference view in separated 10–60 second blocks. Regress the hidden teacher vectors with mean squared error. |
| `future` | 1.0 | Use three clean histories of 30–120 minutes. Each samples one complete future of 3, 6, 12 or 30 tokens. Average smooth L1 over the entire block, then average the represented horizons equally. |
| `contrastive` | 0.25 | Match opposite channels at shared visible times. The within-night guard band covers five minutes. |
| `waveform` | 0.05 | In a separate CNN pass, hide 1–3 seconds inside each visible reference token and reconstruct only that channel. Use smooth L1 on amplitude and on first differences, including the gap boundaries. Average channels equally. |

Both latent terms average same-channel and cross-channel predictions equally. Both divide residuals by the target teacher's per-channel, per-dimension temporal standard deviation over the supplied interval, floored at `loss.future.sigma_floor`. Monitor `teacher_sigma_mean` and `teacher_sigma_floor_frac`. At step 1 and every 250 steps, rank zero measures the four weighted losses' gradient norms on shared tokenizer parameters using two fixed training nights in eval mode.

Only visible samples set the local waveform mean and scale. The waveform head uses the corrupted token alone. The clean forecast history never sees this corruption. Enable `eval_visualizations.waveform_reconstruction.enabled` for W&B views of full tokens, gap close-ups and validation metrics per channel.

The stage probe and matching encoder-only finetuning average consecutive triples before reading 30-second labels. The event probes read ten one-second labels per token. Five-minute prediction probes use 180 history tokens and 30 forecast tokens, with cutoffs on 30-second boundaries. The standalone codebook and predictor workflows still require 30-second checkpoints.

### Dense cross-modal contrast and same-channel forecasts

The [dense CLS recipe](../configs/sleep2world/sleep2world_dense_cls_10s_pretrain.yaml) uses `model.projection.name: dense_cls` and `model.cross_modal: false` for a predictor that always targets its input channel. Each rank draws two distinct channels shared by every night in its batch. This favors widely available channels. Training takes a random 90-minute window per night (540 ten-second tokens), keeping shorter nights intact. Validation uses whole nights and reports the sampled pairs.

The two channels share the encoder and SimCLR projection. Each gets independent 15% masking and a prepended CLS. Symmetric InfoNCE compares each position, including CLS, with the corresponding position of the other channel across local nights. Only positions with at least two valid nights contribute. The heatmap counts both directions and excludes distributed sampler padding. Student temporal diagnostics cover the masked input sequence excluding CLS. The EMA teacher sees clean inputs.

Three clean histories alternate between the two channels, starting on a random side. Each is encoded separately up to its cutoff with the configured chunk attention. The predictor matches the same channel's full-attention EMA states over a 30-second, 1-minute, 2-minute or 5-minute future block. The loss adds 0.25 times horizon-balanced Smooth L1 to InfoNCE. Teacher standard deviation is monitored only. The online probes report each configured input independently and compare its forecast with copying its last state.

### Two-second states and random feature prediction

The [two-second recipe](../configs/sleep2world/sleep2world_dense_cls_2s_pretrain.yaml) keeps dense CLS contrast and same-channel forecasts. It requires Sundial2 and channel FiLM. Each 30-second row splits into 15 tokens. Every encoder layer learns a scale and shift per channel, initialized to the identity. The position table covers the full validation night plus CLS.

Training draws four 20-minute windows per night per epoch (`train_windows_per_night` and `train_window_tokens` are required). Starts are independently sampled on the 30-second grid and may overlap. Each visit reads the night again. Shorter nights stay whole. Each local batch has distinct nights, and the sampler pads across ranks only when the total number of draws is indivisible by the world size. Validation visits whole nights once, excluding sampler padding from scores.

For numeric channels, `normalization` specifies the input unit and fixed center and scale. The recipe uses `(SpO₂ − 95) / 5` for percentages and `(60 / RR_seconds − 70) / 30` for heartbeat intervals, clipping both results to [−10, 10]. The same mapping applies to student, EMA and downstream inputs. These channels have no random masking or random feature prediction (RFP). Other channels use the original waveform with 15% masking on the contrastive path only.

For each selected waveform, RFP samples up to 16 visible time states per night. Fresh random filters and projections measure 32 time-domain, 32 log-spectrum and 16 autocorrelation features of each corresponding two-second input. Within each rank, split nights into two groups. Standardize on one group, fit a differentiable ridge regression there and score mean squared error on the other group, then swap groups. The signal targets are detached. Average across waveform streams, with zero contribution for an all-numeric pair or fewer than two eligible nights. Validation uses fixed random draws and reports only the sampled pairs. The W&B RFP section logs the unweighted training and validation losses.

The objective is InfoNCE + RFP + 0.25 × forecast Smooth L1. Both `loss.rfp.weight` and `loss.rfp.ridge` are required and set to 1. Three clean histories of 10–15 minutes sample future blocks of 10, 30, 60, 120 or 300 seconds. The clinical probe reads 15 minutes to predict the next 5 minutes and skips shorter windows. Stage probes and offline finetuning average 15 successive states per 30-second label. Event probes retain two one-second labels per state.

### Ten-second states with read-only CLS

The [CLS recipe](../configs/sleep2world/sleep2world_cls_10s_pretrain.yaml) uses `model.projection.name: cls`, `model.backbone.channel_film: true` and `model.cross_modal: false`. It keeps the three-hour training interval, full validation nights and the 10-second grid. Each Sundial2 tokenizer receives a third of a 30-second record. Each RoFormer layer applies a learned scale and shift initialized to the identity. Mixed views average the FiLM parameters of their visible channels. Matching downstream encoders also need `channel_film: true`.

Each night contributes one synchronized pair of different channels for a short window (`data.views.cls_window_tokens: 6`). Each channel has independent 1–3 second gaps per token. Visible samples set the local mean and scale. The two channels run separately through the same encoder. A learned CLS query pools each side's final time states by attention. No time state reads CLS. Nights with only one channel contribute waveform and temporal targets but no pair.

| Loss | Initial weight | Supervision | W&B section and validation plot |
| --- | ---: | --- | --- |
| `alignment` | 0.98 | Mean squared difference between synchronized CLS projections divided by four | Alignment · directed channel-pair error and pair counts |
| `sigreg` | 0.002 | Compare each side's projected distribution with a standard Gaussian | SIGReg · projection histograms and median within-direction SD |
| `waveform` | 0.05 | Decode each short-window time state to its own channel. Apply smooth L1 to hidden samples and first differences, including gap edges | Waveform · examples, gap detail and channel metrics |
| `masked` | 1 | Predict the fused EMA states at missing positions in the long window, masking 15–20% in blocks of 10–60 seconds | Infill · student and teacher features at gaps plus absolute error |
| `future` | 0.25 | Predict a complete 30-second, 1-, 2- or 5-minute block from a clean, independently encoded history | Future · student and teacher trajectories plus absolute error by lead |
| `temporal_variance` (optional) | 0.1 | Penalize low temporal variation within each student long view | Temporal · student and teacher time statistics |
| `contrastive` (optional) | 0.05 | Match visible student time states across disjoint views of one night | InfoNCE · loss, accuracy and pair counts, with the `val_pair_acc_matrix` heatmap |

The first two terms follow [LingSante-Pulse, Appendix A.4](https://arxiv.org/html/2611.27206v1#A1.SS4). The two sides use separate batch statistics over valid pairs gathered across ranks, with no affine transform or running averages. A shared 1024 → 512 → 256 MLP projects both sides. SIGReg uses 256 random directions, a reference count of 320 and 17 integration points from 0 to 3. With fewer than two pairs both terms contribute zero. Validation recomputes them over all real validation pairs using fixed directions. These CLS terms use no negatives. The recipe omits random-feature prediction.

At optimizer step 1, steps 10 through 60 in increments of 10, and every 250 steps, rank zero measures each weighted objective's gradient on the first two training nights in eval mode. Tokenizer norms use `train_grad_norm_<objective>` and shared encoder norms use `train_grad_norm_backbone_<objective>`. Each group also reports pairwise gradient cosines, which are undefined for zero norms. The diagnostic uses just those two nights for CLS normalization, so its magnitudes can differ substantially from the training batch.

The long views share the student weights with the short views. They use raw inputs, sampled single channels or groups, and dynamic chunk attention. The teacher sees every available channel over the supplied interval with full attention. Both temporal losses and the Copy and night-mean references use smooth L1 in the original embedding units. The `sigma_floor` threshold only counts low-variation teacher coordinates. Compare these losses and skills within this recipe. Earlier runs scaled residuals by temporal standard deviation.

The template enables `cls_alignment`, `contrastive_heatmap`, `sigreg`, `waveform_reconstruction`, `masked_prediction`, `future_prediction` and `temporal_diagnostics` under `eval_visualizations`. Each plot has its own optional `enabled` switch. Independent teacher probes still score breath, heartbeat and EEG with full and causal attention. Each five-minute predictor probe compares one source-to-fused forecast with that source's Copy baseline. These probes do not update the encoder.

#### Within-night token contrast

The optional `loss.contrastive` uses cosine similarity directly on student time states. The template samples up to 32 ordered pairs per night without replacement. The two views share a visible 10-second position, use disjoint channel sets and include at least one crop. Each anchor competes against 32 draws with replacement from the positive view more than 30 tokens (5 minutes) away. Positions without eligible negatives are excluded. This keeps both night identity and candidate channels fixed. Repeated physiological states can still occur among the negatives.

The block requires positive `weight`, `temperature`, `anchors_per_night`, `within_night_negatives` and `guard_band_tokens`, and `cross_night_negatives` must be 0. The template uses temperature 0.1. Validation aggregates loss and strict top-1 wins over real pairs across ranks. `val_contrastive_pairs` counts these pairs. An empty pool contributes zero loss and no validation accuracy. The heatmap requires the loss.

#### Within-night temporal variation

The five original losses remain required. Omit both `loss.contrastive` and `loss.temporal_variance` and disable the contrastive heatmap to recover that objective. When present, `loss.temporal_variance` requires positive finite `gamma` and `weight`. The template starts at 0.2 and 0.1 respectively. For each night and feature, compute the population variance over visible 10-second states from the student's long view. Average `max(0, gamma - sqrt(variance + 1e-8))` equally over features and nights, then apply the weight. This excludes crops, padding, CLS, predictions and teacher targets. The logged loss is unweighted. When its gradient is zero, the gradient cosine with another objective is undefined.

Validation compares visible student states with the full fused EMA sequence. Each side uses its own positions. W&B records the following statistics even when the loss is omitted. The optional `eval_visualizations.temporal_diagnostics.enabled` switch adds the four-panel `Temporal/val_temporal_diagnostics` image.

- Mean temporal SD averages feature standard deviations without the stabilizing epsilon. Student and teacher curves also appear during training under `Temporal` and `Teacher` respectively.
- Effective rank uses the within-night centered covariance C and computes `trace(C)^2 / trace(C²)`, with zero for a constant night. Compute it separately per night before averaging.
- Raw and night-centered cosine similarities use exact separations of 10 seconds, 1 minute, 5 minutes and 30 minutes. Only pairs with two valid, nonzero vectors contribute. Each eligible night counts equally for each lag. A dash means no eligible night. The lag scalars remain in W&B history without creating separate panels.

## Backbone change

The RoFormer accepts optional absolute `position_ids` of shape `[batch, length]`. Each row can retain different time steps while preserving their original rotary positions. Omitting the IDs uses the original consecutive positions.

## Configuration

Use the five headings at the start of each example YAML for new examples as well. **Purpose** identifies the task, **Run with** gives the entrypoint and required inputs, **Fixed by contract** explains what must match, **Example starting values** identifies experimental choices, and **Resulting checkpoint** explains what is saved and how it is used.

The [large pretraining config](../configs/sleep2world/sleep2world_large_pretrain.yaml) specifies four blocks.

- `model` defines the RoFormer backbone, projection head, predictor, and ordered channels. All tokenizers have the same output width.
- `data` sets the night length cap and view sampling parameters, including channel groups and the validation seed.
- `loss` defines the prediction and contrastive terms, their weights, and the contrastive sampling budget.
- `model_averaging` enables the EMA teacher and sets its momentum schedule. The large config evaluates the live student against the teacher.

For dynamic chunk attention in pretraining or adaptation, set `model.backbone.chunk_attention` with `full_attention_ratio` and `chunk_tokens: [min, max]`. Each student view uses full attention with the specified probability (from 0 up to, but excluding, 1). Other views draw a chunk size uniformly from the inclusive range. Chunks start at multiples of that size on the night's timeline. A token sees valid tokens in its own chunk and all earlier chunks. A size of 1 allows no lookahead. The EMA teacher always uses full attention for training targets, and the predictor keeps its bidirectional attention. Omitting the block gives full attention to every view. Validation samples the same mixture deterministically, so its loss is not directly comparable to a full-attention run's loss.

For downstream use, set the optional positive integer `model.backbone.chunk_tokens` in the finetuning YAML. It applies in training, validation and inference, including inside forecast windows. Omit it for offline full attention. Pretraining warm starts can change the attention policy; pretraining and adaptation resumes require the saved training policy, as does initialization for adaptation. Finetuning from pretrained weights can select any chunk size or full attention. A size outside the pretrained range, or a chunk size applied to a full-attention checkpoint, produces a warning. Resuming finetuning, testing and averaging downstream checkpoints require the saved downstream backbone, including its chunk size. Older checkpoints have no chunk setting.

## Hierarchical pretraining

The [hierarchical example](../configs/sleep2world/sleep2world_hierarchical_pretrain.yaml), [hierarchical Large](../configs/sleep2world/sleep2world_hierarchical_large_pretrain.yaml) and [single-slot recipe](../configs/sleep2world/sleep2world_hierarchical_single_slot_pretrain.yaml) use the same pretraining entrypoint. The optional `model.backbone.hierarchy` block requires hierarchical views and five shared loss blocks. The single-slot recipe adds waveform reconstruction. Keep the same hierarchy and channel definitions for downstream initialization. The original flat configs and checkpoints keep their existing architecture.

Within each 30-second token a channel-specific CNN maps raw samples to 120 frames of width 128 (250 ms per frame). Convolutions span 2, 4 and 8 seconds. Each of eight observations pools its own 15 frames. One learned query per slot attends to the visible observations. Channel and time embeddings enter the keys only. Values contain the normalized observations.

The four-slot encoder alternates temporal attention within each slot and attention across slots at each time. The slots have no assigned physiological meaning. Their concatenation gives the predictor and downstream input, with 1024 dimensions in the smaller example and 3072 in Large. Large uses 48 heads in total, 12 per slot, and has 244.4 million student parameters.

All five terms contribute from the first update. The EMA targets use clean signals and full temporal attention. The four views have distinct roles.

| Term | Weight | Inputs and reduction |
| --- | ---: | --- |
| Local | 0.25 | In V1, zero a contiguous 1–8 frames in each 30-second token before convolution. Average smooth L1 over the hidden frames and their feature coordinates against clean EMA local features. |
| Observation | 0.25 | In V1, decode each observation independently to the 15 clean EMA frames in its interval. Average smooth L1 over all those features. |
| Alignment | 0.10 | Apply InfoNCE to the final temporal states at shared times in history V2 and fixed-channel history V3. Only these histories supply anchors, positives, negatives and projection BatchNorm statistics. |
| State | 1.00 | Reconstruct missing 30-second states from V0, a bidirectional whole-night view with masked blocks and a sampled channel group. |
| Future | 1.00 | V2 and V3 share a cutoff, history length and targets. V3 uses only `data.views.fixed_channels`, here breath and heartbeat. Predict up to 60 future states from the clean histories. |

V2 and V3 use 30–120 minutes of history and the configured dynamic chunks. V1 covers the last 10 minutes of that history. For short nights, reserve the future block while keeping at least one history token, shortening both as needed. State and Future share the residual scaling, floor and smooth L1 threshold in `loss.state`. For this config `h4`, `h20` and `h60` denote **disjoint** lead bands of 1–4, 5–20 and 21–60 tokens. Each nonempty band contributes one mean to Future. Compare the lead-specific probes across runs, since the original pretraining recipe reports overlapping blocks.

The example records `train_` and `val_` losses for local, observation, alignment (logged as `contrastive_loss`), state and future. The validation plot `val_hierarchy` shows those terms alongside all-channel EMA slot cosine, within-night variance and effective rank. Every 250 optimizer steps rank zero reuses the first two training nights and their masks from this process to measure each weighted loss's gradient on the shared tokenizers in eval mode. The `train_hierarchy_gradients` plot shows gradient norms and pairwise cosines. A zero norm leaves the cosine undefined. These measurements do not accumulate optimizer gradients. The optional `eval_visualizations.hierarchy.enabled` switch controls both images.

### Single slot and waveform reconstruction

With `num_slots: 1`, each token has one 1024-dimensional state. A standard 16-layer RoFormer uses 16 attention heads and a 4096-wide feed-forward layer. The supplied recipe has 221,716,922 student parameters including 11 channel-specific waveform heads. Downstream initialization drops these heads. The recipe draws V0 masking targets of 30–50% and blocks of 2–10 tokens (1–5 minutes). The final block may overshoot the target.

Single-slot pretraining requires an explicit `data.views.disjoint_history_channels` boolean. When true, V2 uses all available channels except the fixed channels consumed by V3. Each night needs those fixed channels and at least one other channel. The four-slot recipes omit this option and use all available channels in V2. The full-attention EMA teacher still sees every available channel.

The single-slot example enables `data.views.mixed_alignment_pairs` (optional, default `false`). This mode requires at least four available channels per night. Each night supplies one additional pair for alignment only, using the same history, absolute positions and attention chunks as V2 and V3. With equal probability the pair consists of two distinct single channels, one channel against all the others, or two disjoint groups of at least two channels each. The last option shuffles the channels and splits them at a position drawn uniformly from 2 through the available count minus 2. Both directions are eligible for sampling. The original alignment weight and anchor budget apply once across the batch. V2 and V3 still supply future predictions. Turning this option off restores V2/V3 alignment.

With mixed pairs, `val_contrastive_acc` measures the sampled mix. W&B logs `val_alignment_acc/` and `val_alignment_count/` for `single_single`, `single_multi` and `multi_multi`. The original `val_pair_acc_matrix` still evaluates V2 against V3 at the same sampled times, so its scores can differ from the mixed objective.

The required single-slot `loss.waveform` block adds a sixth term. Before fusion, each channel's linear head decodes the masked V1 observations at the native sample rate. The target uses the mean and population standard deviation of the visible samples in that channel's 30-second token, with unit scale for standard deviations below `1e-6`. Masking must leave at least one visible frame. The example adds `0.05 × (Smooth L1 + 0.25 × first-difference MAE)`. Smooth L1 uses beta 1 and only hidden samples. Differences cover adjacent samples touching the gap, using true visible endpoints and never crossing token boundaries. Training averages the per-channel losses over channels present in the local batch. Validation pools masked samples and edges across ranks before averaging the channels, excluding sampler padding from waveform statistics.

The optional `eval_visualizations.waveform_reconstruction.enabled` switch enables three W&B images. The example enables all three. The first two show one deterministic validation example per observed channel, which can come from different nights.

| W&B key | Contents |
| --- | --- |
| `val_waveform_reconstruction` | 30-second target traces with the mask shaded and student reconstructions drawn only inside each gap. |
| `val_waveform_zoom` | The same gaps with one second of context on either side when available. |
| `val_waveform_metrics` | Per-channel masked MAE, first-difference MAE, prediction-to-target variance ratio and skill (1 − MAE / linear interpolation MAE). Gaps at a token edge use the nearest visible sample. Undefined ratios appear as dashes. |

`train_waveform_loss` and `val_waveform_loss` report the term before its outer weight. Per-channel validation metrics are logged even with images disabled. The hierarchy and gradient plots include the waveform objective. The single-slot plot omits the slot cosine matrix.

## Run pretraining

From the repository root, supply an index with train and val splits and choose a batch size that fits the whole nights and their student views on each device.

```bash
python -m sleep2world.pretrain \
  --config configs/sleep2world/sleep2world_large_pretrain.yaml \
  --pretrain-data-index /path/to/night_index.csv \
  --version-name whole-night --devices 0 --batch-size 2
```

The data loaders use pageable host memory and keep workers alive across epochs whenever the worker count is positive. During pretraining, each training worker prefetches one batch and each validation worker prefetches two. Each night contributes four bytes times its token count times the sum of its available channels’ input dimensions. At 1,535 tokens with all 11 channels, the upper bound is about 122 MB per night, or `num_workers × batch_size × 122 MB` for prefetched raw inputs per pretraining rank during training. Reduce `--num-workers` as you increase `--batch-size` to limit host memory use.

Use `--pretrain-preset-path` for a whole-night preset. To initialize matching student weights from a pretrain checkpoint, use `--pretrained-backbone-path`. The teacher then starts from the initialized student. Use `--ckpt-path` to resume Lightning's full training state. Resume requires the ordered channel definitions, backbone, projection and predictor to match the checkpoint. W&B logs to `sleep2world-pretrain`, and checkpoints go to `log-pretrain/<run_name>/checkpoints`. A fresh run requires a run directory containing no files.

Pretraining and adaptation run for the full `--epochs` and keep a checkpoint after validation every epoch. Select a checkpoint using probes on a downstream validation split, then delete unneeded checkpoints by hand. The logs still report `val_pred_skill` and its per-horizon metrics for tracking prediction quality.

For pretraining, W&B automatic plots prioritize total losses, validation prediction losses, both aggregate skills, teacher scale and floor fraction, contrastive accuracy, staging macro-F1 and event AUPRC. Per-pair scores, horizon details and secondary probe metrics remain in W&B history and the Lightning CSV. Add them to the workspace manually for diagnosis. Image logging follows `eval_visualizations`.

W&B groups current-state probes and teacher diagnostics under `Teacher/`, and future probes and prediction skills under `Predictor/`. For example, the CSV column `breath/val_probe_stage5_macro_f1` appears in W&B as `Teacher/breath_val_probe_stage5_macro_f1`. Metric names below refer to Lightning and CSV. This grouping applies only to pretraining.

For each sampled future horizon, validation compares the predictor with a persistence baseline that copies the teacher state at the crop's last time step. Both losses use the same teacher, targets, and per-night scale. Skill is one minus the ratio of their loss sums across all validation targets and ranks for that horizon. `val_pred_skill` averages the skills of horizons with observations. A positive skill means the predictor improves on persistence, a comparison that stays interpretable as the EMA target changes.

The night-mean baseline predicts the same teacher state at every target position by averaging all valid tokens in that night. It is an oracle reference because it uses the whole night, including future tokens. A `val_pred_skill_vs_night_mean` near zero means the predictor gains little on average over that time-constant prediction, even when its skill against persistence is large.

An unobserved horizon has undefined skill. If every horizon is unobserved, `val_pred_skill` is NaN. When persistence has zero error, a tie scores zero and a positive prediction error scores below zero, using float32 machine epsilon for that denominator.

### Validation heatmaps

To monitor contrastive alignment, set `eval_visualizations.contrastive_heatmap.enabled: true` (default `false`). After each validation epoch, the W&B heatmap `val_pair_acc_matrix` groups sampled anchors by the actual channels of their anchor view (rows) and positive view (columns). Each observed cell shows the fraction whose positive score strictly beats every valid negative score and the number of sampled anchors.

Hierarchical runs can independently enable `eval_visualizations.single_channel_heatmap.enabled` (default `false`, enabled in the single-slot example). For `val_single_channel_acc_matrix`, the student encodes each available channel alone with full attention over the clean V2 history. For each channel pair the alignment sampler uses only real validation nights containing both channels. All candidates, including negatives, come from the column channel. A hit requires the same-time match to score strictly above all valid negatives. Counts exclude anchors without a negative. The diagonal and missing pairs show `n=0`. W&B also logs each observed direction as `val_single_channel_acc/<row>__<column>`. This diagnostic adds validation work only.

### Choosing online probes

For pretraining and adaptation, omit `probe` to disable online readouts. Otherwise include `probe.teacher` for current-state recognition, `probe.predictor` for future targets, or both. Each enabled block requires a nonempty list of distinct `tasks`. The loader reads the union of their labels once. Set `input_channels` once under `probe` to share the same sensor selection. Image switches stay under `eval_visualizations`.

When migrating a previous YAML, move the staging task and event names into `teacher.tasks` and move `chunk_tokens` under `teacher`. Replace the old `forecast` block with `predictor` and list its tasks explicitly. Each role can run independently, including event-only monitoring.

### Online sleep-staging probe

For example, `probe: {teacher: {tasks: [stage5]}}` selects full-attention staging alone. Choose at most one of `stage3`, `stage4` and `stage5` per role. Each uses the original five-class labels with its own stage merges. Each epoch a linear least-squares classifier fits the teacher features of scored 30-second tokens from the training nights and predicts stages on the original validation nights. Nights without scores still participate in pretraining. When a multi-night cohort is split by night, a validation subject may have other nights in training. This applies to 105 of the 223 validation nights in the PSG5 whole-night preset. The scores measure generalization to held-out nights. Assessing generalization to unseen subjects requires a subject-level split. By default the probes use the teacher's available channels (legacy channels during adaptation). Set optional `probe.input_channels` to restrict all current and future readouts before fusion. Each night must have every requested signal. Probe labels and channel selection never affect the training views.

The hierarchical example sets both `probe.input_channels` and the independent training field `data.views.fixed_channels` to `[breath, heartbeat]`. The probes fit and score offline recognition, causal recognition with `chunk_tokens: 1`, and matched predictions at 30 seconds, 2, 10 and 30 minutes. Forecasts re-encode a truncated 120-minute history using full attention inside that history. Offline and copy references use the same two channels. Probe images carry the sensor names as W&B captions. The training teacher still uses all available channels.

Set `eval_visualizations.probe_feature_planes.enabled: false` to skip the LDA/PCA image while retaining the probe metrics. The image defaults to enabled when a probe is configured.

Set `probe.teacher.chunk_tokens` to a positive integer to fit and score a second set of current-state probes on the EMA teacher with that fixed chunk size. This also works with full-attention pretraining. It adds one whole-night teacher forward without gradients per monitored input per batch, plus a second set of probe statistics. The original probe and training targets still use full attention. For example, a size of 4 adds `val_probe_stage5_chunk4_macro_f1`, `val_probe_stage5_chunk4_kappa`, `val_probe_stage5_chunk4_accuracy` and `train_teacher_chunk4_effective_rank` for stage 5. Only the full-attention probe produces feature-plane images.

The logs report `val_probe_<label>_macro_f1` (mean F1 across stages present in validation), `val_probe_<label>_kappa` (chance-corrected agreement), and `val_probe_<label>_accuracy` (fraction of scored tokens classified correctly). Use these curves to track representation quality over epochs. An offline logistic-regression probe fits a different classifier, so its absolute scores are not directly comparable. Stage labels contribute no model gradients. Using these scores to select a checkpoint makes that selection supervised.

`train_teacher_effective_rank` measures how many directions carry variance in the scored training features. The probe accumulates per-night products in float64 and treats variance below one millionth of the mean squared feature coordinate as zero. In the W&B image `val_probe_<label>_feature_planes`, the upper row shows the two directions that best separate training stages (LDA), and the lower row shows the two directions of greatest training variance (PCA). The leftmost column overlays stage contours on the pooled validation-token density in grey. Each contour encloses half of that stage’s smoothed in-range density. The other columns repeat the corresponding contour and show the individual stage’s density in blue, scaled to its own peak, over the same grey background. Each row reports the fraction of all scored validation tokens inside its plotting range. The axes are refitted each epoch, so compare stage separation across epochs rather than individual coordinates.

### Online event probes

Add `arousal_coarse`, `ah_event` or both to `probe.teacher.tasks`. Staging is optional. Without a staging task, the event timeline omits the stage panel. This example monitors all three tasks with full attention and with one-token causal attention.

```yaml
probe:
  teacher:
    tasks: [stage5, arousal_coarse, ah_event]
    chunk_tokens: 1

eval_visualizations:
  probe_feature_planes: {enabled: true}
  probe_event_curves: {enabled: true}
  probe_event_timeline: {enabled: true}
```

Each event probe fits 30 linear ridge outputs per teacher embedding, one score for each second of the current 30-second token. All probes share the same teacher forward for a given attention mode. With `chunk_tokens: 1`, the encoder sees the entire current token and earlier tokens. These metrics measure event recognition at the end of a token. They do not measure advance warning.

The two tasks use independent 1 Hz binary labels. Only complete, fully scored tokens within the signal window contribute to each fit and score. Missing keys, short labels, padding and unscored `ah_event` seconds (`-1`) exclude affected tokens from that probe alone. Neither `ahi` nor `tst` is required. An enabled probe needs at least one scored training token each epoch. Labels never contribute model gradients.

Lightning sends pooled validation average precision (`auprc`) and ROC AUC (`auroc`) to W&B and the metrics CSV. Each score pools individual seconds across all ranks, excluding distributed validation padding. Both metrics are NaN if fewer than two classes are present. For example, `val_probe_ah_event_auprc` monitors full attention and `val_probe_ah_event_chunk1_auprc` monitors one-token chunks. The same naming applies to `arousal_coarse`.

#### Event plots in W&B

Each switch controls images independently. Turning off all three keeps the scalar metrics. The plots reuse the teacher features and fitted readouts from the same epoch.

- `probe_feature_planes` defaults on. Each selected event gets a full-attention `val_probe_<event>_feature_planes` image. A fully scored token is positive if any of its 30 seconds contains the event. The upper panel pairs the single binary LDA direction with the residual of a principal component after removing its association with that direction. The lower panel shows the first two principal components. Both projections are fitted on training tokens and display validation densities.
- `probe_event_curves` defaults off. Each `val_probe_<event>_curves` image compares precision–recall and ROC curves on the same pooled validation seconds. Dashed lines mark event prevalence and chance performance. The plot is omitted when either class is absent. The scalar scores use all thresholds even when the display subsamples a long curve.
- `probe_event_timeline` defaults off. The `val_probe_event_timeline` gallery shows up to three validation nights, preferring nights with more of the requested tasks scored and breaking ties by dataset order. Numbers are one-based validation positions. The plots use elapsed hours and contain no subject identifiers. Red marks true events, grey marks unscored tokens, and the traces show raw ridge scores on a shared scale per event. Missing intervals retain their original duration.

Curves and timelines include the offline readout and the optional chunked readout. Only a chunk size of one is labelled causal.

### Cross-modal five-minute probes

In the [cross-modal recipe](../configs/sleep2world/sleep2world_cross_modal_pretrain.yaml), select any subset of the four tasks below. Each readout uses the entire five-minute prediction (`window_tokens: 10`). The predictor requires at least ten history tokens. All fields in `predictor` are required. Stage transitions use `stage5` and all respiratory tasks use `ah_event`, independently of the teacher tasks. Remove `predictor` and its image switch to keep current-state probes alone.

```yaml
probe:
  input_channels: [breath, heartbeat, eeg_original]
  teacher:
    tasks: [stage5, ah_event, arousal_coarse]
    chunk_tokens: 1
  predictor:
    tasks: [stage_transition, respiratory_onset, respiratory_duration, respiratory_burden]
    context_tokens: 60
    window_tokens: 10
    attention: full
    train_targets_per_night: 4
    val_targets_per_night: 32
eval_visualizations:
  probe_forecast: {enabled: true}
```

The recipe samples up to four training windows and 32 fixed validation windows per night, shared across all routes. The EMA encoder reads a single channel for 60 tokens (30 minutes), with full attention confined to that truncated history. The EMA predictor receives only this history, positions and the target channel ID. Each Forecast head reads the mean of all ten predicted vectors. Each Copy head reads the last encoded source token, shared across destinations. Independent ridge heads fit each epoch on training labels without gradients. Binary readouts are ranking scores, not calibrated risks.

| Predictor panel | Label over the next five minutes | Validation metric |
| --- | --- | --- |
| Stage transition | Any change from the last observed stage through the next ten labels, including a change followed by a return | Mean within-night average precision |
| Respiratory onset | Any positive `ah_event` second, conditional on 300 fully scored, event-free seconds before the cutoff | Mean within-night average precision and pooled specificity at ≥90% sensitivity |
| Respiratory duration | Length of the first new contiguous run of positive seconds starting in the window, conditional on an observed start and end | MAE in seconds |
| Respiratory burden | Count of positive seconds inside the window, including ongoing events and zero-event windows | MAE in seconds |

Stage transitions require all eleven stage labels. Respiratory probes require a fully scored 300-second future raster. Duration follows the first new onset (0 to 1) until the next scored zero, even beyond the window. It excludes censored events and never bridges unscored gaps. It uses raw label runs without the AHI index's merging or duration filters. Burden predictions are bounded to 0–300 seconds and duration predictions to nonnegative values.

Night averages include only nights with both classes. Specificity is a descriptive point on the pooled validation ROC, not a frozen alarm threshold. MAE pools eligible windows. The CSV includes support counts and route metrics such as `val_forecast_stage_transition_5min_breath_to_heartbeat_night_auprc` and `val_forecast_stage_transition_5min_breath_copy_night_auprc`. Enabling `eval_visualizations.probe_forecast` logs one comparison image per task per epoch across all routes. Disabling images retains the scalars.

### Online forecast probes

For models without `model.cross_modal`, use `probe.predictor` with `lead_tokens` to compare future staging and events at matched endpoints. All six fields inside it are required. The task choices match those for `teacher` and can differ between the two blocks. The W&B image is optional and defaults off.

```yaml
probe:
  teacher:
    tasks: [stage5, arousal_coarse, ah_event]
    chunk_tokens: 1
  predictor:
    tasks: [stage5, arousal_coarse, ah_event]
    context_tokens: 60
    lead_tokens: [4, 20, 60]
    attention: full
    train_targets_per_night: 4
    val_targets_per_night: 32
eval_visualizations:
  probe_forecast: {enabled: true}
```

The example uses 30 minutes of history to predict the 30-second token ending 2, 10 or 30 minutes after the cutoff. For a target at index `j` and lead `k`, the EMA encoder sees only `[j-k-59, j-k]`, inclusive. Choose `full` for attention within that history or `causal` for one-token causal attention inside it. The separate `probe.teacher.chunk_tokens` setting controls current-state recognition. The forecast path shares only token-local features with the whole-night pass.

Each epoch fits separate linear ridge heads on training nights using the target label at `j`. Each head receives only the features in its row.

| Readout | Features |
| --- | --- |
| Offline (`offline_matched`) | Full-night EMA state at `j`. This reference can see future signals. |
| Copy (`copy_lead{k}`) | Last history state at `j-k`. Each lead has its own head. |
| Forecast (`forecast_lead{k}`) | Last of exactly `k` future slots from the EMA predictor. Each lead has its own head. |

Targets are sampled without replacement before reading labels. All leads share the same targets, so a night needs room for the context plus the longest lead. Training draws up to the configured count per night using the training seed, epoch and night ID. Validation uses `data.views.val_seed` and night ID, keeping targets fixed across epochs. Each task excludes its own missing labels across all methods. The heads are discarded after use and supply no model gradients.

- Staging reports macro-F1, accuracy, kappa, class recall and predicted class fractions. `changed` and `unchanged` compare the scored stages at the cutoff and target. A stage can change and return in between.
- Event targets require all 30 seconds scored and at least one positive second for a positive token. `night_auroc` and `night_auprc` average ROC AUC and average precision over nights with both classes. The logs include eligible nights, token counts, prevalence and pooled scores. `onset` restricts the comparison to cutoffs preceded by five fully scored event-free minutes, including the last history token. These are 30-second endpoints. The current-state event probes score individual seconds.
- For example, compare `val_probe_stage5_forecast_lead4_macro_f1` with `val_probe_stage5_offline_matched_macro_f1` and `val_probe_stage5_copy_lead4_macro_f1`. The `forecast_minus_copy` columns report differences in score units. The W&B image `val_probe_forecast` displays these differences in percentage points. With a staging task selected, its last row illustrates one longest-lead block using the same offline staging head on all three paths. Colors show uncalibrated ridge scores and red dots mark scored stages.
- `val_forecast_lead{k}_variance_ratio` and `regression_slope` use embeddings centered within each night over the sampled targets. They report predicted variance divided by offline variance and the slope of offline features on predicted features, pooling coordinates and targets. Use multiple validation targets per night. With just one, both diagnostics and within-night ranking are undefined. `val_teacher_lag{k}_distance` measures mean squared change across all valid pairs at lags 1, 4, 20 and 60, after scaling each feature by its floored within-night standard deviation.

## Train a predictor with a frozen encoder

Use `sleep2world.train_predictor` with a whole-night preset or index, the original EMA checkpoint, a fresh output directory, a seed, epochs, learning rate and batch size. The encoder and codebook stay fixed. Only a newly initialized predictor receives gradients. The `train_predictor` recipe accepts the same inputs.

Every standalone predictor YAML must set `model.generation.mode`. The pretraining predictor is unaffected.

| Mode | Target | Example configurations |
| --- | --- | --- |
| `nar` | Parallel prediction of continuous teacher embeddings with per-night, per-feature sigma scaling | [Smooth L1](../configs/sleep2world/sleep2world_predictor_continuous.yaml) |
| `nar` | Parallel code classification | [K256](../configs/sleep2world/sleep2world_predictor_k256.yaml), [K1024](../configs/sleep2world/sleep2world_predictor_k1024.yaml) |
| `ar` | Autoregressive code classification with a required `model.generation.num_samples` | [AR K256](../configs/sleep2world/sleep2world_predictor_ar_k256.yaml), [AR K1024](../configs/sleep2world/sleep2world_predictor_ar_k1024.yaml) |

Each training night supplies four windows using all available channels. The frozen encoder attends freely inside the sampled 30–120 minutes of history. A separate full-night pass supplies the next 60 teacher targets. Both code classifiers require the matching `codebook.pt` and use cross-entropy against the nearest fitted center after the configured normalization. Compare downstream probe scores across objectives since the raw losses have different units.

`--batch-size` counts nights per optimizer update and per probe batch. To process more nights together during frozen encoding, set `--encoder-batch-size` to a multiple of that value. It defaults to the update size. For example, 32 and 8 encode 32 training nights together, then update the predictor on four successive groups of eight. Sampling and the learning rate schedule use the same nights and update boundaries.

### Autoregressive generation

Training shifts the true target codes right by one position and places a learned start token first. Each future query sees all valid history and only earlier codes. History queries see no codes. Probe fitting and scoring both generate from history alone. A per-layer key and value cache shares the initial history computation across paths. The main forecast averages conditional probabilities over sampled prefixes (eight in the supplied configs). The greedy path feeds back the most likely code and has its own readout. Random draws use the existing split seed, night and cutoff.

AR training loss uses teacher forcing. Validation loss and `val_codebook_nll` score the sampled marginal probabilities. `val_codebook_teacher_forced_nll` conditions on true preceding teacher codes that may themselves encode future context. Its difference from the marginal score is diagnostic and includes the value of that extra information. It cannot isolate error accumulation.

### Online probes

Standalone AR and NAR training requires `probe.train_nights` for the fitting budget and `probe.predictor.tasks: [stage5, arousal_coarse, ah_event]` for the three fixed readouts. The predictor block also specifies the context length, leads, full attention and per-night sample counts. The offline reference is included in the predictor comparison.

After each epoch, independent ridge readouts fit fixed training windows, one per task and representation shared across leads. They compare forecasts, the last history state repeated, and offline teacher states on identical validation windows. Discrete forecasts use the entire probability vector, with the expected center as an additional readout. The supplied configs use 120 minutes of history, up to four starts per sampled training night and 32 per validation night. Windows may overlap. Metrics count window and lead pairs, with separate scores at 2, 10 and 30 minutes from each cutoff.

Stage5 uses scored tokens. Each event target is positive if any second is positive and is excluded if any second is unscored. AUROC and average precision are averaged over nights with both classes. Onset analyses require five fully scored event-free minutes before the cutoff. These readouts are diagnostic and do not select checkpoints.

Each epoch saves predictor weights with the encoder and codebook hashes, a metrics row and the enabled PNGs. W&B receives the same scores, lead curves, staging and event timelines, plus code distributions and uncertainty plots for discrete runs. The three AR plots show sampled trajectories, NLL by lead, and stage dynamics. Their stage proxy assigns the most common scored training stage to each teacher code, leaving unseen codes unknown. This proxy is distinct from the linear staging probe. A completed run writes `success.json`.

## Build a frozen teacher codebook

`sleep2world.build_codebook` quantizes whole-night EMA features from an existing pretraining checkpoint. Each code indexes a centroid in embedding space. The encoder stays in evaluation mode with gradients disabled throughout the build. The codebook has no waveform decoder and receives no EMA updates. Existing pretraining and prediction losses are unchanged.

Supply the [codebook YAML](../configs/sleep2world/sleep2world_large_codebook.yaml) with `--config`, the checkpoint with `--pretrained-backbone-path`, one whole-night source (`--pretrain-data-index` or `--pretrain-preset-path`), a fresh `--output-dir` and a fixed `--seed`. The checkpoint specifies the encoder architecture and channel order. The build uses every available signal channel and full attention. For multi-GPU extraction, request one Slurm task on one node and pass `--device cuda --devices N`. Each of the N processes owns a frozen encoder and its own `--batch-size` and `--num-workers`. Each split is partitioned by cumulative token count at existing batch boundaries. The parent reassembles the original night order, then fits one shared codebook per grid point and runs probes on the CPU.

Each extraction process saves features, probe labels and lengths in parts of up to 32 batches under `<output-dir>/features/`. The parent records each complete part's SHA-256 in `progress.json` before logging progress. If extraction stops, pass the old features directory with `--reuse-parts-from` alongside the original preset or index in a fresh output directory. Keep the same checkpoint, sampling, data, batch size and device count. The new run copies and verifies recorded parts, then extracts only missing batches. The old run remains untouched.

Treat these files as private research data. After all shards finish, `manifest.json` records their hashes, checkpoint and source hashes, sampling settings and anonymous grouping indices. To compare another grid without reading raw signals, supply this directory with `--features-dir` in place of the preset or index, keep the same checkpoint, seed, data block and tokens per night, and choose a fresh output directory. This CPU refit needs no GPU. The [build_codebook recipe](../doc/agent_contracts/task_recipe.md#sleep2world-codebooks) supports both paths.

- The example compares 64, 128, 256 and 1024 centers with raw or L2-normalized observations. MiniBatchKMeans fits each candidate on the same training features, sampled without replacement before label filtering, up to 64 tokens per night. L2 normalization applies to observations before fitting and assignment. Centroids keep their fitted norms.
- Each split is encoded once. Training samples and all valid validation tokens stay in host memory during comparison. With 36,743 nights, 64 samples per night and 1,024 coordinates, the sampled float32 training matrix alone takes up to 9 GiB. Concatenation, normalized copies and validation features need additional memory.
- The same training tokens fit separate linear ridge readouts for the continuous features, assigned centroids and one-hot codes. The probes score the same validation tokens per task. Stage5 uses scored tokens. Each event uses 30 fully scored seconds per token, with any positive second making the token positive. Within-night AUROC and average precision average over nights containing both classes.
- `scores.csv` contains the readouts. `quantization.csv` reports squared error in the fitted space, error relative to feature energy, occupied fraction, effective number of codes (exponentiated entropy) and adjusted mutual information with validation source. Set `data.subject_column` explicitly to measure association with subjects within their source. Raw subject identifiers and signal paths are excluded from the feature files and reports.
- Each candidate directory contains `codebook.pt`, validation counts in `profiles.csv`, plots and `transitions.npz`. The latter contains within-night counts at lags of 1, 4, 20 and 60 tokens with origin codes on rows. Both endpoints use full-night attention, so these counts describe temporal structure and cannot establish causal forecasting performance. `Codebook.load` checks the supplied encoder checkpoint SHA-256.

The standalone build logs extraction progress to the W&B project `sleep2world-codebook`. Each completed candidate adds scores, a stage and event profile, and a timeline for the same first validation night. The final retention plot compares all candidates with continuous features. The PNGs and CSVs are saved locally even with `WANDB_MODE=offline`. Only a completed build has `success.json`.

## Adapt channels to a trained model

`python -m sleep2world.adapt` uses the pretraining YAML with one additional required block, `adapt.new_channels`. List the channels whose tokenizers and fusion ID rows should train. A listed channel already in the base checkpoint continues from its EMA tokenizer and ID row. A listed channel absent from the checkpoint starts fresh. Keep every base channel and its configuration, and keep the backbone, projection, and predictor configurations identical to the base. At least one unlisted (legacy) channel must remain.

Both the training and validation splits retain only nights with at least one available listed channel and one available legacy channel. The teacher encodes the legacy channels. Each student view includes an available listed channel. The frozen stage can learn only what the legacy channels already express in the teacher's latent space. The backbone, predictor, projection head, and legacy tokenizers run in eval mode, keeping their dropout disabled and BatchNorm statistics fixed.

Put each listed channel in a `data.views.channel_groups` group with legacy channels that occur on the same nights. Its ID row receives a task gradient only when the channel is visible alongside another channel. A single-channel draw uses an available listed channel. If no eligible group exists on a night, group draws also fall back to singletons. In singleton-only views the loss can train the tokenizer, while the ID row has zero task gradient and can still move under AdamW weight decay.

Supply the base checkpoint with `--pretrained-backbone-path` for a fresh run. Adaptation loads the `ema_model.` subtree and requires matching tensor dtypes. Use `--ckpt-path` to resume an adaptation run with the same listed channels. The full model configuration must also match the adaptation checkpoint. Adaptation uses `log-adapt/<run_name>/checkpoints` and the `sleep2world-adapt` W&B project. Supported strategies are `ddp` and `none` (auto). Use FP32 (`32`, `32-true`) or native mixed precision (`bf16`, `bf16-mixed`, `16-mixed`) to preserve FP32 weight storage. See `python -m sleep2world.adapt --help` for the shared runtime flags.

For joint training, use ordinary `sleep2world.pretrain` with the full channel list, a pretraining YAML without the `adapt` block, and the adaptation checkpoint as `--pretrained-backbone-path`. This initializes the student from the adapted EMA weights. The same checkpoint can initialize finetuning with matching model channels and backbone and a smaller deployment subset in `data.input_channels`.

## Finetune on whole nights

Start with a copy of the [PPG stage-5 finetune config](../configs/sleep2world/sleep2world_large_finetune_stage5_ppg.yaml). Set exactly one of `data.finetune_data_index` (CSV) and `data.finetune_preset_path` (whole-night pickle). Set `data.input_channels` to the sensors available at deployment. Each retained night must have every requested sensor. The channel mask excludes all other sensors from fusion.

To initialize from pretraining, keep the ordered `model.channels` list and `model.backbone` identical to the checkpoint. `--pretrained-backbone-path` loads the EMA teacher’s encoder weights, including its tokenizers and fusion. The downstream head starts fresh. To resume an existing finetuning checkpoint, use `--ckpt-path` with a fresh run directory. Restoring or evaluating a downstream checkpoint requires `model.channels` (including tokenizer settings) and `model.backbone` to match the checkpoint.

For the stage-5 PPG example, substitute your configured YAML and selected pretraining checkpoint in this command template.

```bash
python -m sleep2world.finetune \
  --config /path/to/ppg_stage5.yaml --label-name stage5 \
  --pretrained-backbone-path /path/to/pretrain.ckpt \
  --version-name ppg-stage5 --devices 0 --results-csv-path results/ppg-stage5.csv
```

`stage3`, `stage4`, and `stage5` use token-level annotations from the NPZ `stage5` channel. `sex` uses a binary metadata label and `age` uses a numeric metadata label. For other metadata columns, supply the column name as `--label-name` and define `finetune.task` for binary classification or scalar regression. Night-level heads pool only valid time steps.

The example selects the best checkpoint by validation accuracy. The run writes checkpoints and `run_manifest.json` under `log-finetune/<version>/` and logs to the `sleep2world-finetune` W&B project. By default it evaluates the selected checkpoint on the test split and appends its metrics to `--results-csv-path`. Use `--no-test-after-fit` to keep the test split out of a model-selection run.

### Read masked positions for whole-night labels

`model.infill` gives one prediction per night for `age`, `sex`, or a custom scalar regression or binary classification task with `is_seq: false`. The encoder sees only the visible tokens from the night's available input channels. With `readout: predicted`, the predictor receives those encoder states and a mask token at each hidden position. The head reads the mean of the resulting hidden-position embeddings. With `readout: visible`, omit `model.predictor`: the head reads the mean of the visible encoder states. Both modes use the existing task head, loss and metrics. The [PPG age example](../configs/sleep2world/sleep2world_large_finetune_infill_age_ppg.yaml) uses a frozen encoder and predictor and trains only the regression head.

All four fields in `model.infill` are required. Both readouts use the same sampling rule. Each training step draws one block mask per night. `train_hidden_ratio` supplies the lower and upper target ratios, both strictly between zero and one. `train_hidden_block_tokens` supplies the inclusive range of positive block lengths. Before drawing blocks, infill clamps the target hidden count to at least one and at most the night length minus one. A night must contain at least two tokens.

Validation, test and inference use two deterministic passes. Number the blocks from one and use a block length of `min(eval_block_tokens, night_length // 2)`, with a shorter final block when necessary. The first pass hides the even-numbered blocks and the second hides the odd-numbered blocks. The model adds the embedding sums and token counts across both passes before applying the head once. Each token contributes exactly once, including on nights where the two masks have different sizes.

Choose either `model.infill` or `model.forecast` in a config. Initializing the predicted readout from pretraining loads the EMA encoder and EMA predictor and requires a matching predictor configuration. Downstream checkpoint loading checks the infill mode and readout, plus the predictor configuration when present. The training mask bounds and evaluation block length may change when loading the checkpoint.

## Inference and prediction export

Use `python -m sleep2world.infer` with the finetuning YAML (`--config`), the downstream checkpoint (`--ckpt-path`), and the same `--label-name`. Choose the split with `--eval-split` (default `test`). To evaluate a different whole-night preset, pass `--inference-preset-path`. For checkpoint averaging, `--avg-ckpts` sets the count and `--avg-ckpt-dir` identifies the directory when needed.

Inference writes metrics, predictions, and `run_manifest.json` under `<results-root>/sleep2world/<label>/<run-id>/` and appends metrics to `<results-root>/overview.csv`. The default root is `results/inference`. Each prediction row identifies one night. Stage rows store token-level predictions and per-class scores in arrays. Metadata tasks store scalar predictions. Finetuning can write the same prediction format to `log-finetune/<version>/predictions.csv` during its test step with `--export-predictions`.

### Evaluate an offline head on predicted embeddings

Use `--offline-head` in `sleep2world.infer` to evaluate a head trained on ordinary whole-night encoder states. Supply the infill or forecast YAML with `--config`, the same `--label-name`, and one offline finetuning checkpoint file with `--ckpt-path` (`--avg-ckpts 1`). For example, pair a head trained with the [offline PPG age config](../configs/sleep2world/sleep2world_large_finetune_age_ppg.yaml) with the [infill PPG age config](../configs/sleep2world/sleep2world_large_finetune_infill_age_ppg.yaml) to score the same regression head on predicted embeddings.

For forecast and predicted infill, pass the original pretraining checkpoint with `--pretrained-backbone-path`. Its EMA predictor supplies both predictor copies when downstream EMA is enabled. The offline checkpoint supplies the head and encoder. Every live encoder tensor, including tokenizers and channel fusion, must equal its pretrained initialization. The check uses the live encoder because even frozen tensors can acquire rounding differences in their EMA copy. Infill with `readout: visible` uses the offline encoder and head directly and needs no pretraining checkpoint.

Evaluation follows the selected config's usual readout and averaging settings. Forecast with `readout: all` also writes the per-lead table. Event tasks use the threshold saved with the offline head. The inference manifest records `runtime.offline_head` when the flag is used.

In a managed recipe with `task: infer` and `variant: sleep2world`, set `runtime.offline_head: true` to pass `--offline-head`.

### Apnea–hypopnea index

The [PPG AHI config](../configs/sleep2world/sleep2world_large_finetune_ahi_ppg.yaml) uses `--label-name ahi`. Each 30-second token has 30 one-second event labels from the NPZ `ah_event` array. The AHI task excludes nights whose recording is longer than `data.max_tokens`. AHI evaluation keeps unscored (`-1`) seconds on the recording timeline, where they hold no event, are never predicted active, do not count as sleep, and are never bridged by the 3-second event merge, so events on either side of an unscored gap stay separate. The NPZ must also contain the auxiliary `stage5` sequence, a finite scalar `ahi` of at least zero, and a finite positive scalar `tst` in hours.

Validation fits an event threshold. The default monitor is `val_ahi_pearson`; `val_ahi_event_f1` is also supported. Both use `monitor_mod: max`. The per-night estimate counts predicted event segments that overlap sleep and divides by total sleep hours. Summary metrics use nights with at least two hours of sleep. Test and inference reuse the threshold saved in the chosen checkpoint, so AHI inference requires `--avg-ckpts 1`.

### Coarse arousal events

Use `--label-name arousal_coarse` with the [offline PPG config](../configs/sleep2world/sleep2world_large_finetune_arousal_coarse_ppg.yaml) or the [forecast PPG config](../configs/sleep2world/sleep2world_large_finetune_forecast_arousal_coarse_ppg.yaml). The task is named after its NPZ key. It predicts a single coarse arousal raster at 1 Hz. The separate `sleep2vec2` task `arousal` uses four subtype channels and five indices.

The signal NPZ must contain numeric `arousal_coarse` values of exactly 0 or 1, shaped `[seconds]` or `[seconds, 1]`, and a finite positive scalar `tst` in hours. The loader checks the NPZ directly. An index CSV value of 1 in `arousal_coarse_event_mask` indicates the label has been written to that night. Missing labels or invalid values exclude the night. Each complete 30-second token supplies 30 labels. Trailing seconds are discarded, and nights with more complete label tokens than the window allows are excluded. No stage labels or reported arousal index are required.

Validation selects a probability threshold from 0.01 through 0.99 that maximizes pooled event F1, choosing the largest on a tie. It requires at least one true event in the scored validation interval. The stored threshold is required for test and single-checkpoint inference. A predicted event consists of at least three consecutive seconds strictly above threshold. Gaps separate events. Any positive temporal overlap permits a one-to-one event match. Short true events, including those under three seconds in the source labels, count at their original duration. Pointwise precision, recall and F1 use the duration-filtered predictions, while AUPRC uses the scores. Some sources assign a nominal event duration, such as exactly three seconds, so their pointwise metrics reflect that convention. The monitor is `val_arousal_coarse_event_f1` with mode `max`.

The true whole-night index counts contiguous positive runs in the complete-token label raster and divides by total sleep hours. Both truth and prediction include arousals during wake. This shared definition makes their indices comparable and can produce higher values than clinical reports that count only sleep-period arousals. The label-derived index is not a clinical arousal index. Pearson correlation, MAE and bias (prediction minus truth) use nights with at least two hours of sleep; shorter nights still contribute to event and pointwise metrics.

In forecast mode, each predicted token supplies 30 one-second arousal scores. Event and pointwise metrics cover only the predicted suffix. The first `H + k − 1` tokens can contribute events to the whole-night true count but cannot contribute to the predicted count, biasing the forecast index downward. The per-night export uses the final lead and includes the first predicted token, the number of predicted seconds, the scored truth and predictions, and both event counts and indices per hour.

## Forecast sleep stages and events from past signals

Forecast mode supports `stage3`, `stage4`, `stage5`, `ahi` and `arousal_coarse`. The encoder reads all requested channels in a contiguous window of `H` tokens. The predictor appends `k = lead_tokens` masks, one for each 30-second token after the window ends.

Set both `model.predictor` and `model.forecast` in the finetuning YAML. The predictor configuration must match the pretraining checkpoint. With `--pretrained-backbone-path`, the EMA encoder and EMA predictor initialize the downstream model. The `head_only` preset freezes both. The `full` preset trains both by default, and `custom` requires an explicit `predictor` tuning group. See the [EEG stage-5 forecast config](../configs/sleep2world/sleep2world_large_finetune_forecast_stage5_eeg.yaml).

The required `model.forecast.readout` chooses which predictor embeddings reach the shared task head. A downstream checkpoint must match the configured readout.

- `last` uses only the embedding at lead `k` for training, validation and test.
- `all` trains on leads 1 through `k`. Each embedding is scored against its own token. Staging uses cross-entropy over scored window–lead pairs with the configured class weights. Event tasks use binary cross-entropy over all scored seconds with the configured positive weight. A token seen from two sampled windows contributes once for each window.

Both readouts sample up to `--forecast-train-targets` distinct windows per night (default 16). The token at lead `k` must be scored, with at least one scored second for an event task. For each window, the model samples a context length that fits from the inclusive `train_context_tokens` range. Validation, test and inference use `eval_context_tokens`. Inference accepts `--forecast-context-tokens` as an override and records the effective length in `run_manifest.json`. Both CLIs accept `--forecast-window-batch-size` (default 256) to bound the number of windows in one forward pass. The large pretraining recipe uses future blocks of 4, 20 and 60 tokens and crops of 60–240 tokens. Forecast settings may fall outside these values.

Validation, event threshold fitting, the main test metrics and prediction exports always use lead `k`. With `all`, test also scores **the same tokens at every lead**: for token `j` at lead `l`, the input window ends at `j − l`. Every lead covers positions `H + k − 1` through the last token of the night. For windows near the end, the predictor masks future positions beyond the night. All event rows use the same validation-fitted checkpoint threshold. Test retains `k` times as many evaluation records as `last`.

The per-lead table has one row per `lead_tokens` value from 1 through `k`. Its metric columns use the main test metric names with the `test_` prefix removed. The final row reproduces the main test metrics. Finetuning with testing enabled writes `lead_metrics.csv` in the experiment directory. Inference writes `lead_metrics__<label>__<split>__<ckpt_tag>.csv` in the run directory. Both record the file in the run manifest.

Forecasting uses the existing loader’s night selection and token lengths. For staging, nights missing the stage label key are excluded from validation, test and inference. Each retained staging night ends at the shorter of its signal and label sequences, so signals beyond the label array receive no prediction. Within that timeline, evaluation predicts every position starting at zero-based index `H + k − 1`, including unscored positions. Only scored predictions enter the loss, metrics and per-class export arrays. The stage-5 `prediction_full` keeps the entire retained timeline and marks the initial positions lacking context with `−1`.

The [PPG respiratory-event forecast config](../configs/sleep2world/sleep2world_large_finetune_forecast_ahi_ppg.yaml) uses `readout: last` and predicts the 30 one-second event labels at lead `k`. Loss, pointwise counts and event metrics cover only predicted, scored seconds.

Whole-night AHI metrics (Pearson correlation, MAE and severity grades) and validation threshold fitting still compare the recorded whole-night AHI with the count of predicted events divided by whole-night sleep time. Events in the first `H + k − 1` tokens cannot contribute to that count, which can bias predicted AHI downward. Use `val_ahi_event_f1` to monitor forecast performance on the covered seconds.
