from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn.functional as F

from sleep2world.codebook import Codebook
from sleep2world.config import ClinicalProbeConfig, load_predictor_config
from sleep2world.forecast_probe import clinical_targets, sample_targets
from sleep2world.predictor_probe import PredictorProbe, _dynamics, _night_ranking
from sleep2world.probe import EventProbe
from sleep2world.visualization import events


@pytest.mark.parametrize("train_epoch", [None, 3])
def test_ten_second_probe_samples_same_physical_cutoffs_as_thirty_seconds(train_epoch):
    ids = ["short", "exact", "long"]
    lengths = torch.tensor([69, 70, 120])
    targets = []
    for seconds, stride in [(30, 1), (10, 3)]:
        cfg = ClinicalProbeConfig(["stage_transition"], 60 * stride, 10 * stride, "full", 4, 32, seconds)
        short, exact, long = sample_targets(ids, lengths * stride, cfg, val_seed=12, train_epoch=train_epoch)
        assert short.numel() == 0
        assert exact.tolist() == [70 * stride - 1]
        targets.append((long + 1) * seconds)
    assert torch.equal(*targets)
    assert (targets[1] % 30 == 0).all()


def test_ten_second_probe_uses_stage_epochs_and_second_level_event_boundaries():
    tasks = ["stage_transition", "respiratory_onset", "respiratory_duration", "respiratory_burden"]
    cfg = ClinicalProbeConfig(tasks, 180, 30, "full", 4, 32, token_seconds=10)
    stages = torch.full((4, 71), 2)
    stages[0, 60] = stages[1, 69] = stages[2, 70] = 1
    stages[3, 59] = -1
    # History ends at 1800 s. The clear interval starts at 1500 s and the target ends at 2100 s.
    y = torch.zeros(4, 2130, dtype=torch.int8)
    y[0, 1499] = y[0, 1800:1811] = y[0, 2099] = 1
    y[1, 1500] = y[1, 2099:2107] = 1
    y[2, 2100] = 1
    y[3, 1800] = -1
    batch = {"probe_labels": stages, "probe_events": {"ah_event": y.view(4, 213, 10)}}
    labels = clinical_targets(batch, torch.arange(4), torch.full((4,), 209), cfg)
    assert labels["stage_transition"].tolist() == [1, 1, 0, -1]
    assert labels["respiratory_onset"].tolist() == [1, -1, 0, -1]
    assert labels["respiratory_duration"].tolist() == [11, 8, -1, -1]
    assert labels["respiratory_burden"].tolist() == [12, 1, 0, -1]


def test_ten_second_event_probe_preserves_scored_seconds_and_stage_timeline(monkeypatch):
    x = torch.eye(6)[None]
    y = torch.zeros(1, 6, 10, dtype=torch.int8)
    y[0, 1, 2] = -1
    y[0, 5, 9] = 1
    traces = {}
    probe = EventProbe("ah_event", token_seconds=10, feature_planes=True)
    probe.reset("cpu", 6)
    probe.accumulate(x, y)
    probe.fit()
    probe.score(x, y, timelines={0: (6, traces)})
    assert probe.metrics()["val_probe_ah_event_auprc"] == 1
    assert probe.scored_tokens == 5
    _, series = traces["ah_event"]
    assert np.nanargmax(series[None]) == 59
    assert np.flatnonzero(np.isnan(series[None])).tolist() == list(range(10, 20))
    monkeypatch.setattr(events, "_rgb", lambda fig: fig)
    fig = events.render_event_timeline(0, 0, ["W", "N1", "N2", "N3", "REM"], np.array([0, 2]), traces)
    assert fig.axes[0].get_xlim() == pytest.approx((0, 60 / 3600))
    np.testing.assert_allclose(fig.axes[-1].lines[-1].get_xdata(), np.arange(60) / 3600)


def _probe(codes=False, plots=False, ar=False):
    root = Path(__file__).resolve().parents[2] / "configs/sleep2world"
    name = "k256" if codes else "continuous"
    if ar:
        name = "ar_k256"
    cfg = load_predictor_config(root / f"sleep2world_predictor_{name}.yaml")
    cfg.data.future_tokens = 5
    cfg.probe.predictor.lead_tokens = [1, 3, 5]
    cfg.probe.predictor.context_tokens = 10
    if not plots:
        for plot in vars(cfg.eval_visualizations).values():
            plot.enabled = False
    if not codes:
        return PredictorProbe(cfg, None)
    counts = torch.arange(20, 0, -1)
    cfg.loss.num_codes = len(counts)
    return PredictorProbe(cfg, Codebook(torch.eye(20), "l2", "test", {}, 1, int(counts.sum()), counts))


def _windows():
    night = torch.arange(3).repeat_interleave(5)
    future = (night.new_tensor([10, 25, 40, 55, 70]).repeat(3))[:, None] + torch.arange(5)
    stage = (torch.arange(len(night))[:, None] + torch.arange(5)) % 5
    labels = torch.full((3, 75), -1)
    labels[night[:, None], future] = stage
    event = torch.zeros(3, 75, 30, dtype=torch.int8)
    event[night[:, None], future, 17] = (stage == 0).to(torch.int8)
    batch = {"probe_labels": labels, "probe_events": {"ah_event": event, "arousal_coarse": event.clone()}}
    offline = F.one_hot(stage, 20).float()
    return batch, night, future, torch.zeros_like(offline[:, 0]), offline


def test_batched_night_ranking_matches_sklearn_with_ties_missing_labels_and_one_class_nights():
    rng = np.random.default_rng(17)
    labels = rng.integers(-1, 2, (10, 32))
    labels[0, :] = 1
    labels[1, :] = -1
    values = rng.integers(0, 5, (3, 10, 32)).astype(float)
    ranking = _night_ranking(labels, values)
    assert np.isnan(ranking[:, :2]).all()
    for i, method in enumerate(values):
        for j in range(2, 10):
            valid = labels[j] >= 0
            y, x = labels[j, valid], method[j, valid]
            np.testing.assert_allclose(ranking[i, j], (roc_auc_score(y, x), average_precision_score(y, x)))


def test_probe_decodes_all_slots_keeps_missing_event_masks_separate_and_requires_ten_clean_tokens():
    probe = _probe()
    data = _windows()
    forecast = data[-1].clone().requires_grad_()
    probe.update(*data, forecast, train=True)
    probe.fit()
    assert not any(w.requires_grad for w in probe.weights.values())
    batch = data[0]
    event = batch["probe_events"]["ah_event"]
    event[1, [9, 24, 39, 54, 69], 7] = -1
    # One unscored second invalidates the whole target token for this event only.
    event[2, :, 15] = -1
    batch["probe_labels"][0, 10] = -1
    probe.update(*data, forecast, train=False)
    scores, images = probe.compute(1)
    assert not images
    assert scores["val_probe_stage5_scored_tokens"] == 74
    assert scores["val_probe_stage5_forecast_macro_f1"] == 1
    assert scores["val_probe_stage5_forecast_lead5_accuracy"] == 1
    assert scores["val_probe_stage5_copy_macro_f1"] < 0.5
    assert scores["val_probe_ah_event_eligible_nights"] == 2
    assert scores["val_probe_ah_event_onset_eligible_nights"] == 1
    assert scores["val_probe_arousal_coarse_onset_eligible_nights"] == 3
    assert scores["val_probe_ah_event_forecast_lead3_onset_night_auroc"] == 1
    assert scores["val_probe_ah_event_forecast_onset_night_auprc"] == 1
    assert scores["val_probe_ah_event_copy_night_auroc"] == 0.5
    assert scores["val_probe_ah_event_copy_night_auprc"] == pytest.approx(0.2)


def test_codebook_probe_uses_full_distribution_and_prior_predictions_and_generates_all_plots():
    data = _windows()
    probe = _probe(codes=True, plots=True)
    # The same unrelated code wins every argmax. The rest of the distribution contains all stage information.
    logits = data[-1] * 3
    logits[:, :, 8] = 4
    probe.update(*data, logits, train=True)
    probe.fit()
    probe.update(*data, logits, train=False)
    scores, images = probe.compute(2)
    assert scores["val_probe_stage5_forecast_macro_f1"] == 1
    assert scores["val_probe_stage5_expected_center_macro_f1"] == 1
    assert scores["val_codebook_top1_accuracy"] == 0
    assert scores["val_codebook_top5_accuracy"] == 1
    assert scores["val_codebook_top20_accuracy"] == 1
    assert scores["val_codebook_prior_top1_accuracy"] == pytest.approx(0.2)
    assert scores["val_codebook_prior_top5_accuracy"] == 1
    counts = probe.book.cluster_counts.float()
    expected_nll = -(counts[:5] / counts.sum()).log().mean().item()
    assert scores["val_codebook_prior_nll"] == pytest.approx(expected_nll)
    p = logits[0, 0].softmax(-1)
    assert scores["val_codebook_nll"] == pytest.approx(-p[0].log().item())
    entropy = -(p * p.log()).sum().item()
    assert scores["val_codebook_entropy"] == pytest.approx(entropy)
    assert scores["val_codebook_effective_codes"] == pytest.approx(np.exp(entropy))
    assert scores["val_codebook_top1_ece"] == pytest.approx(p[8].item())
    assert set(images) == {
        "val_probe_forecast",
        "val_probe_forecast_events",
        "val_probe_forecast_timeline",
        "val_probe_codebook_distribution",
        "val_probe_codebook_uncertainty",
    }
    assert all(image.std() > 1 and image.dtype == np.uint8 for image in images.values())
    for flag in vars(probe.cfg.eval_visualizations).values():
        flag.enabled = False
    same_scores, hidden = probe.compute(2)
    assert scores == same_scores and not hidden


def test_ar_dynamics_never_bridge_unscored_tokens_or_paths():
    paths = np.array([[0, 0, -1, 1, 1], [0, 1, 1, 1, 2]])
    result = _dynamics(paths, 3)
    assert result["runs"].tolist() == [2, 2, 1, 3, 1]
    assert result["switches"].tolist() == [2]
    assert result["switch_rate"] == pytest.approx(2 / 6)
    assert result["agreement"] == pytest.approx([4 / 6, 1 / 3, 0, 0])
    np.testing.assert_allclose(result["transitions"], [[0.5, 0.5, 0], [0, 0.75, 0.25], [np.nan] * 3])


def test_ar_probe_decodes_sampled_and_greedy_paths_and_keeps_teacher_forcing_separate():
    data = _windows()
    probe = _probe(codes=True, ar=True, plots=True)
    labels = data[-1].argmax(-1)
    forecast = (data[-1] * 3).log_softmax(-1)
    greedy = torch.zeros_like(forecast).log_softmax(-1)
    codes = torch.zeros((len(labels), 8, 5), dtype=torch.long)
    codes[:, 4:] = 1
    probe.update(*data, forecast, train=True, greedy=greedy)
    probe.fit()
    # A wrong-code teacher-forced prediction must affect only conditional NLL and its gap.
    forced = data[-1].roll(1, dims=-1) * 7
    probe.update(*data, forecast, train=False, greedy=greedy, sampled_codes=codes, teacher_forced=forced)
    scores, images = probe.compute(3)
    assert scores["val_probe_stage5_forecast_macro_f1"] == 1
    assert scores["val_probe_stage5_greedy_macro_f1"] < 0.2
    assert scores["val_probe_arousal_coarse_greedy_night_auroc"] == 0.5
    assert scores["val_codebook_nll"] == pytest.approx(-forecast[0, 0, 0].item())
    assert scores["val_codebook_greedy_nll"] == pytest.approx(np.log(20))
    assert scores["val_codebook_lead3_teacher_forced_nll"] == pytest.approx(
        F.cross_entropy(forced[:, 2], labels[:, 2]).item()
    )
    assert scores["val_codebook_nll_gap"] == pytest.approx(
        scores["val_codebook_nll"] - scores["val_codebook_teacher_forced_nll"]
    )
    assert scores["val_ar_teacher_stage_switch_rate"] == scores["val_ar_annotated_stage_switch_rate"] == 1
    assert scores["val_ar_sampled_stage_switch_rate"] == scores["val_ar_greedy_stage_switch_rate"] == 0
    assert scores["val_ar_sample_stage_disagreement"] == pytest.approx(4 / 7)
    assert {k for k in images if k.startswith("val_probe_ar_")} == {
        "val_probe_ar_trajectories",
        "val_probe_ar_error_accumulation",
        "val_probe_ar_dynamics",
    }
    assert len(images) == 8 and all(i.std() > 1 for i in images.values())
    for flag in vars(probe.cfg.eval_visualizations).values():
        flag.enabled = False
    other, hidden = probe.compute(3)
    assert scores == other and not hidden


def test_ar_code_stage_mapping_uses_only_scored_training_tokens():
    batch, night, future, last, offline = _windows()
    probe = _probe(codes=True, ar=True)
    forecast = offline.log_softmax(-1)
    stages = batch["probe_labels"]
    stages[stages == 0] = -1
    stages[stages == 3] = 4
    probe.update(batch, night, future, last, offline, forecast, train=True, greedy=forecast)
    probe.fit()
    stages[night[:, None], future] = offline.argmax(-1)
    codes = offline.argmax(-1)[:, None].expand(-1, 8, -1)
    probe.update(
        batch,
        night,
        future,
        last,
        offline,
        forecast,
        train=False,
        greedy=forecast,
        sampled_codes=codes,
        teacher_forced=offline,
    )
    assert probe.records[0]["paths"][0].tolist() == [[-1, 1, 2, 4, 4]] * 10
