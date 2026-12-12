from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn.functional as F

from sleep2world.codebook import Codebook
from sleep2world.config import load_predictor_config
from sleep2world.predictor_probe import PredictorProbe, _night_ranking


def _probe(codes=False, plots=False):
    root = Path(__file__).resolve().parents[2] / "configs/sleep2world"
    name = "k256" if codes else "continuous"
    cfg = load_predictor_config(root / f"sleep2world_predictor_{name}.yaml")
    cfg.data.future_tokens = 5
    cfg.probe.forecast.lead_tokens = [1, 3, 5]
    cfg.probe.forecast.context_tokens = 10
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
