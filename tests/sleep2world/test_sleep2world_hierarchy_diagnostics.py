import math

import numpy as np
import pytest
import torch

from sleep2world import hierarchy_diagnostics
from sleep2world.hierarchy_diagnostics import (
    SlotDiagnostics,
    TemporalDiagnostics,
    WaveformDiagnostics,
    gradient_metrics,
)
from sleep2world.visualization import cls, hierarchy


def test_temporal_diagnostics_keep_physical_lags_exclude_padding_and_center_each_night(monkeypatch):
    # The four valid pairs all start at zero. The rest are separated by masked gaps.
    positions = torch.tensor([[0, 1, 6, 30, 180, 0], [0, 1, 2, 3, 0, 0]])
    student = torch.tensor(
        [
            [[3, 0], [1, 0], [3, 0], [1, 0], [3, 0], [100, 100]],
            [[9, 8], [7, 8], [8, 9], [8, 7], [100, 100], [100, 100]],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    teacher = torch.full((2, 181, 2), 10.0)
    teacher[1, 4:] = -10
    penalty = torch.tensor([0.2, 0.4])
    pooled = TemporalDiagnostics("cpu")
    pooled.update(student, positions, [5, 4], teacher, [181, 4], penalty)
    metrics = pooled.metrics()
    assert all(not v.requires_grad for v in metrics.values())
    assert metrics["val_temporal_variance_loss"] == pytest.approx(0.3)
    assert metrics["val_temporal_student_effective_rank"] == pytest.approx(1.5)
    assert metrics["val_temporal_teacher_effective_rank"] == 0
    assert metrics["val_teacher_sigma_mean"] == 0
    assert metrics["val_student_sigma_mean"] == pytest.approx((math.sqrt(0.96) / 2 + math.sqrt(0.5)) / 2)
    for lag, value in ((60, 1), (300, -1), (1800, 1)):
        assert metrics[f"val_temporal_student_raw_cosine_{lag}s"] == pytest.approx(1)
        assert metrics[f"val_temporal_student_centered_cosine_{lag}s"] == pytest.approx(value)
        assert f"val_temporal_teacher_centered_cosine_{lag}s" not in metrics
    assert metrics["val_temporal_student_centered_cosine_10s"] == pytest.approx((-1 - 2 / 3) / 2)

    local, remote = TemporalDiagnostics("cpu"), TemporalDiagnostics("cpu")
    local.update(student[:1], positions[:1], [5], teacher[:1], [181], penalty[:1])
    remote.update(student[1:], positions[1:], [4], teacher[1:], [4], penalty[1:])
    monkeypatch.setattr(hierarchy_diagnostics, "is_torch_distributed_ready", lambda: True)
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda t: t.add_(remote.loss if t.ndim == 1 else remote.totals)
    )
    torch.testing.assert_close(local.metrics(), metrics)

    monkeypatch.setattr(cls, "_rgb", lambda fig: fig)
    sigma, rank, raw, centered, _ = cls.temporal_image(metrics, gamma=0.2).axes
    assert sigma.lines[0].get_xdata()[0] == 0.2
    assert rank.patches[0].get_width() == 1.5
    assert raw.images[0].get_array()[0, 3] == 1
    values = centered.images[0].get_array()
    np.testing.assert_allclose(values[0], [-5 / 6, 1, -1, 1])
    assert values.mask[1].all()


def test_two_second_diagnostics_use_five_tokens_for_ten_seconds():
    pooled = TemporalDiagnostics("cpu", token_seconds=2)
    states = torch.tensor([[[1.0], [-1.0], [-1.0], [-1.0], [-1.0], [1.0]]])
    pooled.update(states, torch.arange(6)[None], [6], states, [6], None)
    values = pooled.metrics()
    for role in ("student", "teacher"):
        assert values[f"val_temporal_{role}_raw_cosine_10s"] == 1
        assert f"val_temporal_{role}_raw_cosine_60s" not in values


def test_slot_statistics_ignore_padding_and_between_night_offsets(monkeypatch):
    first = torch.tensor([[2, 0], [-2, 0], [0, 1], [0, -1]], dtype=torch.float32)
    hidden = torch.stack((torch.cat([first, -first, torch.ones_like(first)], -1), torch.full((4, 6), 90.0)))
    hidden[1, 1:] = 10000
    lengths = torch.tensor([4, 1])
    pooled = SlotDiagnostics(3, 2, "cpu")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        pooled.update(hidden.requires_grad_(), lengths)
    metrics = pooled.metrics()
    assert metrics["val_slot_cosine_1_2"] == pytest.approx(-3 / 5)
    assert metrics["val_slot_1_variance"] == pytest.approx(1)
    rank = math.exp(-0.8 * math.log(0.8) - 0.2 * math.log(0.2))
    assert metrics["val_slot_2_effective_rank"] == pytest.approx(rank)
    assert metrics["val_slot_3_variance"] == 0
    assert metrics["val_slot_3_effective_rank"] == 0
    assert not any(v.requires_grad for v in metrics.values())

    local, remote = (SlotDiagnostics(3, 2, "cpu") for _ in range(2))
    local.update(hidden[:1], lengths[:1])
    remote.update(hidden[1:], lengths[1:])
    remote_stats = {v.shape: v for v in (remote.count, remote.scatter, remote.cosine)}
    monkeypatch.setattr(hierarchy_diagnostics, "is_torch_distributed_ready", lambda: True)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda t: t.add_(remote_stats[t.shape]))
    torch.testing.assert_close(local.metrics(), metrics)


def test_gradient_cosines_preserve_disconnected_parameters_and_optimizer_gradients():
    x, y, unused = [torch.tensor(1.0, requires_grad=True) for _ in range(3)]
    x.grad = torch.tensor(8.0)
    common = 3 * x + 4 * y
    losses = dict(local=0.25 * common, observation=x, alignment=-common, state=y, future=0 * common)
    stats = gradient_metrics(losses, iter([x, y, unused]))
    assert stats["train_grad_norm_local"] == pytest.approx(1.25)
    assert stats["train_grad_cosine_local_observation"] == pytest.approx(0.6)
    assert stats["train_grad_cosine_local_alignment"] == pytest.approx(-1)
    assert stats["train_grad_cosine_observation_state"] == 0
    assert stats["train_grad_norm_future"] == 0
    assert stats["train_grad_cosine_state_future"].isnan()
    separate = gradient_metrics(losses, [x], backbone=[y, unused])
    assert separate["train_grad_norm_local"] == pytest.approx(0.75)
    assert separate["train_grad_norm_backbone_local"] == pytest.approx(1.0)
    assert separate["train_grad_cosine_backbone_local_alignment"] == pytest.approx(-1)
    assert separate["train_grad_norm_backbone_observation"] == 0
    assert separate["train_grad_cosine_backbone_observation_state"].isnan()
    assert x.grad == 8 and y.grad is None and unused.grad is None
    sum(losses.values()).backward()
    assert x.grad == pytest.approx(6.75)
    assert y.grad == pytest.approx(-2)
    assert unused.grad is None


def test_waveform_metrics_pool_samples_across_ranks_then_average_present_channels(monkeypatch):
    local, remote = (WaveformDiagnostics(["breath", "heartbeat", "eeg"], "cpu", plot=True) for _ in range(2))
    target = torch.tensor([[0.0, 3, 2, 3], [4.0, 0, 2, 3], [0.0, 1, 2, 0]])
    mask = torch.tensor([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=torch.bool)
    prediction = torch.zeros_like(target)
    prediction[0, 1] = 2
    local.update("breath", prediction[:1], target[:1], mask[:1])
    remote.update("breath", prediction[1:], target[1:], mask[1:])
    pulse = torch.tensor([[0.0, 2, 1, 3]])
    remote.update("heartbeat", pulse, pulse, torch.tensor([[False, True, True, False]]))
    monkeypatch.setattr(hierarchy_diagnostics, "get_rank_world_size", lambda: (0, 2))
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda x: x.add_(torch.stack(list(remote.totals.values()))))

    def gather(examples, outputs, dst):
        assert dst == 0
        outputs[:] = [examples, remote.examples]

    monkeypatch.setattr(torch.distributed, "gather_object", gather)
    results = local.metrics(difference_weight=0.25)
    assert set(local.examples) == {"breath", "heartbeat"}
    np.testing.assert_array_equal(local.examples["breath"][0], target[0])
    assert results["val_waveform_breath_mae"] == pytest.approx(5 / 3)
    assert results["val_waveform_breath_diff_mae"] == pytest.approx(6 / 4)
    assert results["val_waveform_breath_variance_ratio"] == pytest.approx(4 / 13)
    # Interior interpolation and the two edge holds miss by 2, 4 and 2 respectively.
    assert results["val_waveform_breath_skill"] == pytest.approx(1 - 5 / 8)
    assert results["val_waveform_heartbeat_skill"] == 1
    assert results["val_waveform_loss"] == pytest.approx((4 / 3 + 0.25 * 6 / 4) / 2)
    assert not any("eeg" in key for key in results)


def test_monitoring_images_display_actual_objectives_and_undefined_angles(monkeypatch):
    figures = []
    render = hierarchy._rgb

    def capture(fig):
        figures.append(fig)
        return render(fig)

    monkeypatch.setattr(hierarchy, "_rgb", capture)
    slots = SlotDiagnostics(2, 1, "cpu")
    slots.update(torch.tensor([[[1, -1], [0, 1]]]), torch.tensor([2]))
    values = slots.metrics()
    values.update(
        val_local_loss=0.2, val_observation_loss=0.8, val_contrastive_loss=3, val_state_loss=1, val_future_loss=2
    )
    slot_image = hierarchy.render_hierarchy(2, values)
    np.testing.assert_allclose(figures[0].axes[0].images[0].get_array(), [[0.5, -0.5], [-0.5, 1]])
    assert [p.get_width() for p in figures[0].axes[-1].patches] == [0.2, 0.8, 3, 1, 2]
    x = torch.tensor(1.0, requires_grad=True)
    stats = gradient_metrics(dict(local=x, observation=-x, alignment=3 * x, state=x, future=0 * x), [x])
    gradient_image = hierarchy.render_gradients(2, stats)
    matrix = figures[1].axes[0].images[0].get_array()
    assert matrix[0, 1] == matrix[1, 0] == -1
    assert matrix.mask[-1].all()
    for image in (slot_image, gradient_image):
        assert image.dtype == np.uint8 and image.shape[-1] == 3 and np.ptp(image) > 0


def test_single_slot_plots_waveform_loss_and_gradients_without_self_cosine(monkeypatch):
    monkeypatch.setattr(hierarchy, "_rgb", lambda fig: fig)
    values = dict(
        val_slot_1_variance=0.15,
        val_slot_1_effective_rank=25,
        val_local_loss=0.2,
        val_observation_loss=0.8,
        val_contrastive_loss=3,
        val_state_loss=1,
        val_future_loss=2,
        val_waveform_loss=0.45,
    )
    stats = hierarchy.render_hierarchy(2, values)
    assert [ax.get_title() for ax in stats.axes] == ["Temporal variance", "Effective rank", "Unweighted losses"]
    assert stats.axes[-1].get_yticklabels()[-1].get_text() == "Waveform"
    assert stats.axes[-1].patches[-1].get_width() == 0.45
    x = torch.tensor(1.0, requires_grad=True)
    losses = dict(local=x, observation=x, alignment=x, state=x, future=x, waveform=-2 * x)
    angles, norms = hierarchy.render_gradients(2, gradient_metrics(losses, [x])).axes
    assert norms.get_yticklabels()[-1].get_text() == "Waveform"
    assert norms.patches[-1].get_width() == 2
    np.testing.assert_allclose(angles.images[0].get_array()[-1], [-1, -1, -1, -1, -1, 1])


def test_waveform_plots_keep_native_sample_times_and_reconstruct_only_the_gap(monkeypatch):
    monkeypatch.setattr(hierarchy, "_rgb", lambda fig: fig)
    samples = np.arange(120)
    mask = samples == 24
    high_rate = np.arange(3840)
    examples = {
        "breath": (samples, -samples, mask),
        "ecg_original": (high_rate, -high_rate, (high_rate >= 128) & (high_rate < 160)),
    }
    overview = hierarchy.render_waveforms(1, examples)
    zoom = hierarchy.render_waveforms(1, examples, zoom=True)
    for ax, detail, (name, (target, prediction, masked)) in zip(
        overview.axes, zoom.axes, examples.items(), strict=True
    ):
        assert ax.get_ylabel() == name
        assert ax.get_xlim() == (0, 30)
        truth, estimate = ax.lines
        np.testing.assert_array_equal(truth.get_ydata(), target)
        np.testing.assert_allclose(np.diff(truth.get_xdata()), 30 / len(target))
        np.testing.assert_array_equal(estimate.get_ydata(), prediction[masked])
        np.testing.assert_array_equal(estimate.get_xdata(), truth.get_xdata()[masked])
        np.testing.assert_array_equal(detail.lines[1].get_ydata(), prediction[masked])
        assert masked.sum() < len(detail.lines[0].get_ydata()) < len(target)
        start, end = detail.get_xlim()
        assert start < estimate.get_xdata()[0] <= estimate.get_xdata()[-1] < end
    assert overview.axes[0].lines[1].get_marker() == "o"
    assert zoom.axes[0].lines[1].get_marker() == "o"


def test_waveform_metrics_keep_channel_order_signed_skill_and_undefined_values(monkeypatch):
    monkeypatch.setattr(hierarchy, "_rgb", lambda fig: fig)
    channels = ["heartbeat", "breath"]
    values = {
        f"val_waveform_{name}_{key}": value
        for name, scores in zip(channels, [(0.2, 0.1, np.nan, -0.25), (0.5, 0.3, 1.3, 0.125)], strict=True)
        for key, value in zip(("mae", "diff_mae", "variance_ratio", "skill"), scores, strict=True)
    }
    mae, diff, ratio, skill = hierarchy.render_waveform_metrics(3, values, channels).axes
    assert [tick.get_text() for tick in mae.get_yticklabels()] == channels
    assert [p.get_width() for p in mae.patches] == [0.2, 0.5]
    assert [p.get_width() for p in diff.patches] == [0.1, 0.3]
    assert [t.get_text() for t in ratio.texts] == ["—", "1.3"]
    assert [t.get_text() for t in skill.texts] == ["-25.0%", "+12.5%"]


def test_cls_alignment_plot_keeps_pair_counts_and_distinguishes_exact_matches_from_missing(monkeypatch):
    monkeypatch.setattr(cls, "_rgb", lambda fig: fig)
    projected = torch.tensor([[[2, 2], [2, 2]], [[0, 0], [2, 0]], [[0, 0], [2, 2]]], dtype=torch.float32)
    channels = torch.tensor([[0, 1], [1, 0], [1, 0]])
    ax = cls.cls_alignment_image(projected, channels, ["breath", "heartbeat"]).axes[0]
    matrix = ax.images[0].get_array()
    assert matrix.mask.diagonal().all()
    assert matrix[0, 1] == 0 and matrix[1, 0] == 0.75
    assert [t.get_text() for t in ax.texts] == ["—\nn=0", "0\nn=1", "0.75\nn=2", "—\nn=0"]


def test_sigreg_plot_uses_both_views_and_keeps_tail_probability(monkeypatch):
    monkeypatch.setattr(cls, "_rgb", lambda fig: fig)
    projected = torch.tensor([[[-1, 1], [-6, 1]], [[-1, 1], [1, 6]]], dtype=torch.float32)
    left, right = cls.sigreg_image(projected).axes
    assert left.get_title().endswith("0.00")
    assert right.get_title().endswith("3.00")
    for ax, mass in ((left, 1), (right, 0.5)):
        histogram = ax.patches[0].get_data()
        assert histogram.values @ np.diff(histogram.edges) == pytest.approx(mass)
        assert ax.lines[0].get_ydata().max() == pytest.approx(1 / math.sqrt(2 * math.pi))


def test_prediction_plots_keep_gaps_shared_scale_and_all_feature_errors(monkeypatch):
    monkeypatch.setattr(cls, "_rgb", lambda fig: fig)
    target = torch.zeros(2, 33)
    prediction = target.clone()
    target[:, 0] = torch.tensor([1, 2])
    prediction[1, -1] = 31
    for future, positions, times in ((False, [40, 43], [405, 435]), (True, [40, 41], [5, 15])):
        axes = cls.prediction_image(prediction, target, torch.tensor(positions), future=future, token_seconds=10).axes
        teacher, student = (ax.images[0] for ax in axes[:2])
        assert teacher.get_clim() == student.get_clim() == (-2, 2)
        np.testing.assert_allclose(teacher.get_array()[0, [0, -1]], [1, 2])
        if not future:
            assert student.get_array().mask[:, 1:3].all()
        np.testing.assert_allclose(axes[2].collections[0].get_offsets(), [[times[0], 1 / 33], [times[1], 1]])
