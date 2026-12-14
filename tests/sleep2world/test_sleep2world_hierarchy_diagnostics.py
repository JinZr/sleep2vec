import math

import numpy as np
import pytest
import torch

from sleep2world import hierarchy_diagnostics
from sleep2world.hierarchy_diagnostics import SlotDiagnostics, gradient_metrics
from sleep2world.visualization import hierarchy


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
    assert x.grad == 8 and y.grad is None and unused.grad is None
    sum(losses.values()).backward()
    assert x.grad == pytest.approx(6.75)
    assert y.grad == pytest.approx(-2)
    assert unused.grad is None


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
