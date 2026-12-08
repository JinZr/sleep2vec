from __future__ import annotations

import importlib

import pytest
import torch
import torch.nn as nn


class _Trainer:
    estimated_stepping_batches = 100


@pytest.mark.parametrize("package", ["sleep2vec", "sleep2vec2", "sleep2expert"])
def test_ema_copy_tracks_student_batchnorm_statistics(package: str) -> None:
    ema_module = importlib.import_module(f"{package}.averagings.ema")
    config_module = importlib.import_module(f"{package}.config")

    torch.manual_seed(0)
    student = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3))
    cfg = config_module.ModelAveragingConfig(name="ema", params={"enabled": True, "base_momentum": 0.9})
    averager = ema_module.EmaModelAverager(cfg, student)
    averager.on_fit_start(_Trainer())

    student.train()
    for step in range(5):
        student(torch.randn(16, 4) * 3 + 5)
        averager.on_train_batch_end(trainer=_Trainer(), global_step=step)

    student_bn = student[1]
    ema_bn = averager.averaged_model[1]
    # The EMA copy is only forwarded in eval mode, so its running statistics must come from the student.
    assert int(student_bn.num_batches_tracked) == 5
    torch.testing.assert_close(ema_bn.running_mean, student_bn.running_mean)
    torch.testing.assert_close(ema_bn.running_var, student_bn.running_var)
    assert int(ema_bn.num_batches_tracked) == 5


class _SteppedTrainer:
    estimated_stepping_batches = 100

    def __init__(self, global_step: int) -> None:
        self.global_step = global_step


def _build_averager(package: str, name: str, student: nn.Module):
    module = importlib.import_module(f"{package}.averagings.{'ema' if name == 'ema' else 'running_mean'}")
    config_module = importlib.import_module(f"{package}.config")
    params = {"enabled": True, "base_momentum": 0.9} if name == "ema" else {"enabled": True, "average_period": 1}
    cfg = config_module.ModelAveragingConfig(name=name, params=params)
    cls = module.EmaModelAverager if name == "ema" else module.RunningAverageModelAverager
    return cls(cfg, student)


def _run_batches(package: str, name: str, batch_steps: list[int], *, start_step: int = 0) -> nn.Module:
    """Feed batch-end hooks; the student weights only change when global_step advances (an optimizer step)."""
    student = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        student.weight.fill_(0.0)
    averager = _build_averager(package, name, student)
    averager.on_fit_start(_SteppedTrainer(0))
    averager.on_train_start(_SteppedTrainer(start_step))
    for global_step in batch_steps:
        with torch.no_grad():
            student.weight.fill_(float(global_step))
        averager.on_train_batch_end(trainer=_SteppedTrainer(global_step), global_step=global_step)
    return averager.averaged_model


@pytest.mark.parametrize("name", ["ema", "running_mean"])
@pytest.mark.parametrize("package", ["sleep2vec", "sleep2vec2", "sleep2expert"])
def test_averager_updates_once_per_optimizer_step_under_gradient_accumulation(package: str, name: str) -> None:
    # accumulate_grad_batches=3: global_step only advances on every third batch.
    accumulated = _run_batches(package, name, [0, 0, 1, 1, 1, 2, 2, 2, 3])
    stepwise = _run_batches(package, name, [1, 2, 3])

    torch.testing.assert_close(accumulated.weight, stepwise.weight)
    assert not torch.equal(stepwise.weight, torch.zeros_like(stepwise.weight))


@pytest.mark.parametrize("name", ["ema", "running_mean"])
@pytest.mark.parametrize("package", ["sleep2vec", "sleep2vec2", "sleep2expert"])
def test_averager_does_not_update_before_first_optimizer_step_after_resume(package: str, name: str) -> None:
    # Resumed at optimizer step 10 with accumulation: batches before the next step must not touch the average.
    before_step = _run_batches(package, name, [10, 10], start_step=10)
    torch.testing.assert_close(before_step.weight, torch.zeros_like(before_step.weight))

    resumed = _run_batches(package, name, [10, 10, 11], start_step=10)
    direct = _run_batches(package, name, [11], start_step=10)
    torch.testing.assert_close(resumed.weight, direct.weight)
