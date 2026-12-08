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
