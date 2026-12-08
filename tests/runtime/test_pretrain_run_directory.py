from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

PACKAGES = ("sleep2vec", "sleep2vec2", "sleep2expert")
RUN_DIR = Path("log-pretrain/v1-dense-unsupervised")


class _StopAfterRunDirectory(Exception):
    pass


def _patch_pretrain(monkeypatch: pytest.MonkeyPatch, package: str) -> list[Path]:
    module = importlib.import_module(f"{package}.pretrain")
    persisted: list[Path] = []
    bundle = SimpleNamespace(
        model=None,
        loss=None,
        averaging=None,
        data=SimpleNamespace(mask_rate=0.0, max_tokens=8),
    )

    def apply_model_config_args(args, model_config, *, set_backbone_arch):
        args.backbone_arch = "dense"

    def persist_run_config_and_args(args, exp_dir):
        persisted.append(Path(exp_dir))

    def get_pretrain_dataloader(args):
        raise _StopAfterRunDirectory

    monkeypatch.setattr(module, "load_pretrain_config", lambda path: bundle)
    monkeypatch.setattr(module, "apply_model_config_args", apply_model_config_args)
    monkeypatch.setattr(module, "apply_data_backend_args", lambda args, data, preset_attr: None)
    monkeypatch.setattr(module, "persist_run_config_and_args", persist_run_config_and_args)
    monkeypatch.setattr(module, "get_pretrain_dataloader", get_pretrain_dataloader)
    return persisted


def _fresh_run_args() -> argparse.Namespace:
    return argparse.Namespace(config=Path("config.yaml"), ckpt_path=None, version_name="v1", exp_info="")


@pytest.mark.parametrize("package", PACKAGES)
def test_fresh_pretrain_rejects_run_directory_with_files_before_persisting(
    package: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for name in ("RANK", "SLURM_PROCID", "LOCAL_RANK", "SLURM_LOCALID"):
        monkeypatch.delenv(name, raising=False)
    persisted = _patch_pretrain(monkeypatch, package)
    (RUN_DIR / "checkpoints").mkdir(parents=True)
    (RUN_DIR / "cli_args.yaml").write_text("previous: run\n")

    with pytest.raises(FileExistsError, match="already contains files"):
        importlib.import_module(f"{package}.pretrain").sleep2vec_pretrain(_fresh_run_args())

    assert persisted == []
    assert (RUN_DIR / "cli_args.yaml").read_text() == "previous: run\n"


@pytest.mark.parametrize("package", PACKAGES)
def test_fresh_pretrain_accepts_directories_created_by_concurrent_ranks(
    package: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for name in ("RANK", "SLURM_PROCID", "LOCAL_RANK", "SLURM_LOCALID"):
        monkeypatch.delenv(name, raising=False)
    persisted = _patch_pretrain(monkeypatch, package)
    (RUN_DIR / "checkpoints").mkdir(parents=True)

    # The run directory is persisted before the (expensive) dataloaders are built.
    with pytest.raises(_StopAfterRunDirectory):
        importlib.import_module(f"{package}.pretrain").sleep2vec_pretrain(_fresh_run_args())

    assert persisted == [RUN_DIR]


@pytest.mark.parametrize("package", PACKAGES)
def test_non_zero_rank_reenters_populated_run_directory(
    package: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for name in ("RANK", "SLURM_PROCID", "SLURM_LOCALID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LOCAL_RANK", "1")
    persisted = _patch_pretrain(monkeypatch, package)
    (RUN_DIR / "checkpoints").mkdir(parents=True)
    (RUN_DIR / "cli_args.yaml").write_text("written: by rank zero\n")

    with pytest.raises(_StopAfterRunDirectory):
        importlib.import_module(f"{package}.pretrain").sleep2vec_pretrain(_fresh_run_args())

    assert persisted == [RUN_DIR]
