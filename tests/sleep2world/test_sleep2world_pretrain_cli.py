from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock

import pytest

from sleep2world import pretrain


@pytest.fixture
def pretrain_run(tmp_path, monkeypatch):
    config = Path(__file__).resolve().parents[2] / "configs/sleep2world/sleep2world_large_pretrain.yaml"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RANK", "0")
    args = Namespace(
        config=config,
        version_name="example",
        exp_info="",
        ckpt_path=None,
        pretrain_data_index="index.csv",
        pretrain_preset_path=None,
        batch_size=1,
        num_workers=0,
        val_num_workers=0,
    )
    run_dir = Path("log-pretrain/example-roformer-unsupervised")
    loader = Mock(side_effect=RuntimeError("reached data scan"))
    monkeypatch.setattr(pretrain.pl, "seed_everything", Mock())
    monkeypatch.setattr(pretrain.torch, "set_float32_matmul_precision", Mock())
    monkeypatch.setattr(pretrain, "build_pretrain_dataloaders", loader)
    return args, run_dir, loader


def test_fresh_pretraining_rejects_nonempty_run_before_data_scan(pretrain_run):
    args, run_dir, loader = pretrain_run
    checkpoints = run_dir / "checkpoints"
    checkpoints.mkdir(parents=True)
    checkpoint = checkpoints / "previous.ckpt"
    checkpoint.write_bytes(b"previous run")
    with pytest.raises(FileExistsError, match="already contains files") as error:
        pretrain.sleep2world_pretrain(args)
    for part in (str(run_dir), "--version-name", "--exp-info", "--ckpt-path"):
        assert part in str(error.value)
    loader.assert_not_called()
    assert checkpoint.read_bytes() == b"previous run"
    assert list(run_dir.iterdir()) == [checkpoints]


@pytest.mark.parametrize("case", ["missing", "empty", "child_rank", "resume"])
def test_pretraining_allows_data_scan(pretrain_run, monkeypatch, case):
    args, run_dir, loader = pretrain_run
    if case != "missing":
        run_dir.mkdir(parents=True)
    if case == "empty":
        (run_dir / "checkpoints").mkdir()
    if case == "child_rank":
        (run_dir / "config.yaml").write_text("written by rank zero")
        monkeypatch.setenv("RANK", "1")
    if case == "resume":
        args.ckpt_path = run_dir / "checkpoints/epoch=1.ckpt"
        args.ckpt_path.parent.mkdir()
        args.ckpt_path.touch()
    with pytest.raises(RuntimeError, match="reached data scan"):
        pretrain.sleep2world_pretrain(args)
    loader.assert_called_once()
