from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from sleep2world import build_codebook
from sleep2world.checkpoints import checkpoint_model_config
from sleep2world.codebook import Codebook, file_sha256, fit_codebook, load_frozen_encoder
from sleep2world.codebook_evaluation import (
    TeacherFeatures,
    code_profiles,
    continuous_scores,
    quantization_metrics,
    quantized_scores,
    retention_metrics,
    transition_counts,
)
from sleep2world.config import TokenizerConfig, load_pretrain_config
from sleep2world.data.collate import collate_nights
from sleep2world.pretrain_model import Sleep2worldEncoder, Sleep2worldPretrainModel


@pytest.fixture
def checkpoint(tmp_path):
    path = Path(__file__).resolve().parents[2] / "configs/sleep2world/sleep2world_large_pretrain.yaml"
    cfg = load_pretrain_config(path).model
    model = replace(
        cfg,
        channels=[replace(c, tokenizer=TokenizerConfig("linear", 8), input_dim=4) for c in cfg.channels[:2]],
        backbone=replace(
            cfg.backbone,
            hidden_size=8,
            num_attention_heads=2,
            num_hidden_layers=1,
            config_overrides={"max_position_embeddings": 16, "intermediate_size": 16},
        ),
        projection=replace(cfg.projection, hidden_dim=8, out_dim=4),
        predictor=replace(
            cfg.predictor, hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16
        ),
    )
    state = Sleep2worldPretrainModel(model).state_dict()
    ckpt = {"ema_model." + key: value for key, value in state.items()}
    ckpt.update({"model." + key: torch.zeros_like(value) for key, value in state.items()})
    file = tmp_path / "teacher.ckpt"
    torch.save({"model_config": checkpoint_model_config(model), "state_dict": ckpt}, file)
    return file


def test_codebook_loads_only_frozen_ema_encoder(checkpoint):
    teacher, cfg = load_frozen_encoder(checkpoint)
    assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())
    payload = torch.load(checkpoint, weights_only=True)
    assert "chunk_attention" not in payload["model_config"]["backbone"]
    assert cfg.backbone.chunk_attention is None
    for key, tensor in teacher.state_dict().items():
        assert torch.equal(tensor, payload["state_dict"]["ema_model." + key])
    del payload["state_dict"]["ema_model.embedding_projection.weight"]
    torch.save(payload, checkpoint)
    with pytest.raises(RuntimeError, match="embedding_projection.weight"):
        load_frozen_encoder(checkpoint)
    payload["state_dict"] = {k: v for k, v in payload["state_dict"].items() if k.startswith("model.")}
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="ema_model"):
        load_frozen_encoder(checkpoint)


def test_codebook_l2_assignments_and_checkpoint_binding(tmp_path):
    x = torch.tensor([[1.0, 0.0], [50.0, 0.0], [0.0, 1.0], [0.0, 20.0]])
    book, codes = fit_codebook(x, 2, "l2", encoder_checkpoint_sha256="abc", model_config={}, seed=3)
    assert codes[0] == codes[1] and codes[2] == codes[3] and codes[0] != codes[2]
    file = tmp_path / "codebook.pt"
    book.save(file)
    with pytest.raises(ValueError, match="SHA-256"):
        Codebook.load(file, encoder_checkpoint_sha256="def")
    restored = Codebook.load(file, encoder_checkpoint_sha256="abc")
    assert torch.equal(restored.assign(x.reshape(2, 2, 2)), codes.reshape(2, 2))
    assert restored.cluster_counts.tolist() == [2, 2]
    # Fitted centers can lie inside the unit sphere. Normalizing them changes the nearest code.
    restored.centers = torch.tensor([[0.1, 0.0], [0.8, 0.6]])
    assert restored.assign(torch.tensor([[1.0, 0.0]])).item() == 1


@pytest.mark.parametrize(
    "vectors, auc", [(torch.eye(3), 1.0), (torch.tensor([[1.0, 2.0], [1.0, 0.0], [1.0, -3.0]]), 0.0)]
)
def test_code_profile_fit_equals_explicit_token_ridge_and_keeps_missing_labels_separate(vectors, auc):
    train_ids = torch.tensor([0, 0, 1, 2, 2, 2])
    val_ids = torch.tensor([1, 0, 2, 0])
    train = TeacherFeatures(
        vectors[train_ids],
        {
            "stage5": torch.tensor([0, 1, -1, 3, 4, 3]),
            "ah_event": torch.tensor([1, -1, 0, 1, -1, 1], dtype=torch.int8),
        },
        [2, 4],
    )
    val = TeacherFeatures(
        vectors[val_ids],
        {
            "stage5": torch.tensor([1, 0, -1, 0]),
            "ah_event": torch.tensor([0, 1, -1, 1], dtype=torch.int8),
        },
        [2, 2],
    )
    counts = code_profiles(train_ids, train.labels, 3)
    assert counts["ah_event"].tolist() == [[0, 1], [1, 0], [0, 2]]
    assert counts["stage5"].sum(1).tolist() == [2, 0, 3]
    fitted = quantized_scores(counts, vectors, val_ids)
    torch.testing.assert_close(fitted, continuous_scores(train, val))
    scores = retention_metrics(val, fitted)
    assert scores["ah_event_tokens"] == 3
    assert scores["ah_event_eligible_nights"] == 1
    # With collinear centers, the two positives at -3 pull the slope below zero. One-hot separates all codes.
    assert scores["ah_event_night_auroc"] == auc
    assert scores["stage5_tokens"] == 3


def test_codebook_quality_distinguishes_unoccupied_codes_and_subject_association():
    val = TeacherFeatures(torch.tensor([[2.0, 0.0], [4.0, 0.0], [0.0, 1.0], [0.0, 7.0]]), {}, [2, 2])
    book = Codebook(torch.eye(3, 2), "l2", "hash", {}, 1, 4, torch.tensor([2, 2, 0]))
    result = quantization_metrics(book, val, book.assign(val.x), ["a", "a"], ["one", "two"])
    assert result["val_relative_squared_error"] == 0
    assert result["train_used_fraction"] == pytest.approx(2 / 3)
    assert result["val_effective_codes"] == pytest.approx(2)
    assert np.isnan(result["val_source_ami"])
    assert result["val_subject_ami"] == pytest.approx(1)


def test_codebook_transitions_never_join_different_nights():
    transitions = transition_counts(torch.tensor([0, 1, 0, 1, 0, 0, 0, 1]), [5, 3], 2)
    assert transitions["lag1"].tolist() == [[1, 3], [2, 0]]
    assert transitions["lag4"].tolist() == [[1, 0], [0, 0]]
    assert transitions["lag20"].sum() == transitions["lag60"].sum() == 0


@pytest.fixture
def args(checkpoint, tmp_path):
    config = tmp_path / "grid.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "data": {"max_tokens": 16, "subject_column": "participant"},
                "codebook": {"num_codes": [2, 3], "normalization": ["none", "l2"], "tokens_per_night": 5},
            }
        )
    )
    rows = []
    rng = np.random.default_rng(2)
    for i, n in enumerate([4, 8, 9, 6, 7]):
        signals = {"heartbeat": rng.normal(size=n * 4).astype(np.float32), "stage5": np.arange(n) % 5}
        if i % 2 == 0:
            signals["psg_breath"] = rng.normal(size=n * 4).astype(np.float32)
        ah = np.zeros((n, 30), dtype=np.int8)
        ah[::2, 5] = 1
        ah[0, 6] = -1
        signals["ah_event"] = ah.ravel()
        if i != 4:
            signals["arousal_coarse"] = (np.arange(n * 30) % 60 == 0).astype(np.int8)
        path = tmp_path / f"sample_{i}.npz"
        np.savez(path, **signals)
        rows.append(
            dict(
                split="train" if i < 3 else "val",
                path=path,
                duration=n * 30,
                participant=f"private-{i}",
                source=f"cohort_{i%2}",
            )
        )
    index = tmp_path / "index.csv"
    pd.DataFrame(rows).to_csv(index, index=False)
    return SimpleNamespace(
        config=config,
        pretrained_backbone_path=checkpoint,
        pretrain_data_index=index,
        pretrain_preset_path=None,
        output_dir=tmp_path / "output",
        seed=12345,
        batch_size=2,
        num_workers=0,
        device="cpu",
        devices=1,
        features_dir=None,
        reuse_parts_from=None,
    )


def test_codebook_training_sample_ignores_labels_and_validation_signals(args):
    encoder, model = load_frozen_encoder(args.pretrained_backbone_path)
    config = build_codebook.load_codebook_config(args.config)

    def sample():
        train, val, _, _ = build_codebook._datasets(args, config, model)
        samples = collate_nights([train[i] for i in range(len(train))], train.channel_names)
        return build_codebook.extract_features(
            encoder, [samples], "cpu", split="train", tokens_per_night=5, seed=args.seed
        )

    original = sample()
    assert original.lengths == [4, 5, 5]
    assert all(len(x.unique(dim=0)) == len(x) for x in original.x.split(original.lengths))
    rows = pd.read_csv(args.pretrain_data_index)
    for row in rows.itertuples():
        with np.load(row.path) as npz:
            values = dict(npz)
        values["stage5"][:] = -1
        if row.split == "val":
            values["heartbeat"][:] = 55
        np.savez(row.path, **values)
    after = sample()
    assert torch.equal(after.x, original.x)
    assert (after.labels["stage5"] == -1).all()


def test_codebook_shared_extraction_and_wandb_outputs(args, monkeypatch):
    wb = MagicMock()
    monkeypatch.setattr(build_codebook, "wandb", wb)
    original = Sleep2worldEncoder.encode_night
    batches = []

    def observe(self, batch):
        assert not self.training and not torch.is_grad_enabled()
        assert "views" not in batch
        batches.append(batch["length"].tolist())
        return original(self, batch)

    monkeypatch.setattr(Sleep2worldEncoder, "encode_night", observe)
    build_codebook.build_codebooks(args)
    assert batches == [[4, 8], [9], [6, 7]]
    output = args.output_dir
    manifest = json.loads((output / "success.json").read_text())
    assert manifest["train_tokens"] == 14 and manifest["val_tokens"] == 13
    scores = pd.read_csv(output / "scores.csv")
    assert list(scores.representation).count("continuous") == 1
    assert len(scores) == 1 + 2 * 4
    assert (scores.ah_event_tokens == 11).all() and (scores.arousal_coarse_tokens == 6).all()
    quality = pd.read_csv(output / "quantization.csv")
    assert len(quality) == 4 and "val_subject_ami" in quality
    assert (output / "retention.png").stat().st_size > 0
    for norm in ("none", "l2"):
        for k in (2, 3):
            directory = output / f"{norm}-k{k}"
            book = Codebook.load(
                directory / "codebook.pt", encoder_checkpoint_sha256=file_sha256(args.pretrained_backbone_path)
            )
            assert book.num_fit_tokens == book.cluster_counts.sum() == 14
            assert book.normalization == norm
            assert (directory / "profiles.png").stat().st_size and (directory / "timeline.png").stat().st_size
            profile = pd.read_csv(directory / "profiles.csv")
            assert profile.tokens.sum() == 13 and profile.ah_event_scored.sum() == 11
            with np.load(directory / "transitions.npz") as matrices:
                assert matrices["lag1"].sum() == 11
    wb.login.assert_called_once()
    assert wb.init.call_args.kwargs["project"] == "sleep2world-codebook"
    calls = wb.init.return_value.__enter__.return_value.log.call_args_list
    keys = [key for call in calls for key in call.args[0]]
    assert keys.count("validation/profiles") == 4 and keys.count("validation/timeline") == 4
    assert keys.count("validation/retention") == 1 and keys.count("one_hot/stage5_macro_f1") == 4
    assert "private-" not in str(calls) + str(manifest)
    with pytest.raises(FileExistsError):
        build_codebook.build_codebooks(args)
    assert len(batches) == 3


def test_codebook_rejects_split_overlap_before_encoding(args, monkeypatch):
    rows = pd.read_csv(args.pretrain_data_index)
    rows.loc[3, "path"] = rows.loc[0, "path"]
    rows.to_csv(args.pretrain_data_index, index=False)
    wb = MagicMock()
    monkeypatch.setattr(build_codebook, "wandb", wb)
    with pytest.raises(ValueError, match="overlapping night"):
        build_codebook.build_codebooks(args)
    wb.init.assert_not_called()
    assert not (args.output_dir / "success.json").exists()


def test_codebook_shards_match_one_device_and_refit_without_encoder(args, monkeypatch):
    wb = MagicMock()
    monkeypatch.setattr(build_codebook, "wandb", wb)
    original = args.output_dir
    build_codebook.build_codebooks(args)
    sharded = original.parent / "two-devices"
    args.output_dir = sharded
    args.devices = 2
    build_codebook.build_codebooks(args)
    cache = sharded / "features"
    manifest = json.loads((cache / "manifest.json").read_text())
    reference = json.loads((original / "features/manifest.json").read_text())
    assert "private-" not in str(manifest) and str(original.parent) not in str(manifest)
    assert [p["nights"] for p in manifest["shards"]["train"]] == [2, 1]
    assert [p["nights"] for p in manifest["shards"]["val"]] == [2]
    for split in ("train", "val"):
        expected = build_codebook._read_features(original / "features", reference, split)
        actual = build_codebook._read_features(cache, manifest, split)
        assert expected.lengths == actual.lengths
        assert torch.equal(expected.x, actual.x)
        for name in expected.labels:
            assert torch.equal(expected.labels[name], actual.labels[name])
    for file in ("scores.csv", "quantization.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(original / file), pd.read_csv(sharded / file))
    assert wb.init.call_count == 2
    args.devices = 1
    args.output_dir = original.parent / "refit"
    args.features_dir = cache
    args.pretrain_data_index.unlink()
    args.pretrain_data_index = None
    cfg = yaml.safe_load(args.config.read_text())
    cfg["codebook"]["num_codes"] = [2]
    args.config.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(build_codebook, "load_frozen_encoder", MagicMock(side_effect=AssertionError))
    build_codebook.build_codebooks(args)
    scores = pd.read_csv(sharded / "scores.csv")
    pd.testing.assert_frame_equal(
        pd.read_csv(args.output_dir / "scores.csv"), scores[scores.num_codes != 3].reset_index(drop=True)
    )
    assert json.loads((args.output_dir / "success.json").read_text())["features_sha256"] == file_sha256(
        cache / "manifest.json"
    )


def test_codebook_rejects_incompatible_or_incomplete_cache(args, monkeypatch):
    monkeypatch.setattr(build_codebook, "wandb", MagicMock())
    build_codebook.build_codebooks(args)
    args.features_dir = args.output_dir / "features"
    args.pretrain_data_index = None
    args.output_dir = args.output_dir.parent / "invalid"
    args.seed += 1
    with pytest.raises(ValueError, match="seed"):
        build_codebook.build_codebooks(args)
    args.seed -= 1
    original = args.config.read_text()
    cfg = yaml.safe_load(original)
    cfg["codebook"]["tokens_per_night"] += 1
    args.config.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="tokens_per_night"):
        build_codebook.build_codebooks(args)
    args.config.write_text(original)
    with (args.features_dir / "train-0.pt").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        build_codebook.build_codebooks(args)
    assert not (args.output_dir / "success.json").exists()
    (args.features_dir / "manifest.json").unlink()
    args.output_dir = args.output_dir.parent / "incomplete"
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        build_codebook.build_codebooks(args)


def test_reuse_verified_parts_after_interruption(args, monkeypatch):
    monkeypatch.setattr(build_codebook, "wandb", MagicMock())
    monkeypatch.setattr(build_codebook, "_BATCHES_PER_PART", 1)
    root = args.output_dir.parent
    original = Sleep2worldEncoder.encode_night
    calls = []

    def interrupt(self, batch):
        calls.append(batch["length"].tolist())
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return original(self, batch)

    monkeypatch.setattr(Sleep2worldEncoder, "encode_night", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        build_codebook.build_codebooks(args)
    cache = args.output_dir / "features"
    progress = json.loads((cache / "progress.json").read_text())
    assert progress["completed"] == {"train-0.pt": file_sha256(cache / "train-0.pt")}
    assert not (cache / "manifest.json").exists() and not (args.output_dir / "success.json").exists()
    (cache / "train-1.tmp").write_bytes(b"incomplete")
    args.reuse_parts_from = cache
    args.output_dir = root / "recovered"
    build_codebook.build_codebooks(args)
    assert calls == [[4, 8], [9], [9], [6, 7]]
    assert sorted(json.loads((args.output_dir / "features/progress.json").read_text())["completed"]) == [
        "train-0.pt",
        "train-1.pt",
        "val-0.pt",
    ]
    assert file_sha256(args.output_dir / "features/train-0.pt") == progress["completed"]["train-0.pt"]
    assert not (cache / "manifest.json").exists()
    args.reuse_parts_from = None
    args.output_dir = root / "fresh"
    build_codebook.build_codebooks(args)
    for name in ("scores.csv", "quantization.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(args.output_dir / name), pd.read_csv(root / "recovered" / name))
    args.reuse_parts_from = cache
    args.output_dir = root / "incompatible"
    args.seed += 1
    with pytest.raises(ValueError, match="extraction settings"):
        build_codebook.build_codebooks(args)
    args.seed -= 1
    args.output_dir = root / "corrupt"
    with (cache / "train-0.pt").open("ab") as stream:
        stream.write(b"damage")
    with pytest.raises(ValueError, match="SHA-256"):
        build_codebook.build_codebooks(args)
    assert not (args.output_dir / "success.json").exists()


@pytest.mark.parametrize("variant", ["continuous", "k256", "ar_k256"])
def test_frozen_predictor_run_saves_reloadable_weights_and_logs_matched_probes(args, monkeypatch, variant):
    from sleep2world import train_predictor
    from sleep2world.modules.predictor import AutoregressivePredictor, LatentPredictor

    ar = variant == "ar_k256"
    discrete = variant != "continuous"

    root = Path(__file__).resolve().parents[2] / "configs/sleep2world"
    cfg = yaml.safe_load((root / f"sleep2world_predictor_{variant}.yaml").read_text())
    cfg["model"]["predictor"].update(hidden_size=8, num_attention_heads=2, num_hidden_layers=1, intermediate_size=16)
    cfg["data"].update(max_tokens=16, context_tokens=[2, 4], future_tokens=2)
    cfg["probe"]["predictor"].update(context_tokens=2, lead_tokens=[1, 2])
    args.codebook_path = None
    teacher_hash = file_sha256(args.pretrained_backbone_path)
    if discrete:
        cfg["loss"]["num_codes"] = 3
        args.codebook_path = args.config.parent / "book.pt"
        Codebook(torch.eye(3, 8), "l2", teacher_hash, {"backbone": {"hidden_size": 8}}, 2, 3, torch.ones(3)).save(
            args.codebook_path
        )
    args.config.write_text(yaml.safe_dump(cfg))
    vars(args).update(
        epochs=1,
        encoder_batch_size=4 if ar else None,
        lr=0.001,
        warmup_steps=0,
        weight_decay=0.01,
        precision="32-true",
        wandb_mode="disabled",
        wandb_project="test",
    )
    wb = MagicMock()
    monkeypatch.setattr(train_predictor, "wandb", wb)
    train_predictor.train_predictor(args, device="cpu")
    result = json.loads((args.output_dir / "success.json").read_text())
    assert result["global_step"] == 2
    assert result["encoder_checkpoint_sha256"] == teacher_hash
    ckpt = torch.load(args.output_dir / "checkpoints/epoch=01-step=2.ckpt", weights_only=True)
    model = train_predictor.load_predictor_config(args.config).model
    if ar:
        predictor = AutoregressivePredictor(8, model.predictor, "eager", 16, 3)
    else:
        predictor = LatentPredictor(8, model.predictor, "eager", 16)
        if discrete:
            predictor.out_proj = torch.nn.Linear(8, 3)
    assert ckpt["config"]["model"]["generation"] == cfg["model"]["generation"]
    predictor.load_state_dict(ckpt["predictor"], strict=True)
    row = pd.read_csv(args.output_dir / "metrics.csv").iloc[0]
    assert row.val_windows == 7 and np.isfinite(row.val_loss)
    assert row.val_probe_stage5_scored_tokens == 14
    metrics = wb.init.return_value.__enter__.return_value.log.call_args.args[0]
    assert metrics["val_loss"] == pytest.approx(row.val_loss)
    assert metrics["val_probe_stage5_forecast_macro_f1"] == pytest.approx(row.val_probe_stage5_forecast_macro_f1)
    assert len(list(args.output_dir.glob("*.png"))) == wb.Image.call_count == (8 if ar else 5 if discrete else 3)
    if ar:
        assert row.val_loss == pytest.approx(row.val_codebook_nll)
        assert row.val_codebook_lead1_nll == pytest.approx(row.val_codebook_lead1_teacher_forced_nll)
        assert row.val_codebook_nll != pytest.approx(row.val_codebook_teacher_forced_nll)
        assert "val_probe_stage5_greedy_macro_f1" in metrics
    with pytest.raises(FileExistsError):
        train_predictor.train_predictor(args, device="cpu")
