import importlib
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pytorch_lightning")

RUNTIME_PACKAGES = ("sleep2vec", "sleep2vec2", "sleep2expert")
HEAD_KEY = "model.head.mlp.1.weight"


class _StopAfterTest(Exception):
    pass


def _bundle(package_name, ema):
    cfg = importlib.import_module(f"{package_name}.config")
    model = cfg.ModelConfig(
        channels=[cfg.ChannelConfig(name="ppg", input_dim=8, tokenizer=cfg.TokenizerConfig(name="linear", out_dim=16))],
        backbone=cfg.BackboneConfig(
            name="roformer",
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            vocab_size=1,
            config_overrides={"intermediate_size": 32, "max_position_embeddings": 16},
        ),
        projection=cfg.ProjectionConfig(name="simclr", enabled=True, hidden_dim=16, out_dim=8),
        cls=cfg.ClsConfig(downstream="tokens", embedding_type=None),
        head=cfg.HeadConfig(
            name="classification",
            channel_agg=cfg.ChannelAggConfig(name="mean"),
            temporal_agg=cfg.TemporalAggConfig(name="mean"),
            hidden_dim=8,
            dropout=0.0,
        ),
    )
    finetune = cfg.FinetuneConfig(
        tuning=cfg.FinetuneTuningConfig(
            preset="full",
            groups={
                name: cfg.FinetuneGroupConfig(train=train, lr_scale=scale)
                for name, (train, scale) in cfg._FINETUNE_TUNING_PRESETS["full"].items()
            },
        ),
        layer_mix=cfg.LayerMixConfig(enabled=True, layer_indices=[1, 2]),
        task=cfg.TaskConfig(
            type="classification", output_dim=2, is_seq=False, monitor="val_sex_acc", monitor_mod="max"
        ),
    )
    averaging = cfg.ModelAveragingConfig(name="ema", params={"enabled": True, "use_for_eval": True}) if ema else None
    return SimpleNamespace(model=model, finetune=finetune, averaging=averaging)


def _fill_args(args):
    args.device = "cpu"
    args.label_name = "sex"
    args.output_dim = 2
    args.is_classification = True
    args.is_seq = False
    args.pretrained_backbone_path = None
    args.init_checkpoint_path = None
    args.print_diagnostics = False
    args.diagnostics_steps = 5
    return args


def _save_checkpoints(tmp_path, package_name, *, stored_ema, drop_key=None):
    """Two epochs: student weights 1 and 3, EMA weights 5 and 7 when stored."""
    module_cls = importlib.import_module(f"{package_name}.sleep2vec_finetuning").Sleep2vecFinetuning
    bundle = _bundle(package_name, stored_ema)
    module = module_cls(
        _fill_args(SimpleNamespace()), bundle.model, finetune_config=bundle.finetune, averaging_config=bundle.averaging
    )
    state = module.state_dict()
    assert HEAD_KEY in state
    assert any(key.startswith("ema_model.") for key in state) == stored_ema
    for epoch in range(2):
        checkpoint = {
            "state_dict": {
                key: torch.full_like(value, (5 if key.startswith("ema_model.") else 1) + 2 * epoch)
                for key, value in state.items()
                if key != drop_key
            }
        }
        module.on_save_checkpoint(checkpoint)
        path = tmp_path / f"epoch={epoch}.ckpt"
        torch.save(checkpoint, path)
    return path


def _run_averaged_inference(monkeypatch, package_name, last_ckpt, *, eval_ema):
    infer_mod = importlib.import_module(f"{package_name}.infer")
    bundle = _bundle(package_name, eval_ema)
    captured = {}

    class _Trainer:
        def __init__(self, *args, **kwargs):
            pass

        def test(self, model=None, ckpt_path=None, dataloaders=None):
            captured["model"], captured["ckpt_path"] = model, ckpt_path
            raise _StopAfterTest

    monkeypatch.setattr(
        "sys.argv",
        [
            f"{package_name}.infer",
            "--config",
            "config.yaml",
            "--label-name",
            "sex",
            "--ckpt-path",
            str(last_ckpt),
            "--avg-ckpts",
            "2",
            "--accelerator",
            "cpu",
        ],
    )
    args = infer_mod.parse_args()

    def _apply_finetune_config(args):
        _fill_args(args)
        return bundle, bundle.model

    monkeypatch.setattr(infer_mod, "apply_finetune_config", _apply_finetune_config)
    monkeypatch.setattr(infer_mod, "_build_inference_loader", lambda args: None)
    monkeypatch.setattr(infer_mod, "prepare_inference_result_paths", lambda *args, **kwargs: None)
    monkeypatch.setattr(infer_mod, "_init_wandb", lambda args: None)
    monkeypatch.setattr(infer_mod.pl, "Trainer", _Trainer)
    with pytest.raises(_StopAfterTest):
        infer_mod.run_inference(args)
    assert captured["ckpt_path"] is None
    return captured["model"]


def _assert_filled(module, value):
    for tensor in module.state_dict().values():
        assert torch.equal(tensor, torch.full_like(tensor, value))


@pytest.mark.parametrize("package_name", RUNTIME_PACKAGES)
@pytest.mark.parametrize("stored_ema", [False, True])
def test_averaged_inference_evaluates_loaded_weights(tmp_path, monkeypatch, package_name, stored_ema):
    last_ckpt = _save_checkpoints(tmp_path, package_name, stored_ema=stored_ema)

    module = _run_averaged_inference(monkeypatch, package_name, last_ckpt, eval_ema=True)

    # Without a stored EMA subtree the averager's fallback seeds it from the averaged student, as single restore does.
    assert module._get_eval_model() is module.ema_model
    _assert_filled(module.model, 2)
    _assert_filled(module._get_eval_model(), 6 if stored_ema else 2)


@pytest.mark.parametrize("package_name", RUNTIME_PACKAGES)
def test_averaged_inference_without_ema_evaluates_averaged_student(tmp_path, monkeypatch, package_name):
    last_ckpt = _save_checkpoints(tmp_path, package_name, stored_ema=False)

    module = _run_averaged_inference(monkeypatch, package_name, last_ckpt, eval_ema=False)

    assert module._get_eval_model() is module.model
    _assert_filled(module.model, 2)


@pytest.mark.parametrize("package_name", RUNTIME_PACKAGES)
@pytest.mark.parametrize(
    "stored_ema,drop_key,match",
    [(True, None, r"unexpected keys=\['ema_model\."), (False, HEAD_KEY, rf"missing keys=\['{HEAD_KEY}'\]")],
)
def test_averaged_inference_rejects_key_mismatch(tmp_path, monkeypatch, package_name, stored_ema, drop_key, match):
    last_ckpt = _save_checkpoints(tmp_path, package_name, stored_ema=stored_ema, drop_key=drop_key)

    with pytest.raises(RuntimeError, match=match):
        _run_averaged_inference(monkeypatch, package_name, last_ckpt, eval_ema=False)
