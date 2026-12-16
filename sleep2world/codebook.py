from dataclasses import dataclass
import hashlib

from sklearn.cluster import MiniBatchKMeans
import torch
import torch.nn.functional as F

from sleep2world.checkpoints import ENCODER_EXCLUDED_PREFIXES, extract_pretrain_init_state_dict, load_checkpoint
from sleep2world.config import _build_model_config
from sleep2world.pretrain_model import Sleep2worldEncoder


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_frozen_encoder(path):
    checkpoint = load_checkpoint(path, "cpu")
    state, _ = extract_pretrain_init_state_dict(checkpoint, prefixes=("ema_model.",))
    model = _build_model_config(checkpoint["model_config"])
    if model.backbone.token_seconds != 30:
        raise ValueError("Frozen codebook and standalone predictor workflows require 30-second encoder tokens.")
    encoder = Sleep2worldEncoder(model.channels, model.backbone)
    encoder.load_state_dict(
        {k: v for k, v in state.items() if not k.startswith(ENCODER_EXCLUDED_PREFIXES)}, strict=True
    )
    return encoder.eval().requires_grad_(False), model


def normalized_features(x, normalization):
    if normalization == "none":
        return x
    if normalization == "l2":
        return F.normalize(x, dim=-1)
    raise ValueError(f"Unknown codebook normalization: {normalization!r}.")


@dataclass
class Codebook:
    centers: torch.Tensor
    normalization: str
    encoder_checkpoint_sha256: str
    model_config: dict
    seed: int
    num_fit_tokens: int
    cluster_counts: torch.Tensor

    def save(self, path):
        torch.save(vars(self), path)

    @classmethod
    def load(cls, path, *, encoder_checkpoint_sha256):
        book = cls(**torch.load(path, map_location="cpu", weights_only=True))
        if book.encoder_checkpoint_sha256 != encoder_checkpoint_sha256:
            raise ValueError("Codebook and EMA encoder checkpoint SHA-256 differ.")
        return book

    @torch.no_grad()
    def assign(self, features):
        centers = self.centers.to(features.device)
        # L2 mode normalizes observations only. K-means centers retain their fitted norms.
        chunks = features.reshape(-1, centers.size(1)).split(4096)
        codes = [torch.cdist(normalized_features(x.float(), self.normalization), centers).argmin(-1) for x in chunks]
        return torch.cat(codes).reshape(features.shape[:-1])


def fit_codebook(features, num_codes, normalization, *, encoder_checkpoint_sha256, model_config, seed):
    x = normalized_features(features, normalization)
    fit = MiniBatchKMeans(n_clusters=num_codes, batch_size=4096, random_state=seed, n_init=1).fit(x.numpy())
    codes = torch.from_numpy(fit.labels_).long()
    book = Codebook(
        centers=torch.from_numpy(fit.cluster_centers_),
        normalization=normalization,
        encoder_checkpoint_sha256=encoder_checkpoint_sha256,
        model_config=model_config,
        seed=seed,
        num_fit_tokens=len(x),
        cluster_counts=torch.bincount(codes, minlength=num_codes),
    )
    return book, codes
