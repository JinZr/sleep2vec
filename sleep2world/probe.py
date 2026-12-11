import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn.functional as F

from sleep2world.common import get_probe_stage_names
from sleep2world.distributed import get_rank_world_size, is_torch_distributed_ready

_BINS = 96
# Measure variance relative to the mean squared feature coordinate before centering.
_RELATIVE_VARIANCE_FLOOR = 1e-6
_RELATIVE_RIDGE = 1e-4
# A collapsed axis still needs a finite plotting interval.
_ZERO_VARIANCE_HALF_WIDTH = 1.0


def _scored_nights(features, labels):
    for night, targets in zip(features, labels):
        valid = targets >= 0
        if targets.ndim == 2:
            # The 30 per-second readouts share a Gram matrix on fully scored tokens.
            valid = valid.all(dim=-1)
        scored = targets[valid]
        if scored.numel():
            yield night[valid], scored


def _fit_ridge(gram, sums, name):
    if is_torch_distributed_ready():
        torch.distributed.all_reduce(gram)
        torch.distributed.all_reduce(sums)
    if gram[-1, -1] == 0:
        raise ValueError(f"{name}: no scored labels were seen in this training epoch.")
    second = gram[:-1, :-1]
    ridge = (_RELATIVE_RIDGE * second.trace() / len(second)).clamp_min(torch.finfo(second.dtype).eps)
    regularized = gram.clone()
    regularized.diagonal()[:-1].add_(ridge)
    return torch.linalg.solve(regularized, sums.T)


class EventProbe:
    def __init__(self, label_name, *, chunk_tokens=None):
        self.label_name = label_name
        self.chunk_tokens = chunk_tokens

    def reset(self, device, hidden_size):
        self.gram = torch.zeros(hidden_size + 1, hidden_size + 1, device=device, dtype=torch.float64)
        self.sums = self.gram.new_zeros(30, hidden_size + 1)
        self.records = []

    @torch.no_grad()
    def accumulate(self, full_target, labels):
        for night, events in _scored_nights(full_target, labels):
            z = F.pad(night.double(), (0, 1), value=1)
            self.gram.add_(z.T @ z)
            self.sums.add_(events.double().T @ z)

    @torch.no_grad()
    def fit(self):
        self.weights = _fit_ridge(self.gram, self.sums, f"probe.events.{self.label_name}")

    @torch.no_grad()
    def score(self, full_target, labels):
        for night, events in _scored_nights(full_target, labels):
            scores = night.double() @ self.weights[:-1] + self.weights[-1]
            self.records.append((events.cpu().numpy(), scores.cpu().numpy()))

    def metrics(self):
        rank, world_size = get_rank_world_size()
        records = self.records
        if world_size > 1:
            gathered = [None] * world_size if rank == 0 else None
            torch.distributed.gather_object(records, gathered, dst=0)
            if rank == 0:
                records = [record for part in gathered for record in part]

        # Ranking metrics must pool seconds before sorting, including ties across ranks.
        values = self.gram.new_full((2,), float("nan"))
        if rank == 0 and records:
            truth, scores = (np.concatenate(parts).ravel() for parts in zip(*records))
            if truth.min() != truth.max():
                values[0] = average_precision_score(truth, scores)
                values[1] = roc_auc_score(truth, scores)
        if world_size > 1:
            torch.distributed.broadcast(values, src=0)
        suffix = "" if self.chunk_tokens is None else f"_chunk{self.chunk_tokens}"
        prefix = f"val_probe_{self.label_name}{suffix}"
        return {f"{prefix}_auprc": values[0], f"{prefix}_auroc": values[1]}


class StageProbe:
    def __init__(self, label_name, *, feature_planes=True, chunk_tokens=None):
        self.label_name = label_name
        self.feature_planes = feature_planes
        self.chunk_tokens = chunk_tokens
        self.stage_names = get_probe_stage_names(label_name)
        self.classes = len(self.stage_names)

    def reset(self, device, hidden_size):
        self.gram = torch.zeros(hidden_size + 1, hidden_size + 1, device=device, dtype=torch.float64)
        self.sums = self.gram.new_zeros(self.classes, hidden_size + 1)

    @torch.no_grad()
    def accumulate(self, full_target, labels):
        with torch.autocast(device_type=full_target.device.type, enabled=False):
            for night, stages in _scored_nights(full_target, labels):
                z = F.pad(night.double(), (0, 1), value=1)
                self.gram.add_(z.T @ z)
                self.sums.add_(F.one_hot(stages, self.classes).double().T @ z)

    @torch.no_grad()
    def fit(self):
        self.weights = _fit_ridge(self.gram, self.sums, f"probe.label_name={self.label_name}")
        counts = self.sums[:, -1]
        n = counts.sum()
        second = self.gram[:-1, :-1]
        energy = second.trace()
        hidden_size = len(second)
        self.mean = self.gram[:-1, -1] / n
        cov = second / n - torch.outer(self.mean, self.mean)
        eigenvalues, axes = torch.linalg.eigh(cov)
        cutoff = _RELATIVE_VARIANCE_FLOOR * energy / (n * hidden_size)
        eigenvalues = eigenvalues.masked_fill(eigenvalues < cutoff, 0)
        total = eigenvalues.sum()
        self.effective_rank = total.square() / eigenvalues.square().sum() if total > 0 else total
        self.confusion = counts.new_zeros((self.classes, self.classes), dtype=torch.long)
        if not self.feature_planes:
            return

        active = eigenvalues > 0
        present = counts > 0
        offsets = self.sums[present, :-1] / counts[present, None] - self.mean
        pca = axes[:, -2:].flip((1,))
        half_width = 4 * eigenvalues[-2:].flip((0,)).sqrt()
        half_width = torch.where(half_width == 0, _ZERO_VARIANCE_HALF_WIDTH, half_width)

        # Solve LDA only in the retained PCA subspace so whitening cannot amplify discarded directions.
        lda = pca.clone()
        if active.any():
            retained = axes[:, active]
            weighted_offsets = offsets * (counts[present, None] / n).sqrt()
            # The regularizer uses within-stage variance over all original features.
            within_trace = cov.trace() - weighted_offsets.square().sum()
            epsilon = torch.where(within_trace > 0, _RELATIVE_RIDGE * within_trace / hidden_size, _RELATIVE_RIDGE)
            centers = weighted_offsets @ retained
            within = eigenvalues[active].diag() - centers.T @ centers
            variance, basis = torch.linalg.eigh(within)
            whiten = (basis * (variance.masked_fill(variance < cutoff, 0) + epsilon).rsqrt()) @ basis.T
            # Filter between-stage variance in feature units before changing scale by whitening.
            _, spread, directions = torch.linalg.svd(centers, full_matrices=False)
            separated = spread.square() >= cutoff
            transform = retained @ whiten
            if separated.any():
                centers = (spread[separated, None] * directions[separated]) @ whiten
                _, axes = torch.linalg.eigh(centers.T @ centers)
                transform = transform @ axes
            lda[:, : min(2, len(variance))] = transform[:, -2:].flip((1,))
        else:
            # All directions tie; use fixed coordinate axes for the completely collapsed plane.
            lda = torch.eye(len(second), 2, dtype=second.dtype, device=second.device)
        projected = offsets @ lda
        self.planes = torch.stack((lda, pca))
        collapsed = ~active[-2:].flip((0,))
        self.low = torch.stack(
            ((projected.amin(dim=0) - 4).masked_fill(collapsed, -_ZERO_VARIANCE_HALF_WIDTH), -half_width)
        )
        self.high = torch.stack(
            ((projected.amax(dim=0) + 4).masked_fill(collapsed, _ZERO_VARIANCE_HALF_WIDTH), half_width)
        )
        if is_torch_distributed_ready():
            # Eigensolvers may choose different signs or bases for tied directions across devices.
            for tensor in (self.planes, self.low, self.high):
                torch.distributed.broadcast(tensor, src=0)
        self.histograms = self.confusion.new_zeros(2, self.classes, _BINS, _BINS)

    @torch.no_grad()
    def score(self, full_target, labels):
        for night, stages in _scored_nights(full_target, labels):
            x = night.double()
            pred = (x @ self.weights[:-1] + self.weights[-1]).argmax(dim=1)
            pairs = stages * self.classes + pred
            self.confusion.add_(torch.bincount(pairs, minlength=self.classes**2).view_as(self.confusion))
            if not self.feature_planes:
                continue
            coords = (x - self.mean) @ self.planes
            for pos, low, high, hist in zip(coords, self.low, self.high, self.histograms):
                inside = ((pos >= low) & (pos <= high)).all(dim=1)
                bins = ((_BINS * (pos[inside] - low) / (high - low)).long()).clamp_max(_BINS - 1)
                indices = (stages[inside] * _BINS + bins[:, 1]) * _BINS + bins[:, 0]
                hist.add_(torch.bincount(indices, minlength=hist.numel()).view_as(hist))

    @torch.no_grad()
    def metrics(self):
        if is_torch_distributed_ready():
            torch.distributed.all_reduce(self.confusion)
            if self.feature_planes:
                torch.distributed.all_reduce(self.histograms)
        matrix = self.confusion.double()
        actual, predicted = matrix.sum(dim=1), matrix.sum(dim=0)
        active = actual > 0
        accuracy = matrix.trace() / matrix.sum()
        expected = (actual @ predicted) / matrix.sum().square()
        suffix = "" if self.chunk_tokens is None else f"_chunk{self.chunk_tokens}"
        prefix = f"val_probe_{self.label_name}{suffix}"
        return {
            f"{prefix}_macro_f1": (2 * matrix.diagonal()[active] / (actual + predicted)[active]).mean(),
            f"{prefix}_kappa": (accuracy - expected) / (1 - expected),
            f"{prefix}_accuracy": accuracy,
            f"train_teacher{suffix}_effective_rank": self.effective_rank,
        }

    def image(self, epoch, metrics):
        import matplotlib as mpl
        from matplotlib import patheffects
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.colors import LinearSegmentedColormap
        from matplotlib.figure import Figure
        from scipy.ndimage import gaussian_filter

        from sleep2world.visualization import theme

        with mpl.rc_context():
            theme.use_openai_like_theme()
            stage_colors = {
                "W": "#f2a600",
                "N1": "#00b894",
                "N2": theme._PRIMARY_DARK,
                "N3": "#008a17",
                "REM": "#ec4647",
                "N1N2": theme._PRIMARY_DARK,
                "NREM": theme._PRIMARY_DARK,
            }
            backdrop = LinearSegmentedColormap.from_list("backdrop", [theme._FIGURE_BG, theme._GRID_COLOR, "#C3C8D6"])
            halo = [patheffects.withStroke(linewidth=3, foreground=theme._FIGURE_BG)]
            columns = self.classes + 1
            fig = Figure(figsize=(2.75 * columns, 6.4), layout="constrained")
            canvas = FigureCanvasAgg(fig)
            axes = fig.subplots(2, columns, sharex="row", sharey="row")
            for ax, title in zip(axes[0], ["All stages", *self.stage_names]):
                ax.set_title(title, fontsize=12, pad=10)

            scored_tokens = self.confusion.sum().item()
            for row, name in enumerate(("Stage-separating plane (LDA)", "Largest-variance plane (PCA)")):
                hist = self.histograms[row].cpu().numpy()
                total = hist.sum(axis=0)
                low, high = self.low[row].cpu().numpy(), self.high[row].cpu().numpy()
                extent = (low[0], high[0], low[1], high[1])
                xs, ys = low[:, None] + ((high - low) / _BINS)[:, None] * (np.arange(_BINS) + 0.5)
                display = dict(origin="lower", extent=extent, aspect="auto", interpolation="nearest", vmin=0)
                for ax in axes[row]:
                    theme.style_axes(ax, show_grid=False)
                    ax.tick_params(labelsize=8, pad=3)
                    ax.imshow(total, cmap=backdrop, vmax=max(1, total.max()), **display)
                combined = axes[row, 0]
                fraction = f"{total.sum() / scored_tokens:.1%}" if scored_tokens else "N/A"
                combined.set_ylabel(f"{name}\n{fraction} of tokens in range", fontsize=9, labelpad=6)

                for ax, stage, counts in zip(axes[row, 1:], self.stage_names, hist):
                    mass = counts.sum()
                    if not mass:
                        continue
                    peak = counts.max()
                    ax.imshow(counts, cmap=theme._OPENAI_BLUE_CMAP, vmax=peak, alpha=np.sqrt(counts / peak), **display)
                    smooth = gaussian_filter(counts.astype(float), sigma=1.2)
                    ordered = np.sort(smooth.ravel())[::-1]
                    level = ordered[np.searchsorted(ordered.cumsum(), ordered.sum() * 0.5)]
                    if smooth.min() < level < smooth.max():
                        for panel in (combined, ax):
                            panel.contour(xs, ys, smooth, levels=[level], colors=[stage_colors[stage]], linewidths=2)
                    cx = counts.sum(axis=0) @ xs / mass
                    cy = counts.sum(axis=1) @ ys / mass
                    combined.text(
                        cx, cy, stage, ha="center", va="center", fontsize=9, fontweight="bold", path_effects=halo
                    )

            prefix = f"val_probe_{self.label_name}"
            fig.suptitle(
                f"Epoch {epoch}   Macro-F1 {metrics[f'{prefix}_macro_f1']:.3f}   "
                f"Kappa {metrics[f'{prefix}_kappa']:.3f}   Accuracy {metrics[f'{prefix}_accuracy']:.3f}",
                fontsize=14,
                fontweight="bold",
            )
            fig.supxlabel(
                "Each line encloses half of that stage's validation tokens. "
                "Grey: all tokens. Blue: that stage's tokens.",
                fontsize=9,
            )
            canvas.draw()
            return np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
