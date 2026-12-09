import numpy as np
import torch
import torch.nn.functional as F

from sleep2world.common import get_probe_stage_names
from sleep2world.distributed import is_torch_distributed_ready

_BINS = 96
# A collapsed PCA axis still needs a finite plotting interval.
_ZERO_VARIANCE_HALF_WIDTH = 1.0


def _scored_nights(features, labels):
    for night, stages in zip(features, labels):
        valid = stages >= 0
        scored = stages[valid]
        if scored.numel():
            yield night[valid], scored


class StageProbe:
    def __init__(self, label_name):
        self.label_name = label_name
        self.stage_names = get_probe_stage_names(label_name)
        self.classes = len(self.stage_names)

    def reset(self, device, hidden_size):
        self.gram = torch.zeros(hidden_size + 1, hidden_size + 1, device=device, dtype=torch.float64)
        self.sums = self.gram.new_zeros(self.classes, hidden_size + 1)
        # FP32 Gram roundoff can give constant features spurious variance. Track min(x) and min(-x).
        self.extrema = torch.full((2, hidden_size), torch.inf, device=device, dtype=torch.float32)

    @torch.no_grad()
    def accumulate(self, full_target, labels):
        with torch.autocast(device_type=full_target.device.type, enabled=False):
            for night, stages in _scored_nights(full_target, labels):
                x = night.float()
                z = F.pad(x, (0, 1), value=1)
                self.gram.add_((z.T @ z).double())
                self.sums.add_((F.one_hot(stages, self.classes).float().T @ z).double())
                low, high = torch.aminmax(x, dim=0)
                torch.minimum(self.extrema, torch.stack((low, -high)), out=self.extrema)

    @torch.no_grad()
    def fit(self):
        distributed = is_torch_distributed_ready()
        if distributed:
            torch.distributed.all_reduce(self.gram)
            torch.distributed.all_reduce(self.sums)
            torch.distributed.all_reduce(self.extrema, op=torch.distributed.ReduceOp.MIN)
        counts = self.sums[:, -1]
        n = counts.sum()
        if n == 0:
            raise ValueError(f"probe.label_name={self.label_name}: 本轮训练没有已评分标签")

        second = self.gram[:-1, :-1]
        energy = second.trace()
        if energy == 0:
            self.weights = torch.zeros_like(self.sums.T)
            self.weights[-1] = counts / n
        else:
            regularized = self.gram.clone()
            regularized.diagonal()[:-1].add_(1e-4 * energy / len(second))
            self.weights = torch.linalg.solve(regularized, self.sums.T)

        self.mean = self.gram[:-1, -1] / n
        present = counts > 0
        offsets = self.sums[present, :-1] / counts[present, None] - self.mean
        cov = second / n - torch.outer(self.mean, self.mean)
        if torch.equal(self.extrema[0], -self.extrema[1]):
            self.mean = self.extrema[0].double()
            offsets.zero_()
            cov.zero_()
        eigenvalues, axes = torch.linalg.eigh(cov)
        eigenvalues = eigenvalues.clamp_min(0)
        total = eigenvalues.sum()
        self.effective_rank = total.square() / eigenvalues.square().sum() if cov.trace() > 0 else total.new_zeros(())
        pca = axes[:, -2:].flip((1,))
        half_width = 4 * eigenvalues[-2:].flip((0,)).sqrt()
        half_width = torch.where(half_width == 0, _ZERO_VARIANCE_HALF_WIDTH, half_width)

        weighted = offsets * (counts[present, None] / n).sqrt()
        within = cov - weighted.T @ weighted
        variance, basis = torch.linalg.eigh(within)
        # Discard negative roundoff before regularizing the pooled within-class covariance.
        whiten = (basis * (variance.clamp_min(0) + 1e-6).rsqrt()) @ basis.T
        if torch.count_nonzero(weighted):
            centers = weighted @ whiten
            _, directions = torch.linalg.eigh(centers.T @ centers)
            lda = whiten @ directions[:, -2:].flip((1,))
        else:
            # Without between-class scatter every direction ties. Use the first two whitened coordinate axes.
            lda = whiten[:, :2]
        projected = offsets @ lda
        self.planes = torch.stack((lda, pca))
        self.low = torch.stack((projected.amin(dim=0) - 4, -half_width))
        self.high = torch.stack((projected.amax(dim=0) + 4, half_width))
        if distributed:
            # Eigensolvers may choose different signs or bases for tied directions across devices.
            for tensor in (self.planes, self.low, self.high):
                torch.distributed.broadcast(tensor, src=0)
        self.confusion = counts.new_zeros((self.classes, self.classes), dtype=torch.long)
        self.histograms = self.confusion.new_zeros(2, self.classes, _BINS, _BINS)

    @torch.no_grad()
    def score(self, full_target, labels):
        for night, stages in _scored_nights(full_target, labels):
            x = night.double()
            pred = (x @ self.weights[:-1] + self.weights[-1]).argmax(dim=1)
            pairs = stages * self.classes + pred
            self.confusion.add_(torch.bincount(pairs, minlength=self.classes**2).view_as(self.confusion))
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
            torch.distributed.all_reduce(self.histograms)
        matrix = self.confusion.double()
        actual, predicted = matrix.sum(dim=1), matrix.sum(dim=0)
        active = actual > 0
        accuracy = matrix.trace() / matrix.sum()
        expected = (actual @ predicted) / matrix.sum().square()
        prefix = f"val_probe_{self.label_name}"
        return {
            f"{prefix}_macro_f1": (2 * matrix.diagonal()[active] / (actual + predicted)[active]).mean(),
            f"{prefix}_kappa": (accuracy - expected) / (1 - expected),
            f"{prefix}_accuracy": accuracy,
            "train_teacher_effective_rank": self.effective_rank,
        }

    def image(self, epoch, metrics):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        fig = Figure(figsize=(2.5 * self.classes, 5.3), layout="constrained")
        canvas = FigureCanvasAgg(fig)
        axes = fig.subplots(2, self.classes, sharex="row", sharey="row")
        for row, name in enumerate(("LDA", "PCA")):
            hist = self.histograms[row].cpu().numpy()
            total = hist.sum(axis=0)
            low, high = self.low[row].tolist(), self.high[row].tolist()
            extent = (low[0], high[0], low[1], high[1])
            for col, stage in enumerate(self.stage_names):
                ax = axes[row, col]
                display = dict(origin="lower", extent=extent, aspect="auto", interpolation="nearest", vmin=0)
                ax.imshow(total, cmap="Greys", vmax=max(1, total.max()), alpha=0.3, **display)
                ax.imshow(
                    np.ma.masked_equal(hist[col], 0),
                    cmap="Blues",
                    vmax=max(1, hist[col].max()),
                    **display,
                )
                if row == 0:
                    ax.set_title(stage)
                ax.set_xlabel(f"{name} 1")
                if col == 0:
                    ax.set_ylabel(f"{name} 2")
        prefix = f"val_probe_{self.label_name}"
        title = (
            f"Macro-F1 {metrics[f'{prefix}_macro_f1']:.3f}   "
            f"Kappa {metrics[f'{prefix}_kappa']:.3f}   Accuracy {metrics[f'{prefix}_accuracy']:.3f}"
        )
        fig.suptitle(f"Epoch {epoch}   {title}")
        canvas.draw()
        return np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
