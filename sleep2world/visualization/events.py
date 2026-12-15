import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from sleep2world.visualization import theme

_TITLES = {"arousal_coarse": "Arousal", "ah_event": "Apnea / hypopnea"}
_TEAL = "#008C77"


def _mode(chunk_tokens):
    if chunk_tokens is None:
        return "Offline"
    return "Causal" if chunk_tokens == 1 else f"Chunk {chunk_tokens}"


def event_curves(truth, scores):
    # Keep the display bounded even when millions of validation seconds have distinct scores.
    def display_points(x, y):
        indices = np.linspace(0, len(x) - 1, min(len(x), 4096), dtype=int)
        return x[indices], y[indices]

    precision, recall, _ = precision_recall_curve(truth, scores)
    pr = display_points(recall, precision)
    fpr, tpr, _ = roc_curve(truth, scores)
    return pr, display_points(fpr, tpr), truth.mean()


def _rgb(fig):
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[:, :, :3].copy()


def render_event_curves(epoch, probes, metrics):
    with mpl.rc_context():
        theme.use_openai_like_theme()
        fig = Figure(figsize=(11, 5.2), layout="constrained")
        pr, roc = fig.subplots(1, 2)
        name = probes[0].label_name
        fig.suptitle(f"Epoch {epoch}   {_TITLES[name]}   ·   Validation seconds", fontsize=15, fontweight="bold")
        for ax, title, xlabel, ylabel in (
            (pr, "Precision–recall", "Recall", "Precision"),
            (roc, "ROC", "False positive rate", "True positive rate"),
        ):
            theme.style_axes(ax, show_grid=True)
            ax.set_title(title, fontsize=13, pad=10)
            ax.set(xlim=(0, 1), ylim=(0, 1.015))
            ax.set_xlabel(xlabel, fontsize=11)
            ax.set_ylabel(ylabel, fontsize=11)
        for probe in probes:
            chunk = probe.chunk_tokens
            prefix = f"val_probe_{name}" + ("" if chunk is None else f"_chunk{chunk}")
            color = theme._PRIMARY_DARK if chunk is None else _TEAL
            for ax, curve, metric in zip((pr, roc), probe.curve[:2], ("auprc", "auroc")):
                value = metrics[f"{prefix}_{metric}"]
                ax.plot(*curve, color=color, lw=1.8, label=f"{_mode(chunk)}  {metric.upper()} {value:.3f}")
        rate = probes[0].curve[2]
        pr.axhline(rate, ls="--", lw=1, color="#83889B", label=f"Prevalence {rate:.2%}")
        roc.plot([0, 1], [0, 1], ls="--", lw=1, color="#83889B", label="Chance")
        theme.add_openai_legend(pr, loc="upper right", borderaxespad=0.7, fontsize=9)
        theme.add_openai_legend(roc, loc="lower right", borderaxespad=0.7, fontsize=9)
        return _rgb(fig)


def render_event_timeline(epoch, index, stage_names, stages, traces):
    with mpl.rc_context():
        theme.use_openai_like_theme()
        ratios = [1.55] if stages is not None else []
        for _, series in traces.values():
            ratios.extend([0.38] + [1] * len(series))
        fig = Figure(figsize=(14, 1.5 + sum(ratios)), layout="constrained")
        axes = fig.subplots(len(ratios), 1, sharex=True, height_ratios=ratios)
        fig.suptitle(f"Epoch {epoch}   ·   Validation night {index + 1}", fontsize=15, fontweight="bold")
        for ax in axes:
            theme.style_axes(ax, show_grid=False)
            ax.grid(axis="x", color=theme._GRID_COLOR, linewidth=0.9)
            ax.tick_params(labelsize=9, pad=4)
        duration = next(iter(traces.values()))[0].size
        if stages is not None:
            edges = np.arange(len(stages) + 1) / 120
            order = [0, len(stage_names) - 1, *range(1, len(stage_names) - 1)]
            y = np.where(stages >= 0, np.argsort(order)[stages], np.nan)
            axes[0].stairs(y, edges, baseline=None, color=theme._TEXT_COLOR, lw=1.1)
            axes[0].set_yticks(range(len(order)), [stage_names[i] for i in order])
            axes[0].set_ylim(len(order) - 0.65, -0.35)
            axes[0].set_ylabel("Stage", fontsize=10)
        axes[-1].set_xlim(0, duration / 3600)
        axes[-1].set_xlabel("Hours from recording start", fontsize=11)
        seconds = np.arange(duration + 1) / 3600
        row = int(stages is not None)
        for name, (truth, series) in traces.items():
            ax = axes[row]
            ax.set_title(_TITLES[name], fontsize=12, loc="left", pad=5)
            ax.set_yticks([0.5], ["True events"])
            ax.set_ylim(0, 1)
            ax.spines["left"].set_visible(False)
            ax.tick_params(length=0)
            valid = (truth >= 0).all(axis=1).repeat(truth.shape[1])
            ax.stairs(~valid, seconds, fill=True, color=theme._GRID_COLOR)
            ax.stairs((truth.ravel() == 1) & valid, seconds, fill=True, color="#D85957", lw=0.5, edgecolor="#D85957")
            if not valid.any():
                ax.text(0.5, 0.5, "No scored tokens", transform=ax.transAxes, ha="center", va="center", fontsize=9)
            low = min(0, *(np.min(s[valid]) for s in series.values())) if valid.any() else 0
            high = max(0, *(np.max(s[valid]) for s in series.values())) if valid.any() else 0
            margin = (high - low) * 0.05 or 0.05
            for chunk, scores in series.items():
                row += 1
                ax = axes[row]
                color = theme._PRIMARY_DARK if chunk is None else _TEAL
                ax.set_ylabel(_mode(chunk), color=color, fontsize=10)
                ax.set_ylim(low - margin, high + margin)
                ax.axhline(0, lw=0.8, color=theme._GRID_COLOR)
                ax.plot(seconds[:-1], scores, color=color, lw=0.65)
            row += 1
        fig.supxlabel(
            "Red marks annotated events. Grey gaps are unscored. Traces show raw per-second ridge scores.", fontsize=9
        )
        return _rgb(fig)
