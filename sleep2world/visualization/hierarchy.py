import matplotlib as mpl
from matplotlib.figure import Figure
import numpy as np

from sleep2world.hierarchy_diagnostics import OBJECTIVES
from sleep2world.visualization import theme
from sleep2world.visualization.events import _TEAL, _rgb


def _cosines(ax, values, labels, title):
    cmap = mpl.colors.LinearSegmentedColormap.from_list("cosine", ["#B03F44", "#F7F8FC", theme._PRIMARY_DARK])
    cmap.set_bad(theme._GRID_COLOR)
    ax.imshow(values, cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
    ax.set_title(title, fontsize=12, pad=10)
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(length=0, labelsize=10)
    for (i, j), value in np.ndenumerate(values):
        text = f"{value:.2f}" if np.isfinite(value) else "—"
        color = "white" if abs(value) > 0.65 else theme._TEXT_COLOR
        ax.text(j, i, text, ha="center", va="center", color=color, fontsize=10)


def _bars(ax, values, labels, title, color):
    theme.style_axes(ax, show_grid=True)
    bars = ax.barh(labels, values, color=color, height=0.58)
    ax.bar_label(bars, labels=[f"{v:.3g}" for v in values], padding=5, fontsize=10)
    ax.invert_yaxis()
    ax.margins(x=0.36)
    ax.tick_params(labelsize=10)
    ax.set_title(title, fontsize=12, pad=10)


def render_hierarchy(epoch, metrics):
    slots = sorted(int(k.split("_")[2]) for k in metrics if k.startswith("val_slot_") and k.endswith("_variance"))
    labels = [f"Slot {slot}" for slot in slots]
    objectives = OBJECTIVES + (("waveform",) if "val_waveform_loss" in metrics else ())
    loss_names = ["contrastive" if name == "alignment" else name for name in objectives]
    with mpl.rc_context():
        theme.use_openai_like_theme()
        fig = Figure(figsize=(13 if len(slots) > 1 else 9, 5.5), layout="constrained")
        fig.suptitle(f"Epoch {epoch}   ·   Validation   ·   EMA slots and objectives", fontsize=15, fontweight="bold")
        grid = fig.add_gridspec(2, 3 if len(slots) > 1 else 2)
        if len(slots) > 1:
            cosine = np.array(
                [[float(metrics[f"val_slot_cosine_{min(i, j)}_{max(i, j)}"]) for j in slots] for i in slots]
            )
            _cosines(fig.add_subplot(grid[:, 0]), cosine, labels, "Mean slot cosine")
        for row, (key, name) in enumerate((("variance", "Temporal variance"), ("effective_rank", "Effective rank"))):
            values = [float(metrics[f"val_slot_{slot}_{key}"]) for slot in slots]
            _bars(fig.add_subplot(grid[row, -2]), values, labels, name, theme._PRIMARY)
        losses = [float(metrics[f"val_{name}_loss"]) for name in loss_names]
        _bars(fig.add_subplot(grid[:, -1]), losses, [name.title() for name in objectives], "Unweighted losses", _TEAL)
        fig.supxlabel("Variance and effective rank use valid 30 s tokens centered within each night.", fontsize=9)
        return _rgb(fig)


def render_gradients(epoch, metrics):
    objectives = OBJECTIVES + (("waveform",) if "train_grad_norm_waveform" in metrics else ())
    labels = [name.title() for name in objectives]
    norms = [float(metrics[f"train_grad_norm_{name}"]) for name in objectives]
    cosine = np.diag([1.0 if v > 0 else np.nan for v in norms])
    for i, a in enumerate(objectives):
        for j, b in enumerate(objectives[:i]):
            cosine[i, j] = cosine[j, i] = float(metrics[f"train_grad_cosine_{b}_{a}"])
    with mpl.rc_context():
        theme.use_openai_like_theme()
        fig = Figure(figsize=(11, 5.6), layout="constrained")
        fig.suptitle(
            f"Epoch {epoch}   ·   Weighted objectives   ·   Tokenizer gradients", fontsize=15, fontweight="bold"
        )
        heatmap, bars = fig.subplots(1, 2)
        _cosines(heatmap, cosine, labels, "Gradient cosine")
        _bars(bars, norms, labels, "Gradient L2 norm", _TEAL)
        fig.supxlabel("Red indicates opposing gradients. A dash indicates an undefined angle.", fontsize=9)
        return _rgb(fig)


def render_waveforms(epoch, examples, *, zoom=False, token_seconds=30):
    with mpl.rc_context():
        theme.use_openai_like_theme()
        fig = Figure(figsize=(12, 1.5 + 1.35 * len(examples)), layout="constrained")
        view = "Masked intervals" if zoom else f"{token_seconds} s overview"
        fig.suptitle(f"Epoch {epoch}   ·   Waveform reconstruction   ·   {view}", fontsize=15, fontweight="bold")
        axes = fig.subplots(len(examples), 1, squeeze=False, sharex=not zoom)[:, 0]
        for ax, (name, (target, prediction, mask)) in zip(axes, examples.items(), strict=True):
            theme.style_axes(ax, show_grid=True)
            ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=10)
            ax.tick_params(labelsize=9, pad=3)
            dt = token_seconds / len(target)
            time = (np.arange(len(target)) + 0.5) * dt
            gap = np.flatnonzero(mask)
            start, end = gap[0] * dt, (gap[-1] + 1) * dt
            left, right = (max(0, start - 1), min(token_seconds, end + 1)) if zoom else (0, token_seconds)
            visible = (time >= left) & (time < right)
            ax.set_xlim(left, right)
            ax.margins(y=0.15)
            ax.axvspan(start, end, color="#F4A344", alpha=0.25, lw=0, label="Masked interval")
            ax.plot(time[visible], target[visible], color=theme._PRIMARY_DARK, lw=1.1, label="Target")
            ax.plot(
                time[mask],
                prediction[mask],
                color=_TEAL,
                lw=1.5,
                marker="o" if len(gap) == 1 else None,
                markersize=5,
                label="Reconstruction",
            )
        axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3, fontsize=10)
        fig.supxlabel(
            "Seconds within token   ·   Standardized amplitude   ·   Examples selected per channel", fontsize=10
        )
        return _rgb(fig)


def render_waveform_metrics(epoch, metrics, channels):
    with mpl.rc_context():
        theme.use_openai_like_theme()
        fig = Figure(figsize=(14, 1.7 + 0.45 * len(channels)), layout="constrained")
        fig.suptitle(f"Epoch {epoch}   ·   Validation   ·   Masked waveform metrics", fontsize=15, fontweight="bold")
        axes = fig.subplots(1, 4, sharey=True)
        axes[0].set_yticks(range(len(channels)), channels)
        axes[0].invert_yaxis()
        for ax, (key, title) in zip(
            axes,
            (
                ("mae", "MAE"),
                ("diff_mae", "First-difference MAE"),
                ("variance_ratio", "Variance ratio"),
                ("skill", "MAE skill"),
            ),
            strict=True,
        ):
            theme.style_axes(ax, show_grid=True)
            ax.set_title(title, fontsize=11, pad=10)
            ax.tick_params(labelsize=9, pad=4)
            ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
            values = np.array([float(metrics[f"val_waveform_{name}_{key}"]) for name in channels])
            color = theme._PRIMARY
            if key == "variance_ratio":
                ax.axvline(1, color="#83889B", lw=1, ls="--")
            if key == "skill":
                ax.axvline(0, color="#83889B", lw=1)
                ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1))
                color = np.where(values < 0, "#B03F44", _TEAL)
            bars = ax.barh(range(len(channels)), np.nan_to_num(values), height=0.55, color=color)
            fmt = "+.1%" if key == "skill" else ".3g"
            labels = [format(v, fmt) if np.isfinite(v) else "—" for v in values]
            ax.bar_label(bars, labels=labels, padding=4, fontsize=9)
            ax.margins(x=0.42)
        fig.supxlabel(
            "Variance ratio = reconstructed / target. Positive skill means lower MAE than linear interpolation. "
            "A dash indicates an undefined metric.",
            fontsize=9,
        )
        return _rgb(fig)
