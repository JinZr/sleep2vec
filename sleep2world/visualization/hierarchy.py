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
    cosine = np.array([[float(metrics[f"val_slot_cosine_{min(i, j)}_{max(i, j)}"]) for j in slots] for i in slots])
    loss_names = ["contrastive" if name == "alignment" else name for name in OBJECTIVES]
    with mpl.rc_context():
        theme.use_openai_like_theme()
        fig = Figure(figsize=(13, 5.5), layout="constrained")
        fig.suptitle(f"Epoch {epoch}   ·   Validation   ·   EMA slots and objectives", fontsize=15, fontweight="bold")
        grid = fig.add_gridspec(2, 3)
        _cosines(fig.add_subplot(grid[:, 0]), cosine, labels, "Mean slot cosine")
        for row, (key, name) in enumerate((("variance", "Temporal variance"), ("effective_rank", "Effective rank"))):
            values = [float(metrics[f"val_slot_{slot}_{key}"]) for slot in slots]
            _bars(fig.add_subplot(grid[row, 1]), values, labels, name, theme._PRIMARY)
        losses = [float(metrics[f"val_{name}_loss"]) for name in loss_names]
        _bars(fig.add_subplot(grid[:, 2]), losses, [name.title() for name in OBJECTIVES], "Unweighted losses", _TEAL)
        fig.supxlabel("Variance and effective rank use valid 30 s tokens centered within each night.", fontsize=9)
        return _rgb(fig)


def render_gradients(epoch, metrics):
    labels = [name.title() for name in OBJECTIVES]
    norms = [float(metrics[f"train_grad_norm_{name}"]) for name in OBJECTIVES]
    cosine = np.diag([1.0 if v > 0 else np.nan for v in norms])
    for i, a in enumerate(OBJECTIVES):
        for j, b in enumerate(OBJECTIVES[:i]):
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
