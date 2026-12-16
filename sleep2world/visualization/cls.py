import matplotlib as mpl
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np

from sleep2world.hierarchy_diagnostics import TEMPORAL_LAGS_SECONDS
from sleep2world.visualization import theme
from sleep2world.visualization.events import _TEAL, _rgb
from sleep2world.visualization.heatmaps import render_matrix_heatmap


def cls_alignment_image(projected, channels, names):
    errors = (projected[:, 0].float() - projected[:, 1].float()).square().mean(-1).numpy() / 4
    indices = tuple(channels.numpy().T)
    counts = np.zeros((len(names), len(names)), dtype=int)
    totals = np.zeros_like(counts, dtype=float)
    np.add.at(counts, indices, 1)
    np.add.at(totals, indices, errors)
    means = np.divide(totals, counts, where=counts > 0, out=np.full_like(totals, np.nan))
    annotations = np.empty(counts.shape, dtype=object)
    for cell, count in np.ndenumerate(counts):
        annotations[cell] = f"{means[cell]:.3g}\nn={count}" if count else "—\nn=0"
    with mpl.rc_context():
        fig = render_matrix_heatmap(
            means,
            names,
            names,
            title="CLS alignment   ·   Lower is better",
            xlabel="Second channel",
            ylabel="First channel",
            cmap=theme._OPENAI_BLUE_CMAP.with_extremes(bad=theme._GRID_COLOR),
            vmin=0,
            figsize=(11, 10),
            annotation_formatter=str,
            annotation_texts=annotations,
            annotation_fontsize=8,
            annotation_fontweight="normal",
            colorbar_title="MSE / 4",
            subplots_adjust={"left": 0.22, "bottom": 0.23, "right": 0.93, "top": 0.92},
        )
        try:
            ax = fig.axes[0]
            ax.tick_params(labelsize=9)
            plt.setp(ax.get_xticklabels(), rotation=55, ha="right", rotation_mode="anchor")
            return _rgb(fig)
        finally:
            plt.close(fig)


def sigreg_image(projections):
    with mpl.rc_context():
        theme.use_openai_like_theme()
        fig = Figure(figsize=(11, 4.8), layout="constrained")
        fig.suptitle("SIGReg   ·   CLS projections across all directions", fontsize=15, fontweight="bold")
        edges = np.linspace(-4, 4, 81)
        x = np.linspace(-4, 4, 401)
        for side, ax in enumerate(fig.subplots(1, 2, sharey=True)):
            values = projections[:, side].float().numpy()
            counts, _ = np.histogram(values, bins=edges)
            # Keep tail mass in the denominator even if a view drifts off the displayed range.
            density = counts / (values.size * np.diff(edges))
            theme.style_axes(ax, show_grid=True)
            ax.stairs(density, edges, color=(theme._PRIMARY, _TEAL)[side], fill=True, alpha=0.75)
            ax.plot(x, np.exp(-(x**2) / 2) / np.sqrt(2 * np.pi), color=theme._TEXT_COLOR, label="N(0, 1)")
            # A constant vector can still look Gaussian when pooled over many random directions.
            median_sd = np.median(values.std(axis=0))
            ax.set_title(f"View {side + 1}   ·   Median SD within direction {median_sd:.2f}", fontsize=11)
            ax.set_xlabel(f"Projection   ·   Outside range {1 - counts.sum() / values.size:.1%}", fontsize=10)
            ax.set_xlim(-4, 4)
            ax.legend(loc="upper right", fontsize=10)
        fig.axes[0].set_ylabel("Density", fontsize=11)
        return _rgb(fig)


def temporal_image(metrics, gamma):
    roles = ("student", "teacher")
    labels = ("Student\nvisible", "EMA\nfull")
    with mpl.rc_context():
        theme.use_openai_like_theme()
        fig = Figure(figsize=(12, 6.2), layout="constrained")
        fig.suptitle("Within-night dynamics   ·   Validation   ·   Equal weight per night", fontsize=15)
        axes = fig.subplots(2, 2)
        for ax, title, key in (
            (axes[0, 0], "Mean temporal SD", "val_{}_sigma_mean"),
            (axes[0, 1], "Effective rank", "val_temporal_{}_effective_rank"),
        ):
            theme.style_axes(ax, show_grid=True)
            values = [float(metrics[key.format(role)]) for role in roles]
            bars = ax.barh(labels, values, color=[theme._PRIMARY_DARK, _TEAL], height=0.52)
            ax.bar_label(
                bars,
                labels=[f"{v:.4g}" for v in values],
                padding=6,
                bbox=dict(facecolor="white", edgecolor="none", pad=1),
            )
            ax.invert_yaxis()
            ax.set_title(title, fontsize=13)
            ax.margins(x=0.3, y=0.25)
        if gamma is not None:
            ax = axes[0, 0]
            ax.axvline(gamma, ymin=0.5, color=theme._TEXT_COLOR, linestyle="--", linewidth=1)
            ax.text(gamma, 0.5, f" γ = {gamma:g}", va="center", fontsize=10)

        cmap = mpl.colors.LinearSegmentedColormap.from_list("cosine", [theme._PRIMARY_DARK, "#FFFFFF", _TEAL])
        cmap.set_bad(theme._GRID_COLOR)
        for ax, kind, label in zip(axes[1], ("raw", "centered"), ("Raw", "Night-centered"), strict=True):
            values = np.array(
                [
                    [
                        float(metrics.get(f"val_temporal_{role}_{kind}_cosine_{s}s", np.nan))
                        for s in TEMPORAL_LAGS_SECONDS
                    ]
                    for role in roles
                ]
            )
            image = ax.imshow(values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
            ax.set_title(f"{label} cosine similarity", fontsize=13, pad=10)
            ax.set_yticks(range(2), labels)
            ax.set_xticks(range(4), ["10 s", "1 min", "5 min", "30 min"])
            for (i, j), value in np.ndenumerate(values):
                color = "white" if abs(value) > 0.65 else theme._TEXT_COLOR
                ax.text(j, i, f"{value:.3f}" if np.isfinite(value) else "—", ha="center", va="center", color=color)
        fig.colorbar(image, ax=axes[1], ticks=[-1, 0, 1], shrink=0.9)
        return _rgb(fig)


def prediction_image(prediction, target, positions, *, future, token_seconds):
    offsets = (positions - positions[0]).numpy()
    # Cap the infill timeline so a single masked token remains visible on a whole-night example.
    n = np.searchsorted(offsets, 1800 / token_seconds) if not future else len(offsets)
    offsets = offsets[:n]
    sample = np.stack([x[:n].float().numpy() for x in (target, prediction)])
    error = np.abs(sample[0] - sample[1]).mean(axis=-1)
    states = sample[:, :, :32].transpose(0, 2, 1)
    timeline = np.full((*states.shape[:2], offsets[-1] + 1), np.nan)
    timeline[:, :, offsets] = states
    bound = np.abs(states).max() or 1
    start = 0 if future else int(positions[0]) * token_seconds
    end = start + timeline.shape[-1] * token_seconds
    title = "Future prediction" if future else "Masked infill (up to 30 min)"
    with mpl.rc_context():
        theme.use_openai_like_theme()
        fig = Figure(figsize=(12, 6.2), layout="constrained")
        fig.suptitle(f"{title}   ·   One validation view   ·   First {states.shape[1]} features", fontsize=14)
        axes = fig.subplots(3, 1, sharex=True)
        cmap = mpl.colors.LinearSegmentedColormap.from_list("state", [theme._PRIMARY_DARK, "#FFFFFF", _TEAL])
        cmap.set_bad(theme._GRID_COLOR)
        for ax, state, label in zip(axes[:2], timeline, ("EMA target", "Prediction"), strict=True):
            image = ax.imshow(
                state,
                aspect="auto",
                extent=(start, end, state.shape[0], 0),
                cmap=cmap,
                vmin=-bound,
                vmax=bound,
                interpolation="nearest",
            )
            ax.set_ylabel(label, fontsize=11)
        fig.colorbar(image, ax=axes, shrink=0.85)
        ax = axes[-1]
        theme.style_axes(ax, show_grid=True)
        ax.scatter(start + (offsets + 0.5) * token_seconds, error, color=theme._PRIMARY_DARK, s=18)
        ax.set_ylabel("MAE\nAll features", fontsize=10)
        ax.set_ylim(0, error.max() * 1.15 or 0.1)
        ax.set_xlabel(
            "Seconds after cutoff" if future else "Seconds from start   ·   Gray marks visible tokens",
            fontsize=11,
        )
        return _rgb(fig)
