import matplotlib as mpl
from matplotlib.figure import Figure
import numpy as np

from sleep2world.common import get_probe_stage_names
from sleep2world.visualization import theme
from sleep2world.visualization.events import _TEAL, _TITLES, _rgb


def render_codebook_profiles(title, stage_counts, event_counts):
    names = get_probe_stage_names("stage5")
    totals = stage_counts.sum(axis=1)
    dominant = np.where(totals > 0, stage_counts.argmax(axis=1), len(names))
    order = np.argsort(dominant, kind="stable")
    with np.errstate(invalid="ignore"):
        stages = stage_counts.T / totals
        rates = np.stack([counts[:, 1] / counts.sum(axis=1) for counts in event_counts.values()])
    with mpl.rc_context():
        theme.use_openai_like_theme()
        fig = Figure(figsize=(14, 6), layout="constrained")
        axes = fig.subplots(2, 1, sharex=True, height_ratios=[len(names), len(rates)])
        fig.suptitle(title, fontsize=15, fontweight="bold")
        for ax, values, labels, heading in (
            (axes[0], stages, names, "Stage composition within each code"),
            (axes[1], rates, [_TITLES[name] for name in event_counts], "Event prevalence within each code"),
        ):
            theme.style_axes(ax, show_grid=False)
            ax.set_title(heading, fontsize=12, loc="left", pad=7)
            image = ax.imshow(
                values[:, order],
                cmap=theme._OPENAI_BLUE_CMAP.with_extremes(bad=theme._ROUTING_MASK),
                vmin=0,
                vmax=1,
                interpolation="nearest",
                aspect="auto",
            )
            ax.set_yticks(range(len(labels)), labels)
            ax.tick_params(labelsize=9, pad=4)
        ticks = np.linspace(0, len(order) - 1, min(len(order), 16), dtype=int)
        axes[-1].set_xticks(ticks, order[ticks])
        axes[-1].set_xlabel("Code ID, sorted by most frequent stage", fontsize=11)
        fig.colorbar(image, ax=axes, shrink=0.8, format=mpl.ticker.PercentFormatter(1))
        fig.supxlabel("Grey indicates no scored 30-second tokens for that task.", fontsize=9)
        return _rgb(fig)


def render_codebook_timeline(title, stages, codes, events):
    names = get_probe_stage_names("stage5")
    edges = np.arange(len(stages) + 1) / 120
    with mpl.rc_context():
        theme.use_openai_like_theme()
        fig = Figure(figsize=(14, 6), layout="constrained")
        axes = fig.subplots(2 + len(events), 1, sharex=True, height_ratios=[2, 2] + [0.6] * len(events))
        fig.suptitle(title, fontsize=15, fontweight="bold")
        for ax in axes:
            theme.style_axes(ax, show_grid=False)
            ax.grid(axis="x", color=theme._GRID_COLOR, lw=0.9)
            ax.tick_params(labelsize=9, pad=4)
        order = [0, 4, 1, 2, 3]
        y = np.where(stages >= 0, np.argsort(order)[stages], np.nan)
        axes[0].stairs(y, edges, baseline=None, color=theme._TEXT_COLOR, lw=1.1)
        axes[0].set_yticks(range(len(order)), [names[i] for i in order])
        axes[0].set_ylim(len(order) - 0.65, -0.35)
        axes[1].scatter((edges[:-1] + edges[1:]) / 2, codes, s=5, color=theme._PRIMARY_DARK, linewidths=0)
        axes[1].set_ylabel("Code ID", fontsize=10)
        axes[1].yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4, integer=True))
        for ax, (name, labels) in zip(axes[2:], events.items(), strict=True):
            ax.set_yticks([0.5], [_TITLES[name]])
            ax.set_ylim(0, 1)
            ax.stairs(labels < 0, edges, fill=True, color=theme._ROUTING_MASK)
            ax.stairs(labels == 1, edges, fill=True, color="#D85957")
        axes[-1].set_xlim(0, edges[-1])
        axes[-1].set_xlabel("Hours from recording start", fontsize=11)
        fig.supxlabel("Red marks positive 30-second tokens. Grey marks missing event labels.", fontsize=9)
        return _rgb(fig)


def render_codebook_retention(rows):
    reference = next(row for row in rows if row["representation"] == "continuous")
    sizes = sorted({row["num_codes"] for row in rows if row["num_codes"]})
    measures = {
        "stage5_macro_f1": "Sleep staging   ·   Macro-F1",
        "ah_event_night_auroc": "Apnea / hypopnea   ·   Within-night AUROC",
        "arousal_coarse_night_auroc": "Arousal   ·   Within-night AUROC",
    }
    with mpl.rc_context():
        theme.use_openai_like_theme()
        fig = Figure(figsize=(15, 5), layout="constrained")
        axes = fig.subplots(1, len(measures))
        fig.suptitle("Validation probes on frozen teacher features", fontsize=15, fontweight="bold")
        for ax, (key, label) in zip(axes, measures.items(), strict=True):
            theme.style_axes(ax, show_grid=True)
            ax.set_title(label, fontsize=11)
            ax.set_xticks(range(len(sizes)), sizes)
            ax.axhline(reference[key], color=theme._TEXT_COLOR, lw=1.2, label="Continuous")
            for mode, name, color in (("center", "Center", theme._PRIMARY_DARK), ("one_hot", "One-hot", _TEAL)):
                for norm, style, marker in (("none", "-", "o"), ("l2", "--", "s")):
                    values = {
                        row["num_codes"]: row[key]
                        for row in rows
                        if row["representation"] == mode and row["normalization"] == norm
                    }
                    if values:
                        ax.plot(
                            range(len(sizes)),
                            [values[k] for k in sizes],
                            color=color,
                            ls=style,
                            marker=marker,
                            label=f"{name} ({'L2' if norm == 'l2' else 'raw'})",
                        )
            if not any(np.isfinite(row[key]) for row in rows):
                ax.set_ylim(0, 1)
                ax.text(0.5, 0.5, "No eligible observations", transform=ax.transAxes, ha="center", va="center")
        axes[1].set_xlabel("Number of codes", fontsize=11)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=len(labels), fontsize=9)
        return _rgb(fig)
