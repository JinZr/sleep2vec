import matplotlib as mpl
from matplotlib.figure import Figure
import numpy as np
from scipy.special import softmax

from sleep2world.visualization import theme
from sleep2world.visualization.events import _TEAL, _TITLES, _rgb

_COLORS = {
    "offline": theme._PRIMARY_DARK,
    "copy": "#878B9F",
    "forecast": _TEAL,
    "expected_center": "#C47318",
    "greedy": "#9752AF",
}
_NAMES = {
    "offline": "Offline",
    "copy": "Copy",
    "forecast": "Forecast",
    "expected_center": "Expected center",
    "greedy": "Greedy path",
}
_TRUE = "#D85957"


def _figure(title, rows, cols, *, grid=True):
    fig = Figure(figsize=(14, rows * 2.45 + 1.2), layout="constrained")
    axes = fig.subplots(rows, cols, squeeze=False, sharex=False)
    fig.suptitle(title, fontsize=15, fontweight="bold")
    for ax in axes.flat:
        theme.style_axes(ax, show_grid=grid)
        ax.tick_params(labelsize=9, pad=4)
    return fig, axes


def _forecast(title, probe, curves, minutes):
    fig, axes = _figure(title + "   ·   Validation by lead", 5, 2)
    for method in probe.methods:
        line = dict(color=_COLORS[method], lw=1.8, label=_NAMES[method])
        for ax, metric in zip(axes[0], ("macro_f1", "accuracy"), strict=True):
            ax.plot(minutes, curves[probe.stage, method, metric], **line)
    axes[0, 0].set_title("Stage5   ·   Macro-F1", fontsize=11)
    axes[0, 1].set_title("Stage5   ·   Accuracy", fontsize=11)
    for i, task in enumerate(probe.events):
        for onset, subset in ((False, "All"), (True, "Event-free last 5 min")):
            row = axes[1 + 2 * i + int(onset)]
            for j, metric in enumerate(("AUROC", "Average precision")):
                ax = row[j]
                for key in probe.methods:
                    ax.plot(minutes, curves[task, key, onset][:, j], color=_COLORS[key], lw=1.8, label=_NAMES[key])
                ax.set_title(f"{_TITLES[task]}   ·   {metric}   ·   {subset}", fontsize=11)
            row[0].axhline(0.5, color=theme._PRIMARY_LIGHT, ls="--", lw=0.8)
    for ax in axes.flat:
        ax.set_ylim(0, 1.01)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=len(names), fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel("Minutes from cutoff   ·   Mean over eligible nights", fontsize=10)
    return _rgb(fig)


def _stage_timeline(title, probe, examples):
    fig, axes = _figure(title + "   ·   Sleep stage", len(probe.methods), len(examples), grid=False)
    for column, example in enumerate(examples):
        axes[0, column].set_title(f"Window {column + 1}", fontsize=12)
        truth = example[probe.stage]
        valid = np.flatnonzero(truth >= 0)
        for row, method in enumerate(probe.methods):
            ax = axes[row, column]
            image = ax.imshow(
                softmax(example[probe.stage, method], axis=-1).T,
                extent=(0, len(truth) / 2, len(probe.names) - 0.5, -0.5),
                aspect="auto",
                interpolation="nearest",
                vmin=0,
                vmax=1,
                cmap=theme._OPENAI_BLUE_CMAP,
            )
            ax.set_yticks(range(len(probe.names)), probe.names)
            ax.scatter((valid + 0.5) / 2, truth[valid], s=9, color=_TRUE)
            if column == 0:
                ax.set_ylabel(_NAMES[method], color=_COLORS[method], fontsize=10)
    fig.colorbar(image, ax=axes, shrink=0.75)
    fig.supxlabel(
        "Minutes from cutoff   ·   Uncalibrated softmax of ridge scores   ·   Red dots show annotated stages",
        fontsize=10,
    )
    return _rgb(fig)


def _events(title, probe, examples, minutes):
    fig, axes = _figure(title + "   ·   Future events", len(probe.events), len(examples))
    for column, example in enumerate(examples):
        for row, task in enumerate(probe.events):
            ax = axes[row, column]
            truth = example[task]
            empty = (truth < 0).all()
            edges = np.r_[0, minutes]
            for method in probe.methods:
                ax.stairs(
                    example[task, method], edges, baseline=None, color=_COLORS[method], lw=1.4, label=_NAMES[method]
                )
            ax.stairs(
                truth == 1,
                edges,
                fill=True,
                color=_TRUE,
                alpha=0.17,
                transform=ax.get_xaxis_transform(),
            )
            ax.stairs(
                truth < 0,
                edges,
                fill=True,
                color=theme._ROUTING_MASK,
                alpha=0.29,
                transform=ax.get_xaxis_transform(),
            )
            if empty:
                ax.text(0.5, 0.92, "No scored labels", transform=ax.transAxes, ha="center", va="top", fontsize=9)
            ax.set_title(f"Window {column+1}   ·   {_TITLES[task]}", fontsize=11)
            if column == 0:
                ax.set_ylabel("Ridge score", fontsize=10)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=len(names), fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel("Minutes from cutoff   ·   Red = positive, grey = missing", fontsize=9)
    return _rgb(fig)


def _distribution(title, examples):
    fig, axes = _figure(title + "   ·   Future state codes", 2, len(examples), grid=False)
    for col, e in enumerate(examples):
        probs, true = e["probabilities"], e["codes"]
        top = np.argsort(-probs.mean(0))[:16]
        top = np.concatenate((top, np.setdiff1d(true, top)))
        selected = probs[:, top]
        remaining = np.maximum(1 - selected.sum(-1), 0)
        extent = (0, len(probs) / 2, len(top) - 0.5, -0.5)
        ax = axes[0, col]
        ax.set_title(f"Window {col+1}   ·   Top 16 + observed codes", fontsize=10)
        ticks = np.arange(0, len(top), max(1, int(np.ceil(len(top) / 12))))
        ax.set_yticks(ticks, top[ticks], fontsize=7)
        vmax = max(1e-6, float(selected.max()))
        im = ax.imshow(
            selected.T,
            cmap=theme._OPENAI_BLUE_CMAP,
            aspect="auto",
            extent=extent,
            interpolation="nearest",
            vmin=0,
            vmax=vmax,
        )
        x, y = np.where(true[:, None] == top)
        ax.scatter((x + 0.5) / 2, y, s=8, color=_TRUE)
        fig.colorbar(im, ax=ax, shrink=0.8, format=mpl.ticker.PercentFormatter(1))
        other = axes[1, col]
        leads = (np.arange(len(probs)) + 0.5) / 2
        other.plot(leads, remaining, color=_TEAL)
        other.set(xlim=(0, len(probs) / 2), ylim=(0, 1.04))
        other.set_title("Probability mass in all other codes", fontsize=10)
        other.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1))
    fig.supxlabel(
        "Minutes from cutoff   ·   Red dots show the true teacher code. Rows are selected separately in each window.",
        fontsize=10,
    )
    return _rgb(fig)


def _uncertainty(title, curves, minutes):
    fig, axes = _figure(title + "   ·   Code uncertainty", 2, 3)
    for ax, (key, heading) in zip(
        axes.flat,
        [
            ("entropy", "Entropy (nats)"),
            ("effective_codes", "Mean effective code count"),
            ("nll", "Negative log likelihood (nats)"),
        ],
    ):
        ax.set_title(heading, fontsize=11)
        ax.plot(minutes, curves[key], lw=1.8, label="Forecast", color=_TEAL)
        if key == "nll":
            ax.plot(minutes, curves["prior_nll"], lw=1.6, ls="--", label="Training prior", color=theme._PRIMARY_DARK)
            theme.add_openai_legend(ax, fontsize=8)
        ax.set_xlabel("Minutes from cutoff", fontsize=9)
    for ax, mode, name in zip(axes[1], ["", "prior_"], ["Forecast", "Training prior"]):
        ax.set_title(name + "   ·   Code accuracy", fontsize=11)
        for k, color in zip((1, 5, 20), (_TEAL, theme._PRIMARY_DARK, "#C47318")):
            key = f"{mode}top{k}_accuracy"
            if key in curves:
                ax.plot(minutes, curves[key], label=f"Top {k}", color=color, lw=1.7)
        ax.set_ylim(0, 1.01)
        ax.set_xlabel("Minutes from cutoff", fontsize=9)
        theme.add_openai_legend(ax, fontsize=8, loc="best")
    ax = axes[1, 2]
    predicted, observed = curves["calibration"]
    ax.set_title("Top-1 reliability   ·   All leads", fontsize=11)
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color=theme._ROUTING_MASK)
    ax.plot(predicted, observed, color=_TEAL, marker="o", lw=1.6)
    ax.set(xlim=(0, 1.01), ylim=(0, 1.01))
    ax.set_xlabel("Mean confidence", fontsize=9)
    ax.set_ylabel("Observed accuracy", fontsize=9)
    return _rgb(fig)


def _ar_trajectories(title, probe, examples):
    fig, axes = _figure(title + "   ·   Sampled future trajectories", len(examples), 1, grid=False)
    colors = ["#f2a600", "#00b894", theme._PRIMARY_DARK, "#008a17", "#ec4647"]
    cmap = mpl.colors.ListedColormap(colors).with_extremes(under=theme._ROUTING_MASK)
    for i, (ax, e) in enumerate(zip(axes.flat, examples, strict=True)):
        stages = np.vstack((e[probe.stage], e["paths"]))
        labels = ["Annotated", "Teacher code", "Greedy"] + [f"Sample {j + 1}" for j in range(len(stages) - 3)]
        ax.imshow(
            stages,
            cmap=cmap,
            interpolation="nearest",
            aspect="auto",
            extent=(0, stages.shape[1] / 2, len(stages) - 0.5, -0.5),
            vmin=-0.5,
            vmax=len(colors) - 0.5,
        )
        ax.hlines(np.arange(0.5, len(stages) - 1), 0, stages.shape[1] / 2, lw=0.7, color="white")
        ax.set_yticks(range(len(stages)), labels, fontsize=8)
        ax.set_title(f"Window {i + 1}", fontsize=10)
    handles = [mpl.patches.Patch(color=color, label=name) for color, name in zip(colors, probe.names, strict=True)]
    handles.append(mpl.patches.Patch(color=theme._ROUTING_MASK, label="Unknown"))
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), fontsize=10)
    axes[-1, 0].set_xlabel(
        "Minutes from cutoff   ·   Code colors use the most frequent training stage per code", fontsize=10
    )
    return _rgb(fig)


def _ar_errors(title, curves, minutes):
    fig, axes = _figure(title + "   ·   State code forecasting", 1, 2)
    loss, gap = axes[0]
    for key, name, color in (
        ("nll", "Sampled marginal", _TEAL),
        ("greedy_nll", "Greedy path", _COLORS["greedy"]),
        ("teacher_forced_nll", "Teacher forced", theme._PRIMARY_DARK),
    ):
        loss.plot(minutes, curves[key], label=name, color=color, lw=1.8)
    loss.set_title("Negative log likelihood (nats)", fontsize=11)
    handles, names = loss.get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=3, fontsize=10)
    gap.plot(minutes, curves["nll_gap"], lw=1.8, color=_TEAL)
    gap.axhline(0, color=theme._ROUTING_MASK, lw=1, ls="--")
    gap.set_title("Marginal minus teacher-forced NLL (nats)", fontsize=11)
    loss.set_xlabel("Minutes from cutoff", fontsize=10)
    gap.set_xlabel("Minutes from cutoff   ·   Teacher forcing uses true prior codes", fontsize=9)
    return _rgb(fig)


def _ar_dynamics(title, probe, curves, minutes):
    fig, axes = _figure(title + "   ·   Stage dynamics", 2, 4, grid=False)
    duration, switches, agreement, diversity = axes[1]
    methods = (
        ("annotated", "Annotated", _TRUE),
        ("teacher", "Teacher code", theme._PRIMARY_DARK),
        ("greedy", "Greedy", _COLORS["greedy"]),
        ("sampled", "Sampled", _TEAL),
    )
    for i, (key, label, color) in enumerate(methods):
        stats = curves["dynamics", key]
        ax = axes[0, i]
        im = ax.imshow(
            stats["transitions"],
            cmap=theme._OPENAI_BLUE_CMAP.with_extremes(bad=theme._ROUTING_MASK),
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )
        ax.set_title(label, color=color, fontsize=11)
        ax.set_yticks(range(len(probe.names)), probe.names)
        ax.set_xticks(range(len(probe.names)), probe.names)
        if not i:
            ax.set_ylabel("From stage", fontsize=10)
        ax.set_xlabel("Next stage", fontsize=10)
        for panel, x, data, start in (
            (duration, minutes, stats["runs"], 1),
            (switches, np.arange(len(minutes)), stats["switches"], 0),
        ):
            if len(data):
                counts = np.bincount(data, minlength=len(x) + start)[start:]
                panel.step(x, counts[::-1].cumsum()[::-1] / len(data), where="pre", lw=1.5, color=color)
        agreement.plot(minutes[:-1], stats["agreement"], color=color, label=label, lw=1.5)
    fig.colorbar(im, ax=axes[0], shrink=0.8, format=mpl.ticker.PercentFormatter(1))
    diversity.plot(minutes, curves["sample_disagreement"], color=_TEAL, lw=1.5)
    for panel, heading, xlabel in (
        (duration, "Run length ≥ x", "Minutes in window"),
        (switches, "Switches ≥ x", "Count per complete window"),
        (agreement, "Same stage at lag", "Lag (min)"),
        (diversity, "Sample pairs disagree", "Minutes from cutoff"),
    ):
        panel.set_title(heading, fontsize=10)
        panel.set_xlabel(xlabel, fontsize=9)
        panel.set_ylim(0, 1.02)
        panel.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1))
    fig.supxlabel(
        "Colors match the panel titles above   ·   Stage proxy uses training modes per code   ·   Gaps split runs",
        fontsize=9,
    )
    return _rgb(fig)


def render_predictor(epoch, probe, curves):
    flags = probe.cfg.eval_visualizations
    title = f"Epoch {epoch}   ·   {probe.cfg.probe.predictor.context_tokens/2:g} min history"
    examples = [data for _, data in probe.examples]
    minutes = np.arange(1, probe.cfg.data.future_tokens + 1) / 2
    images = {}
    with mpl.rc_context():
        theme.use_openai_like_theme()
        if flags.probe_forecast.enabled:
            images["val_probe_forecast"] = _forecast(title, probe, curves, minutes)
        if flags.probe_forecast_timeline.enabled:
            images["val_probe_forecast_timeline"] = _stage_timeline(title, probe, examples)
        if flags.probe_forecast_events.enabled:
            images["val_probe_forecast_events"] = _events(title, probe, examples, minutes)
        if flags.probe_codebook_distribution.enabled:
            images["val_probe_codebook_distribution"] = _distribution(title, examples)
        if flags.probe_codebook_uncertainty.enabled:
            images["val_probe_codebook_uncertainty"] = _uncertainty(title, curves, minutes)
        if probe.ar:
            if flags.probe_ar_trajectories.enabled:
                images["val_probe_ar_trajectories"] = _ar_trajectories(title, probe, examples)
            if flags.probe_ar_error_accumulation.enabled:
                images["val_probe_ar_error_accumulation"] = _ar_errors(title, curves, minutes)
            if flags.probe_ar_dynamics.enabled:
                images["val_probe_ar_dynamics"] = _ar_dynamics(title, probe, curves, minutes)
    return images
