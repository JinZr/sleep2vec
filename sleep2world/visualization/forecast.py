import matplotlib as mpl
from matplotlib.figure import Figure
import numpy as np

from sleep2world.forecast_probe import TEACHER_LAGS
from sleep2world.visualization import theme
from sleep2world.visualization.events import _TEAL, _TITLES, _rgb


def render_clinical_forecast(epoch, probe, metrics, task):
    titles = {
        "stage_transition": "Any stage transition",
        "respiratory_onset": "Apnea / hypopnea onset after 5 clear minutes",
        "respiratory_duration": "First new event · Complete duration",
        "respiratory_burden": "Total event seconds",
    }
    ranking = task in ("stage_transition", "respiratory_onset")
    measures = (
        [("night_auprc", "Mean within-night AUPRC")] if ranking else [("mae_seconds", "MAE (s) · lower is better")]
    )
    if task == "respiratory_onset":
        measures.append(("pooled_specificity_at_90_sensitivity", "Pooled specificity at ≥90% sensitivity"))
    routes = [(src, dst) for src in probe.channels for dst in probe.channels]
    prefix = f"val_forecast_{task}_5min_"
    with mpl.rc_context():
        theme.use_openai_like_theme()
        fig = Figure(figsize=(7 * len(measures) + 2, 2.0 + 0.72 * len(routes)), layout="constrained")
        axes = fig.subplots(1, len(measures), squeeze=False)[0]
        fig.suptitle(f"Epoch {epoch}   ·   Next 5 min   ·   {titles[task]}", fontsize=14, fontweight="bold")
        for ax, (metric, label) in zip(axes, measures, strict=True):
            theme.style_axes(ax, show_grid=False)
            ax.set_title(label, fontsize=11)
            y = np.arange(len(routes))
            ax.set_yticks(y, [f"{src} -> {dst}" for src, dst in routes], fontsize=10)
            for method, offset, color in (("Forecast", -0.18, _TEAL), ("Copy", 0.18, "#9197AB")):
                values = []
                for src, dst in routes:
                    key = f"to_{dst}" if method == "Forecast" else "copy"
                    values.append(metrics[f"{prefix}{src}_{key}_{metric}"])
                bars = ax.barh(y + offset, np.nan_to_num(values, nan=0), height=0.32, color=color, label=method)
                labels = [f"{v:.3f}" if np.isfinite(v) else "N/A" for v in values]
                ax.bar_label(bars, labels=labels, padding=4, fontsize=9)
            ax.invert_yaxis()
            ax.set_xlim(0, 1.15 if ranking else max(ax.get_xlim()[1] * 1.15, 1))
        theme.add_openai_legend(axes[-1], loc="lower right", bbox_to_anchor=(1, 1.09), fontsize=9)
        # Every route sees the same windows, including the same exclusions for missing labels.
        key = prefix + probe.channels[0] + "_"
        support = f"{metrics[key + 'windows']:,.0f} windows"
        if ranking:
            support += f"   ·   {metrics[key + 'eligible_nights']:.0f} nights with both classes for AUPRC"
        fig.supxlabel(support, fontsize=10)
        return _rgb(fig)


def render_forecast(epoch, probe, metrics):
    leads = sorted(probe.cfg.lead_tokens)
    x = np.arange(len(leads))
    tasks = [probe.stage, *probe.events]
    colors = {"Offline": theme._PRIMARY_DARK, "Copy": "#9197AB", "Forecast": _TEAL}
    with mpl.rc_context():
        theme.use_openai_like_theme()
        rows = len(tasks) + 1 + int(probe.example is not None)
        fig = Figure(figsize=(14, 3.15 * rows), layout="constrained")
        axes = fig.subplots(rows, 3)
        fig.suptitle(
            f"Epoch {epoch}   ·   Matched targets   ·   {probe.cfg.context_tokens / 2:g} min history"
            f"   ·   {probe.cfg.attention} attention",
            fontsize=15,
            fontweight="bold",
        )
        for ax in axes.flat:
            theme.style_axes(ax, show_grid=True)
            ax.set_xticks(x, [f"{k / 2:g} min" for k in leads])
            ax.tick_params(labelsize=9, pad=3)
        for task, (overall, subset, gain) in zip(tasks, axes):
            prefix = f"val_probe_{task}_"
            staging = task == probe.stage
            title = task.title() if staging else _TITLES[task]
            measure = "macro_f1" if staging else "night_auroc"
            part = "changed" if staging else "onset"
            label = "Macro-F1" if staging else "Within-night AUROC"
            overall.set_title(f"{title}   ·   {label}", fontsize=11)
            subset.set_title("Stage changed" if staging else "Event-free last 5 min", fontsize=11)
            gain.set_title("Forecast minus copy (pp)", fontsize=11)
            for ax, restricted in ((overall, False), (subset, True)):
                suffix = f"{part}_{measure}" if restricted else measure
                for name, color in colors.items():
                    mode = "offline_matched" if name == "Offline" else name.lower()
                    keys = [mode if name == "Offline" and not restricted else f"{mode}_lead{k}" for k in leads]
                    values = [metrics[f"{prefix}{key}_{suffix}"] for key in keys]
                    ax.plot(x, values, color=color, marker="o", ms=4, lw=1.8, label=name)
                ax.set_ylim(0, 1)
            gain.axhline(0, color=theme._TEXT_COLOR, lw=0.9)
            for offset, suffix, color, name in (
                (-0.18, measure, _TEAL, "All"),
                (0.18, f"{part}_{measure}", theme._PRIMARY_MID, "Changed" if staging else "Onset"),
            ):
                values = [100 * metrics[f"{prefix}forecast_minus_copy_lead{k}_{suffix}"] for k in leads]
                gain.bar(x + offset, values, width=0.35, color=color, label=name)
            theme.add_openai_legend(gain, loc="best", fontsize=8)
        theme.add_openai_legend(axes[0, 0], loc="best", fontsize=8)
        for ax, metric, title in zip(
            axes[len(tasks)], ("variance_ratio", "regression_slope"), ("Variance ratio", "Regression slope")
        ):
            ax.set_title(title, fontsize=11)
            ax.axhline(1, color="#9197AB", lw=1, ls="--")
            ax.plot(x, [float(metrics[f"val_forecast_lead{k}_{metric}"]) for k in leads], marker="o", color=_TEAL)
        distance = axes[len(tasks), -1]
        distance.set_title("Teacher mean squared change", fontsize=11)
        distance.set_xticks(range(len(TEACHER_LAGS)), [f"{lag / 2:g} min" for lag in TEACHER_LAGS])
        distance.plot(
            [float(metrics[f"val_teacher_lag{lag}_distance"]) for lag in TEACHER_LAGS],
            marker="o",
            color=theme._PRIMARY_DARK,
        )
        if probe.example is not None:
            scores, truth = probe.example
            valid = np.flatnonzero(truth >= 0)
            for ax, values, name in zip(axes[-1], scores, colors, strict=True):
                ax.grid(False)
                ax.set_title(f"{name}   ·   One future block", fontsize=11)
                image = ax.imshow(
                    values.T,
                    aspect="auto",
                    cmap=theme._OPENAI_BLUE_CMAP,
                    vmin=scores.min(),
                    vmax=scores.max(),
                    interpolation="nearest",
                )
                ax.scatter(valid, truth[valid], marker="o", s=10, color="#D85957")
                ticks = np.unique(np.linspace(0, len(truth) - 1, min(len(truth), 5), dtype=int))
                ax.set_xticks(ticks, [f"{(i + 1) / 2:g}" for i in ticks])
                ax.set_yticks(range(len(probe.names)), probe.names)
                ax.set_xlabel("Minutes from cutoff", fontsize=10)
            fig.colorbar(image, ax=axes[-1], shrink=0.75)
            fig.supxlabel(
                "Example only   ·   Common offline ridge scores (uncalibrated)   ·   Red dots show true stages",
                fontsize=9,
            )
        return _rgb(fig)
