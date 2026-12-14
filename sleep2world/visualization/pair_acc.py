from __future__ import annotations

import textwrap
import typing as t

from matplotlib.colors import PowerNorm
import matplotlib.pyplot as plt
import numpy as np

from sleep2world.visualization.events import _rgb
from sleep2world.visualization.heatmaps import add_axis_title_boxes, render_matrix_heatmap
from sleep2world.visualization.theme import _OPENAI_BLUE_CMAP


def render_single_channel_heatmap(totals, names):
    wins, counts = totals.cpu().numpy()
    accuracy = np.divide(wins, counts, where=counts > 0, out=np.full(counts.shape, np.nan))
    fig = render_pair_acc_heatmap(accuracy, counts, names, title="Single-Channel Alignment (Top-1)")
    try:
        return _rgb(fig)
    finally:
        plt.close(fig)


def render_pair_acc_heatmap(
    matrix: np.ndarray,
    counts: np.ndarray,
    modality_names: t.Sequence[str],
    *,
    title: str = "Alignment Accuracy (Top-1)",
) -> plt.Figure:
    mat = np.array(matrix, dtype=np.float32, copy=True)
    size = len(modality_names)
    if mat.shape != (size, size):
        raise ValueError(f"pair acc matrix shape {mat.shape} does not match modalities {size}x{size}")
    annotations = np.empty(mat.shape, dtype=object)
    for i, j in np.ndindex(mat.shape):
        annotations[i, j] = f"{mat[i, j]:.3f}\nn={counts[i, j]}" if counts[i, j] else "—\nn=0"
    names = [name.replace("+", " + ") for name in modality_names]
    # A cell holds three 8 pt lines; a fourth runs into the neighbouring row, so widen the wrap until three suffice.
    wrap = 28
    while any(len(textwrap.wrap(name, wrap, break_long_words=False)) > 3 for name in names):
        wrap += 1
    labels = [textwrap.fill(name, wrap, break_long_words=False) for name in names]
    # Both label margins grow with the longest wrapped line: 8 pt Roboto Mono advances 0.067 in per character.
    label_inches = 0.07 * max(len(line) for label in labels for line in label.split("\n"))
    left, bottom = label_inches + 0.9, label_inches + 1.0
    width, height = max(8.2, left + 0.65 * size + 2.1), max(8.0, bottom + 0.65 * size + 1.6)

    fig = render_matrix_heatmap(
        mat,
        labels,
        labels,
        title=title,
        xlabel="Positive view channels",
        ylabel="Anchor view channels",
        cmap=_OPENAI_BLUE_CMAP.with_extremes(bad="#E8EBF2"),
        norm=PowerNorm(gamma=0.5, vmin=0.0, vmax=1.0),
        figsize=(width, height),
        annotation_texts=annotations,
        annotation_formatter=lambda value: f"{value:.3f}",
        annotation_fontsize=8,
        annotation_fontweight="normal",
        colorbar_title="Accuracy",
        colorbar_fraction=0.045,
        colorbar_pad=0.02,
        subplots_adjust={"left": left / width, "right": 0.94, "bottom": bottom / height, "top": 0.90},
    )
    ax = fig.axes[0]
    ax.tick_params(axis="x", pad=6, labelsize=8)
    ax.tick_params(axis="y", pad=7, labelsize=8)
    ax.xaxis.labelpad = 34
    for label in ax.get_xticklabels():
        label.set_rotation(60)
        label.set_ha("right")
        label.set_rotation_mode("anchor")
    add_axis_title_boxes(
        fig,
        ax,
        xlabel="Positive view channels",
        ylabel="Anchor view channels",
        x_box_height=0.035,
        y_box_width=0.035,
        label_gap=0.012,
        figure_margin=0.012,
    )
    return fig
