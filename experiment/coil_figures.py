"""Figures of the coil-space comparison (Agg backend, 300 dpi).

Three PNG outputs under ``results/figures/``, one figure per function:

* ``coil_violins.png`` — violin plot of the per-channel correlations
  for conditions A and B (14 channels x 2 = 28 violins, A green / B
  blue): the coil-space replica of the article's figure 2a;
* ``coil_ctw_paths_A.png`` / ``coil_ctw_paths_B.png`` — the 63 CTW
  warping paths of each condition superimposed in one plot (article's
  supplementary figure S1a/S1b style), drawn from the paths saved by
  ``run_alignments``.

Usage:
    py src\\coil_figures.py
"""

import argparse
import logging

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

try:
    from . import coil_stats, ctw_coils, paths, run_alignments
    from .paths import FIGURES_DIR
except ImportError:  # executed as a script from inside src/
    import coil_stats
    import ctw_coils
    import paths
    import run_alignments
    from paths import FIGURES_DIR

LOGGER = logging.getLogger("coil_figures")

#: Violin colors per condition (A green / B blue, article's figure 2a).
CONDITION_COLORS = {"A": "lightgreen", "B": "lightblue"}

#: Path color per condition (article's supplementary figures S1a/S1b).
PATH_COLORS = {"A": "lightgreen", "B": "lightblue"}


def save_figure(fig, filename):
    """
    Save one figure to results/figures/ at 300 dpi.

    Args:
        fig (matplotlib.figure.Figure): Figure to save.
        filename (str): Output file name (PNG).
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / filename
    fig.savefig(str(out_path), dpi=300)
    plt.close(fig)
    LOGGER.info("[figures] saved %s", out_path)


def plot_violins(corr_a, corr_b):
    """
    Violin plot of the per-channel correlations, conditions A and B.

    Coil-space replica of the article's figure 2a: one A/B violin pair
    per channel, interleaved positions, medians shown, y range driven
    by the data (a few channels have slightly negative correlations,
    unlike the parameter-space original).

    Args:
        corr_a (np.ndarray): (n, 14) condition-A correlations.
        corr_b (np.ndarray): (n, 14) condition-B correlations.

    Returns:
        matplotlib.figure.Figure: The created figure.
    """
    interleaved = coil_stats.interleave_ab(corr_a, corr_b)
    labels = [f"{condition}/{name}"
              for name in ctw_coils.CHANNEL_NAMES
              for condition in ("A", "B")]
    positions = [base + offset
                 for base in (1.5 * k for k in range(14))
                 for offset in (0.5, 1.0)]

    fig, ax = plt.subplots(figsize=(16, 6))
    violin_parts = ax.violinplot(
        [interleaved[:, i] for i in range(28)], positions=positions,
        showmeans=False, showmedians=True)
    for i, body in enumerate(violin_parts["bodies"]):
        body.set_facecolor(
            CONDITION_COLORS["A" if i % 2 == 0 else "B"])
        body.set_alpha(0.7)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
    ax.set_title("Per-channel correlations by condition (coil space, "
                 "no linear projection)")
    ax.set_xlabel("Condition/Channel")
    ax.set_ylabel("Correlation coefficient")
    ax.grid(True, alpha=0.3, axis="y")
    lower = min(-0.1, float(interleaved.min()) - 0.05)
    ax.set_ylim(lower, 1.0)
    fig.tight_layout()
    return fig


def plot_ctw_paths(condition, names=None):
    """
    Superimpose the 63 CTW warping paths of one condition.

    Article's supplementary S1a/S1b style: every path is drawn as a
    thin line with small markers, x = model frame index, y = Kasper
    frame index.

    Args:
        condition (str): "A" or "B".
        names (list of str or None): Stimuli to draw (default: all 63).

    Returns:
        matplotlib.figure.Figure: The created figure.
    """
    if names is None:
        names = paths.stimulus_names()
    color = PATH_COLORS[condition]
    fig, ax = plt.subplots(figsize=(6, 5))
    for name in names:
        path = run_alignments.load_warping_path(name, condition)
        idx_model, idx_kasper = path[:, 0], path[:, 1]
        ax.plot(idx_model, idx_kasper, color=color, linewidth=0.1)
        ax.scatter(idx_model, idx_kasper, marker=".", color=color,
                   s=0.1, zorder=5)
    ax.set_xlabel("Model frame index")
    ax.set_ylabel("Kasper frame index")
    ax.set_title(f"CTW paths for condition {condition} (coil space)")
    ax.grid(True, linestyle="--", alpha=0.6)
    return fig


def main():
    """Build the three figures of the coil-space comparison."""
    corr_a, corr_b = coil_stats.correlation_matrices()
    save_figure(plot_violins(corr_a, corr_b), "coil_violins.png")
    for condition in ("A", "B"):
        save_figure(plot_ctw_paths(condition),
                    f"coil_ctw_paths_{condition}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Figures of the coil-space A/B comparison.")
    parser.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(message)s",
                        datefmt="%H:%M:%S")
    main()
