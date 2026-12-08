"""Statistics of the coil-space comparison: per-channel correlations,
A-vs-B paired t-tests (Holm), per-coil summary and quasi-constant
diagnosis.

The 126 alignments of ``run_alignments`` (``CCA_/CCB_<Y0X>.npy``, z-scored
aligned model tracks on the Kasper grid) are correlated channel by
channel with their Kasper reference — 14 Pearson coefficients per phrase
per condition, exactly the article's figure-2a analysis transposed from
the 6 Maeda parameters to the 14 coil channels. The paired t-tests A vs
B reuse the article's ``paired_ttests_holm`` (imported by path, Holm
correction at FWER 0.05), and the outputs follow the article's
``tests/reference_stats.json`` conventions: values stored with 12
significant digits.

Outputs: ``results/coil_stats.json`` (full tables) and
``results/coil_summary.csv`` (one row per coil: x/y-averaged A/B means).

A small diagnosis section measures, per channel, the raw standard
deviation (cm) of each side AFTER the 8 Hz filtering used in the
pipeline: channels whose model side is quasi-constant (std < 0.01 cm —
measured: y_UL and x_JAW, whose coil is a fixed landmark in the model)
get their z-score dominated by numerical residue, and their
correlations carry no articulatory information; the tables flag them so
the report can discuss them honestly.

Usage:
    py experiment\\coil_stats.py
"""

import argparse
import csv
import json
import logging
import time
from datetime import date

import numpy as np

try:
    from . import ctw_coils, model_coils, paths, run_alignments
    from .article_imports import article_ctw, article_stats
    from .paths import COIL_SUMMARY_CSV, COIL_STATS_JSON, \
        KASPER_COILS_DIR, MODEL_COILS_DIR
except ImportError:  # executed as a script from inside src/
    import ctw_coils
    import model_coils
    import paths
    import run_alignments
    from article_imports import article_ctw, article_stats
    from paths import COIL_SUMMARY_CSV, COIL_STATS_JSON, \
        KASPER_COILS_DIR, MODEL_COILS_DIR

LOGGER = logging.getLogger("coil_stats")

#: Channels whose MODEL-side raw std (cm, after 8 Hz filtering) below
#: this threshold are flagged quasi-constant (z-score = noise).
QUASI_CONSTANT_STD_CM = 0.01


def round12(value):
    """Round to 12 significant digits (article's JSON convention)."""
    return float(f"{float(value):.12g}")


def correlation_matrices(names=None):
    """
    Compute the per-channel correlation tables of both conditions.

    Args:
        names (list of str or None): Stimuli in row order (default: the
            63 study stimuli, article's X-outer/Y-inner order).

    Returns:
        tuple: (corr_a, corr_b) — (63, 14) arrays of per-channel
        Pearson correlations between the aligned model and the Kasper
        reference.
    """
    if names is None:
        names = paths.stimulus_names()
    n = len(names)
    corr_a = np.zeros((n, 14))
    corr_b = np.zeros((n, 14))
    for i, name in enumerate(names):
        kc = np.load(KASPER_COILS_DIR / f"KC_{name}.npy")
        corr_a[i] = ctw_coils.channel_correlations(
            run_alignments.load_alignment(name, "A"), kc)
        corr_b[i] = ctw_coils.channel_correlations(
            run_alignments.load_alignment(name, "B"), kc)
    return corr_a, corr_b


def interleave_ab(corr_a, corr_b):
    """
    Interleave the two conditions per channel (figure-2a layout).

    Args:
        corr_a (np.ndarray): (n, 14) condition-A correlations.
        corr_b (np.ndarray): (n, 14) condition-B correlations.

    Returns:
        np.ndarray: (n, 28) with column 2k = channel k condition A and
        column 2k+1 = channel k condition B — the layout expected by
        the article's ``paired_ttests_holm``.
    """
    interleaved = np.zeros((corr_a.shape[0], 2 * corr_a.shape[1]))
    interleaved[:, 0::2] = corr_a
    interleaved[:, 1::2] = corr_b
    return interleaved


def run_ttests(corr_a, corr_b):
    """
    Paired t-tests A vs B per channel with Holm correction.

    Args:
        corr_a (np.ndarray): (n, 14) condition-A correlations.
        corr_b (np.ndarray): (n, 14) condition-B correlations.

    Returns:
        list of dict: One entry per channel with keys "name", "mean_a",
        "mean_b", "mean_diff", "t_stat", "p_raw", "p_holm",
        "significant" (the article's ``paired_ttests_holm`` output).
    """
    indices = [(2 * k, 2 * k + 1) for k in range(14)]
    return article_stats().paired_ttests_holm(
        interleave_ab(corr_a, corr_b), indices, ctw_coils.CHANNEL_NAMES,
        row_label="Channel")


def per_coil_rows(corr_a, corr_b, ttests):
    """
    Build the per-coil summary rows (mean of the x and y channels).

    Args:
        corr_a (np.ndarray): (n, 14) condition-A correlations.
        corr_b (np.ndarray): (n, 14) condition-B correlations.
        ttests (list of dict): Holm-corrected t-test table per channel.

    Returns:
        list of dict: One row per coil with the x/y-averaged A/B means
        and stds, the per-axis means, and the coil's channels that are
        significant after Holm.
    """
    significant = {t["name"] for t in ttests if t["significant"]}
    rows = []
    for k, coil in enumerate(model_coils.COIL_ORDER):
        coil_a = corr_a[:, [2 * k, 2 * k + 1]].mean(axis=1)
        coil_b = corr_b[:, [2 * k, 2 * k + 1]].mean(axis=1)
        axes = ((2 * k, f"x_{coil}"), (2 * k + 1, f"y_{coil}"))
        row = {
            "coil": coil,
            "kasper_coil": ctw_coils.CHANNEL_MAP[coil],
            "mean_a": round12(np.mean(coil_a)),
            "std_a": round12(np.std(coil_a)),
            "mean_b": round12(np.mean(coil_b)),
            "std_b": round12(np.std(coil_b)),
            "diff_a_minus_b": round12(np.mean(coil_a) - np.mean(coil_b)),
        }
        for column, channel in axes:
            for condition, matrix in (("a", corr_a), ("b", corr_b)):
                row[f"mean_{condition}_{channel}"] = round12(
                    np.mean(matrix[:, column]))
        row["sig_channels_holm"] = ",".join(
            channel for _, channel in axes if channel in significant)
        rows.append(row)
    return rows


def quasi_constant_diagnosis(threshold_cm=QUASI_CONSTANT_STD_CM):
    """
    Measure the per-channel raw variability of each side after the 8 Hz
    filtering used in the pipeline.

    The model side is smoothed with the article's 8 Hz zero-phase
    low-pass (the same filter the aligned tracks undergo) before the
    per-channel std is taken, so both sides are measured in comparable
    conditions. A channel whose MODEL side is quasi-constant (std below
    ``threshold_cm``) has a z-score dominated by numerical residue: its
    correlations are noise-driven and flagged as such.

    Args:
        threshold_cm (float): Model-side std (cm) under which a channel
            is flagged quasi-constant.

    Returns:
        dict: Per-channel stds (median over the corpus) for both sides
        and the flagged channel list.
    """
    def median_std(tracks):
        return np.median([np.std(track, axis=0) for track in tracks],
                         axis=0)

    model_tracks = [
        article_ctw().zero_phase_lowpass_filter(
            np.load(MODEL_COILS_DIR / f"MC_P0{x}.npy").T).T
        for x in paths.model_indices()]
    kasper_tracks = [np.load(KASPER_COILS_DIR / f"KC_{name}.npy")
                     for name in paths.stimulus_names()]
    std_model = median_std(model_tracks)
    std_kasper = median_std(kasper_tracks)
    channels = [{
        "channel": name,
        "std_model_cm": round12(std_model[k]),
        "std_kasper_cm": round12(std_kasper[k]),
        "quasi_constant_model_side": bool(std_model[k] < threshold_cm),
    } for k, name in enumerate(ctw_coils.CHANNEL_NAMES)]
    return {
        "model_std_threshold_cm": threshold_cm,
        "note": ("per-channel median over the corpus of the raw std (cm) "
                 "after the pipeline's 8 Hz zero-phase filtering; a "
                 "quasi-constant model side makes the per-channel z-score "
                 "numerical noise, so the channel correlation carries no "
                 "articulatory information"),
        "channels": channels,
        "flagged_channels": [c["channel"] for c in channels
                             if c["quasi_constant_model_side"]],
    }


def write_summary_csv(rows, csv_path=COIL_SUMMARY_CSV):
    """
    Write the per-coil summary table.

    Args:
        rows (list of dict): Per-coil rows from ``per_coil_rows``.
        csv_path (Path): Output CSV path.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["coil", "kasper_coil", "mean_a", "std_a", "mean_b",
               "std_b", "mean_a_x", "mean_a_y", "mean_b_x", "mean_b_y",
               "diff_a_minus_b", "sig_channels_holm"]
    with open(csv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns,
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_stats(force=False):
    """
    Compute and save every statistic of the coil-space comparison.

    Args:
        force (bool): Recompute even if the outputs already exist.

    Returns:
        dict: The payload written to ``results/coil_stats.json``.

    Raises:
        SystemExit: If the alignments are missing (run the alignments
            stage first).
    """
    if not force and COIL_STATS_JSON.exists() and COIL_SUMMARY_CSV.exists():
        LOGGER.info("[stats] outputs present, skipped (use --force)")
        with open(COIL_STATS_JSON, encoding="utf-8") as handle:
            return json.load(handle)
    missing = [name for name in paths.stimulus_names()
               if not (run_alignments.alignment_output_paths(name)
                       ["CCA"]).exists()]
    if missing:
        raise SystemExit(
            f"{len(missing)} alignments missing (e.g. {missing[0]}) — "
            f"run `py run_all.py --stage alignments` first")
    t0 = time.perf_counter()
    corr_a, corr_b = correlation_matrices()
    ttests = run_ttests(corr_a, corr_b)
    coil_rows = per_coil_rows(corr_a, corr_b, ttests)
    write_summary_csv(coil_rows)

    interleaved = interleave_ab(corr_a, corr_b)
    payload = {
        "description": (
            "Coil-space A/B statistics (figure-2a analysis transposed to "
            "the 14 coil channels), computed by experiment/coil_stats.py from "
            "the data/coilctw alignments; values with 12 significant "
            "digits, layout of the article's tests/reference_stats.json"),
        "date": date.today().isoformat(),
        "convention": run_alignments.documented_convention(),
        "n_phrases": int(corr_a.shape[0]),
        "channels": ctw_coils.CHANNEL_NAMES,
        "violin_labels": [f"{cond}/{name}"
                          for name in ctw_coils.CHANNEL_NAMES
                          for cond in ("A", "B")],
        "means": [round12(v) for v in np.mean(interleaved, axis=0)],
        "stds": [round12(v) for v in np.std(interleaved, axis=0)],
        "ttests": [{
            "name": r["name"],
            "mean_a": round12(r["mean_a"]),
            "mean_b": round12(r["mean_b"]),
            "mean_diff": round12(r["mean_diff"]),
            "t_stat": round12(r["t_stat"]),
            "p_raw": round12(r["p_raw"]),
            "p_holm": round12(r["p_holm"]),
            "significant": bool(r["significant"]),
        } for r in ttests],
        "coils": coil_rows,
        "channels_a_mean_greater_than_b": int(
            np.sum(np.mean(corr_a, axis=0) > np.mean(corr_b, axis=0))),
        "coils_a_mean_greater_than_b": int(
            sum(row["mean_a"] > row["mean_b"] for row in coil_rows)),
        "quasi_constant_diagnosis": quasi_constant_diagnosis(),
        "duration_s": round(time.perf_counter() - t0, 1),
    }
    COIL_STATS_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(COIL_STATS_JSON, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    significant = [r["name"] for r in ttests if r["significant"]]
    LOGGER.info(
        "[stats] A > B on %d/14 channels (means); %d/14 significant "
        "after Holm: %s", payload["channels_a_mean_greater_than_b"],
        len(significant), ", ".join(significant) or "none")
    LOGGER.info("[stats] written %s and %s (%.1f s)", COIL_STATS_JSON,
                COIL_SUMMARY_CSV, payload["duration_s"])
    return payload


def main():
    """Compute and save the coil-space statistics."""
    parser = argparse.ArgumentParser(
        description="Statistics of the coil-space A/B comparison.")
    parser.add_argument("--force", action="store_true",
                        help="recompute even if outputs exist")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(message)s",
                        datefmt="%H:%M:%S")
    run_stats(force=args.force)


if __name__ == "__main__":
    main()
