"""CTW alignment in coil space (conditions A and B, no linear projection).

The model coil track (T1, 14) and the Kasper coil track (T2, 14) live in
different physical frames (Maeda mid-sagittal cm vs the recording
frame), so each signal is standardized **per channel** (z-score over the
whole signal) before alignment — a normalization, not an inter-space
linear mapping. The CTW path is computed on the 14 channels
simultaneously exactly as the article computed it on its 6 Maeda
parameters (``apply_ctw_path`` of the article repository, imported by
path), the aligned model is reconstructed on the Kasper time grid and
smoothed with the article's 8 Hz zero-phase low-pass, and per-channel
Pearson correlations are computed with the article's ddof=1 rule
(constant channel -> 0).

Condition A pairs utterance Y0X with model P0<X>; condition B pairs it
with a random model X2 != X drawn from the article's seed-126 stream
(identical call order, replicated below: ``2010`` -> P015).
"""

import random

import numpy as np

try:
    from .article_imports import article_correlations, article_ctw
    from .kasper_coils import CANONICAL_COIL_ORDER
    from .paths import condition_a_model_index
    from .model_coils import COIL_ORDER as MODEL_COIL_ORDER
except ImportError:  # executed as a script from inside src/
    from article_imports import article_correlations, article_ctw
    from kasper_coils import CANONICAL_COIL_ORDER
    from paths import condition_a_model_index
    from model_coils import COIL_ORDER as MODEL_COIL_ORDER

#: Seed of the random model pairing (same as the article, figs1b).
RANDOM_SEED = 126

#: Model-side coil -> Kasper-side coil (channel correspondence table).
CHANNEL_MAP = {"T1": "TT", "T2": "TM", "T3": "TB", "T4": "TD",
               "UL": "UL", "LL": "LL", "JAW": "JAW"}

#: Canonical 14-channel names of the comparison (model side naming).
CHANNEL_NAMES = [f"{axis}_{coil}"
                 for coil in MODEL_COIL_ORDER
                 for axis in ("x", "y")]

#: Same 14 channels, Kasper-side naming (same positions/order).
KASPER_CHANNEL_NAMES = [f"{axis}_{CHANNEL_MAP[coil]}"
                        for coil in MODEL_COIL_ORDER
                        for axis in ("x", "y")]

assert len(CHANNEL_NAMES) == 14, "the comparison uses exactly 14 channels"
assert [CHANNEL_MAP[c] for c in MODEL_COIL_ORDER] == CANONICAL_COIL_ORDER, (
    "model coil order and canonical Kasper order disagree")


def pick_random_models(seed=RANDOM_SEED):
    """
    Build the stimulus -> random-model-index map of condition B.

    Replicates the seeded generator of the article
    (``figures/figs1b_ctw_paths_condition_b.py`` via
    ``src/ctw_condition_b.py::pick_random_models``) call for call: seed
    126, one ``random.choice`` per stimulus in the Y-outer/X-inner
    order.

    Args:
        seed (int): Seed of the legacy generator (default 126).

    Returns:
        dict: Maps each stimulus name to its random model index X2.
    """
    random.seed(seed)
    picks = {}
    for y in range(2, 11):
        for x in range(10, 17):
            picks[f"{y}0{x}"] = random.choice(
                [i for i in range(10, 17) if i != x])
    return picks


def condition_b_model_index(name, seed=RANDOM_SEED):
    """
    Return the random model index X2 of one stimulus (condition B).

    Args:
        name (str): Stimulus name, e.g. "2010".
        seed (int): Seed of the legacy generator (default 126).

    Returns:
        int: The drawn model index X2 (!= the stimulus index X).
    """
    return pick_random_models(seed)[name]


def zscore_per_channel(signal_2d):
    """
    Standardize each channel of a (T, C) array.

    Args:
        signal_2d (np.ndarray): Signal of shape (T, C).

    Returns:
        np.ndarray: z-scored signal (same shape); the +1e-9 constant in
        the denominator keeps near-constant channels finite.
    """
    signal_2d = np.asarray(signal_2d, dtype=float)
    return (signal_2d - signal_2d.mean(axis=0)) / (
        signal_2d.std(axis=0) + 1e-9)


def align_model_to_kasper(model_track, kasper_track, return_path=False):
    """
    CTW-align a model coil track onto a Kasper coil track.

    Both sides are z-scored per channel (after frame calibration, which
    the caller applies to the model side), the CTW path is computed on
    the 14 channels simultaneously, and the aligned model is
    reconstructed on the Kasper time grid then smoothed with the
    article's 8 Hz zero-phase low-pass.

    Args:
        model_track (np.ndarray): (T1, 14) model coils.
        kasper_track (np.ndarray): (T2, 14) Kasper coils.
        return_path (bool): Also return the CTW warping path
            (n_points, 2) of (model index, Kasper index) pairs —
            needed by the warping-path figures.

    Returns:
        np.ndarray: Aligned, smoothed model track (T2, 14), z-scored
        per channel (same normalization as the reference validation);
        with ``return_path=True``, a ``(aligned, path)`` tuple instead.
    """
    model_z = zscore_per_channel(model_track)
    kasper_z = zscore_per_channel(kasper_track)
    aligned, path = article_ctw().apply_ctw_path(model_z, kasper_z)
    # ctw.py filters along the last axis; our frames are on axis 0.
    smoothed = article_ctw().zero_phase_lowpass_filter(aligned.T).T
    if return_path:
        return smoothed, path
    return smoothed


def channel_correlations(aligned_model_z, kasper_track):
    """
    Per-channel Pearson correlations between aligned model and reference.

    Uses the article's ``compute_correlation_simple`` (ddof=1 standard
    deviations; a channel with zero variance on either side gets a
    correlation of 0).

    Args:
        aligned_model_z (np.ndarray): (T, 14) aligned model (z-scored).
        kasper_track (np.ndarray): (T, 14) raw Kasper reference
            (z-scored here; Pearson is affine-invariant per channel).

    Returns:
        np.ndarray: (14,) correlation coefficients.
    """
    kasper_z = zscore_per_channel(kasper_track)
    return article_correlations().compute_correlation_simple(
        np.asarray(aligned_model_z, dtype=float), kasper_z)
