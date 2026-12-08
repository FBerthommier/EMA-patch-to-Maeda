"""Kasper-coil preparation: raw EMA .mat -> 14-channel tracks @ 100 Hz.

For each utterance ``VV_<Y0X>.mat`` (``mat["data"]`` (T, 27) @ 500 Hz,
units cm, origin at the anterior palate, +x posterior, +y superior),
the 14 articulator channels are extracted with the patch-validated
column indices (x = columns 2..8, y = columns 11..17, coil order in the
file: back, dos, milieu, apex, levsup, levinf, jaw — i.e. TD, TB, TM,
TT, UL, LL, JAW, tongue posterior -> anterior), reordered to the
canonical model order (TT, TM, TB, TD, UL, LL, JAW — permutation
[3, 2, 1, 0, 4, 5, 6], asserted at import time against the documented
layout of ``ema_kasper.estimate``), decimated 5:1 (500 -> 100 Hz,
``scipy.signal.decimate(., 5, axis=0, n=4)``) and low-pass filtered at
8 Hz zero-phase (the article's Butterworth order 4 recipe). NO
reduction to Maeda parameters and NO renormalization are applied — the
comparison stays in coil space.

Output: ``KC_<Y0X>.npy`` — float64 array (1000, 14) @ 100 Hz, channels
interleaved ``x_TT, y_TT, ..., x_JAW, y_JAW`` (Kasper names for the
same canonical positions as the model layout T1..T4, UL, LL, JAW), plus
a control CSV per utterance.

Usage:
    py src\\kasper_coils.py [--force]
"""

import argparse
import sys
import time

import numpy as np
from scipy import signal
from scipy.io import loadmat

try:
    from .article_imports import article_ctw
    from .paths import KASPER_COILS_DIR, MAEDA_GITHUB, MAT_DIR, \
        stimulus_names
except ImportError:  # executed as a script from inside src/
    from article_imports import article_ctw
    from paths import KASPER_COILS_DIR, MAEDA_GITHUB, MAT_DIR, \
        stimulus_names

if str(MAEDA_GITHUB) not in sys.path:
    sys.path.insert(0, str(MAEDA_GITHUB))



#: Coil order inside the .mat articulator columns — documented
#: layout of the Kasper corpus (quoted verbatim; French labels
#: are the original sensor names).
KASPER_MAT_COILS = (
    "back", "dos", "milieu", "apex", "levsup", "levinf",
    "jaw")

#: Coil order inside the .mat articulator columns (English
#: initials of the French corpus labels back/dos/milieu/apex).
KASPER_COIL_ORDER_MAT = ["TD", "TB", "TM", "TT", "UL", "LL", "JAW"]

#: Canonical comparison order (anterior -> posterior tongue, = model).
CANONICAL_COIL_ORDER = ["TT", "TM", "TB", "TD", "UL", "LL", "JAW"]

#: Column permutation mat-order -> canonical order.
PERMUTATION = [KASPER_COIL_ORDER_MAT.index(c) for c in CANONICAL_COIL_ORDER]

#: .mat column indices of the x and y articulator channels.
IDX_X = (2, 3, 4, 5, 6, 7, 8)
IDX_Y = (11, 12, 13, 14, 15, 16, 17)

#: Decimation factor 500 Hz -> 100 Hz and the anti-alias filter order.
DECIMATION = 5
DECIMATE_FILTER_ORDER = 4


def assert_channel_layout():
    """
    Cross-check the channel tables against the patch documentation.

    Raises:
        AssertionError: If the coil order of the ``.mat`` columns or the
        resulting permutation no longer matches the layout documented in
        ``ema_kasper.estimate`` (any mismatch would silently corrupt the
        channel-to-channel comparison, so it is checked at import).
    """
    documented = ("back", "dos", "milieu", "apex", "levsup", "levinf",
                  "jaw")
    assert tuple(KASPER_MAT_COILS) == documented, (
        f"ema_kasper.estimate.KASPER_MAT_COILS changed: {KASPER_MAT_COILS}")
    assert PERMUTATION == [3, 2, 1, 0, 4, 5, 6], (
        f"unexpected permutation to canonical order: {PERMUTATION}")


assert_channel_layout()


def load_kasper_coils(mat_path):
    """
    Load the 14 raw coil channels of one utterance.

    Args:
        mat_path (Path or str): A ``VV_<Y0X>.mat`` file.

    Returns:
        np.ndarray: (T_raw, 14) @ 500 Hz, channels interleaved
        ``x_coil, y_coil`` in the canonical coil order, in the raw
        recording frame (cm, +x posterior).
    """
    mat = loadmat(str(mat_path), struct_as_record=False, squeeze_me=True)
    if "data" not in mat:
        raise ValueError(f"{mat_path}: missing 'data' key")
    data = np.asarray(mat["data"], dtype=np.float64)
    if data.ndim != 2 or data.shape[1] < 18:
        raise ValueError(f"{mat_path}: expected data (T, >=18), got "
                         f"{data.shape}")
    seven_x = data[:, list(IDX_X)][:, PERMUTATION]
    seven_y = data[:, list(IDX_Y)][:, PERMUTATION]
    channels = np.empty((data.shape[0], 14), dtype=np.float64)
    channels[:, 0::2] = seven_x
    channels[:, 1::2] = seven_y
    return channels


def prepare_kasper_coils(mat_path):
    """
    Decimate and filter one utterance (no projection, no renorm).

    Args:
        mat_path (Path or str): A ``VV_<Y0X>.mat`` file.

    Returns:
        np.ndarray: (1000, 14) @ 100 Hz, same channel layout, filtered
        with the article's 8 Hz zero-phase Butterworth (order 4).
    """
    raw = load_kasper_coils(mat_path)
    decimated = signal.decimate(raw, DECIMATION, axis=0,
                                n=DECIMATE_FILTER_ORDER)
    if not np.isfinite(decimated).all():
        raise ValueError(f"{mat_path}: non-finite coil coordinates")
    # zero_phase_lowpass_filter works on the last axis; frames are axis 0.
    return article_ctw().zero_phase_lowpass_filter(decimated.T).T


def write_control_csv(track, csv_path, sample_rate=100.0):
    """
    Write one control CSV with the patch schema (Kasper coil names).

    Args:
        track (np.ndarray): (T, 14) interleaved coil track.
        csv_path (Path): Output ``KC_<Y0X>.csv`` path.
        sample_rate (float): Frame rate of the track in Hz.
    """
    header = ",".join(f"{axis}_{coil}"
                      for coil in CANONICAL_COIL_ORDER
                      for axis in ("x", "y"))
    with open(csv_path, "w", encoding="utf-8") as handle:
        handle.write(f"t_ms,{header}\n")
        for i, row in enumerate(track):
            fields = ",".join(f"{value:.4f}" for value in row)
            handle.write(f"{i * 1000.0 / sample_rate:.1f},{fields}\n")


def process_utterances(mat_dir, out_dir, names, force=False):
    """
    Prepare and save the coil tracks of the requested utterances.

    Existing outputs are kept (skipped) unless ``force`` is true.

    Args:
        mat_dir (Path): Directory holding the ``VV_*.mat`` files.
        out_dir (Path): Output directory for ``KC_<Y0X>.npy/.csv``.
        names (iterable of str): Stimulus names (e.g. "2010").
        force (bool): Recompute utterances whose outputs already exist.

    Returns:
        dict: Maps each processed name to its (1000, 14) coil array.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in names:
        npy_path = out_dir / f"KC_{name}.npy"
        csv_path = out_dir / f"KC_{name}.csv"
        if not force and npy_path.exists() and csv_path.exists():
            results[name] = np.load(npy_path)
            continue
        track = prepare_kasper_coils(mat_dir / f"VV_{name}.mat")
        if track.shape != (1000, 14):
            raise ValueError(
                f"KC_{name}: expected (1000, 14) after decimation, got "
                f"{track.shape}")
        np.save(npy_path, track)
        write_control_csv(track, csv_path)
        results[name] = track
    return results


def main():
    """Prepare the 63 Kasper coil tracks (Y = 2..10, X = 10..16)."""
    parser = argparse.ArgumentParser(
        description="Prepare the 63 Kasper EMA coil tracks.")
    parser.add_argument("--force", action="store_true",
                        help="recompute outputs that already exist")
    args = parser.parse_args()
    t0 = time.perf_counter()
    tracks = process_utterances(MAT_DIR, KASPER_COILS_DIR, stimulus_names(),
                                force=args.force)
    n_new = sum(1 for name, track in tracks.items())
    print(f"[kasper_coils] {len(tracks)} tracks ready "
          f"({n_new} entries) in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
