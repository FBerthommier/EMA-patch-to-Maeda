"""Model-coil extraction: Maeda parameter tracks -> virtual EMA coils.

For each model parameter track ``P0<X>.npy`` (dict ``{'fval', 'Pv',
'dur'}`` with ``Pv`` (T, 7) @ 100 Hz in the canonical order J, B, D, T,
LP, LH, Hy — the tracks already obtained for the article's conditions
A/B, reused as-is with no re-synthesis), the ``ema_kasper`` patch of
the read-only timit-to-maeda checkout is run in contour mode: each
frame goes through ``vlam.compute_vlam_geometry`` (58-point sagittal
contour) and the 7 Kasper-layout coils (T1 tip, T2 blade 1.7 cm, T3
dorsum 3.6 cm, T4 back 4.9 cm, UL, LL, JAW lower incisor) are located
on the contour by continuous arc interpolation.

Output: ``MC_P0<X>.npy`` — float64 array (T, 14) @ 100 Hz, channels
interleaved ``x_T1, y_T1, ..., x_T4, y_T4, x_UL, y_UL, x_LL, y_LL,
x_JAW, y_JAW`` (the canonical comparison layout), in cm in the Maeda
head-fixed frame (origin at the upper incisor, +x anterior, +y
superior), plus a control CSV per model with the patch schema
``t_ms, x_T1, y_T1, ..., y_JAW``.

Usage:
    py src\\model_coils.py [--force]
"""

import argparse
import time

import numpy as np

try:
    from .paths import MAEDA_DIR, MAEDA_GITHUB, MODEL_COILS_DIR, \
        model_indices
except ImportError:  # executed as a script from inside src/
    from paths import MAEDA_DIR, MAEDA_GITHUB, MODEL_COILS_DIR, \
        model_indices

import sys

if str(MAEDA_GITHUB) not in sys.path:
    sys.path.insert(0, str(MAEDA_GITHUB))

from ema_kasper import EmaExtractor, write_ema  # noqa: E402

#: Coil order of the extractor (the Kasper et al. 7-coil layout).
COIL_ORDER = ["T1", "T2", "T3", "T4", "UL", "LL", "JAW"]


def load_model_track(maeda_dir, x_index):
    """
    Load one Maeda model parameter track.

    Args:
        maeda_dir (Path): Directory holding the ``P0<X>.npy`` tracks.
        x_index (int): Model index X (e.g. 10 for ``P010.npy``).

    Returns:
        np.ndarray: ``Pv`` as a float64 array of shape (T, 7) @ 100 Hz.
    """
    data = np.load(maeda_dir / f"P0{x_index}.npy", allow_pickle=True).item()
    pv = np.asarray(np.squeeze(data["Pv"]), dtype=float)
    if pv.ndim != 2 or pv.shape[1] != 7:
        raise ValueError(f"P0{x_index}: expected Pv (T, 7), got {pv.shape}")
    return pv


def extract_one_model(pv):
    """
    Extract the coil trajectories of one model in contour mode.

    Args:
        pv (np.ndarray): Model parameters of shape (T, 7) @ 100 Hz.

    Returns:
        tuple:
            coils (np.ndarray): (T, 14) float64, interleaved x/y per
            coil in the canonical order ``COIL_ORDER``;
            result (EmaResult): The patch result object (used for the
            control CSV and the contour-mode assertion).
    """
    extractor = EmaExtractor(mode="contour")
    if list(extractor.coils) != COIL_ORDER:
        raise AssertionError(
            f"unexpected extractor coil set: {list(extractor.coils)}")
    result = extractor.extract_from_array(pv, sr=100.0)
    if result.mode != "contour":
        raise RuntimeError(
            "contour mode unavailable (ema_kasper fell back to 'approx'; "
            "is vlam importable from P:\\maeda-github?)")
    coils = np.asarray(result.data, dtype=float).reshape(result.n_frames, -1)
    return coils, result


def extract_model_coils(maeda_dir, out_dir, x_indices, force=False):
    """
    Extract and save the coil tracks of the requested models.

    Existing outputs are kept (skipped) unless ``force`` is true, which
    makes the step idempotent when re-run.

    Args:
        maeda_dir (Path): Directory holding the ``P0<X>.npy`` tracks.
        out_dir (Path): Output directory for ``MC_P0<X>.npy/.csv``.
        x_indices (iterable of int): Model indices to process.
        force (bool): Recompute models whose outputs already exist.

    Returns:
        dict: Maps each processed x_index to its (T, 14) coil array.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for x in x_indices:
        npy_path = out_dir / f"MC_P0{x}.npy"
        csv_path = out_dir / f"MC_P0{x}.csv"
        if not force and npy_path.exists() and csv_path.exists():
            results[x] = np.load(npy_path)
            print(f"[model_coils] P0{x}: outputs present, skipped")
            continue
        t0 = time.perf_counter()
        pv = load_model_track(maeda_dir, x)
        coils, result = extract_one_model(pv)
        np.save(npy_path, coils)
        write_ema(result, csv_path)
        results[x] = coils
        print(f"[model_coils] P0{x}: {coils.shape[0]} frames, "
              f"max step {max_frame_step(coils):.3f} cm, "
              f"{time.perf_counter() - t0:.2f} s")
    return results


def max_frame_step(coils):
    """
    Largest inter-frame displacement of a coil track, per coil.

    Args:
        coils (np.ndarray): (T, 14) interleaved coil track.

    Returns:
        float: The maximum Euclidean step (cm) over all coils and frames.
    """
    pts = np.asarray(coils).reshape(coils.shape[0], 7, 2)
    return float(np.max(np.linalg.norm(np.diff(pts, axis=0), axis=2)))


def main():
    """Extract the 7 model coil tracks (X = 10..16)."""
    parser = argparse.ArgumentParser(
        description="Extract the virtual EMA coils of the 7 Maeda models.")
    parser.add_argument("--force", action="store_true",
                        help="recompute outputs that already exist")
    args = parser.parse_args()
    t0 = time.perf_counter()
    extract_model_coils(MAEDA_DIR, MODEL_COILS_DIR, model_indices(),
                        force=args.force)
    print(f"[model_coils] done in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
