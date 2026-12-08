"""Full CTW alignments of the coil-space comparison (63 phrases x A/B).

Consumes the calibrated coil tracks of sub-task 1 (``MC_P0<X>.npy`` model
tracks, ``KC_<Y0X>.npy`` Kasper tracks) and the frame convention
DOCUMENTED in ``results/frame_convention.json`` (read as-is, never
re-derived here): each model track is mapped into the recording frame
with the contracted convention (``mirror+rot0``), each utterance is
CTW-aligned onto its Kasper track for condition A (own model P0<X>) and
condition B (seeded random model P0<X2>, seed 126, X2 != X), and the
aligned model tracks are saved on the Kasper time grid after the
article's 8 Hz zero-phase smoothing — no linear projection anywhere,
only the per-channel z-score normalization of ``ctw_coils``.

Outputs, per stimulus ``<Y0X>`` (all under ``data/coilctw/``):
``CCA_<Y0X>.npy`` / ``CCB_<Y0X>.npy`` — aligned condition-A/B model
tracks, float64 (1000, 14); ``PATHA_<Y0X>.npy`` / ``PATHB_<Y0X>.npy``
— the CTW warping paths (n_points, 2) as (model index, Kasper index)
pairs, kept for the warping-path figures. Existing outputs are skipped
unless ``force`` is set, so the step is idempotent.

Usage:
    py src\\run_alignments.py [--force]
"""

import argparse
import json
import logging
import time

import numpy as np

try:
    from . import ctw_coils, frame_calibration, kasper_coils, model_coils, \
        paths
    from .paths import COILCTW_DIR, FRAME_CONVENTION_JSON, \
        KASPER_COILS_DIR, MODEL_COILS_DIR
except ImportError:  # executed as a script from inside src/
    import ctw_coils
    import frame_calibration
    import kasper_coils
    import model_coils
    import paths
    from paths import COILCTW_DIR, FRAME_CONVENTION_JSON, \
        KASPER_COILS_DIR, MODEL_COILS_DIR

LOGGER = logging.getLogger("alignments")

#: Output prefix of each condition ("CC" = coil comparison).
CONDITION_PREFIX = {"A": "CCA", "B": "CCB"}
PATH_PREFIX = {"A": "PATHA", "B": "PATHB"}


def documented_convention():
    """
    Read the frame convention from the sub-task-1 contract.

    Returns:
        str: The documented convention name (e.g. "mirror+rot0").

    Raises:
        SystemExit: If the contract is missing — the convention is
            calibrated by the sub-task-1 pilot, never re-derived here.
    """
    if not FRAME_CONVENTION_JSON.exists():
        raise SystemExit(
            f"missing {FRAME_CONVENTION_JSON} — run `py run_all.py "
            f"--stage data` first (it initializes the contract from "
            f"the bundled calibration evidence)")
    with open(FRAME_CONVENTION_JSON, encoding="utf-8") as handle:
        contract = json.load(handle)
    convention = contract["convention"]
    if convention != frame_calibration.DEFAULT_CONVENTION:
        raise SystemExit(
            f"contract convention {convention!r} differs from the module "
            f"default {frame_calibration.DEFAULT_CONVENTION!r} — resolve "
            f"the discrepancy before aligning")
    return convention


def alignment_output_paths(name):
    """
    Build the four output paths of one stimulus.

    Args:
        name (str): Stimulus name, e.g. "2010".

    Returns:
        dict: Maps ("CCA"|"CCB"|"PATHA"|"PATHB") to Path objects.
    """
    return {prefix: COILCTW_DIR / f"{prefix}_{name}.npy"
            for prefix in ("CCA", "CCB", "PATHA", "PATHB")}


def load_alignment(name, condition):
    """
    Load one saved aligned track.

    Args:
        name (str): Stimulus name, e.g. "2010".
        condition (str): "A" or "B".

    Returns:
        np.ndarray: The (1000, 14) aligned model track.
    """
    return np.load(COILCTW_DIR / f"{CONDITION_PREFIX[condition]}_{name}.npy")


def load_warping_path(name, condition):
    """
    Load one saved CTW warping path.

    Args:
        name (str): Stimulus name, e.g. "2010".
        condition (str): "A" or "B".

    Returns:
        np.ndarray: The (n_points, 2) path of (model, Kasper) indices.
    """
    return np.load(COILCTW_DIR / f"{PATH_PREFIX[condition]}_{name}.npy")


def align_all(names=None, force=False):
    """
    Run the 126 CTW alignments (63 phrases, conditions A and B).

    The model side is mapped into the recording frame with the
    documented convention once per model; each utterance is then aligned
    with its condition-A model and its condition-B model. Outputs whose
    four files all exist are skipped unless ``force`` is true.

    Args:
        names (list of str or None): Stimuli to process (default: the
            63 study stimuli, in the article's X-outer/Y-inner order).
        force (bool): Recompute stimuli whose outputs already exist.

    Returns:
        dict: Summary with the convention used, per-condition counts of
        computed vs skipped alignments and the wall-clock duration.
    """
    if names is None:
        names = paths.stimulus_names()
    convention = documented_convention()
    picks = ctw_coils.pick_random_models()

    mc_cal = {x: frame_calibration.apply_convention(
        np.load(MODEL_COILS_DIR / f"MC_P0{x}.npy"), convention)
        for x in paths.model_indices()}
    COILCTW_DIR.mkdir(parents=True, exist_ok=True)

    n_computed = n_skipped = 0
    for name in names:
        outputs = alignment_output_paths(name)
        if not force and all(path.exists() for path in outputs.values()):
            n_skipped += 1
            continue
        kc = np.load(KASPER_COILS_DIR / f"KC_{name}.npy")
        x_a = paths.condition_a_model_index(name)
        x_b = picks[name]
        t0 = time.perf_counter()
        aligned_a, path_a = ctw_coils.align_model_to_kasper(
            mc_cal[x_a], kc, return_path=True)
        aligned_b, path_b = ctw_coils.align_model_to_kasper(
            mc_cal[x_b], kc, return_path=True)
        for array, path in ((aligned_a, outputs["CCA"]),
                            (aligned_b, outputs["CCB"]),
                            (path_a, outputs["PATHA"]),
                            (path_b, outputs["PATHB"])):
            np.save(path, array)
        n_computed += 1
        LOGGER.info("[alignments] %s: A = P0%d, B = P0%d, "
                    "%.2f s", name, x_a, x_b,
                    time.perf_counter() - t0)

    summary = {
        "convention": convention,
        "n_stimuli": len(names),
        "n_computed": n_computed,
        "n_skipped": n_skipped,
    }
    LOGGER.info("[alignments] %d computed, %d skipped (convention %s)",
                n_computed, n_skipped, convention)
    return summary


def main():
    """Run the 126 alignments (idempotent)."""
    parser = argparse.ArgumentParser(
        description="CTW-align the 63 phrases x 2 conditions in coil space.")
    parser.add_argument("--force", action="store_true",
                        help="recompute alignments that already exist")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(message)s",
                        datefmt="%H:%M:%S")
    t0 = time.perf_counter()
    summary = align_all(force=args.force)
    summary["duration_s"] = round(time.perf_counter() - t0, 1)
    LOGGER.info("[alignments] done in %.1f s", summary["duration_s"])


if __name__ == "__main__":
    main()
