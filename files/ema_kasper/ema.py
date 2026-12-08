# SPDX-FileCopyrightText: 2026 Frédéric Berthommier
# SPDX-License-Identifier: MIT
# -*- coding: utf-8 -*-
"""
ema.py
======
EMA (Electromagnetic Articulography) simulation from Maeda / VLAM
anchor points — adaptation of the covtl-pipeline VTL→EMA patch
(v1.3.0) to the `timit-to-maeda` model (VLAM 3.2.0, GIPSA-Lab).

This module extracts EMA-style coil trajectories from a Maeda
``params_*.npz`` file (``Pval`` (T, 7) at 100 Hz + ``envelope``).
Each frame is converted to a set of (x, y) coordinates representing
the position of standard EMA coils placed on the articulators.

Two extraction modes
--------------------
1. ``mode='contour'`` (default, level L3): calls
   ``vlam.compute_vlam_geometry`` (which internally runs
   ``_build_sagittal_contour`` — 58 points) on each frame and
   identifies anatomical landmarks on the contour. Requires the
   companion module ``vlam.py`` (pure Python, always present in a
   timit-to-maeda checkout).

2. ``mode='approx'`` (fallback): computes (x, y) from the 7 Maeda
   parameters directly using an affine mapping calibrated against
   the contour model (see :data:`_COIL_SENSITIVITY_MAEDA`). Coarse
   (~5 mm) — useful for testing I/O and writers in environments
   where ``vlam`` is not importable.

The 7 Maeda parameters (canonical order, cf. repo README)::

    J   B   D   T   LP  LH  Hy
    0   1   2   3   4   5   6

with J = jaw, B = tongue body, D = tongue dorsum, T = tongue tip,
LP = lip protrusion, LH = lip (vertical) opening, Hy = larynx
height. Range ≈ [-3.4, +3.3]; rest ≈ 0 except T = +0.5 and
LH = +0.5. NOTE (measured on the VLAM 3.2.0 geometry): in this
implementation a *positive* J **raises** the jaw (closing) — the
open vowel /a/ is synthesised with J ≈ -0.6.

Coordinate frame
----------------
Coil positions are expressed in **cm** in the Maeda mid-sagittal
plane, origin at the **upper incisor** (``sagittal[55]``, a static
maxillary reference on the outer wall contour), +x **anterior**,
+y **superior**. The scale (29.5 internal units per cm) is the one
used by ``vlam.plot_vocal_tract``, so CSV, HTML report and overlay
video all share the same geometry. Because the upper incisor is
part of the static wall contour, the frame is head-fixed — the
same convention as real EMA recordings.

Standard EMA coils (Kasper et al. 2026 set — 7 coils)
-----------------------------------------------------
================  ===================================================
Coil name         Anatomical landmark (on the 58-pt contour)
================  ===================================================
``T1``            Tongue tip (apex)      <- anterior-most tongue point
``T2``            Tongue blade (milieu)  <- 1.7 cm back along the arc
``T3``            Tongue dorsum (dos)    <- 3.6 cm back along the arc
``T4``            Tongue back (back)     <- 4.9 cm back along the arc
``UL``            Upper lip              <- anterior upper-lip point
``LL``            Lower lip              <- anterior lower-lip point
``JAW``           Lower incisor          <- sagittal[1], under incisor
``HY``            Larynx (optional)      <- sagittal[29], informative
================  ===================================================

The 7-coil default set reproduces the sensor layout of Kasper, Kell
& Perrier (J. Neurolinguistics 78, 101298, 2026): four tongue
sensors (tip / blade "milieu" / dorsum "dos" / back "back") plus
upper lip, lower lip and jaw. The arc distances T2 = 1.7 cm, T3 =
3.6 cm and T4 = 4.9 cm from the apex were calibrated on the corpus
itself (169 utterances of data/mat/VV_*.mat, chord distances apex-
milieu 1.68 ± 0.03 cm, milieu-dos 1.87 ± 0.04 cm, dos-back
1.28 ± 0.03 cm — cf. ``EMA-KASPER.md``): they are the empirically
stable spacings of the real recordings, not a convention. The extra
posterior coil T4 is the key improvement for parameter estimation:
it is the only coil strongly sensitive to the tongue-body/back
dimension (d y/d D = +0.43 cm per unit, vs +0.24 for T3), which
disambiguates the B (body) and D (dorsum) parameters that the
3-tongue-coil set cannot separate.

The velum (VEL) coil of the VTL patch has **no Maeda counterpart**:
the 7 Maeda parameters include no nasal/velar dimension, so VEL is
absent from the catalogue. ``Hy`` maps to no standard coil but is
kept as the optional ``HY`` coil for research use.

Contour landmark heuristics (adapted from the covtl patch v1.3)
---------------------------------------------------------------
The 58-point contour is assembled by ``_build_sagittal_contour`` as
``vstack(flipud(ivt), evt)`` — inner (tongue/lower-lip) + outer
(wall/upper-lip) contours. In the raw contour (internal units,
+x posterior, +y superior):

- indices 2..26  : tongue surface, anterior (2) -> posterior (26);
- index  55      : upper incisor (static wall point, the origin);
- indices 56, 57 : upper lip (under-incisor point, anterior point);
- indices 0, 1   : lower lip (anterior point, under-incisor point);
- index  29      : larynx emergence point (optional HY coil).

Landmark identification reuses the **covtl v1.3 stabilisation**:
continuous linear interpolation along the arc
(:func:`_point_at_arc_back`, no vertex snapping) with a
forward-walk fallback when the reference sits at a contour end.
Because the VLAM contour is a smooth (piecewise-linear) function of
the parameters, the landmarks are continuous in time by
construction — the SVG snap/rate-limit machinery of the VTL overlay
is not needed here (the video overlay owns its transform).

References
----------
- Maeda, S. (1979). An articulatory model of the vocal tract based
  on a statistical analysis of X-ray data.
- VLAM 3.2.0 (GIPSA-Lab) — refactor of synthSYL.py. MIT.
- Berthommier, F. (2024). Synthèse de syllabes avec un modèle de
  Maeda piloté par une représentation complexe. JEP 2024.
  https://aclanthology.org/2024.jeptalnrecital-jep.55/
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)


# ========================================================================== #
# Model constants                                                             #
# ========================================================================== #

#: Maeda parameter names, canonical order of the ``Pval`` .npz files.
MAEDA_PARAM_NAMES: Tuple[str, ...] = ('J', 'B', 'D', 'T', 'LP', 'LH', 'Hy')

#: Number of Maeda tract parameters per frame.
N_MAEDA_PARAMS: int = 7

#: Native tract frame rate (Hz): 200 samples of ``envelope`` per tract
#: frame at a 20 kHz audio rate -> 100 Hz.
TRACT_SR_MAEDA: float = 100.0

#: Audio sample rate of the synthesis chain (Hz).
AUDIO_SR_MAEDA: float = 20000.0

#: Internal sagittal units per cm — the scale used by
#: ``vlam.plot_vocal_tract`` (``sag = state.sagittal / 29.5``).
SAGITTAL_UNITS_PER_CM: float = 29.5

#: Rest (neutral) Maeda parameters: all zeros except T = +0.5 and
#: LH = +0.5 (observed on ``params_0001.npz`` frame 0 and documented
#: in the transferability analysis).
_REST_PARAM_MAEDA: Dict[str, float] = {
    'J': 0.0, 'B': 0.0, 'D': 0.0, 'T': 0.5,
    'LP': 0.0, 'LH': 0.5, 'Hy': 0.0,
}

_PARAM_INDEX: Dict[str, int] = {name: idx for idx, name in
                                enumerate(MAEDA_PARAM_NAMES)}


def rest_param_vector() -> np.ndarray:
    """The (7,) Maeda parameter vector at the resting position."""
    return np.array([_REST_PARAM_MAEDA[n] for n in MAEDA_PARAM_NAMES],
                    dtype=np.float64)


# ========================================================================== #
# Coil catalogue and default coil set                                         #
# ========================================================================== #

#: Catalogue of all supported EMA coils and a short anatomical note.
EMA_COIL_CATALOG: Dict[str, str] = {
    'T1':  'Tongue tip (apex)         — anterior-most tongue point',
    'T2':  'Tongue blade (milieu)     — 1.7 cm back along the arc',
    'T3':  'Tongue dorsum (dos)       — 3.6 cm back along the arc',
    'T4':  'Tongue back (back)        — 4.9 cm back along the arc',
    'UL':  'Upper lip                 — anterior upper-lip point',
    'LL':  'Lower lip                 — anterior lower-lip point',
    'JAW': 'Lower incisor           — sagittal[1], under upper incisor',
    # Optional, non-standard coil kept for research use
    'HY':  'Larynx reference          — sagittal[29], driven by Hy',
}

#: Default coil set (7 coils) — the Kasper et al. (2026) EMA layout:
#: four tongue sensors (tip, blade, dorsum, back) + lips + jaw.
EMA_COILS_DEFAULT: Tuple[str, ...] = (
    'T1', 'T2', 'T3', 'T4', 'UL', 'LL', 'JAW',
)

#: Tongue-coil arc distances from the apex (cm), calibrated on the
#: Kasper et al. corpus (chord means over 169 utterances; the VLAM
#: tongue arc is ≈ 11.7 cm at rest, so all coils sit on the arc).
TONGUE_ARC_CM: Dict[str, float] = {'T2': 1.7, 'T3': 3.6, 'T4': 4.9}


# ========================================================================== #
# .npz reader                                                                 #
# ========================================================================== #

def read_maeda_npz(path: Union[str, Path]) -> Tuple[np.ndarray, float]:
    """Read a Maeda ``params_*.npz`` file.

    Parameters
    ----------
    path : path
        Input ``.npz`` file produced by ``python -m synthSYL.batch``
        (keys ``Pval`` (T, 7) and ``envelope`` (N,)).

    Returns
    -------
    (ndarray, float)
        ``Pval`` as a float64 array of shape (T, 7), and the tract
        frame rate in Hz. The frame rate is deduced from the audio
        chain: ``envelope`` holds 200 samples per tract frame at
        20 kHz, i.e. 100 Hz — so ``sr = 20000 / (N / T)``. When the
        ``envelope`` key is missing, the nominal 100 Hz is returned.
    """
    data = np.load(str(path))
    if 'Pval' not in data:
        raise ValueError(f'{path}: missing "Pval" key')
    pval = np.asarray(data['Pval'], dtype=np.float64)
    if pval.ndim != 2 or pval.shape[1] != N_MAEDA_PARAMS:
        raise ValueError(
            f'{path}: expected Pval of shape (T, {N_MAEDA_PARAMS}), '
            f'got {pval.shape}')
    if 'envelope' in data and len(pval) > 0:
        env = data['envelope']
        samples_per_frame = len(env) / len(pval)
        if samples_per_frame > 0:
            sr = AUDIO_SR_MAEDA / samples_per_frame
            return pval, float(sr)
    return pval, TRACT_SR_MAEDA


# ========================================================================== #
# vlam import helper                                                          #
# ========================================================================== #

def _import_vlam():
    """Import the companion ``vlam`` module (repo root), whatever cwd.

    The ``ema_kasper`` package lives at the timit-to-maeda repo root,
    next to ``vlam.py``; adding the package parent to ``sys.path``
    makes the import work from any working directory.
    """
    try:
        import vlam  # noqa: F401  (may already be importable)
        return vlam
    except ImportError:
        pass
    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import vlam
    return vlam


def is_vlam_available() -> bool:
    """True when the companion ``vlam`` module can be imported."""
    try:
        _import_vlam()
        return True
    except Exception:
        return False


# ========================================================================== #
# Contour geometry (mode='contour', level L3)                                 #
# ========================================================================== #

def _sagittal_to_cm(sagittal: np.ndarray) -> np.ndarray:
    """Convert the (58, 2) internal-unit contour to cm.

    Origin: upper incisor (``sagittal[55]``); +x anterior, +y
    superior (the internal frame is +x posterior, so x is negated).
    """
    sagittal = np.asarray(sagittal, dtype=np.float64)
    inci = sagittal[55]
    x = (inci[0] - sagittal[:, 0]) / SAGITTAL_UNITS_PER_CM
    y = (sagittal[:, 1] - inci[1]) / SAGITTAL_UNITS_PER_CM
    return np.column_stack([x, y])


def get_outlines_maeda(
    params: Union[np.ndarray, 'object'],
    tract_len_mm: float = 195.0,
) -> Dict[str, np.ndarray]:
    """Sagittal outlines of the Maeda model for one frame, in cm.

    Calls ``vlam.compute_vlam_geometry`` (which internally builds the
    58-point contour via ``_build_sagittal_contour``) and returns a
    dict of contour pieces in the EMA cm frame (origin at the upper
    incisor, +x anterior, +y superior):

    ============ =====================================================
    key          content
    ============ =====================================================
    ``sagittal`` full (58, 2) contour (cm)
    ``tongue``   (25, 2) tongue surface, ordered posterior->anterior
    ``upper``    (2, 2) upper lip [under-incisor pt, anterior pt]
    ``lower``    (2, 2) lower lip [under-incisor pt, anterior pt]
    ``inci``     (2,) upper incisor = frame origin (0, 0)
    ``jaw_ref``  (2,) lower incisor (contour point sagittal[1])
    ============ =====================================================

    Parameters
    ----------
    params : ndarray (7,) or VlamState
        Canonical-order Maeda parameters [J, B, D, T, LP, LH, Hy]
        (any ``VlamState`` is accepted for symmetry with
        ``VLAMvidmaker.freqevalNN_visual``; only its first 7 params
        are used).
    tract_len_mm : float
        Vocal-tract length for ``VlamState.initial`` (195 = adult
        male, the default of the video pipeline).

    Notes
    -----
    ``jaw_ref`` is the **lower incisor** landmark: the contour point
    ``sagittal[1]`` — the inner contour point sitting directly under
    the upper incisor (``sagittal[55]``). Measured kinematics (exact
    to <1e-4 cm): x fixed at +0.187 cm anterior to the upper
    incisor, y = −1.184 + 0.082·J − 0.523·(LH − 0.5) — the point
    follows the jaw AND the lip opening, which is the model's own
    geometry (in VLAM the jaw parameter enters through the lip
    deformation matrix).
    """
    vlam = _import_vlam()
    if isinstance(params, vlam.VlamState):
        state = params
    else:
        p = np.asarray(params, dtype=np.float64).flatten()
        if p.shape[0] != N_MAEDA_PARAMS:
            raise ValueError(
                f'expected {N_MAEDA_PARAMS} Maeda parameters, got '
                f'{p.shape[0]}')
        state = vlam.VlamState.initial(tract_len_mm)
        state.params[:N_MAEDA_PARAMS] = p
    geo = vlam.compute_vlam_geometry(state)

    sag_cm = _sagittal_to_cm(geo.sagittal)

    # Lower incisor: contour point sagittal[1] (ivtn[0] in
    # _build_sagittal_contour) — the inner contour point sitting
    # directly under the upper incisor (inci = sagittal[55]).
    # Measured kinematics of that point (exact to <1e-4 cm):
    #   x = +0.187 (fixed under-incisor line, insensitive to LP)
    #   y = -1.184 + 0.082*J - 0.523*(LH - 0.5)
    # i.e. it follows the jaw AND the lip opening — this is the
    # model's own lower-incisor landmark (in VLAM the jaw
    # parameter enters through the lip deformation matrix).
    jaw_ref = sag_cm[1].copy()

    return {
        'sagittal': sag_cm,
        # indices 2..26 of the raw contour run anterior -> posterior;
        # reverse to posterior -> anterior so that argmax(x) is the
        # anterior-most point (covtl-compatible convention).
        'tongue': sag_cm[2:27][::-1],
        'upper': sag_cm[[56, 57]],
        'lower': sag_cm[[1, 0]],
        'inci': sag_cm[55],
        'jaw_ref': jaw_ref,
    }


def _point_at_arc_back(
    points: np.ndarray,
    cum: np.ndarray,
    i_ref: int,
    dist_cm: float,
) -> Tuple[float, float]:
    """Continuous position at ``dist_cm`` back along the arc from ``i_ref``.

    Linear interpolation between the two contour vertices bracketing
    the target arc length — avoids the discrete jumps (vertex
    snapping) of a plain ``argmin`` on the cumulative arc array.
    (Stabilisation imported verbatim from the covtl patch v1.3.)
    """
    target = max(0.0, cum[i_ref] - dist_cm)
    if cum[i_ref] < dist_cm:
        # Not enough arc behind the reference point (it sits at the
        # contour end): walk FORWARD along the arc instead, so the
        # coil stays at the requested tissue distance.
        target = cum[i_ref] + dist_cm
    if target <= 0.0:
        return tuple(points[0])
    j = int(np.searchsorted(cum, target))
    if j <= 0:
        return tuple(points[0])
    if j >= len(points):
        return tuple(points[-1])
    c0, c1 = cum[j - 1], cum[j]
    w = 0.0 if c1 == c0 else (target - c0) / (c1 - c0)
    return tuple(points[j - 1] + w * (points[j] - points[j - 1]))


def _identify_landmarks_from_outlines(
    outlines: Dict[str, np.ndarray],
) -> Dict[str, Tuple[float, float]]:
    """Identify EMA coil landmarks on the Maeda sagittal outline dict.

    Parameters
    ----------
    outlines : dict
        Output of :func:`get_outlines_maeda` (cm frame).

    Returns
    -------
    dict
        Maps each available coil name to its ``(x, y)`` position.

    Notes
    -----
    Heuristics (adapted from the covtl patch v1.3 to the 58-point
    Maeda contour):

    - **T1 (tongue tip)**: anterior-most point (max x) of the
      ``tongue`` outline (25 points).
    - **T2 / T3 / T4** (Kasper et al. tongue array): points at
      **1.7 / 3.6 / 4.9 cm** back along the arc from T1 —
      continuously interpolated (no vertex snapping), with
      forward-walk fallback at contour ends. The tongue arc is
      ≈ 11.7 cm at rest, so all tongue coils sit on the arc.
    - **UL (upper lip)**: anterior-most point of the ``upper``
      outline. The Maeda lip outline has only 2 points (the model
      has no vermillion sub-contour), so the covtl "0.5 cm back
      along the arc" rule degenerates — the anterior point IS the
      lip surface where a coil is glued. It moves continuously
      (linear in LP), hence no snapping issue.
    - **LL (lower lip)**: anterior-most point of the ``lower``
      outline (moves with LP in x, J/LH in y).
    - **JAW**: the **lower incisor** — the contour point
      ``sagittal[1]`` (``jaw_ref``), directly under the upper
      incisor. The point follows J and LH exactly linearly (the
      model's own lower-incisor landmark), mirroring the
      covtl v1.3 stabilisation that anchored JAW on the lower
      incisor rather than on lip/chin soft tissue.
    - **HY** (optional): larynx emergence point ``sagittal[29]``.
    """
    out: Dict[str, Tuple[float, float]] = {}

    tongue = outlines.get('tongue')
    if tongue is not None and len(tongue) >= 3:
        tongue = np.asarray(tongue, dtype=np.float64)
        i_t1 = int(np.argmax(tongue[:, 0]))
        out['T1'] = tuple(tongue[i_t1])
        seg = np.linalg.norm(np.diff(tongue, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        # Kasper et al. (2026) placement: T2/blade, T3/dorsum and
        # T4/back at the corpus-calibrated arc distances from the
        # apex — continuously interpolated (no vertex snapping),
        # forward-walk fallback at contour ends.
        for coil, dist_cm in TONGUE_ARC_CM.items():
            out[coil] = _point_at_arc_back(tongue, cum, i_t1, dist_cm)

    upper = outlines.get('upper')
    if upper is not None and len(upper) >= 2:
        upper = np.asarray(upper, dtype=np.float64)
        i_ul = int(np.argmax(upper[:, 0]))
        out['UL'] = tuple(upper[i_ul])

    lower = outlines.get('lower')
    if lower is not None and len(lower) >= 2:
        lower = np.asarray(lower, dtype=np.float64)
        i_ll = int(np.argmax(lower[:, 0]))
        out['LL'] = tuple(lower[i_ll])

    jaw_ref = outlines.get('jaw_ref')
    if jaw_ref is not None:
        out['JAW'] = tuple(np.asarray(jaw_ref, dtype=np.float64))

    sagittal = outlines.get('sagittal')
    if sagittal is not None and len(sagittal) == 58:
        out['HY'] = tuple(np.asarray(sagittal[29], dtype=np.float64))

    return out


# ========================================================================== #
# Approximate (no-vlam) coil mapping                                          #
# ========================================================================== #

#: Resting (neutral) coil positions in the Maeda sagittal cm frame
#: (origin at the upper incisor). Measured on the VLAM 3.2.0 contour
#: at the rest parameters (J=0, B=0, D=0, T=0.5, LP=0, LH=0.5, Hy=0).
_REST_POS_MAEDA: Dict[str, Tuple[float, float]] = {
    'T1':  (-0.427, -1.032),
    'T2':  (-1.833, -0.076),
    'T3':  (-3.593,  0.547),
    'T4':  (-4.782,  0.075),
    'UL':  ( 0.807, -0.198),
    'LL':  ( 0.807, -1.184),
    'JAW': ( 0.187, -1.184),
    'HY':  (-6.398, -7.480),
}

#: Per-coil affine sensitivity to the Maeda parameters, in cm per
#: Maeda unit: ``(param_name, weight_x, weight_y)``. Calibrated by
#: finite differences on ``compute_vlam_geometry`` (delta = +1.0 on
#: each parameter from rest). Semantic assignment: T (tip) -> T1,
#: D (dorsum height) -> T2/T3, B (body) -> T3/T2; LP -> lip x on
#: UL/LL; LH -> lower-lip y only; J -> jaw/tongue lowering axis.
#: NOTE the sign convention measured on this model: a positive J
#: RAISES the jaw (closing) — e.g. /a/ is synthesised with J < 0.
_COIL_SENSITIVITY_MAEDA: Dict[str, List[Tuple[str, float, float]]] = {
    'T1':  [('J', 0.10, 0.24), ('B', -0.09, -0.22),
            ('D', -0.10, -0.23), ('T', 0.11, 0.26)],
    'T2':  [('J', 0.10, 0.24), ('B', -0.17, -0.34),
            ('D', 0.06, -0.04), ('T', 0.05, 0.17)],
    'T3':  [('J', 0.07, 0.16), ('B', -0.16, -0.28),
            ('D', 0.18, 0.24), ('T', 0.03, 0.11)],
    'T4':  [('J', 0.08, 0.14), ('B', -0.23, -0.04),
            ('D', 0.14, 0.43), ('T', 0.04, 0.09)],
    'UL':  [('J', 0.03, 0.00), ('LP', 0.16, 0.00),
            ('LH', -0.07, 0.00)],
    'LL':  [('J', 0.03, 0.08), ('LP', 0.16, 0.00),
            ('LH', -0.07, -0.52)],
    'JAW': [('J', 0.00, 0.08), ('LH', 0.00, -0.52)],
    'HY':  [('J', -0.04, 0.04), ('Hy', 0.08, 0.37)],
}


def _approx_coil_pos(
    coil: str,
    params: np.ndarray,
) -> Tuple[float, float]:
    """Approximate (x, y) of a single coil from the Maeda params.

    Affine model: ``pos = rest + sum_k w * (param - param_rest)``
    with the rest parameters :data:`_REST_PARAM_MAEDA` (T=+0.5,
    LH=+0.5).
    """
    rx0, ry0 = _REST_POS_MAEDA[coil]
    x, y = rx0, ry0
    for pname, wx, wy in _COIL_SENSITIVITY_MAEDA.get(coil, []):
        idx = _PARAM_INDEX.get(pname)
        if idx is None or idx >= len(params):
            continue
        delta = float(params[idx]) - _REST_PARAM_MAEDA.get(pname, 0.0)
        x += wx * delta
        y += wy * delta
    return x, y


# ========================================================================== #
# Data structures                                                             #
# ========================================================================== #

@dataclass
class EmaResult:
    """Container for an EMA extraction result.

    Attributes
    ----------
    data : ndarray, shape (n_frames, n_coils, 2)
        (x, y) coordinates of each coil at each frame, in cm in the
        Maeda sagittal plane (origin at the upper incisor, +x
        anterior, +y superior — head-fixed frame).
    sample_rate : float
        Sampling rate of the EMA frames (Hz). Equals the .npz tract
        rate (100 Hz) unless explicit decimation was requested.
    coils : list of str
        Coil names in the same order as ``data[:, k, :]``.
    mode : str
        Extraction mode actually used ('contour' or 'approx').
    tract_path : str or None
        Source ``params_*.npz`` file path, when applicable (field
        name kept from the VTL patch for writer/report symmetry).
    duration_s : float
        Total duration in seconds (``n_frames / sample_rate``).
    """
    data: np.ndarray
    sample_rate: float
    coils: List[str]
    mode: str
    tract_path: Optional[str] = None

    @property
    def n_frames(self) -> int:
        return int(self.data.shape[0])

    @property
    def n_coils(self) -> int:
        return len(self.coils)

    @property
    def duration_s(self) -> float:
        return float(self.n_frames / self.sample_rate)

    def to_dict(self) -> Dict:
        return {
            'n_frames': self.n_frames,
            'n_coils': self.n_coils,
            'sample_rate': float(self.sample_rate),
            'duration_s': float(self.duration_s),
            'coils': list(self.coils),
            'mode': self.mode,
            'tract_path': self.tract_path,
        }


# ========================================================================== #
# Extractor                                                                   #
# ========================================================================== #

class EmaExtractor:
    """EMA coil-trajectory extractor from Maeda params files/arrays.

    Parameters
    ----------
    coils : sequence of str, optional
        Coil names to extract. Defaults to
        :data:`EMA_COILS_DEFAULT` (T1, T2, T3, UL, LL, JAW).
        Unknown coils raise ``ValueError`` at construction time.
    mode : {'contour', 'approx'}
        - ``'contour'``: use ``vlam.compute_vlam_geometry`` (58-point
          sagittal contour) for an anatomically accurate extraction
          (level L3). Falls back to ``'approx'`` automatically when
          the companion ``vlam`` module is not importable.
        - ``'approx'``: use the affine parameter-only mapping
          (calibrated, coarse ~5 mm; no ``vlam`` import required).
    sample_rate : float, optional
        Output sample rate in Hz. Defaults to the .npz tract rate
        (100 Hz). Pass a lower value (e.g. 50) to decimate.
    tract_len_mm : float
        Vocal-tract length for ``VlamState.initial`` (default 195 =
        adult male, same as ``VLAMvidmaker``).
    """

    def __init__(
        self,
        coils: Optional[Sequence[str]] = None,
        mode: str = 'contour',
        sample_rate: Optional[float] = None,
        tract_len_mm: float = 195.0,
    ) -> None:
        if mode not in ('contour', 'approx'):
            raise ValueError(
                f"mode must be 'contour' or 'approx', got {mode!r}")
        coils = list(coils) if coils is not None else list(EMA_COILS_DEFAULT)
        bad = [c for c in coils if c not in EMA_COIL_CATALOG]
        if bad:
            raise ValueError(
                f'unknown coil name(s): {bad}. '
                f'supported: {sorted(EMA_COIL_CATALOG)}')
        if not coils:
            raise ValueError(
                'coils must contain at least one name from '
                f'{sorted(EMA_COIL_CATALOG)}')
        self.coils: List[str] = coils
        self.mode: str = mode
        self.sample_rate: float = (float(sample_rate) if sample_rate
                                    else float(TRACT_SR_MAEDA))
        self.tract_len_mm = float(tract_len_mm)
        self._vlam_available = is_vlam_available()

    # -- public API ------------------------------------------------------- #

    def extract_from_npz(self, npz_path: Union[str, Path]) -> EmaResult:
        """Extract EMA trajectories from a ``params_*.npz`` file."""
        pval, sr = read_maeda_npz(npz_path)
        return self.extract_from_array(pval, sr=sr, tract_path=str(npz_path))

    def extract_from_array(
        self,
        pval: np.ndarray,
        sr: float = TRACT_SR_MAEDA,
        tract_path: Optional[str] = None,
    ) -> EmaResult:
        """Extract EMA trajectories from a Maeda parameter array.

        Parameters
        ----------
        pval : ndarray, shape (n_frames, 7)
            Maeda parameters [J, B, D, T, LP, LH, Hy] at ``sr`` Hz.
        sr : float
            Frame rate of the input parameters (Hz).
        tract_path : str, optional
            Source path, stored in the result for traceability.
        """
        pval = np.asarray(pval, dtype=np.float64)
        if pval.ndim != 2 or pval.shape[1] != N_MAEDA_PARAMS:
            raise ValueError(
                f'expected (n, {N_MAEDA_PARAMS}) Maeda params, got '
                f'{pval.shape}')
        n = pval.shape[0]
        if n == 0:
            return EmaResult(data=np.zeros((0, len(self.coils), 2)),
                             sample_rate=self.sample_rate,
                             coils=list(self.coils),
                             mode=self.mode, tract_path=tract_path)

        out = np.zeros((n, len(self.coils), 2), dtype=np.float64)
        active_mode = self.mode
        if self.mode == 'contour' and not self._vlam_available:
            logger.warning(
                'vlam module not importable — falling back to the '
                "affine approximation (mode='approx'). Run from a "
                'timit-to-maeda checkout for contour mode.')
            active_mode = 'approx'

        if active_mode == 'contour':
            landmarks_per_frame = self._contour_landmarks(pval)
            for k, name in enumerate(self.coils):
                for i in range(n):
                    if name in landmarks_per_frame[i]:
                        out[i, k, :] = landmarks_per_frame[i][name]
                    else:  # pragma: no cover - defensive
                        out[i, k, :] = _approx_coil_pos(name, pval[i])
        else:
            for k, name in enumerate(self.coils):
                for i in range(n):
                    out[i, k, :] = _approx_coil_pos(name, pval[i])

        # Decimation if a non-default output rate was requested
        if self.sample_rate != sr and sr > 0:
            step = max(1, int(round(sr / self.sample_rate)))
            out = out[::step]
            final_sr = sr / step
        else:
            final_sr = sr

        return EmaResult(data=out,
                         sample_rate=float(final_sr),
                         coils=list(self.coils),
                         mode=active_mode,
                         tract_path=tract_path)

    # -- internals -------------------------------------------------------- #

    def _contour_landmarks(
        self,
        pval: np.ndarray,
    ) -> List[Dict[str, Tuple[float, float]]]:
        """Landmark dict per frame via the VLAM contour (mode L3)."""
        vlam = _import_vlam()
        base = vlam.VlamState.initial(self.tract_len_mm)
        results = []
        for i in range(pval.shape[0]):
            state = vlam.VlamState(
                sagittal=base.sagittal.copy(),
                inci=base.inci.copy(),
                area=base.area.copy(),
                params=base.params.copy(),
                protrusion_distance=base.protrusion_distance,
                lip_height_cm=base.lip_height_cm,
                lip_height_index=base.lip_height_index,
                lip_opening_h=base.lip_opening_h,
                lip_opening_w=base.lip_opening_w,
            )
            state.params[:N_MAEDA_PARAMS] = pval[i]
            outlines = get_outlines_maeda(state,
                                          tract_len_mm=self.tract_len_mm)
            results.append(_identify_landmarks_from_outlines(outlines))
        return results


# ========================================================================== #
# Convenience functions                                                       #
# ========================================================================== #

def extract_ema_from_npz(
    npz_path: Union[str, Path],
    coils: Optional[Sequence[str]] = None,
    mode: str = 'contour',
    sample_rate: Optional[float] = None,
) -> EmaResult:
    """One-shot extraction of EMA trajectories from a ``params_*.npz``."""
    ext = EmaExtractor(coils=coils, mode=mode, sample_rate=sample_rate)
    return ext.extract_from_npz(npz_path)


def extract_ema_from_array(
    pval: np.ndarray,
    sr: float = TRACT_SR_MAEDA,
    coils: Optional[Sequence[str]] = None,
    mode: str = 'contour',
    sample_rate: Optional[float] = None,
) -> EmaResult:
    """One-shot extraction of EMA trajectories from a parameter array."""
    ext = EmaExtractor(coils=coils, mode=mode, sample_rate=sample_rate)
    return ext.extract_from_array(pval, sr=sr)


__all__ = [
    'EmaExtractor',
    'EmaResult',
    'read_maeda_npz',
    'get_outlines_maeda',
    'extract_ema_from_npz',
    'extract_ema_from_array',
    'is_vlam_available',
    'EMA_COIL_CATALOG',
    'EMA_COILS_DEFAULT',
    'MAEDA_PARAM_NAMES',
    'N_MAEDA_PARAMS',
    'TRACT_SR_MAEDA',
]
