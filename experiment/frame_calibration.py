"""Frame calibration: map the Maeda coil frame into the EMA frame.

The model coils live in the Maeda mid-sagittal frame (cm, origin at the
upper incisor, +x anterior, +y superior — documented in
``ema_kasper/ema.py``); the Kasper recordings live in the corpus frame
(cm, origin at the anterior palate, +x posterior, +y superior —
documented in ``ema_kasper/estimate.py``). Both y axes point up and
both frames are head-fixed, so the analytically implied passage is a
**mirror on x only**: convention ``mirror+rot0``. That convention is
imposed as the default here; the full-corpus sweep of all eight rigid
global conventions (4 quarter-turns x optional mirror), run by the
calibration pilot, only *verifies* it empirically. This is a
measurement-frame calibration (one global rigid transform), NOT a
per-channel fit and NOT a data-space projection; per-channel z-scoring
(in ``ctw_coils``) remains the only per-channel treatment.
"""

import numpy as np

#: Candidate conventions: (name, rotation quarter-turns, mirror on x).
CANDIDATES = [
    ("rot0", 0, False), ("rot90", 1, False),
    ("rot180", 2, False), ("rot270", 3, False),
    ("mirror+rot0", 0, True), ("mirror+rot90", 1, True),
    ("mirror+rot180", 2, True), ("mirror+rot270", 3, True),
]

#: Imposed default convention (analytic: homogeneous y axes, opposite x
#: axes — see module docstring; confirmed empirically on phrase 2010,
#: mean corr A 0.562 vs 0.133 uncalibrated).
DEFAULT_CONVENTION = "mirror+rot0"

assert len({name for name, _, _ in CANDIDATES}) == 8, (
    "the calibration sweep explores exactly 8 conventions")


def convention_matrix(quarter_turns, mirror_x):
    """
    Build the 2x2 matrix of one rigid global convention.

    The convention is the composition ``R @ M`` where ``M`` mirrors x
    (when enabled) and ``R`` rotates by the requested number of quarter
    turns counter-clockwise.

    Args:
        quarter_turns (int): Number of 90-degree rotations (0..3).
        mirror_x (bool): Mirror the x axis before rotating.

    Returns:
        np.ndarray: (2, 2) int matrix; row-vector points transform as
        ``p' = p @ M.T``.
    """
    mirror = np.array([[-1.0, 0.0], [0.0, 1.0]]) if mirror_x \
        else np.eye(2)
    theta = (quarter_turns % 4) * np.pi / 2.0
    rot = np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta), np.cos(theta)]])
    return np.rint(rot @ mirror).astype(int)


def get_convention(name):
    """
    Look up one convention by name.

    Args:
        name (str): Convention name, e.g. "mirror+rot0".

    Returns:
        tuple: (quarter_turns, mirror_x).
    """
    for candidate, turns, mirror in CANDIDATES:
        if candidate == name:
            return turns, mirror
    raise ValueError(f"unknown convention {name!r}; "
                     f"known: {[c[0] for c in CANDIDATES]}")


def apply_convention(track, name=DEFAULT_CONVENTION):
    """
    Apply one global rigid convention to a coil track.

    Args:
        track (np.ndarray): Coil track, (T, 14) interleaved x/y per coil
            or (T, 7, 2); the calibration maps the model side from the
            Maeda frame into the Kasper recording frame.
        name (str): Convention name (default: the imposed
            ``mirror+rot0``).

    Returns:
        np.ndarray: Transformed track, same shape as the input.
    """
    turns, mirror = get_convention(name)
    matrix = convention_matrix(turns, mirror)
    track = np.asarray(track, dtype=float)
    shape = track.shape
    points = track.reshape(shape[0], -1, 2)
    return (points @ matrix.T).reshape(shape)
