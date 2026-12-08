"""Shared filesystem locations and external-dependency detection.

Static locations (this repository's own tree) are plain constants.
External dependencies — the timit-to-maeda checkout that receives the
patch (``vlam.py`` + ``ema_kasper``) and the EMA-to-Maeda article
repository (corpus ``.mat`` files, model parameter tracks, and the
CTW/statistics code imported by file path) — are NEVER copied into this
repository; they are detected at access time:

1. explicit override (``configure()`` — used by ``run_all.py`` CLI
   flags, or the environment variables ``EMA_PATCH_MAEDA_GITHUB`` /
   ``EMA_PATCH_ARTICLE_ROOT``);
2. candidate sibling directories of this repository or of the current
   working directory (``maeda-github`` / ``timit-to-maeda`` and
   ``ema-to-maeda-github`` / ``EMA-to-Maeda``), validated by markers
   (``vlam.py`` + ``ema_kasper/`` for the patched checkout;
   ``src/ctw.py`` + ``data/mat`` for the article repository).

Detection failure raises ``SystemExit`` with an actionable message
(install instructions / download pointers), never a silent wrong path.
"""

import os
import sys
from pathlib import Path

# ------------------------------------------------------------------ #
# Static locations (this repository)                                  #
# ------------------------------------------------------------------ #

#: Repository root (the directory holding install.py and run_all.py).
WORK_ROOT = Path(__file__).resolve().parents[1]

#: Patch payload (what install.py copies into timit-to-maeda).
PAYLOAD_DIR = WORK_ROOT / "files"

#: Pipeline outputs.
DATA_DIR = WORK_ROOT / "data"
MODEL_COILS_DIR = DATA_DIR / "model_coils"
KASPER_COILS_DIR = DATA_DIR / "kasper_coils"
COILCTW_DIR = DATA_DIR / "coilctw"
RESULTS_DIR = WORK_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
LOGS_DIR = RESULTS_DIR / "logs"
FRAME_CONVENTION_JSON = RESULTS_DIR / "frame_convention.json"
COIL_STATS_JSON = RESULTS_DIR / "coil_stats.json"
COIL_SUMMARY_CSV = RESULTS_DIR / "coil_summary.csv"
REPORT_MD = RESULTS_DIR / "REPORT.md"
COMPARISON_MD = RESULTS_DIR / "COMPARISON.md"

#: Bundled evidence (committed to this repository, cited in the
#: README): the frame-convention contract produced by the calibration
#: pilot (8-convention sweep + Procrustes cross-check + phrase-2010
#: reproduction) and the article's archived reference statistics.
FRAME_CONVENTION_SEED = Path(__file__).parent / "frame_convention_seed.json"
REFERENCE_STATS_JSON = Path(__file__).parent / "reference_stats.json"

#: External candidate directory names and their validation markers.
MAEDA_GITHUB_CANDIDATES = ("maeda-github", "timit-to-maeda")
MAEDA_GITHUB_MARKER_FILES = ("vlam.py",)
MAEDA_GITHUB_MARKER_DIRS = ("ema_kasper",)   # the patch must be applied
ARTICLE_ROOT_CANDIDATES = ("ema-to-maeda-github", "EMA-to-Maeda")
ARTICLE_ROOT_MARKER_FILES = (os.path.join("src", "ctw.py"),)
ARTICLE_ROOT_MARKER_DIRS = ("data",)

_OVERRIDES = {}


def configure(maeda_github=None, article_root=None):
    """Explicitly set the external roots (run_all.py CLI overrides).

    Args:
        maeda_github (str or Path or None): timit-to-maeda root.
        article_root (str or Path or None): article repository root.
    """
    if maeda_github is not None:
        _OVERRIDES["MAEDA_GITHUB"] = Path(maeda_github).resolve()
    if article_root is not None:
        _OVERRIDES["ARTICLE_ROOT"] = Path(article_root).resolve()


def _root_from_env(env_var):
    """Root path from an environment variable, if set and existing."""
    value = os.environ.get(env_var)
    return Path(value).resolve() if value else None


def _sibling_with_markers(candidates, marker_files, marker_dirs):
    """First candidate directory (sibling of the repo or of CWD) whose
    marker files/directories all exist, else None."""
    search_parents = [WORK_ROOT.parent, WORK_ROOT,
                      Path.cwd(), *Path.cwd().parents]
    seen = set()
    for parent in search_parents:
        if parent in seen:
            continue
        seen.add(parent)
        for name in candidates:
            root = parent / name
            if root in seen:
                continue
            seen.add(root)
            if all((root / f).is_file() for f in marker_files) \
                    and all((root / d).is_dir() for d in marker_dirs):
                return root.resolve()
    return None


def _missing(dep, hint):
    """SystemExit with an actionable message for a missing dependency."""
    raise SystemExit(
        f"{dep} not found — {hint}\n"
        f"  fix: pass the path with the run_all.py flag / "
        f"configure(), or set the environment variable above, or "
        f"place the repository next to this one.")


def _resolve_maeda_github():
    root = (_OVERRIDES.get("MAEDA_GITHUB")
            or _root_from_env("EMA_PATCH_MAEDA_GITHUB")
            or _sibling_with_markers(MAEDA_GITHUB_CANDIDATES,
                                     MAEDA_GITHUB_MARKER_FILES,
                                     MAEDA_GITHUB_MARKER_DIRS))
    if root is None:
        _missing("the patched timit-to-maeda checkout",
                 "apply the patch first (python install.py --repo "
                 "<timit-to-maeda>) or set EMA_PATCH_MAEDA_GITHUB "
                 "(expected markers: vlam.py + ema_kasper/)")
    return root


def _resolve_article_root():
    root = (_OVERRIDES.get("ARTICLE_ROOT")
            or _root_from_env("EMA_PATCH_ARTICLE_ROOT")
            or _sibling_with_markers(ARTICLE_ROOT_CANDIDATES,
                                     ARTICLE_ROOT_MARKER_FILES,
                                     ARTICLE_ROOT_MARKER_DIRS))
    if root is None:
        _missing("the EMA-to-Maeda article repository",
                 "clone https://github.com/FBerthommier/EMA-to-Maeda "
                 "next to this repository (or download its Zenodo "
                 "archive, DOI 10.5281/zenodo.22961484) and set "
                 "EMA_PATCH_ARTICLE_ROOT (expected markers: src/ctw.py "
                 "+ data/mat/)")
    return root


def __getattr__(name):
    """PEP 562: resolve external roots lazily, with clear errors."""
    if name == "MAEDA_GITHUB":
        return _resolve_maeda_github()
    if name == "ARTICLE_ROOT":
        return _resolve_article_root()
    if name == "ARTICLE_SRC_DIR":
        return getattr(sys.modules[__name__], "ARTICLE_ROOT") / "src"
    if name == "MAEDA_DIR":
        return getattr(sys.modules[__name__], "ARTICLE_ROOT") / "data" / "maeda"
    if name == "MAT_DIR":
        return getattr(sys.modules[__name__], "ARTICLE_ROOT") / "data" / "mat"
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def status():
    """Detection status of the external dependencies (for journals)."""
    lines = {}
    for name in ("MAEDA_GITHUB", "ARTICLE_ROOT"):
        try:
            lines[name] = str(getattr(sys.modules[__name__], name))
        except SystemExit as error:
            lines[name] = f"NOT FOUND ({error.args[0].splitlines()[0]})"
    return lines


# ------------------------------------------------------------------ #
# Corpus name helpers (article conventions, unchanged)                #
# ------------------------------------------------------------------ #

def stimulus_names():
    """
    Build the list of the 63 stimulus names of the study.

    Returns:
        list of str: Names ``{Y}0{X}`` for X in 10..16 and Y in 2..10,
        in the (X outer, Y inner) order used by the article scripts.
    """
    return [f"{y}0{x}" for x in range(10, 17) for y in range(2, 11)]


def model_indices():
    """
    Build the list of the 7 reference model indices.

    Returns:
        list of int: Model indices X (10..16), one per P0<X>.npy track.
    """
    return list(range(10, 17))


def condition_a_model_index(name):
    """
    Return the model index X of the condition-A pairing of one stimulus.

    Condition A aligns each utterance Y0X onto its own reference model
    P0X. Names are ``str(Y) + "0" + str(X)`` with a two-digit X, so X is
    always the last two characters (also for the two-digit Y = 10, e.g.
    "10016" -> 16). Same rule as the article's
    ``src/ctw_condition_a.py::condition_a_model_index``.

    Args:
        name (str): Stimulus name, e.g. "2010" or "10016".

    Returns:
        int: The model index X (e.g. 10 or 16).
    """
    return int(name[-2:])
