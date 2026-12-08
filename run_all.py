"""End-to-end pilot of EMA-patch-to-Maeda.

Stages, runnable individually or all together (``--stage all`` runs
them in order):

* ``patch``      — verify the patch payload against the target
                   timit-to-maeda checkout and (re)install it there
                   (``install.py`` logic, ``--check`` semantics: nothing
                   is reinstalled when already applied);
* ``data``       — generate the coil tracks (7 model tracks via the
                   patch's contour mode + 63 Kasper tracks) and
                   initialize the frame-convention contract from the
                   bundled calibration evidence if missing;
* ``alignments`` — the 126 CTW alignments (conditions A and B);
* ``stats``      — per-channel statistics, Holm t-tests, per-coil CSV;
* ``figures``    — the three coil-space figures;
* ``report``     — ``results/REPORT.md``;
* ``compare``    — the linear-mapping-vs-direct-comparison deliverables
                   (``results/COMPARISON.md`` + summary figure).

External roots are auto-detected (sibling repositories) and can be
forced with ``--maeda-github`` / ``--article-root``. Every stage is
idempotent and journaled to ``results/logs/run_all.log``.

Usage:
    py run_all.py [--stage all|patch|data|alignments|stats|figures|
                   report|compare] [--force] [--skip-install]
                  [--maeda-github PATH] [--article-root PATH]
"""

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

LOGGER = logging.getLogger("run_all")


class _Tee:
    """Print-to-both stream: console and the journal file."""

    def __init__(self, console, journal):
        self._console = console
        self._journal = journal

    def write(self, text):
        self._console.write(text)
        self._journal.write(text)

    def flush(self):
        self._console.flush()
        self._journal.flush()


def setup_logging():
    """Journal every pipeline message to results/logs/run_all.log."""
    from experiment import paths

    paths.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = paths.LOGS_DIR / "run_all.log"
    formatter = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    for handler in (logging.FileHandler(log_path, mode="a",
                                        encoding="utf-8"),
                    logging.StreamHandler(sys.stdout)):
        handler.setFormatter(formatter)
        root.addHandler(handler)


def stage_patch(skip_install):
    """Verify/install the patch on the detected timit-to-maeda root."""
    import install as installer
    from experiment import paths

    for name, value in paths.status().items():
        LOGGER.info("[patch] %s: %s", name, value)
    repo = paths.MAEDA_GITHUB
    if not installer.looks_like_repo(repo):
        raise SystemExit(
            f"{repo} does not look like timit-to-maeda — pass "
            f"--maeda-github with the patched checkout")
    if installer.is_already_patched(repo):
        LOGGER.info("[patch] %s already patched (ema_kasper present)",
                    repo)
        return
    if skip_install:
        raise SystemExit(
            f"{repo} is NOT patched and --skip-install was given")
    LOGGER.info("[patch] installing the patch payload into %s ...", repo)
    ok = installer.copy_payload(repo, installer_dir())
    if not ok:
        raise SystemExit("[patch] install failed — see the log above")
    LOGGER.info("[patch] patch installed (run its tests with: "
                "pytest tests/test_ema_kasper.py in %s)", repo)


def installer_dir():
    """Directory holding install.py and the files/ payload."""
    return Path(__file__).resolve().parent


def stage_data():
    """Generate the coil tracks; initialize the contract if missing."""
    from experiment import coil_stats  # noqa: F401  (imports the chain)
    from experiment import kasper_coils, model_coils, paths

    if not paths.FRAME_CONVENTION_JSON.exists():
        paths.FRAME_CONVENTION_JSON.parent.mkdir(parents=True,
                                                 exist_ok=True)
        shutil.copy2(paths.FRAME_CONVENTION_SEED,
                     paths.FRAME_CONVENTION_JSON)
        LOGGER.info("[data] frame-convention contract initialized from "
                    "the bundled calibration evidence")
    model_coils.extract_model_coils(paths.MAEDA_DIR,
                                    paths.MODEL_COILS_DIR,
                                    paths.model_indices())
    kasper_coils.process_utterances(paths.MAT_DIR,
                                    paths.KASPER_COILS_DIR,
                                    paths.stimulus_names())
    LOGGER.info("[data] 7 model tracks + 63 Kasper tracks ready")


def stage_alignments(force):
    """Run the 126 CTW alignments (idempotent)."""
    from experiment import run_alignments

    summary = run_alignments.align_all(force=force)
    LOGGER.info("[alignments] summary: %s", summary)


def stage_stats(force):
    """Compute the statistics (stdout teed: the t-test table prints)."""
    from experiment import coil_stats
    from experiment import paths

    console = sys.stdout
    with open(paths.LOGS_DIR / "run_all.log", "a", encoding="utf-8") \
            as journal:
        sys.stdout = _Tee(console, journal)
        try:
            payload = coil_stats.run_stats(force=force)
        finally:
            sys.stdout = console
    LOGGER.info("[stats] %d/14 channels with A mean > B mean",
                payload["channels_a_mean_greater_than_b"])


def stage_figures():
    """Build the three coil-space figures."""
    from experiment import coil_figures, coil_stats

    corr_a, corr_b = coil_stats.correlation_matrices()
    coil_figures.save_figure(coil_figures.plot_violins(corr_a, corr_b),
                             "coil_violins.png")
    for condition in ("A", "B"):
        coil_figures.save_figure(coil_figures.plot_ctw_paths(condition),
                                 f"coil_ctw_paths_{condition}.png")


def stage_report():
    """Render results/REPORT.md from the stats and the contract."""
    from experiment import coil_report
    from experiment import paths

    coil_report.write_report()
    LOGGER.info("[report] written %s", paths.REPORT_MD)


def stage_compare(force):
    """Build the linear-mapping-vs-patch comparison deliverables."""
    from experiment import comparison

    summary = comparison.run_comparison(force=force)
    if summary:
        LOGGER.info("[compare] grand A-B: article %+.3f, coils %+.3f",
                    summary["article"]["diff"],
                    summary["coils"]["diff"])


STAGES = ["patch", "data", "alignments", "stats", "figures", "report",
          "compare"]


def main():
    """Run the requested pipeline stages in order."""
    parser = argparse.ArgumentParser(
        description="EMA-patch-to-Maeda end-to-end pilot.")
    parser.add_argument("--stage", default="all",
                        choices=["all"] + STAGES,
                        help="stage to run (default: all, in order)")
    parser.add_argument("--force", action="store_true",
                        help="recompute existing outputs")
    parser.add_argument("--skip-install", action="store_true",
                        help="never modify the timit-to-maeda checkout "
                             "(fail instead if it is not patched)")
    parser.add_argument("--maeda-github", default=None,
                        help="path to the patched timit-to-maeda "
                             "checkout (default: auto-detect)")
    parser.add_argument("--article-root", default=None,
                        help="path to the EMA-to-Maeda article "
                             "repository (default: auto-detect)")
    args = parser.parse_args()

    from experiment import paths

    paths.configure(maeda_github=args.maeda_github,
                    article_root=args.article_root)
    setup_logging()
    t0 = time.perf_counter()
    LOGGER.info("=== run_all — stage %s ===", args.stage)
    stages = STAGES if args.stage == "all" else [args.stage]
    for stage in stages:
        if stage == "patch":
            stage_patch(args.skip_install)
        elif stage == "data":
            stage_data()
        elif stage == "alignments":
            stage_alignments(args.force)
        elif stage == "stats":
            stage_stats(args.force)
        elif stage == "figures":
            stage_figures()
        elif stage == "report":
            stage_report()
        elif stage == "compare":
            stage_compare(args.force)
    LOGGER.info("=== stage %s done in %.1f s ===", args.stage,
                time.perf_counter() - t0)


if __name__ == "__main__":
    main()
