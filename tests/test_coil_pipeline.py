"""Coherence, determinism and no-regression tests of the patch-condition
experiment (coil-space A/B comparison, no linear projection).

Invariants verified: channel correspondence, shapes, no NaN,
determinism of the condition-B draw, correlation rules, the "no linear
projection" property, and consistency of the statistics outputs with
the tables recomputed from the alignment files. Equality with archived
numbers is NOT tested here (the reference numbers of phrase 2010 are
checked inside the bundled frame-convention contract, which the
pipeline verifies when it loads it).

Run ``py run_all.py --stage all`` once so that the generated data, the
frame-convention contract and the statistics exist; tests below skip
gracefully when the prerequisites are absent.
"""

import json

import numpy as np
import pytest

from experiment import coil_stats, ctw_coils, frame_calibration, \
    kasper_coils, model_coils, paths, run_alignments

GENERATED = (paths.MODEL_COILS_DIR / "MC_P010.npy").exists() \
    and (paths.KASPER_COILS_DIR / "KC_2010.npy").exists()

requires_generated = pytest.mark.skipif(
    not GENERATED, reason="coil tracks not generated yet — run "
    "`py run_all.py --stage data` first")

ALIGNED = (paths.COILCTW_DIR / "CCA_2010.npy").exists()

requires_alignments = pytest.mark.skipif(
    not ALIGNED, reason="alignments not generated yet — run "
    "`py run_all.py --stage alignments` first")

STATS_READY = paths.COIL_STATS_JSON.exists() \
    and paths.COIL_SUMMARY_CSV.exists() \
    and paths.REPORT_MD.exists()

requires_stats = pytest.mark.skipif(
    not STATS_READY, reason="statistics not computed yet — run "
    "`py run_all.py --stage stats report` first")


# --------------------------------------------------------------------- #
# Channel correspondence (blocking error if it ever breaks)                #
# --------------------------------------------------------------------- #

def test_channel_mapping_table():
    """The 14 comparison channels are consistently named on both sides."""
    mapping = ctw_coils.CHANNEL_MAP
    assert len(ctw_coils.CHANNEL_NAMES) == 14
    assert len(ctw_coils.KASPER_CHANNEL_NAMES) == 14
    assert list(mapping) == model_coils.COIL_ORDER
    assert sorted(mapping.values()) == sorted(
        kasper_coils.CANONICAL_COIL_ORDER)
    assert ctw_coils.KASPER_CHANNEL_NAMES == [
        f"{axis}_{mapping[coil]}"
        for coil in model_coils.COIL_ORDER for axis in ("x", "y")]
    # interleaved layout: even columns are x, odd columns are y
    assert ctw_coils.CHANNEL_NAMES[0::2] == [
        f"x_{coil}" for coil in model_coils.COIL_ORDER]
    assert ctw_coils.CHANNEL_NAMES[1::2] == [
        f"y_{coil}" for coil in model_coils.COIL_ORDER]


def test_condition_b_determinism():
    """Seed-126 draw: stable across calls, X2 != X, 2010 -> P015."""
    first = ctw_coils.pick_random_models()
    second = ctw_coils.pick_random_models()
    assert first == second
    assert len(first) == 63
    assert first["2010"] == 15  # verified draw of the pre-study
    for name, x2 in first.items():
        x = int(name[-2:])
        assert 10 <= x2 <= 16, f"{name}: X2 out of range ({x2})"
        assert x2 != x, f"{name}: X2 must differ from X"


# --------------------------------------------------------------------- #
# Frame conventions                                                       #
# --------------------------------------------------------------------- #

def test_frame_conventions():
    """Eight distinct conventions; the imposed default is mirror+rot0."""
    names = [name for name, _, _ in frame_calibration.CANDIDATES]
    assert len(names) == 8 and len(set(names)) == 8
    assert frame_calibration.DEFAULT_CONVENTION == "mirror+rot0"
    track = np.array([[1.0, 2.0, 3.0, -4.0]] * 5)  # (T, 4) = 2 coils
    mirrored = frame_calibration.apply_convention(track, "mirror+rot0")
    assert mirrored[0, 0] == -1.0 and mirrored[0, 1] == 2.0
    for _, turns, mirror in frame_calibration.CANDIDATES:
        matrix = frame_calibration.convention_matrix(turns, mirror)
        np.testing.assert_allclose(matrix @ matrix.T, np.eye(2),
                                   atol=1e-12)
        assert round(np.linalg.det(matrix)) == (-1 if mirror else 1)


@pytest.mark.skipif(not paths.FRAME_CONVENTION_SEED.exists(),
                    reason="bundled calibration evidence missing")
def test_frame_convention_contract():
    """The bundled calibration evidence documents mirror+rot0 with its
    empirical verifications, and channels match the code."""
    with open(paths.FRAME_CONVENTION_SEED, encoding="utf-8") as handle:
        contract = json.load(handle)
    assert contract["convention"] == "mirror+rot0"
    assert contract["quarter_turns"] == 0
    assert contract["mirror_x"] is True
    assert contract["matrix"] == [[-1, 0], [0, 1]]
    assert contract["channels"] == ctw_coils.CHANNEL_NAMES
    assert contract["no_linear_projection"] is True
    assert contract["sweep"]["best"]["name"] == "mirror+rot0"
    assert contract["sweep"]["default_convention_agrees"] is True
    assert contract["procrustes_cross_check"][
        "all_coherent_with_mirror_x"] is True
    validation = contract["validation_phrase_2010"]
    assert validation["reproduced_within_tolerance"] is True


# --------------------------------------------------------------------- #
# Correlation rules                                                       #
# --------------------------------------------------------------------- #

def test_correlation_constant_channel_rule():
    """A constant channel correlates (numerically) as 0; values in range."""
    rng = np.random.default_rng(0)
    aligned = rng.normal(size=(200, 14))
    reference = rng.normal(size=(200, 14))
    reference[:, 3] = 1.7  # constant Kasper channel
    correlations = ctw_coils.channel_correlations(aligned, reference)
    assert abs(correlations[3]) < 1e-6
    assert np.all(np.abs(correlations) <= 1.0)


# --------------------------------------------------------------------- #
# Generated data and alignments                                           #
# --------------------------------------------------------------------- #

@requires_generated
def test_coil_track_files():
    """The 7 model tracks and the 63 Kasper tracks exist, 14 wide."""
    for x in paths.model_indices():
        track = np.load(paths.MODEL_COILS_DIR / f"MC_P0{x}.npy")
        assert track.shape[1] == 14
        assert np.isfinite(track).all()
    for name in paths.stimulus_names():
        track = np.load(paths.KASPER_COILS_DIR / f"KC_{name}.npy")
        assert track.shape == (1000, 14), f"{name}: {track.shape}"
        assert np.isfinite(track).all()


@requires_alignments
def test_alignment_outputs():
    """CCA/CCB files: (1000, 14) float64, finite; warping paths sane."""
    for name in paths.stimulus_names():
        for prefix in ("CCA", "CCB"):
            track = np.load(paths.COILCTW_DIR / f"{prefix}_{name}.npy")
            assert track.shape == (1000, 14), \
                f"{prefix}_{name}: {track.shape}"
            assert track.dtype == np.float64
            assert np.isfinite(track).all(), f"{prefix}_{name}: NaN"
        for prefix in ("PATHA", "PATHB"):
            path = np.load(paths.COILCTW_DIR / f"{prefix}_{name}.npy")
            assert path.ndim == 2 and path.shape[1] == 2
            assert path[:, 1].max() <= 999


@requires_alignments
def test_condition_b_alignment_determinism():
    """Recomputing CCB of 2010 reproduces the saved file exactly."""
    assert run_alignments.documented_convention() == "mirror+rot0"
    x2 = ctw_coils.condition_b_model_index("2010")
    assert x2 == 15
    mc = frame_calibration.apply_convention(
        np.load(paths.MODEL_COILS_DIR / f"MC_P0{x2}.npy"))
    kc = np.load(paths.KASPER_COILS_DIR / "KC_2010.npy")
    recomputed = ctw_coils.align_model_to_kasper(mc, kc)
    saved = run_alignments.load_alignment("2010", "B")
    np.testing.assert_array_equal(recomputed, saved)


@requires_alignments
def test_correlation_matrices_in_range():
    """The (63, 14) A/B correlation tables are complete and in [-1, 1]."""
    corr_a, corr_b = coil_stats.correlation_matrices()
    assert corr_a.shape == corr_b.shape == (63, 14)
    assert np.isfinite(corr_a).all() and np.isfinite(corr_b).all()
    assert np.all(np.abs(corr_a) <= 1.0)
    assert np.all(np.abs(corr_b) <= 1.0)


# --------------------------------------------------------------------- #
# No linear projection between spaces                                     #
# --------------------------------------------------------------------- #

@requires_generated
def test_no_linear_projection():
    """Every pipeline interface stays 14 channels wide (never 14 -> 6)."""
    assert np.load(paths.MODEL_COILS_DIR / "MC_P010.npy").shape[1] == 14
    assert np.load(paths.KASPER_COILS_DIR / "KC_2010.npy").shape[1] == 14
    mc = frame_calibration.apply_convention(
        np.load(paths.MODEL_COILS_DIR / "MC_P010.npy"))
    kc = np.load(paths.KASPER_COILS_DIR / "KC_2010.npy")
    aligned = ctw_coils.align_model_to_kasper(mc, kc)
    assert aligned.shape[1] == 14
    if paths.COILCTW_DIR.exists():
        for name in ("CCA_2010", "CCB_2010"):
            path = paths.COILCTW_DIR / f"{name}.npy"
            if path.exists():
                assert np.load(path).shape[1] == 14
    # the pipeline modules never reference the article's projection
    # chain (batch_parameters / reduce_to_6vars)
    for module_path in (paths.WORK_ROOT / "experiment").glob("*.py"):
        source = module_path.read_text(encoding="utf-8")
        assert "batch_parameters" not in source, \
            f"{module_path.name} references the projection chain"
        assert "reduce_to_6vars" not in source, \
            f"{module_path.name} references the projection chain"


# --------------------------------------------------------------------- #
# Statistics outputs and comparison                                       #
# --------------------------------------------------------------------- #

@requires_stats
def test_coil_stats_consistency():
    """coil_stats.json matches the tables recomputed from the files."""
    with open(paths.COIL_STATS_JSON, encoding="utf-8") as handle:
        payload = json.load(handle)
    assert payload["channels"] == ctw_coils.CHANNEL_NAMES
    corr_a, corr_b = coil_stats.correlation_matrices()
    interleaved = coil_stats.interleave_ab(corr_a, corr_b)
    np.testing.assert_allclose(payload["means"],
                               np.mean(interleaved, axis=0), rtol=1e-9)
    np.testing.assert_allclose(payload["stds"],
                               np.std(interleaved, axis=0), rtol=1e-9)

    from scipy import stats as sp_stats
    p_raw = []
    for k, entry in enumerate(payload["ttests"]):
        assert entry["name"] == ctw_coils.CHANNEL_NAMES[k]
        t_stat, p = sp_stats.ttest_rel(corr_a[:, k], corr_b[:, k])
        assert abs(entry["mean_a"] - corr_a[:, k].mean()) < 1e-9
        assert abs(entry["t_stat"] - t_stat) < 1e-9
        p_raw.append(p)
    from statsmodels.stats.multitest import multipletests
    reject, p_holm, _, _ = multipletests(p_raw, alpha=0.05, method="holm")
    for entry, p_corr, is_sig in zip(payload["ttests"], p_holm, reject):
        assert abs(entry["p_holm"] - p_corr) <= 1e-12 * max(1.0, p_corr)
        assert entry["significant"] == bool(is_sig)


@requires_stats
def test_coil_summary_csv():
    """The per-coil CSV has the 7 coils with consistent A/B means."""
    lines = paths.COIL_SUMMARY_CSV.read_text(
        encoding="utf-8").strip().splitlines()
    assert lines[0].startswith("coil,kasper_coil")
    assert len(lines) == 8  # header + 7 coils
    with open(paths.COIL_STATS_JSON, encoding="utf-8") as handle:
        coils = json.load(handle)["coils"]
    assert [row["coil"] for row in coils] == model_coils.COIL_ORDER
    for row in coils:
        expected = (row[f"mean_a_x_{row['coil']}"]
                    + row[f"mean_a_y_{row['coil']}"]) / 2.0
        assert abs(row["mean_a"] - expected) < 1e-9


@requires_stats
def test_figures_exist_and_not_empty():
    """The three figures exist as non-trivial PNG files."""
    for name in ("coil_violins.png", "coil_ctw_paths_A.png",
                 "coil_ctw_paths_B.png"):
        path = paths.FIGURES_DIR / name
        assert path.exists(), f"missing {path}"
        assert path.stat().st_size > 10_000, f"{name}: suspiciously small"
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", \
            f"{name}: not a PNG"


@requires_stats
def test_report_mentions_method_essentials():
    """REPORT.md states the methodological commitments."""
    text = paths.REPORT_MD.read_text(encoding="utf-8").lower()
    for needle in ("projection", "z-score", "mirror+rot0",
                   "re-synthesiz", "holm"):
        assert needle in text, f"REPORT.md does not mention {needle!r}"


@requires_stats
@pytest.mark.skipif(not (paths.RESULTS_DIR / "COMPARISON.md").exists(),
                    reason="comparison not built yet — run "
                    "`py run_all.py --stage compare`")
def test_comparison_outputs():
    """COMPARISON.md and the summary figure exist and are coherent with
    the two stats sources."""
    from experiment import comparison

    article = comparison.load_article_stats()
    with open(paths.COIL_STATS_JSON, encoding="utf-8") as handle:
        coil_payload = json.load(handle)
    art_a, art_b, art_diff = comparison.grand_means(article)
    coil_a, coil_b, coil_diff = comparison.grand_means(coil_payload)
    # the headline comparison numbers
    assert abs(art_diff - 0.131) < 0.01
    assert abs(coil_diff - 0.128) < 0.01
    text = paths.COMPARISON_MD.read_text(encoding="utf-8")
    assert "no projection" in text or "no_linear_projection" in text \
        or "without a linear" in text.lower()
    figure = paths.FIGURES_DIR / "comparison_summary.png"
    assert figure.exists() and figure.stat().st_size > 10_000
