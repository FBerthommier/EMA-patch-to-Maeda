# SPDX-FileCopyrightText: 2026 Frédéric Berthommier
# SPDX-License-Identifier: MIT
# -*- coding: utf-8 -*-
"""
test_ema_kasper.py
=================
Tests for the Maeda -> EMA simulation patch (aligned with the
31-test suite of the covtl-pipeline VTL→EMA patch).

Six groups of tests:

  1. **Pure-Python tests** of the affine fallback (mode='approx')
     and of the .npz reader: synthetic parameter arrays, no vlam
     import required.
  2. **Contour landmark identification**: feed synthetic
     ``get_outlines_maeda``-style dicts to the heuristic identifier
     and check that the right coil is picked.
  3. **Contour-mode integration** (skipped when ``vlam`` is not
     importable): real geometry, stability, anatomy.
  4. **Writer tests**: round-trip EMA results through CSV / JSON /
     Posit / NPY and check the formats are readable back.
  5. **Anatomical sanity checks** on synthetic data.
  6. **CLI integration** (``maeda-ema-kasper.py`` subcommands).

Run::

    pytest tests/test_ema_kasper.py -v
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ema_kasper as em  # noqa: E402
from ema_kasper import (  # noqa: E402
    EmaExtractor, EmaResult,
    extract_ema_from_array, read_maeda_npz,
    EMA_COILS_DEFAULT, EMA_COIL_CATALOG,
    MAEDA_PARAM_NAMES, N_MAEDA_PARAMS, TRACT_SR_MAEDA,
)
from ema_kasper.ema import (  # noqa: E402
    _identify_landmarks_from_outlines,   # private but tested
    _approx_coil_pos,                    # private but tested
)
from ema_kasper.ema_writer import (  # noqa: E402
    write_csv, write_json, write_posit, write_npy, write_ema,
)

VLAM_AVAILABLE = em.is_vlam_available()
needs_vlam = pytest.mark.skipif(
    not VLAM_AVAILABLE, reason='vlam module not importable')


# --------------------------------------------------------------------------- #
# Fixtures                                                                    #
# --------------------------------------------------------------------------- #

def _rest_param_vector() -> np.ndarray:
    """A 7-vector at the Maeda rest position (T=+0.5, LH=+0.5)."""
    return np.array([0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0])


def _synthetic_pval(n_frames: int = 100, sr: float = 100.0) -> np.ndarray:
    """A (n_frames, 7) parameter matrix varying jaw, tip and lips.

    Simulates a slow jaw + tongue-tip + lip gesture over 1 s.
    """
    t = np.arange(n_frames) / sr
    s = np.tile(_rest_param_vector(), (n_frames, 1))
    s[:, MAEDA_PARAM_NAMES.index('J')] = -0.8 * np.sin(2 * np.pi * t)
    s[:, MAEDA_PARAM_NAMES.index('T')] = 0.5 + 0.8 * np.sin(2 * np.pi * t)
    s[:, MAEDA_PARAM_NAMES.index('LH')] = 0.5 + 1.0 * np.sin(2 * np.pi * t)
    s[:, MAEDA_PARAM_NAMES.index('LP')] = 0.8 * np.sin(2 * np.pi * t)
    return s


@pytest.fixture
def result_100hz():
    pval = _synthetic_pval(n_frames=100)
    return extract_ema_from_array(pval, sr=100.0, mode='approx')


# --------------------------------------------------------------------------- #
# 1. Affine-fallback extractor + npz reader (no vlam)                         #
# --------------------------------------------------------------------------- #

def test_default_coil_set():
    assert EMA_COILS_DEFAULT == ('T1', 'T2', 'T3', 'T4', 'UL', 'LL', 'JAW')


def test_tongue_arc_distances():
    # Kasper et al. corpus-calibrated spacings
    from ema_kasper.ema import TONGUE_ARC_CM
    assert TONGUE_ARC_CM == {'T2': 1.7, 'T3': 3.6, 'T4': 4.9}


def test_catalog_lists_all_coils():
    for c in EMA_COILS_DEFAULT:
        assert c in EMA_COIL_CATALOG
    # optional coil kept in the catalogue for research use
    assert 'HY' in EMA_COIL_CATALOG
    # VEL intentionally absent: the Maeda model has no velar parameter
    assert 'VEL' not in EMA_COIL_CATALOG


def test_unknown_coil_rejected():
    with pytest.raises(ValueError, match='unknown coil'):
        EmaExtractor(coils=['T1', 'T2', 'NOPE'])
    with pytest.raises(ValueError, match='unknown coil'):
        EmaExtractor(coils=['unknown'])
    with pytest.raises(ValueError, match='must contain at least one'):
        EmaExtractor(coils=[])


def test_unknown_mode_rejected():
    with pytest.raises(ValueError, match='mode'):
        EmaExtractor(mode='vtl')   # the VTL name must not leak here
    with pytest.raises(ValueError, match='mode'):
        EmaExtractor(mode='custom')


def test_approx_extraction_shape():
    pval = _synthetic_pval(n_frames=100)
    result = extract_ema_from_array(pval, sr=100.0, mode='approx')
    assert isinstance(result, EmaResult)
    assert result.n_frames == 100
    assert result.n_coils == 7
    assert result.data.shape == (100, 7, 2)
    assert result.sample_rate == 100.0
    assert result.mode == 'approx'   # forced fallback explicitly


def test_contour_mode_falls_back_to_approx_without_vlam(monkeypatch):
    """Without an importable vlam, mode='contour' degrades to 'approx'."""
    import ema_kasper.ema as ema_mod
    monkeypatch.setattr(ema_mod, 'is_vlam_available', lambda: False)
    pval = _synthetic_pval(n_frames=20)
    ext = EmaExtractor(mode='contour')
    ext._vlam_available = False
    result = ext.extract_from_array(pval, sr=100.0)
    assert result.mode == 'approx'
    assert result.data.shape == (20, 7, 2)


def test_subset_of_coils():
    pval = _synthetic_pval(n_frames=10)
    result = extract_ema_from_array(pval, mode='approx',
                                    coils=['T1', 'JAW'])
    assert result.n_coils == 2
    assert result.coils == ['T1', 'JAW']
    assert result.data.shape == (10, 2, 2)


def test_optional_coils_work():
    pval = _synthetic_pval(n_frames=10)
    result = extract_ema_from_array(pval, mode='approx',
                                    coils=['HY'])
    assert result.coils == ['HY']
    assert result.data.shape == (10, 1, 2)


def test_decimation_to_50hz():
    pval = _synthetic_pval(n_frames=100, sr=100.0)
    result = extract_ema_from_array(pval, sr=100.0, mode='approx',
                                    sample_rate=50.0)
    assert result.sample_rate == 50.0
    assert result.n_frames == 50   # 100 / 2
    # same 1 s span, sampled at half the rate
    assert result.duration_s == pytest.approx(1.0, abs=1e-6)


def test_empty_input_returns_empty_result():
    pval = np.zeros((0, N_MAEDA_PARAMS), dtype=np.float64)
    result = extract_ema_from_array(pval, mode='approx')
    assert result.n_frames == 0
    assert result.data.shape == (0, 7, 2)


def test_wrong_input_shape_rejected():
    bad = np.zeros((10, 5), dtype=np.float64)   # too few columns
    with pytest.raises(ValueError, match='Maeda params'):
        extract_ema_from_array(bad, mode='approx')


def test_approx_rest_state_matches_rest_pos():
    """At the rest parameters, the affine coils sit at their rest pos."""
    import ema_kasper.ema as ema_mod
    s = _rest_param_vector()
    for coil in EMA_COILS_DEFAULT:
        x, y = _approx_coil_pos(coil, s)
        rest = ema_mod._REST_POS_MAEDA[coil]
        assert abs(x - rest[0]) < 1e-6, f'{coil}: x mismatch'
        assert abs(y - rest[1]) < 1e-6, f'{coil}: y mismatch'


def test_approx_jaw_sensitivity():
    """J drives the (lower-incisor) JAW coil vertically.

    Sign convention measured on the VLAM 3.2.0 geometry: a positive
    J RAISES the jaw (closing) — /a/ is synthesised with J < 0.
    The lower-incisor contour point also follows the lip opening LH
    (the model couples the jaw into the lip matrix).
    """
    s = _rest_param_vector().copy()
    s[MAEDA_PARAM_NAMES.index('J')] = 1.0
    x0, y0 = _approx_coil_pos('JAW', _rest_param_vector())
    x1, y1 = _approx_coil_pos('JAW', s)
    assert abs(x1 - x0) < 0.05        # under-incisor line: no x drift
    assert y1 > y0                    # +J raises the jaw
    s2 = _rest_param_vector().copy()
    s2[MAEDA_PARAM_NAMES.index('LH')] = 1.5
    x2, y2 = _approx_coil_pos('JAW', s2)
    assert abs(x2 - x0) < 0.05
    assert y2 < y0                    # lip opening lowers the incisor


def test_approx_lip_aperture_drives_LL_down():
    """Increasing LH (lip opening) lowers the lower-lip coil."""
    s = _rest_param_vector().copy()
    s[MAEDA_PARAM_NAMES.index('LH')] = 1.5
    ll0 = _approx_coil_pos('LL', _rest_param_vector())[1]
    ll1 = _approx_coil_pos('LL', s)[1]
    assert ll1 < ll0                  # lower lip moves down


def test_approx_lip_protrusion_moves_lips_forward():
    """Increasing LP (protrusion) moves both lip coils anteriorly."""
    s = _rest_param_vector().copy()
    s[MAEDA_PARAM_NAMES.index('LP')] = 1.0
    ul0 = _approx_coil_pos('UL', _rest_param_vector())[0]
    ul1 = _approx_coil_pos('UL', s)[0]
    ll0 = _approx_coil_pos('LL', _rest_param_vector())[0]
    ll1 = _approx_coil_pos('LL', s)[0]
    assert ul1 > ul0                  # anterior shift
    assert ll1 > ll0


def test_approx_tongue_tip_moves_with_T():
    s = _rest_param_vector().copy()
    s[MAEDA_PARAM_NAMES.index('T')] = 2.0   # tip raised/advanced
    x0, y0 = _approx_coil_pos('T1', _rest_param_vector())
    x1, y1 = _approx_coil_pos('T1', s)
    assert x1 > x0                    # anterior shift
    assert y1 > y0                    # superior shift


def test_read_maeda_npz(tmp_path):
    """The reader deduces the 100 Hz tract rate from the envelope."""
    pval = _synthetic_pval(n_frames=25)
    env = np.zeros(25 * 200)          # 200 samples/frame @ 20 kHz
    p = tmp_path / 'params_0001.npz'
    np.savez(p, Pval=pval, envelope=env)
    out, sr = read_maeda_npz(p)
    assert out.shape == (25, 7)
    assert out.dtype == np.float64
    assert sr == pytest.approx(100.0)


def test_read_maeda_npz_without_envelope(tmp_path):
    pval = _synthetic_pval(n_frames=10)
    p = tmp_path / 'params_0002.npz'
    np.savez(p, Pval=pval)
    out, sr = read_maeda_npz(p)
    assert out.shape == (10, 7)
    assert sr == TRACT_SR_MAEDA       # nominal default


def test_read_maeda_npz_rejects_bad_shape(tmp_path):
    p = tmp_path / 'params_0003.npz'
    np.savez(p, Pval=np.zeros((5, 3)), envelope=np.zeros(5))
    with pytest.raises(ValueError, match='Pval'):
        read_maeda_npz(p)


# --------------------------------------------------------------------------- #
# 2. Contour landmark identification (synthetic outlines, no vlam)            #
# --------------------------------------------------------------------------- #

def _fake_outlines():
    """A synthetic get_outlines_maeda-style dict (cm frame).

    - tongue: 25 points from a posterior root (x=-5) to an anterior
      tip (x=-0.4), y = 1 - 0.3*(x + 5) roughly (tip raised);
    - upper: [(-0.2, -0.2), (0.8, -0.2)]  (under-incisor, anterior);
    - lower: [( 0.2, -1.2), (0.8, -1.2)]  (under-incisor pt [0] =
      the lower-incisor landmark, anterior lip point [1]);
    - inci: (0, 0); jaw_ref: (0.2, -1.2) == lower[0] (same
      convention as the real geometry: jaw_ref == sagittal[1]).
    """
    # arc ~9.1 cm: long enough for T4 (4.9 cm from the tip)
    x = np.linspace(-9.0, -0.4, 25)
    y = 1.0 - 0.35 * (x + 5.0)          # anterior = higher (tip up)
    return {
        'sagittal': np.column_stack([np.linspace(-8, 1, 58),
                                     np.linspace(-8, 0.5, 58)]),
        'tongue': np.column_stack([x, y]),
        'upper': np.array([[-0.2, -0.2], [0.8, -0.2]]),
        'lower': np.array([[0.2, -1.2], [0.8, -1.2]]),
        'inci': np.array([0.0, 0.0]),
        'jaw_ref': np.array([0.2, -1.2]),
    }


def test_landmarks_pick_anterior_tongue_tip():
    lm = _identify_landmarks_from_outlines(_fake_outlines())
    assert 'T1' in lm
    x_t1, _ = lm['T1']
    # T1 is the anterior-most point of the tongue outline
    assert abs(x_t1 - (-0.4)) < 0.1


def test_landmarks_pick_t2_t3_along_arc():
    lm = _identify_landmarks_from_outlines(_fake_outlines())
    assert 'T2' in lm
    assert 'T3' in lm
    # Along the arc from T1 backwards: x decreasing (posterior)
    x1, y1 = lm['T1']
    x2, y2 = lm['T2']
    x3, y3 = lm['T3']
    x4, y4 = lm['T4']
    assert x1 > x2 > x3 > x4
    # The fake contour is a straight line (slope -0.35), so chord
    # distance == arc distance: T2/T3/T4 must sit at EXACTLY the
    # Kasper-corpus distances 1.7 / 3.6 / 4.9 cm from T1.
    d2 = float(np.hypot(x2 - x1, y2 - y1))
    d3 = float(np.hypot(x3 - x1, y3 - y1))
    d4 = float(np.hypot(x4 - x1, y4 - y1))
    assert d2 == pytest.approx(1.7, abs=1e-6)
    assert d3 == pytest.approx(3.6, abs=1e-6)
    assert d4 == pytest.approx(4.9, abs=1e-6)


def test_landmarks_interpolate_along_arc():
    """T2/T3 use continuous arc interpolation (covtl v1.3 stabilisation):
    on the fake contour y is an exact linear function of x, so an
    interpolated point must satisfy it too — a vertex-snapped point
    at 1.5 cm of arc would generally not."""
    outlines = _fake_outlines()
    lm = _identify_landmarks_from_outlines(outlines)
    x2, y2 = lm['T2']
    y_expected = 1.0 - 0.35 * (x2 + 5.0)
    assert abs(y2 - y_expected) < 1e-9   # strictly on the segment
    x3, y3 = lm['T3']
    y_expected3 = 1.0 - 0.35 * (x3 + 5.0)
    assert abs(y3 - y_expected3) < 1e-9


def test_landmarks_pick_anterior_lips():
    lm = _identify_landmarks_from_outlines(_fake_outlines())
    assert 'UL' in lm
    assert 'LL' in lm
    # UL/LL sit on the anterior lip surface point (x = 0.8)
    assert abs(lm['UL'][0] - 0.8) < 1e-9
    assert abs(lm['LL'][0] - 0.8) < 1e-9
    assert lm['UL'][1] > lm['LL'][1]     # upper above lower


def test_landmarks_pick_jaw_on_lower_incisor():
    outlines = _fake_outlines()
    lm = _identify_landmarks_from_outlines(outlines)
    assert 'JAW' in lm
    # JAW is anchored on the lower incisor: the under-incisor point
    # of the lower outline (== jaw_ref == lower[0] in the real
    # geometry, sagittal[1] of the 58-pt contour).
    x_jaw, y_jaw = lm['JAW']
    assert x_jaw == pytest.approx(0.2)
    assert y_jaw == pytest.approx(-1.2)
    assert lm['JAW'] == tuple(outlines['lower'][0])
    # and distinct from the lower-lip coil (anterior lip point)
    assert lm['JAW'] != lm['LL']


def test_landmarks_no_velum_from_outlines():
    """VEL has no Maeda counterpart — the identifier must not invent it."""
    lm = _identify_landmarks_from_outlines(_fake_outlines())
    assert 'VEL' not in lm


def test_landmarks_empty_outlines():
    lm = _identify_landmarks_from_outlines({})
    assert lm == {}


# --------------------------------------------------------------------------- #
# 3. Contour-mode integration (requires vlam)                                 #
# --------------------------------------------------------------------------- #

@needs_vlam
def test_get_outlines_maeda_shapes():
    outlines = em.get_outlines_maeda(_rest_param_vector())
    assert outlines['sagittal'].shape == (58, 2)   # _build_sagittal_contour
    assert outlines['tongue'].shape == (25, 2)
    assert outlines['upper'].shape == (2, 2)
    assert outlines['lower'].shape == (2, 2)
    # cm frame: incisor at the origin
    assert np.allclose(outlines['inci'], [0.0, 0.0], atol=1e-9)
    # tongue ordered posterior -> anterior: max x at the end
    assert np.argmax(outlines['tongue'][:, 0]) == 24


@needs_vlam
def test_contour_extraction_shape():
    pval = _synthetic_pval(n_frames=30)
    result = extract_ema_from_array(pval, sr=100.0, mode='contour')
    assert result.mode == 'contour'
    assert result.n_frames == 30
    assert result.data.shape == (30, 7, 2)
    assert np.all(np.isfinite(result.data))


@needs_vlam
def test_contour_landmarks_within_tract_bounds():
    pval = _synthetic_pval(n_frames=50)
    result = extract_ema_from_array(pval, mode='contour')
    x = result.data[:, :, 0]
    y = result.data[:, :, 1]
    # plausible sagittal window around the incisor origin
    assert np.all(x > -10.0) and np.all(x < 2.0)
    assert np.all(y > -10.0) and np.all(y < 3.0)


@needs_vlam
def test_contour_no_frame_jumps():
    """A slow ramp gesture must not produce landmark jumps (the covtl
    v1.3 vertex-snapping fix): max inter-frame step stays small."""
    n = 60
    pval = np.tile(_rest_param_vector(), (n, 1))
    pval[:, MAEDA_PARAM_NAMES.index('J')] = np.linspace(-1.0, 0.5, n)
    pval[:, MAEDA_PARAM_NAMES.index('T')] = np.linspace(0.5, 2.0, n)
    result = extract_ema_from_array(pval, mode='contour')
    steps = np.linalg.norm(np.diff(result.data, axis=0), axis=2)
    # a slow 1.6-unit ramp over 0.6 s moves coils <= ~0.05 cm / frame
    assert steps.max() < 0.2, \
        f'landmark jump detected: {steps.max():.3f} cm in 10 ms'


@needs_vlam
def test_contour_tip_follows_T():
    """Raising the tongue-tip parameter raises the T1 coil."""
    p_lo = _rest_param_vector()
    p_hi = _rest_param_vector().copy()
    p_hi[MAEDA_PARAM_NAMES.index('T')] = 2.0
    lm_lo = _identify_landmarks_from_outlines(
        em.get_outlines_maeda(p_lo))
    lm_hi = _identify_landmarks_from_outlines(
        em.get_outlines_maeda(p_hi))
    assert lm_hi['T1'][1] > lm_lo['T1'][1]     # superior shift
    assert lm_hi['T1'][0] > lm_lo['T1'][0]     # anterior shift


@needs_vlam
def test_contour_lh_moves_LL_not_UL():
    """Lip opening lowers the lower lip; the upper lip is unchanged
    (the model's LH acts on the lower lip only)."""
    p_lo = _rest_param_vector()
    p_hi = _rest_param_vector().copy()
    p_hi[MAEDA_PARAM_NAMES.index('LH')] = 2.0
    lm_lo = _identify_landmarks_from_outlines(
        em.get_outlines_maeda(p_lo))
    lm_hi = _identify_landmarks_from_outlines(
        em.get_outlines_maeda(p_hi))
    assert lm_hi['LL'][1] < lm_lo['LL'][1]
    assert lm_hi['UL'][1] == pytest.approx(lm_lo['UL'][1])


@needs_vlam
def test_contour_jaw_on_lower_incisor_point():
    """JAW is anchored on the contour's lower-incisor point
    (sagittal[1], directly under the upper incisor): equal to the
    jaw_ref of the outlines, x fixed on the under-incisor line, and
    moving down with the lip opening LH (the model's own geometry)."""
    p0 = _rest_param_vector()
    outlines0 = em.get_outlines_maeda(p0)
    lm0 = _identify_landmarks_from_outlines(outlines0)
    # equals the contour point sagittal[1] == jaw_ref == lower[0]
    assert lm0['JAW'] == tuple(outlines0['jaw_ref'])
    assert lm0['JAW'] == tuple(outlines0['lower'][0])
    assert lm0['JAW'][0] == pytest.approx(0.187, abs=1e-3)
    p1 = _rest_param_vector().copy()
    p1[MAEDA_PARAM_NAMES.index('LH')] = 2.5
    outlines1 = em.get_outlines_maeda(p1)
    lm1 = _identify_landmarks_from_outlines(outlines1)
    # x unchanged (under-incisor line), y follows LH down (~ -0.52/unit)
    assert lm1['JAW'][0] == pytest.approx(lm0['JAW'][0], abs=1e-12)
    assert lm1['JAW'][1] < lm0['JAW'][1] - 0.8
    # measured exact linearity: y = -1.184 + 0.082*J - 0.523*(LH-0.5)
    expected_y = -1.184 - 0.523 * (2.5 - 0.5)
    assert lm1['JAW'][1] == pytest.approx(expected_y, abs=0.02)


# --------------------------------------------------------------------------- #
# 4. Writers                                                                  #
# --------------------------------------------------------------------------- #

def test_csv_writer_round_trip(tmp_path, result_100hz):
    out = write_csv(result_100hz, tmp_path / 'out.csv')
    assert out.exists()
    lines = out.read_text(encoding='utf-8').splitlines()
    # header + 100 frames
    assert len(lines) == 101
    header = lines[0].split(',')
    assert header[0] == 't_ms'
    # 7 coils * 2 = 14 columns + 1 time = 15
    assert len(header) == 1 + 7 * 2
    # First frame time is 0 ms
    assert float(lines[1].split(',')[0]) == 0.0
    # Last frame time = (100-1)/100 * 1000 = 990 ms
    assert float(lines[-1].split(',')[0]) == pytest.approx(990.0, abs=0.1)


def test_json_writer_round_trip(tmp_path, result_100hz):
    out = write_json(result_100hz, tmp_path / 'out.json')
    assert out.exists()
    payload = json.loads(out.read_text(encoding='utf-8'))
    assert payload['format'] == 'timit-to-maeda.ema-kasper.v1'
    assert payload['n_frames'] == 100
    assert payload['n_coils'] == 7
    assert payload['sample_rate_hz'] == 100.0
    assert payload['coils'] == list(EMA_COILS_DEFAULT)
    assert payload['mode'] == 'approx'
    assert len(payload['data']) == 100
    assert len(payload['data'][0]) == 7
    assert len(payload['data'][0][0]) == 2


def test_posit_writer_round_trip(tmp_path, result_100hz):
    out = write_posit(result_100hz, tmp_path / 'out.pos')
    assert out.exists()
    lines = out.read_text(encoding='utf-8').splitlines()
    # 1 header + 100 frames
    assert len(lines) == 101
    # Header: # n_coils sample_rate coils...
    parts = lines[0].split()
    assert parts[0] == '#'
    assert int(parts[1]) == 7
    assert float(parts[2]) == 100.0
    assert parts[3:] == list(EMA_COILS_DEFAULT)
    # Each frame has 7 coils * 2 coords = 14 values
    assert len(lines[1].split()) == 7 * 2


def test_npy_writer_round_trip(tmp_path, result_100hz):
    out = write_npy(result_100hz, tmp_path / 'out.npy')
    assert out.exists()
    arr = np.load(out)
    assert arr.shape == (100, 7, 2)
    np.testing.assert_allclose(arr, result_100hz.data)


def test_write_ema_dispatch_by_extension(tmp_path, result_100hz):
    for ext, fn in [('.csv', write_csv), ('.json', write_json),
                    ('.pos', write_posit), ('.npy', write_npy)]:
        out = write_ema(result_100hz, tmp_path / f'out{ext}')
        assert out.exists()
        assert out.suffix == ext


def test_write_ema_unknown_extension(tmp_path, result_100hz):
    with pytest.raises(ValueError, match='unsupported EMA file extension'):
        write_ema(result_100hz, tmp_path / 'out.txt')


# --------------------------------------------------------------------------- #
# 5. Anatomical sanity checks on synthetic data                               #
# --------------------------------------------------------------------------- #

def test_anatomical_bounds_approx_mode(result_100hz):
    """Approx-mode coils stay within plausible anatomical bounds."""
    x = result_100hz.data[:, :, 0]
    y = result_100hz.data[:, :, 1]
    assert np.all(np.isfinite(x)) and np.all(np.isfinite(y))
    assert np.all(x > -7.0) and np.all(x < 2.0), \
        f'x out of bounds: [{x.min()}, {x.max()}]'
    assert np.all(y > -4.0) and np.all(y < 2.0), \
        f'y out of bounds: [{y.min()}, {y.max()}]'


def test_trajectory_varying_in_time(result_100hz):
    """At least one coil moves over time (the synthetic input moves)."""
    var = result_100hz.data.var(axis=0)   # (n_coils, 2)
    assert var.max() > 1e-4


def test_duration_field_consistent(result_100hz):
    assert result_100hz.duration_s == pytest.approx(1.0, abs=1e-3)
    assert result_100hz.n_frames == result_100hz.duration_s * \
        result_100hz.sample_rate


# --------------------------------------------------------------------------- #
# 6. CLI integration                                                          #
# --------------------------------------------------------------------------- #

def _run_cli(*argv, timeout=60):
    return subprocess.run(
        [sys.executable, str(ROOT / 'maeda-ema-kasper.py'), *argv],
        cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)


def test_cli_npz_to_ema_help():
    """The npz-to-ema subcommand is registered and has a help text."""
    r = _run_cli('npz-to-ema', '-h')
    assert r.returncode == 0
    assert 'npz-to-ema' in (r.stdout + r.stderr)
    assert 'contour' in (r.stdout + r.stderr)


def test_cli_npz_to_ema_video_help():
    r = _run_cli('npz-to-ema-video', '-h')
    assert r.returncode == 0
    assert '--fps' in (r.stdout + r.stderr)


def test_cli_npz_to_ema_report_help():
    r = _run_cli('npz-to-ema-report', '-h')
    assert r.returncode == 0
    assert '--text' in (r.stdout + r.stderr)


def test_cli_end_to_end_csv(tmp_path):
    """Full npz -> CSV round trip through the CLI (approx mode so the
    test never depends on vlam)."""
    pval = _synthetic_pval(n_frames=20)
    npz = tmp_path / 'params_0001.npz'
    np.savez(npz, Pval=pval, envelope=np.zeros(20 * 200))
    out = tmp_path / 'x.ema.csv'
    r = _run_cli('npz-to-ema', str(npz), '--mode', 'approx',
                 '-o', str(out))
    assert r.returncode == 0, r.stdout + r.stderr
    assert out.exists()
    lines = out.read_text(encoding='utf-8').splitlines()
    assert len(lines) == 21   # header + 20 frames
    assert 'SUCCESS' in r.stdout


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
