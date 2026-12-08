# Architecture

This document describes the architecture of EMA-patch-to-Maeda: what
the repository owns, what it borrows at run time, and how the pieces
connect. English only throughout (the repository contains no French
prose; proper names and verbatim bibliographic titles excepted).

## 1. Design principles

1. **Purely additive patch.** The payload copied into a
   timit-to-maeda checkout contains only NEW files. No upstream file
   (`vlam.py`, `README.md`, …) is ever modified, so the patch cannot
   break the host model and uninstalls by file deletion. A
   regression test (`tests/test_patch_payload.py::`
   `test_payload_patch_is_additive_only`) enforces this.
2. **No copying of the source repositories.** The two external
   dependencies are cited, detected at run time and imported — never
   vendored:
   - **timit-to-maeda** (the Maeda/VLAM model): provides `vlam.py`
     (102 KB of articulatory geometry) — the one heavy piece the
     patch deliberately does NOT duplicate;
   - **EMA-to-Maeda** (the article repository): provides the corpus
     (`data/mat/*.mat`, ≈ 190 MB), the model parameter tracks
     (`data/maeda/P0*.npy`) and the CTW/statistics code
     (`src/ctw.py`, `src/correlations.py`, `src/stats_tests.py`),
     loaded by file path (`experiment/article_imports.py`) so the
     article's own chain is exercised, not a copy of it.
3. **Contract-driven evidence.** The frame convention (`mirror+rot0`)
   is never re-derived at run time: the bundled
   `experiment/frame_convention_seed.json` freezes the calibration
   (8-convention corpus sweep, Procrustes cross-check, phrase-2010
   reproduction) and the pipeline verifies the convention name against
   it before aligning.
4. **Auto-detection over hard-coded paths.** External roots resolve
   lazily (PEP 562 `module.__getattr__`) from (i) explicit CLI
   overrides, (ii) environment variables, (iii) validated sibling
   directories (content markers, not directory names). The repository
   therefore contains no machine-specific paths and is publishable as
   is.

## 2. Component map

```
EMA-patch-to-Maeda/
│
├── install.py ───────────────► timit-to-maeda checkout
│   additive copy of files/      (vlam.py + synthSYL/, detected)
│
├── files/  (the patch payload, owned by this repository)
│   ├── ema_kasper/              the patch package, v2.0.0-kasper
│   │   ├── ema.py               coil extraction: contour mode
│   │   │                        (vlam.compute_vlam_geometry, 58-pt
│   │   │                        sagittal contour, arc interpolation)
│   │   │                        + approx fallback; TONGUE_ARC_CM
│   │   │                        = {T2: 1.7, T3: 3.6, T4: 4.9} cm
│   │   ├── ema_writer.py        CSV / JSON / NPY / Posit writers
│   │   ├── ema_report.py        self-contained HTML report (EN)
│   │   ├── ema_overlay.py       video overlay rendering
│   │   └── cli.py               subcommand dispatch
│   ├── maeda-ema-kasper.py      CLI entry point
│   ├── tests/test_ema_kasper.py patch test suite (47 tests)
│   └── docs/EMA-KASPER.md       patch documentation (EN)
│
├── experiment/  (patch-condition experiment, owns this repo)
│   ├── paths.py                 static locations + lazy external-root
│   │                            detection (PEP 562) + corpus helpers
│   ├── article_imports.py       loads article src/*.py BY PATH
│   ├── model_coils.py           P0<X>.npy params → (T, 14) virtual coils
│   ├── kasper_coils.py          VV_*.mat → (1000, 14) tracks
│   │                            (decimate 5:1, 8 Hz zero-phase LP)
│   ├── frame_calibration.py     mirror+rot0 convention (2×2 matrix)
│   ├── ctw_coils.py             per-channel z-score → CTW on 14
│   │                            channels → 8 Hz smoothing → Pearson r
│   ├── run_alignments.py        63 × {A, B} alignments → data/coilctw/
│   ├── coil_stats.py            correlations, Holm t-tests, per-coil
│   │                            CSV, quasi-constant diagnosis
│   ├── coil_figures.py          violins + warping paths (Agg, 300 dpi)
│   ├── coil_report.py           results/REPORT.md generator
│   ├── comparison.py            article stats vs patch stats →
│   │                            results/COMPARISON.md + summary figure
│   ├── frame_convention_seed.json   bundled calibration evidence
│   └── reference_stats.json     bundled article figure-2a statistics
│
├── run_all.py                   stages: patch → data → alignments →
│                                stats → figures → report → compare
├── tests/                       THIS repository's suite (31 tests)
└── docs/                        example outputs, didactic report
```

## 3. Data flow (experiment)

```
article repo: data/maeda/P0<X>.npy   (model params, reused, no re-synthesis)
      │  patched checkout: vlam + ema_kasper (contour mode)
      ▼
experiment/model_coils.py  ──►  data/model_coils/MC_P0<X>.npy  (1056, 14)
                                                      │ frame calibration
                                                      ▼ (mirror x: mirror+rot0)
article repo: data/mat/VV_<Y0X>.mat
      │  decimate 500→100 Hz, 8 Hz LP
      ▼
experiment/kasper_coils.py ──►  data/kasper_coils/KC_<Y0X>.npy (1000, 14)
                                                      │
        condition A: own model P0<X>  ────────────────┤
        condition B: random P0<X2>, seed 126 ─────────┤ CTW (14 ch)
                                                      ▼
                       data/coilctw/CC{A,B}_<Y0X>.npy (1000, 14) + paths
                                                      │ Pearson r per channel
                                                      ▼
        results/coil_stats.json ──► results/REPORT.md
        bundled reference_stats.json ──► results/COMPARISON.md
                       └────────────────► results/figures/*
```

Key invariant: **no linear projection anywhere.** The two spaces are
never mapped onto each other; the only per-channel treatment is a
z-score within each signal, and the only inter-frame transform is the
one global rigid convention. `tests/test_coil_pipeline.py::`
`test_no_linear_projection` greps `experiment/*.py` for the article's
projection-chain identifiers so the property cannot silently regress.

## 4. Detection and configuration surface

| Dependency | What it must contain | Override |
|---|---|---|
| timit-to-maeda (patched) | `vlam.py`, `synthSYL/`, `ema_kasper/` | `--maeda-github`, `EMA_PATCH_MAEDA_GITHUB`, sibling `maeda-github` / `timit-to-maeda` |
| EMA-to-Maeda (article) | `src/ctw.py`, `data/mat/` | `--article-root`, `EMA_PATCH_ARTICLE_ROOT`, sibling `ema-to-maeda-github` / `EMA-to-Maeda` |

`py run_all.py --stage patch` journals the detection status
(`experiment.paths.status()`) before doing anything.

## 5. What is generated vs committed

| | Committed | Generated (gitignored) |
|---|---|---|
| Patch payload | `files/` | — |
| Experiment code + bundled evidence | `experiment/*.py`, seeds | — |
| Coil tracks, alignments | — | `data/model_coils/`, `data/kasper_coils/`, `data/coilctw/` |
| Statistics, figures, reports | — | `results/` |
| Reference example outputs | `docs/` (REPORT example, didactic report) | — |
