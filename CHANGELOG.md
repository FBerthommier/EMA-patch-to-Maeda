# Changelog

## 1.0.0 — 2026-12-08

Initial public release.

- **Patch payload** `files/ema_kasper/` — the Maeda→EMA coil patch
  (Kasper 7-coil layout, version `2.1.0-kasper`), purely additive on a
  timit-to-maeda checkout: 7 coils (tongue tip T1, blade/dorsum/back
  T2/T3/T4 at 1.7/3.6/4.9 cm arc distance — corpus-calibrated —, upper
  lip, lower lip, jaw), contour mode (58-point sagittal contour through
  `vlam.compute_vlam_geometry`) with an affine `approx` fallback,
  CSV/JSON/NPY/Posit writers, video overlay and self-contained HTML
  report.
- **Installer** `install.py` — one-command, cross-platform, additive
  file copy (pattern of the `maeda-ema-patch` v1 installer); detects
  the timit-to-maeda root by the presence of `vlam.py` + `synthSYL/`.
- **Experiment** `experiment/` — patch-condition reproduction of the
  EMA-to-Maeda condition-A/B validation: direct comparison in the
  14-channel coil space (no linear projection; per-channel z-score;
  frame convention `mirror+rot0`; CTW on 14 channels; Holm t-tests).
  Headline result: the condition-A advantage is preserved without the
  learned inter-space mapping (grand A−B +0.128 vs +0.131 in the
  article's parameter space).
- **Comparison** `experiment/comparison.py` — side-by-side of the
  article's parameter-space results (bundled reference statistics,
  Zenodo DOI 10.5281/zenodo.22961484) and the patch-condition results;
  emits `results/COMPARISON.md` and a summary figure.
- **Showcase** `demo.py` — forward simulation GIF: the Maeda model
  speaks its own phonetic sequence, the patch places the coils.
- **Tests** — patch payload integrity, installer logic (sandboxed),
  coil-pipeline invariants (shapes, determinism, correlation range,
  no-linear-projection assertion).
