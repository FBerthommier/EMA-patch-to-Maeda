# EMA-patch-to-Maeda

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE.md)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.22961484-blue)](https://doi.org/10.5281/zenodo.22961484)

> A self-contained **Maeda → EMA coil patch** (`ema_kasper`, 7-coil
> Kasper layout, contour mode) with a one-command installer, plus the
> **complementary experiment to EMA-to-Maeda**: the article's
> condition-A/B CTW validation redone *directly in coil space*, without
> the corpus-level linear 14→6 projection.
>
> Companion article: *"Assessing a Mathematical Model of Syllable
> Production via CTW Alignment with EMA Data"* — Frédéric Berthommier,
> **arXiv:2609.31508**. Related resources:
> - article repository: https://github.com/FBerthommier/EMA-to-Maeda
> - Maeda model (timit-to-maeda): https://github.com/FBerthommier/timit-to-maeda
> - Zenodo archive of the article: DOI `10.5281/zenodo.22961484`
>
> **Keywords:** EMA (electromagnetic articulography) · Maeda model ·
> virtual coils · coil space · CTW (Canonical Time Warping) ·
> articulatory synthesis · vocal tract · linear projection ·
> timit-to-maeda · VLAM · Interspeech 2026

**The Maeda model speaks, the patch places the coils** (forward
simulation — 10 s, 16 fps; regenerate with `py demo.py --model 12`):

![Forward patch simulation of model P012 — the Maeda model speaks and
the patch places the 7 virtual coils on the
contour](docs/demo/simulation_P012.gif)

## 1. What this repository is

This repository is a **complementary experiment** to the published
EMA-to-Maeda pipeline: where the article compares the model with the
recordings in a projected parameter space, this project compares them
at the sensor level. The interest is twofold:

- the ability to **place EMA patches directly on the Maeda model** —
  the patch defines where the coils of a real EMA setup sit on the
  model's articulatory contour, so anything the model speaks can be
  observed as virtual EMA;
- the ability to **compare these virtual coils with experimental
  reality** — the real EMA recordings of the same corpus — while
  **avoiding the linear projection** entirely: no learned inter-space
  mapping is involved, only a per-channel standardization and a
  documented measurement-frame convention.

Concretely, two things in one repository:

1. **The patch** (`files/`, installed by `install.py` — design borrowed
   from the `maeda-ema-patch` v1 / `vtl-patch-ema` installer family).
   `ema_kasper` is a **purely additive** adapter package: it adds
   virtual EMA coil extraction **directly usable on the Maeda model** —
   7 coils (tongue tip T1, blade/dorsum/back T2/T3/T4 at
   **1.7/3.6/4.9 cm** arc distance *calibrated on the Kasper corpus*,
   upper lip, lower lip, jaw), two extraction modes:
   - `contour`: each Maeda frame goes through
     `vlam.compute_vlam_geometry` (58-point sagittal contour) and the
     coils are located by continuous arc interpolation;
   - `approx`: affine fallback (~5 mm), no `vlam` needed.
   Plus CSV/JSON/NPY/Posit writers and an HTML report with tract
   overlay. No upstream file of timit-to-maeda is ever modified —
   and the whole timit-to-maeda repository is **never copied here**.

2. **The patch-condition experiment** (`experiment/`, pipeline borrowed
   from the EMA-to-Maeda repository design): the article's validation
   redone where the article used its linear mapping. Both sides of the
   comparison are external and imported, never copied: the article
   repository provides the corpus, the model tracks and the CTW /
   statistics code (imported by file path); the patched
   timit-to-maeda checkout provides `vlam` + `ema_kasper`.

### Headline comparison (63 utterances, conditions A/B, Holm t-tests)

| | Article (parameter space) | Patch conditions (coil space) |
|---|---|---|
| Comparison space | 6 Maeda parameters (linear 14→6 mapping fitted on the corpus) | 14 coil channels (no projection, per-channel z-score, frame convention `mirror+rot0`) |
| Grand mean A | 0.676 | 0.483 |
| Grand mean B | 0.545 | 0.355 |
| **Grand A−B** | **+0.131** | **+0.128** |
| A > B | 6/6 parameters | 12/14 channels in mean, 10/14 after Holm, 7/7 coils |

**Reading:** removing the learned inter-space mapping does not shrink
the condition-A advantage — the article's validation does not depend on
its linear projection. The articulator ranking is preserved (lip
protrusion strongest, lip aperture weakest). Two honest exceptions are
documented (`results/REPORT.md`, `docs/report/`): the posterior-tongue
`x_T3` channel reverses under condition B, and `y_UL`/`x_JAW` are
structurally constant on the model side (their correlations are
numerical artifacts, correctly non-significant).

## Showcase: forward patch simulation (GIF)

The animation at the top of this page shows the forward patch
simulation: *the Maeda model speaks its own phonetic sequence
(`P012.npy`, one of the article's seven reference models): the
mid-sagittal VLAM synthesis is rendered frame by frame and the **7
virtual coils of the patch** (tongue tip T1, blade T2, dorsum T3, back
T4, upper/lower lips, jaw) are placed on the contour — the validated
forward direction of the patch. 10 s @ 16 fps, 1.3 MB. Regenerate with
`py demo.py --model 12` (≈ 40 s); a 50 fps MP4 is written as a bonus
when ffmpeg (or `imageio-ffmpeg`) is available. A second example —
model P010, the project's reference model — is
`docs/demo/simulation_P010.gif`.*

## 2. Repository layout

```
EMA-patch-to-Maeda/
├── install.py            one-command additive installer (auto-detects
│                         the timit-to-maeda root via vlam.py + synthSYL/)
├── files/                the patch payload (installed verbatim):
│   ├── ema_kasper/       the patch package (6 modules, v2.1.0-kasper)
│   ├── maeda-ema-kasper.py   CLI entry point
│   ├── tests/test_ema_kasper.py   patch test suite
│   └── docs/EMA-KASPER.md    patch documentation
├── experiment/           patch-condition experiment (coil space):
│   ├── paths.py          static locations + external-root auto-detection
│   ├── model_coils.py    Maeda params → virtual coils (contour mode)
│   ├── kasper_coils.py   corpus .mat → 14-channel tracks (500→100 Hz, 8 Hz LP)
│   ├── frame_calibration.py  the documented mirror+rot0 convention
│   ├── ctw_coils.py      per-channel z-score + 14-channel CTW + smoothing
│   ├── run_alignments.py the 126 A/B alignments (+ warping paths)
│   ├── coil_stats.py     correlations, Holm t-tests, per-coil summary
│   ├── coil_figures.py   violin replica of Fig. 2a, warping-path figures
│   ├── coil_report.py    results/REPORT.md generator
│   ├── comparison.py     article-vs-patch comparison (COMPARISON.md + figure)
│   ├── frame_convention_seed.json  bundled calibration evidence
│   └── reference_stats.json        bundled article reference statistics
├── run_all.py            end-to-end pilot (stages patch→data→…→compare)
├── demo.py               showcase simulation: the model speaks, the
│                         patch places the coils (forward direction only)
├── docs/                 example outputs, the didactic report and the
│   │                     showcase GIF (docs/demo/)
├── ARCHITECTURE.md       design principles, component map, data flow
└── tests/                this repository's test suite
```

## 3. Install the patch

```bash
git clone https://github.com/FBerthommier/timit-to-maeda
cd timit-to-maeda
python /path/to/EMA-patch-to-Maeda/install.py        # auto-detect
# or: python /path/to/EMA-patch-to-Maeda/install.py --repo /path/to/timit-to-maeda
#     flags: --check (no changes), --force, --no-tests
```

The installer copies the payload additively (10 new files), then runs
the patch test suite inside the checkout. Quick use after install:

```bash
python maeda-ema-kasper.py npz-to-ema maeda_params/params_0001.npz -o out/x.ema.csv
```

The patch coexists with the 6-coil `ema_maeda` v1 patch (both additive,
independent).

## 4. Reproduce the experiment in patched conditions

Prerequisites (external, never bundled here):

- a **patched** timit-to-maeda checkout (Section 3) — provides `vlam`
  and `ema_kasper` for the contour-mode coil extraction;
- the **EMA-to-Maeda repository** (or its Zenodo archive,
  DOI `10.5281/zenodo.22961484`) — provides the corpus (`data/mat/`,
  63 utterances ≈ 190 MB), the model tracks (`data/maeda/P0*.npy`) and
  the CTW/statistics modules.

Then, from this repository:

```bash
pip install -r requirements.txt
python run_all.py --stage all
```

Auto-detection finds the two sibling repositories (`maeda-github` /
`timit-to-maeda`, `ema-to-maeda-github` / `EMA-to-Maeda`); force the
paths if needed with `--maeda-github` / `--article-root` (or the
`EMA_PATCH_MAEDA_GITHUB` / `EMA_PATCH_ARTICLE_ROOT` environment
variables). `--skip-install` forbids any modification of the checkout.

Stages: `patch` (verify/install), `data` (coil tracks + contract),
`alignments` (126 CTW), `stats`, `figures`, `report` (REPORT.md),
`compare` (COMPARISON.md + summary figure). Everything is idempotent
and journaled to `results/logs/run_all.log`. Expected wall time:
**≈ 2 minutes fresh** (coil extraction ≈ 30 s, 126 CTW ≈ 25 s at
≈ 0.06 s/pair after the ~4 s numba warm-up), ≈ 3 s when cached.
Headline outputs: `results/coil_stats.json`,
`results/COMPARISON.md`, `results/REPORT.md`, `results/figures/`.

## 5. Tests

```bash
python -m pytest tests/ -q
```

Covers: patch payload integrity (complete, additive-only, imports,
documented arc calibration), installer logic on a sandboxed fake repo
(detection, copy, `--check`, `--force`, idempotence), and the
experiment invariants (shapes, NaN, condition-B determinism, Correlation
range, a regression-tested **no-linear-projection** assertion, statistics
consistency with an independent Holm re-derivation).

## 6. Design notes

- **How to read the showcase vs the experiment.** The showcase GIF
  (Section "Showcase") demonstrates the FORWARD simulation only: model
  parameters → VLAM contour → patch coils. The experiment
  (Section 4) validates at the COIL level: virtual coils are compared
  with the real EMA coils by CTW, with no parameters and no formants
  anywhere — deliberately, since adding formants would require
  converting coils back to parameters, i.e. reintroducing exactly the
  learned mapping the experiment avoids. (In the article, formants
  were computed from the linear-projection parameters; that acoustic
  level belongs to the article's pipeline, not to this experiment.)

- **Additive only.** `install.py` never touches an upstream file;
  detection keys on content markers (`vlam.py` + `synthSYL/`), not on
  directory names.
- **No copying of the source repositories.** The article repository and
  timit-to-maeda are runtime dependencies, cited above; only the patch
  payload (which this repository OWNS) is copied at install time.
- **Contract-driven frame convention.** The `mirror+rot0` convention is
  not re-derived at run time: it is loaded from
  `experiment/frame_convention_seed.json` (full-corpus 8-convention
  sweep: best 0.483 vs 0.351 runner-up; Procrustes cross-check on 3
  utterances, coherent with the x-mirror; phrase-2010 reference numbers
  reproduced to 2×10⁻⁴).
- **Honest reporting.** Quasi-constant model channels (y_UL, x_JAW) are
  diagnosed in the statistics payload, and the A−B exceptions
  (x_T3 reversal) are discussed, not hidden.

## 7. Citation

If you use this repository, please cite the companion article
(arXiv:2609.31508) and its archive (DOI `10.5281/zenodo.22961484`);
see `CITATION.cff`.

## 8. License

MIT — see [LICENSE.md](LICENSE.md). The repository architecture is
documented in [ARCHITECTURE.md](ARCHITECTURE.md).
