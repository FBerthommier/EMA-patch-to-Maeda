# Maeda → EMA — Kasper variant (7 virtual coils)

> Second, **separate** version of the `maeda-ema-patch` (v1 installer of
> the patch-ema family), aligned with the EMA setup of **Kasper, Kell &
> Perrier (J. Neurolinguistics 78, 101298, 2026)**. The patch installs
> into a clone of `timit-to-maeda` (auto-detected via `vlam.py` +
> `synthSYL/`) and **coexists** with the standard patch (package
> `ema_kasper`, CLI `maeda-ema-kasper.py`).

## 1. The 7-coil set (Kasper et al. 2026)

Sources: article (SDM, restricted access) + supplement `mmc1.pdf`
(§1.2, fig. 3) + the `data/mat` corpus of the EMA-to-Maeda repository
(`Sensor names: incsup back dos milieu apex nez levsup levinf jaw` —
the sensor labels are quoted verbatim from the original French corpus).

| Coil | Kasper sensor | Model anchoring (58-point contour) |
|--------|----------------|--------------------------------|
| T1 | `apex` (tip) | maximally anterior lingual point |
| T2 | `milieu` (blade) | 1.7 cm of arc from T1 |
| T3 | `dos` (dorsum) | 3.6 cm of arc |
| T4 | `back` (back) — **the additional coil** | 4.9 cm of arc |
| UL | `levsup` | anterior upper-lip point |
| LL | `levinf` | anterior lower-lip point |
| JAW | `jaw` | lower incisor, `sagittal[1]` |

The arc distances are **calibrated on the corpus itself**
(169 utterances, mean chord gaps: apex–milieu 1.68 ± 0.03 cm,
milieu–dos 1.87 ± 0.04, dos–back 1.28 ± 0.03 — 4.83 cm cumulative
apex→back): these are the real spacings of the recordings, not a
convention. Head references: `incsup` + `nez` (static, "Ref. Sensors
1 6"), occlusal plane; EMA frame: origin at the anterior palate
point, **+x posterior**, +y superior, 500 Hz.

T4 is the decisive contribution for estimation: the only coil strongly
sensitive to the posterior tongue dimension (d y/d D = +0.43 cm per
unit vs +0.24 for T3; d y/d B = −0.04 vs −0.28) — it separates B
(body) and D (dorsum), which three tongue coils cannot discriminate.

## 2. Installation and tests

```bash
python install.py --repo /path/to/timit-to-maeda   # coexists with maeda-patch
pytest tests/test_ema_kasper.py -v                  # 53 tests
```

47 tests: the standard-patch template (writers, landmarks, contour
L3, CLI) adapted to the 7-coil set + specifics (Kasper arc distances,
approx-mode sensitivities, contour landmark heuristics, CLI coverage).

## 3. Licenses and sources

Patch MIT (like vlam); Kasper et al. EMA corpus — MIT third-party
(via EMA-to-Maeda, cite Kasper et al. 2026). Local source material:
`mmc1.pdf` (article supplement), `arxiv_bert.pdf` (arXiv:2609.31508),
`calibrate_coils.py`, `validate_corpus.py`, `demo_substitution.py` (in
the patch development work tree).
