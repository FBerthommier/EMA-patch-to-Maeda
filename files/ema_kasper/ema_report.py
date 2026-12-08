# SPDX-FileCopyrightText: 2026 Frédéric Berthommier
# SPDX-License-Identifier: MIT
# -*- coding: utf-8 -*-
"""
ema_report.py
=============
Self-contained HTML report generator for EMA simulations (Maeda).

Adapted from the covtl-pipeline EMA patch (GPL-3.0-or-later,
© 2026 Frédéric Berthommier); the report generator is model-
agnostic — only the wording and the extractor entry point differ.

Produces a single ``.html`` file that bundles:
  - A PNG figure of the EMA trajectories (2D sagittal + time-series)
  - Optionally the MP4 video with coil overlays
  - An auto-generated textual description (statistics computed from
    the actual data — no hardcoded values)

All assets are embedded as base64 data URIs, so the HTML works
offline (e.g. opened directly in Safari on iPhone).

Public API
----------
- :func:`plot_trajectories` — render the trajectory figure to a PNG
- :func:`generate_html_report` — produce the self-contained HTML
- :func:`describe_trajectories` — auto-generate the description
"""

from __future__ import annotations

import base64
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np

logger = logging.getLogger(__name__)


# ========================================================================== #
# 1. Trajectory plot (PNG)                                                   #
# ========================================================================== #

def plot_trajectories(
    result,
    out_png: Union[str, Path],
    title: Optional[str] = None,
) -> Path:
    """Render the trajectory figure (2D + time-series) to a PNG file.

    Parameters
    ----------
    result : EmaResult
        Output of :class:`ema_kasper.ema.EmaExtractor.extract_from_npz`.
    out_png : path
        Output PNG path.
    title : str, optional
        Figure title. Defaults to the source file name.

    Returns
    -------
    Path
        Absolute path of the written PNG.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from .ema_overlay import EMA_COIL_COLORS

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    n_frames = result.n_frames
    n_coils = result.n_coils
    t = np.arange(n_frames) / result.sample_rate
    data = result.data   # (n, k, 2)
    coils = result.coils
    colors = {c: tuple(np.array(EMA_COIL_COLORS[c]) / 255.0) for c in coils}

    src_label = (Path(result.tract_path).stem.replace('_', ' ')
                 if result.tract_path else 'maeda')

    fig = plt.figure(figsize=(14, 10), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.1, 1.4], hspace=0.08)

    # ---- Top: 2D sagittal trajectories ----
    ax2d = fig.add_subplot(gs[0, 0])
    ax2d.set_aspect('equal')
    ax2d.set_facecolor('#fafafa')
    ax2d.set_title(
        'EMA coil trajectories in the Maeda sagittal plane\n'
        f'"{src_label}"  ({result.duration_s:.2f} s, {result.mode} mode)',
        fontsize=12, fontweight='bold')

    for k, coil in enumerate(coils):
        xy = data[:, k, :]
        x, y = xy[:, 0], xy[:, 1]
        base = colors[coil]
        points = np.column_stack([x, y]).reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        n_seg = len(segments)
        alphas = np.linspace(0.15, 1.0, n_seg)
        rgba = np.tile(np.array(base), (n_seg, 1))
        rgba = np.column_stack([rgba, alphas])
        lc = LineCollection(segments, colors=rgba, linewidths=2.2)
        ax2d.add_collection(lc)
        ax2d.plot(x[0], y[0], 'o', color=base, markersize=7,
                  markerfacecolor='white', markeredgewidth=1.5)
        ax2d.plot(x[-1], y[-1], 'o', color=base, markersize=8)
        ax2d.annotate(coil, xy=(x[-1], y[-1]),
                      xytext=(6, 4), textcoords='offset points',
                      fontsize=10, fontweight='bold', color=base)

    ax2d.set_xlabel('x (cm, anterior →)')
    ax2d.set_ylabel('y (cm, superior ↑)')
    ax2d.grid(True, alpha=0.3, linestyle=':')
    all_x = data[:, :, 0].flatten()
    all_y = data[:, :, 1].flatten()
    ax2d.set_xlim(all_x.min() - 0.5, all_x.max() + 1.0)
    ax2d.set_ylim(all_y.min() - 0.5, all_y.max() + 0.5)
    legend_text = '  '.join([f'● {c}' for c in coils])
    ax2d.text(0.02, 0.98, 'Coils: ' + legend_text,
              transform=ax2d.transAxes, fontsize=9, va='top', ha='left',
              bbox=dict(boxstyle='round,pad=0.4', fc='white',
                        ec='gray', alpha=0.85))

    # ---- Bottom: time-series (one subplot per coil) ----
    gs_ts = gs[1, 0].subgridspec(n_coils, 1, hspace=0.05)
    axs = [fig.add_subplot(gs_ts[k, 0]) for k in range(n_coils)]
    for k, coil in enumerate(coils):
        ax = axs[k]
        base = colors[coil]
        ax.plot(t, data[:, k, 0], color=base, linewidth=1.6,
                linestyle='-', label='x (antero-posterior)')
        ax.plot(t, data[:, k, 1], color=base, linewidth=1.4,
                linestyle='--', alpha=0.65,
                label='y (supero-inferior)')
        ax.set_ylabel(coil, fontsize=10, fontweight='bold',
                      color=base, rotation=0, labelpad=22, va='center')
        ax.grid(True, alpha=0.25, linestyle=':')
        ax.tick_params(labelsize=8)
        if k == 0:
            ax.legend(loc='upper right', fontsize=8, ncol=2,
                      framealpha=0.9)
        if k < n_coils - 1:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel('time (s)', fontsize=10)
    for ax in axs:
        ax.set_xlim(0, t[-1])

    if title:
        fig.suptitle(title, fontsize=13, fontweight='bold', y=0.995)
    else:
        fig.suptitle('Classical EMA representation — Maeda → EMA '
                     'simulation (VLAM 3.2.0)',
                     fontsize=13, fontweight='bold', y=0.995)

    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    logger.info('trajectory PNG: %s', out_png)
    return out_png.resolve()


# ========================================================================== #
# 2. Auto-generated description                                               #
# ========================================================================== #

@dataclass
class CoilStats:
    """Per-coil trajectory statistics, used by the auto-describer."""
    name: str
    x_mean: float
    x_range: float
    y_mean: float
    y_range: float
    excursion_cm: float   # total path length in cm
    n_samples: int

    def as_dict(self) -> Dict[str, float]:
        return {
            'x_mean_cm': round(self.x_mean, 3),
            'x_range_cm': round(self.x_range, 3),
            'y_mean_cm': round(self.y_mean, 3),
            'y_range_cm': round(self.y_range, 3),
            'excursion_cm': round(self.excursion_cm, 3),
            'n_samples': self.n_samples,
        }


def compute_coil_stats(result) -> List[CoilStats]:
    """Compute per-coil trajectory statistics from an EmaResult."""
    data = result.data   # (n, k, 2)
    stats: List[CoilStats] = []
    for k, name in enumerate(result.coils):
        xy = data[:, k, :]
        x = xy[:, 0]
        y = xy[:, 1]
        if len(xy) >= 2:
            seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
            excursion = float(seg.sum())
        else:
            excursion = 0.0
        stats.append(CoilStats(
            name=name,
            x_mean=float(np.mean(x)),
            x_range=float(x.max() - x.min()),
            y_mean=float(np.mean(y)),
            y_range=float(y.max() - y.min()),
            excursion_cm=excursion,
            n_samples=len(xy),
        ))
    return stats


def describe_trajectories(
    result,
    text: Optional[str] = None,
) -> Dict[str, str]:
    """Auto-generate a textual description of the trajectories.

    The description is **purely data-driven**: it computes statistics
    from the actual EmaResult (means, ranges, excursions) and
    references the transcript if provided.

    Returns
    -------
    dict
        Keys: 'overview', 'per_coil', 'summary_table_rows',
        'n_syllables'
    """
    stats = compute_coil_stats(result)
    n_syl = (str(text).count('.') + 1) if text and '.' in text else None

    overview_parts = [
        f'The synthesis produced {result.n_frames} frames at '
        f'{result.sample_rate:.0f} Hz ({result.duration_s:.2f} s total).',
    ]
    if text:
        overview_parts.append(
            f'The phonetic input is `{text}`'
            + (f' ({n_syl} syllables).' if n_syl else '.'))
    overview_parts.append(
        f'Extraction mode: `{result.mode}` '
        f'({"VLAM sagittal contour (anatomically accurate)" if result.mode == "contour"
          else "affine fallback (no vlam import)"}).')
    overview_parts.append(
        f'The default {result.n_coils}-coil set '
        f'({", ".join(result.coils)}) was used, '
        f'following the standard Carstens AG500 placement.')
    overview = ' '.join(overview_parts)

    sorted_stats = sorted(stats, key=lambda s: -s.excursion_cm)
    per_coil_lines = []
    for s in sorted_stats:
        per_coil_lines.append(
            f'**{s.name}** — mean position '
            f'({s.x_mean:+.2f}, {s.y_mean:+.2f}) cm, '
            f'x range {s.x_range:.2f} cm, y range {s.y_range:.2f} cm, '
            f'total excursion {s.excursion_cm:.2f} cm.')
    per_coil = '\n'.join(per_coil_lines)

    summary_rows = []
    for s in stats:
        summary_rows.append(
            f'<tr><td>{s.name}</td>'
            f'<td>{s.x_mean:+.2f}</td><td>{s.y_mean:+.2f}</td>'
            f'<td>{s.x_range:.2f}</td><td>{s.y_range:.2f}</td>'
            f'<td>{s.excursion_cm:.2f}</td></tr>')

    return {
        'overview': overview,
        'per_coil': per_coil,
        'summary_table_rows': ''.join(summary_rows),
        'n_syllables': str(n_syl) if n_syl else 'N/A',
    }


# ========================================================================== #
# 3. HTML report                                                              #
# ========================================================================== #

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Rapport EMA — {source_label}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         background: #f8f8f8; color: #2a2a2a; margin: 0; padding: 20px;
         line-height: 1.5; max-width: 1000px; margin: 0 auto; }}
  h1 {{ color: #2c3e50; border-bottom: 3px solid #2c3e50; padding-bottom: 10px; }}
  h2 {{ color: #34495e; margin-top: 32px; }}
  .figure {{ text-align: center; margin: 20px 0; background: white;
            padding: 12px; border-radius: 8px; box-shadow: 0 2px 6px rgba(0,0,0,0.08); }}
  .figure img {{ max-width: 100%; height: auto; }}
  .info {{ background: white; padding: 16px; border-radius: 8px;
           margin: 16px 0; box-shadow: 0 2px 6px rgba(0,0,0,0.08); }}
  .video-wrap {{ text-align: center; margin: 20px 0; background: white;
                padding: 12px; border-radius: 8px;
                box-shadow: 0 2px 6px rgba(0,0,0,0.08); }}
  video {{ max-width: 100%; }}
  table {{ border-collapse: collapse; width: 100%; margin: 16px 0;
           background: white; box-shadow: 0 2px 6px rgba(0,0,0,0.08); }}
  th, td {{ border: 1px solid #ddd; padding: 10px 8px; text-align: center;
           font-size: 13px; }}
  th {{ background: #2c3e50; color: white; }}
  tr:nth-child(even) {{ background: #f2f2f2; }}
  code {{ background: #eef; padding: 1px 4px; border-radius: 3px;
          font-family: monospace; font-size: 13px; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 12px; justify-content: center;
             margin: 12px 0; font-size: 14px; }}
  .legend span {{ padding: 4px 10px; border-radius: 14px; color: white;
                  font-weight: bold; }}
  .c-T1 {{ background: #ff3c3c; }}
  .c-T2 {{ background: #ff8c3c; }}
  .c-T3 {{ background: #ffd23c; color: #222; }}
  .c-T4 {{ background: #dcff3c; color: #222; }}
  .c-UL {{ background: #3cc8ff; }}
  .c-LL {{ background: #3c82ff; }}
  .c-JAW {{ background: #b43cff; }}
  .c-HY {{ background: #888; }}
</style>
</head>
<body>
<h1>EMA report — "{source_label}"</h1>

<div class="info">
<strong>Maeda synthesis (VLAM 3.2.0):</strong> {n_frames} frames at {sample_rate:.0f} Hz, duration {duration:.2f} s.<br>
<strong>Utterance (synthSYL notation):</strong> <code>{text}</code>.<br>
<strong>Extraction mode:</strong> {mode_desc}.<br>
<strong>Coils:</strong> {n_coils} ({coils_list}) — standard Carstens AG500 placement.
</div>

<h2>Figure — EMA trajectories</h2>
<div class="legend">{legend_html}</div>
<div class="figure">
  <img src="data:image/png;base64,{png_b64}" alt="EMA trajectories">
</div>

{video_block}

<h2>Description of the observed movement</h2>
<div class="info">
<p>{overview}</p>
<p><strong>Per-coil statistics (sorted by decreasing total excursion):</strong></p>
<ul>
{per_coil_html}
</ul>
</div>

<h2>Summary table</h2>
<table>
<tr><th>Coil</th><th>mean x (cm)</th><th>mean y (cm)</th>
<th>x range (cm)</th><th>y range (cm)</th>
<th>total excursion (cm)</th></tr>
{summary_rows}
</table>

<p style="text-align:center; margin-top:40px; color:#888; font-size:12px;">
Report auto-generated by the Maeda→EMA patch — timit-to-maeda (<code>ema_kasper</code>
adapter of the ema-vtl / ema-maeda family).<br>
Sources: Maeda 1979; VLAM 3.2.0 GIPSA-Lab; Berthommier JEP 2024,
Interspeech 2025. EMA outputs Open Data CC-BY 4.0.
</p>

</body>
</html>
"""


def _try_read_text(npz_path: Path) -> Optional[str]:
    """Try to read the transcript from a companion .txt file."""
    txt_path = npz_path.with_suffix('.txt')
    if not txt_path.exists():
        return None
    try:
        return txt_path.read_text(encoding='utf-8').strip()
    except Exception:
        return None


def _embed_png(png_path: Path) -> str:
    """Read a PNG and return its base64-encoded payload."""
    return base64.b64encode(png_path.read_bytes()).decode('ascii')


def _embed_mp4(mp4_path: Path) -> str:
    """Read an MP4 and return its base64-encoded payload."""
    return base64.b64encode(mp4_path.read_bytes()).decode('ascii')


def _build_legend_html(coils: List[str]) -> str:
    """Build the colored legend chips HTML for the given coils."""
    label_map = {
        'T1': 'T1 (tip)', 'T2': 'T2 (blade)', 'T3': 'T3 (dorsum)', 'T4': 'T4 (back)',
        'UL': 'UL (upper lip)', 'LL': 'LL (lower lip)',
        'JAW': 'JAW (lower incisor)', 'HY': 'HY (larynx)',
    }
    parts = []
    for c in coils:
        cls = f'c-{c}'
        label = label_map.get(c, c)
        parts.append(f'<span class="{cls}">{label}</span>')
    return ''.join(parts)


def _build_per_coil_html(per_coil_text: str) -> str:
    """Convert the per-coil description (markdown-ish) to HTML <li>."""
    lines = [ln.strip() for ln in per_coil_text.splitlines() if ln.strip()]
    items = []
    for ln in lines:
        ln = ln.replace('**', '<strong>', 1).replace('**', '</strong>', 1)
        items.append(f'<li>{ln}</li>')
    return '\n'.join(items)


def generate_html_report(
    npz_path: Union[str, Path],
    out_html: Union[str, Path],
    mp4_path: Optional[Union[str, Path]] = None,
    work_dir: Optional[Union[str, Path]] = None,
    mode: str = 'contour',
    coils: Optional[List[str]] = None,
    text: Optional[str] = None,
) -> Path:
    """Generate a self-contained HTML report from a params .npz file.

    Parameters
    ----------
    npz_path : path
        Input ``params_*.npz`` file (Pval (T,7) @ 100 Hz).
    out_html : path
        Output HTML file path. All assets (PNG, MP4) are embedded
        as base64 inside the HTML, so it works offline.
    mp4_path : path, optional
        MP4 video to embed (typically produced by ``npz-to-ema-video``).
        If None, no video block.
    work_dir : path, optional
        Working directory for the intermediate PNG. Default: a
        sibling directory next to ``out_html``.
    mode : str
        Extraction mode ('contour' or 'approx').
    coils : list of str, optional
        Coil names to extract. Default: 6-coil set.
    text : str, optional
        Transcript (synthSYL notation) for the report header. Falls
        back to a companion ``.txt`` file next to the .npz.

    Returns
    -------
    Path
        Absolute path of the written HTML.
    """
    from .ema import EmaExtractor

    npz_path = Path(npz_path)
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)

    work = Path(work_dir) if work_dir is not None else \
        out_html.parent / f'.{out_html.stem}_work'
    work.mkdir(parents=True, exist_ok=True)
    png_path = work / 'trajectories.png'

    # 1. Extract EMA + plot
    ext = EmaExtractor(coils=coils, mode=mode)
    result = ext.extract_from_npz(npz_path)
    plot_trajectories(result, png_path)

    # 2. Auto-generated description
    if text is None:
        text = _try_read_text(npz_path)
    desc = describe_trajectories(result, text=text)

    # 3. Build HTML
    source_label = npz_path.stem.replace('_', ' ')
    mode_desc = (f'<code>{result.mode}</code> — contour sagittal VLAM '
                 f'(<code>compute_vlam_geometry</code>), anatomically '
                 f'accurate'
                 if result.mode == 'contour'
                 else f'<code>{result.mode}</code> — mapping affine '
                 f'(without the vlam module)')

    video_block = ''
    if mp4_path is not None and Path(mp4_path).exists():
        mp4_b64 = _embed_mp4(Path(mp4_path))
        video_block = (
            f'<h2>Video with coil overlay</h2>\n'
            f'<div class="video-wrap">\n'
            f'  <video controls width="480">\n'
            f'    <source src="data:video/mp4;base64,{mp4_b64}" '
            f'type="video/mp4">\n'
            f'    Your browser does not support MP4 video playback.\n'
            f'  </video>\n'
            f'</div>')

    html = HTML_TEMPLATE.format(
        source_label=source_label,
        n_frames=result.n_frames,
        sample_rate=result.sample_rate,
        duration=result.duration_s,
        text=text if text else '(not available)',
        mode_desc=mode_desc,
        n_coils=result.n_coils,
        coils_list=', '.join(result.coils),
        legend_html=_build_legend_html(result.coils),
        png_b64=_embed_png(png_path),
        video_block=video_block,
        overview=desc['overview'],
        per_coil_html=_build_per_coil_html(desc['per_coil']),
        summary_rows=desc['summary_table_rows'],
    )

    # Browser-locked output (file open in Firefox etc.): write to a
    # .new file then replace by rename; if the original is locked
    # keep the .new file, per the install guidelines.
    try:
        out_html.write_text(html, encoding='utf-8')
    except PermissionError:
        new_path = out_html.with_suffix(out_html.suffix + '.new')
        new_path.write_text(html, encoding='utf-8')
        try:
            new_path.replace(out_html)
        except OSError:
            logger.warning(
                '%s is locked (open in a browser?); report kept as %s',
                out_html, new_path)
            out_html = new_path
    logger.info('HTML report: %s (%d bytes)', out_html,
                out_html.stat().st_size)
    return out_html.resolve()


__all__ = [
    'plot_trajectories',
    'compute_coil_stats',
    'CoilStats',
    'describe_trajectories',
    'generate_html_report',
]
