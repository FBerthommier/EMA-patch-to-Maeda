# SPDX-FileCopyrightText: 2026 Frédéric Berthommier
# SPDX-License-Identifier: MIT
# -*- coding: utf-8 -*-
"""
ema_overlay.py
==============
Sagittal video with EMA coil overlays for the Maeda (VLAM) model.

Given a ``params_*.npz`` file (Pval (T, 7) at 100 Hz), render the
sagittal cross-section of the vocal tract at video frame rate
(default **100 fps** — the tract is native 100 Hz, so trajectories
are smooth with no 25 Hz quantisation) and overlay the EMA coil
positions as colored dots with labels.

Rendering path (option (b) of the transferability analysis)
-----------------------------------------------------------
1. Each frame is drawn by ``vlam.plot_vocal_tract`` — the exact
   renderer used by ``VLAMvidmaker.playVLAMvid_fast`` (the existing
   Maeda video pipeline) — through a matplotlib Agg canvas.
2. The frame buffer is post-processed with PIL
   (:func:`_draw_ema_on_png`, adapted from the covtl patch): white
   ring + colored dot + label per coil.
3. The PNG sequence is encoded by ffmpeg (H.264 + AAC when a WAV is
   given).

Coordinate transform
--------------------
Contrary to the VTL patch (which rasterises an SVG with an unknown
transform and had to calibrate/snap against SVG polylines), the
Maeda renderer is ours: the cm -> pixel mapping goes through
``ax.transData`` of the very axes that drew the contour, so it is
**exact by construction** — no polyline snapping, no sticky hints,
no rate-limiting (the covtl v1.3 stabilisations live in
``ema_kasper.ema._point_at_arc_back``, on the *landmark* side).

:data:`EMA_OVERLAY_TRANSFORM` holds the display constants of
``vlam.plot_vocal_tract`` (the analogue of the covtl
``EMA_OVERLAY_TRANSFORM``): the contour is drawn as
``(sag_x - inci_x)/scale + mx`` in x and
``(sag_y + inci_y)/scale - my`` in y, with scale = 29.5 units/cm.

ffmpeg
------
Resolved via the ``ffmpeg=`` argument, else ``shutil.which``; a
clear error message is raised when neither works (on Windows, e.g.
``--ffmpeg P:/ffmpeg/ffmpeg.exe``).

References
----------
- Maeda, S. (1979). Articulatory model of the vocal tract.
- VLAM 3.2.0 (GIPSA-Lab) — ``plot_vocal_tract``, ``VLAMvidmaker``.
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .ema import (
    EmaExtractor, EMA_COILS_DEFAULT, N_MAEDA_PARAMS,
    _identify_landmarks_from_outlines, get_outlines_maeda,
    read_maeda_npz, _import_vlam, is_vlam_available,
)

logger = logging.getLogger(__name__)


# ========================================================================== #
# Display transform of vlam.plot_vocal_tract (cm -> display axes)             #
# ========================================================================== #

@dataclass
class EmaOverlayTransform:
    """cm-to-display-transform of ``vlam.plot_vocal_tract``.

    ``plot_vocal_tract`` draws ``sag/29.5`` centered on the upper
    incisor with the constants below, i.e.::

        display_x = -x_cm + mx          (x_cm = (inci_x - sag_x)/29.5)
        display_y =  y_cm + 2*inci_y/29.5 - my

    ``inci_y`` (internal units) is frame-constant for a given tract
    length; :meth:`cm_to_display` computes the full mapping given
    the raw incisor position.
    """
    mx: float = -0.0153
    my: float = 138.4566
    scale: float = 29.5     # internal sagittal units per cm

    def cm_to_display(
        self, x_cm: float, y_cm: float, inci_raw: np.ndarray,
    ) -> Tuple[float, float]:
        """Map a cm-frame point to the plot axes coordinates.

        ``inci_raw`` is the raw (internal-unit) incisor position
        ``state.inci`` of the same frame.
        """
        off_y = 2.0 * float(inci_raw[1]) / self.scale - self.my
        return (-x_cm + self.mx, y_cm + off_y)


#: Default transform — constants read from ``vlam.plot_vocal_tract``.
EMA_OVERLAY_TRANSFORM = EmaOverlayTransform()


# ========================================================================== #
# Coil colors                                                                 #
# ========================================================================== #

#: Distinct colors per coil (Kasper 7-coil layout; T1-T4 tongue
#: gradient from tip to back).
EMA_COIL_COLORS: Dict[str, Tuple[int, int, int]] = {
    'T1':  (255,  60,  60),    # red — tongue tip
    'T2':  (255, 140,  60),    # orange — tongue blade
    'T3':  (255, 210,  60),    # yellow — tongue dorsum
    'T4':  (220, 255,  60),    # lime — tongue back (Kasper extra)
    'UL':  ( 60, 200, 255),    # cyan — upper lip
    'LL':  ( 60, 130, 255),    # blue — lower lip
    'JAW': (180,  60, 255),    # purple — jaw (lower incisor)
    'HY':  (140, 140, 140),    # gray — larynx (optional)
}


# ========================================================================== #
# PIL overlay on a rendered frame                                             #
# ========================================================================== #

def _load_font(size: int = 14):
    """A bold TrueType font if available, else PIL's default."""
    candidates = [
        'C:/Windows/Fonts/arialbd.ttf',           # Windows
        'C:/Windows/Fonts/arial.ttf',
        '/usr/share/fonts/truetype/dejavu/'
        'DejaVuSans-Bold.ttf',                    # Linux
        '/System/Library/Fonts/Helvetica.ttc',    # macOS
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _draw_ema_on_png(
    img: Image.Image,
    pixel_positions: Dict[str, Tuple[float, float]],
    radius_px: int = 7,
) -> None:
    """Draw EMA coil dots + labels on a PIL image (in place).

    Adapted from the covtl patch ``_draw_ema_on_png``: the pixel
    positions are computed exactly by the caller (via the matplotlib
    ``transData`` of the frame), so the covtl calibration/snap/rate-
    limit stages are unnecessary — this function is pure drawing.

    ``pixel_positions`` maps coil name -> (px, py) in PIL pixel
    coordinates (origin top-left).
    """
    draw = ImageDraw.Draw(img)
    font = _load_font(14)

    for name, (px_f, py_f) in pixel_positions.items():
        px, py = int(round(px_f)), int(round(py_f))
        color = EMA_COIL_COLORS.get(name, (200, 200, 200))
        # White ring (outline for contrast)
        draw.ellipse(
            [px - radius_px - 2, py - radius_px - 2,
             px + radius_px + 2, py + radius_px + 2],
            fill='white', outline='white')
        # Filled colored dot
        draw.ellipse(
            [px - radius_px, py - radius_px,
             px + radius_px, py + radius_px],
            fill=color, outline='black')
        # Label, upper-right of the dot
        draw.text((px + radius_px + 3, py - radius_px - 14),
                  name, fill='black', font=font)


# ========================================================================== #
# ffmpeg helpers                                                              #
# ========================================================================== #

def find_ffmpeg(ffmpeg: Optional[str] = None) -> str:
    """Resolve the ffmpeg executable.

    Order: explicit ``ffmpeg`` argument (if it exists), then
    ``shutil.which('ffmpeg')``. Raises RuntimeError with an
    actionable message otherwise (ffmpeg is required for the MP4).
    """
    if ffmpeg:
        if Path(ffmpeg).exists():
            return str(Path(ffmpeg))
        found = shutil.which(ffmpeg)
        if found:
            return found
        raise RuntimeError(
            f"ffmpeg not found at '{ffmpeg}'. Install ffmpeg and/or "
            "pass --ffmpeg P:/ffmpeg/ffmpeg.exe")
    found = shutil.which('ffmpeg')
    if found:
        return found
    raise RuntimeError(
        "ffmpeg was not found on PATH. Install ffmpeg (e.g. "
        "P:\\ffmpeg\\ffmpeg.exe on this machine) and either add it to "
        "PATH or pass --ffmpeg <full-path>.")


def _encode_mp4(
    png_dir: Path,
    out_path: Path,
    fps: int,
    wav_path: Optional[Path] = None,
    ffmpeg_exe: Optional[str] = None,
) -> Path:
    """Encode the PNG sequence into an MP4 (H.264 + AAC if WAV)."""
    import subprocess

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_png = len(list(png_dir.glob('*.png')))
    if n_png == 0:
        raise RuntimeError(f'no PNG frames in {png_dir}')

    ffmpeg_exe = find_ffmpeg(ffmpeg_exe)
    cmd = [
        ffmpeg_exe, '-y',
        '-framerate', str(fps),
        '-i', str(png_dir / 'frame_%05d.png'),
    ]
    if wav_path is not None:
        wav_path = Path(wav_path)
        cmd += ['-i', str(wav_path)]
    cmd += [
        '-c:v', 'libx264',
        '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart',
    ]
    if wav_path is not None:
        cmd += ['-c:a', 'aac', '-b:a', '192k', '-shortest']
    cmd += [str(out_path)]

    logger.info('ffmpeg: %s', ' '.join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(
            f'ffmpeg failed (code {r.returncode}):\n{r.stderr[:1500]}')
    logger.info('MP4 written: %s (%d frames, %d fps)',
                out_path, n_png, fps)
    return out_path.resolve()


# ========================================================================== #
# Main overlay renderer                                                       #
# ========================================================================== #

def render_ema_overlay_video(
    npz_path: Union[str, Path],
    out_path: Union[str, Path],
    wav_path: Optional[Union[str, Path]] = None,
    coils: Optional[Sequence[str]] = None,
    fps: int = 100,
    work_dir: Optional[Union[str, Path]] = None,
    mode: str = 'contour',
    ffmpeg: Optional[str] = None,
    tract_len_mm: float = 195.0,
    fig_size: Tuple[float, float] = (6.0, 4.0),
    keep_frames: bool = False,
) -> Path:
    """Render an MP4 of the Maeda sagittal tract + EMA coil overlay.

    Parameters
    ----------
    npz_path : path
        Input ``params_*.npz`` (Pval (T, 7) @ 100 Hz + envelope).
    out_path : path
        Output ``.mp4`` file.
    wav_path : path, optional
        Audio track (20 kHz mono WAV from ``batch_synthesize.py``).
        If None, the video is silent.
    coils : sequence of str, optional
        Coil names to overlay. Default: 6-coil set
        :data:`EMA_COILS_DEFAULT`.
    fps : int
        Output video frame rate (default **100** — the Maeda tract
        is native 100 Hz, one video frame per tract state, smooth
        coil trajectories with no 25 Hz quantisation).
    work_dir : path, optional
        Working directory for the intermediate PNG frames (purged
        and recreated; default ``<out>.parent / temp_ema_video``).
    mode : str
        Landmark extraction mode ('contour' or 'approx').
    ffmpeg : str, optional
        ffmpeg executable (default: resolved via ``shutil.which``).
    tract_len_mm : float
        Vocal-tract length for ``VlamState.initial`` (195 = adult
        male, same default as ``VLAMvidmaker``).
    fig_size : (float, float)
        Figure size in inches at 100 dpi -> frame resolution
        (default (6.0, 4.0) = 600x400 px, same as ``VLAMvidmaker``).
    keep_frames : bool
        Keep the intermediate PNG frames (debug).

    Returns
    -------
    Path
        Absolute path of the produced MP4.
    """
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    vlam = _import_vlam()   # raises with a clear message if missing

    npz_path = Path(npz_path)
    out_path = Path(out_path)
    if coils is None:
        coils = EMA_COILS_DEFAULT
    transform = EMA_OVERLAY_TRANSFORM

    work = Path(work_dir) if work_dir is not None else \
        out_path.parent / 'temp_ema_video'
    if work.exists():
        shutil.rmtree(work)
    png_dir = work / 'png'
    png_dir.mkdir(parents=True)

    # Read the parameter trajectory
    pval, sr = read_maeda_npz(npz_path)
    step = max(1, round(sr / fps))
    frame_indices = list(range(0, pval.shape[0], step))
    n_frames = len(frame_indices)
    logger.info('rendering %d frames (step=%d, sr=%.0f Hz, fps=%d)',
                n_frames, step, sr, fps)

    # Contour landmarks are computed per frame in the cm frame
    use_contour = (mode == 'contour') and is_vlam_available()
    if mode == 'contour' and not use_contour:
        logger.warning('vlam not available - overlay landmarks fall '
                       'back to the affine approximation')

    base_state = vlam.VlamState.initial(tract_len_mm)
    extractor_coils = list(coils)

    fig = plt.subplots(figsize=fig_size)[0]
    ax = fig.add_subplot(111)
    try:
        for k, f_idx in enumerate(frame_indices):
            params = pval[f_idx]

            # 1. Geometry + contour rendering (same path as
            #    VLAMvidmaker.playVLAMvid_fast -> plot_vocal_tract)
            state = vlam.VlamState(
                sagittal=base_state.sagittal.copy(),
                inci=base_state.inci.copy(),
                area=base_state.area.copy(),
                params=base_state.params.copy(),
                protrusion_distance=base_state.protrusion_distance,
                lip_height_cm=base_state.lip_height_cm,
                lip_height_index=base_state.lip_height_index,
                lip_opening_h=base_state.lip_opening_h,
                lip_opening_w=base_state.lip_opening_w,
            )
            state.params[:N_MAEDA_PARAMS] = params
            state = vlam.compute_vlam_geometry(state)
            ax.clear()
            vlam.plot_vocal_tract(state, ax=ax)
            fig.set_dpi(100)
            canvas = FigureCanvasAgg(fig)
            canvas.draw()

            # 2. Coil positions in the cm frame
            if use_contour:
                outlines = get_outlines_maeda(
                    state, tract_len_mm=tract_len_mm)
                landmarks = _identify_landmarks_from_outlines(outlines)
            else:
                from .ema import _approx_coil_pos
                landmarks = {c: _approx_coil_pos(c, params)
                             for c in extractor_coils}
            coil_cm = {c: landmarks[c] for c in extractor_coils
                       if c in landmarks}

            # 3. cm -> display axes -> exact pixel coordinates via
            #    transData (y flipped: PIL origin is top-left)
            inci_raw = np.asarray(state.inci, dtype=np.float64)
            pixel_positions = {}
            for c, (x_cm, y_cm) in coil_cm.items():
                dx, dy = transform.cm_to_display(x_cm, y_cm, inci_raw)
                px, py = ax.transData.transform((dx, dy))
                pixel_positions[c] = (px, fig.bbox.height - py)

            # 4. Rasterise the frame and post-process with PIL
            buf = np.asarray(canvas.buffer_rgba())
            img = Image.fromarray(buf[:, :, :3], mode='RGB').copy()
            if pixel_positions:
                _draw_ema_on_png(img, pixel_positions)
            img.save(png_dir / f'frame_{k:05d}.png')

            if (k + 1) % 100 == 0:
                logger.info('frame %d/%d', k + 1, n_frames)
    finally:
        plt.close(fig)

    # 5. Encode with ffmpeg
    mp4 = _encode_mp4(png_dir, out_path, fps=fps,
                      wav_path=wav_path, ffmpeg_exe=ffmpeg)
    if not keep_frames:
        shutil.rmtree(work, ignore_errors=True)
    return mp4


__all__ = [
    'EmaOverlayTransform',
    'EMA_OVERLAY_TRANSFORM',
    'EMA_COIL_COLORS',
    'find_ffmpeg',
    'render_ema_overlay_video',
]
