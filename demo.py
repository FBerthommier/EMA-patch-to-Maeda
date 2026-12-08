#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Frédéric Berthommier
# SPDX-License-Identifier: MIT
"""
demo.py — showcase simulation: the model speaks, the patch places the coils.
============================================================================

Forward direction only. Takes one Maeda model parameter track
(``P0<X>.npy`` — the model's own phonetic content, the same archived
tracks as the article), renders the mid-sagittal VLAM synthesis frame
by frame, overlays the **7 virtual coils of the patch** (contour mode),
and assembles an animated **GIF** for the repository showcase
(``docs/demo/simulation_P0<X>.gif``). An MP4 is written as a bonus
when ffmpeg is available (resolved via ``imageio-ffmpeg`` when not on
PATH).


Usage:
    py demo.py --model 12            # showcase GIF of model P012
    py demo.py --model 10            # second example (reference model)
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

import numpy as np

WORK_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK_ROOT))

LOGGER = logging.getLogger("demo")

#: The 7 coils of the Kasper layout (the patch's own set).
DEMO_COILS = ["T1", "T2", "T3", "T4", "UL", "LL", "JAW"]

#: GIF target frame rate (fps) — the rendering runs at 100 Hz natively.
GIF_FPS = 16

#: Cap on the GIF payload (bytes); frames are downscaled when exceeded.
GIF_SIZE_BUDGET = 8 * 1024 * 1024


def _resolve_ffmpeg():
    """ffmpeg path via shutil.which, else imageio-ffmpeg, else None."""
    import shutil as _shutil

    found = _shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def model_npz(model: int) -> Path:
    """Prepare the cached npz of one model track (Pval + envelope)."""
    from experiment import paths

    sys.path.insert(0, str(paths.MAEDA_GITHUB))
    from ema_kasper import read_maeda_npz  # noqa: F401  (API check)

    out_npz = paths.RESULTS_DIR / "demo" / f"P0{model}.npz"
    if out_npz.exists():
        LOGGER.info("[model] %s cached, skipped", out_npz)
        return out_npz
    data = np.load(paths.MAEDA_DIR / f"P0{model}.npy",
                   allow_pickle=True).item()
    pv = np.squeeze(data["Pv"]).astype(float)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, Pval=pv, envelope=np.ones(200 * pv.shape[0]))
    LOGGER.info("[model] P0%d: %d frames @ 100 Hz written", model,
                pv.shape[0])
    return out_npz


def gif_stage(model: int, npz_path: Path) -> Path:
    """Render the sagittal synthesis + coil overlay, assemble the GIF."""
    from experiment import paths

    sys.path.insert(0, str(paths.MAEDA_GITHUB))
    from ema_kasper.ema_overlay import render_ema_overlay_video

    out_gif = WORK_ROOT / "docs" / "demo" / f"simulation_P0{model}.gif"
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    work = paths.RESULTS_DIR / "demo" / f"frames_P0{model}"

    ffmpeg = _resolve_ffmpeg()
    mp4 = paths.RESULTS_DIR / "demo" / f"simulation_P0{model}.mp4"
    if ffmpeg is None:
        LOGGER.warning("[gif] no ffmpeg found (install imageio-ffmpeg "
                       "for the MP4 bonus) — rendering frames only")
        mp4 = None

    # Native-quality frames at 50 fps (subsampled 100 Hz tract), the
    # exact rendering path of ema_overlay (vlam contour + PIL overlay).
    render_ema_overlay_video(
        npz_path, mp4 if mp4 is not None else out_gif.with_suffix(".mp4"),
        coils=DEMO_COILS, fps=50, work_dir=work, keep_frames=True,
        ffmpeg=ffmpeg)

    frames_dir = work / "png"
    frame_paths = sorted(frames_dir.glob("frame_*.png"))
    if not frame_paths:
        raise SystemExit(f"no rendered frames in {frames_dir}")
    step = max(1, round(50 / GIF_FPS))
    selected = frame_paths[::step]
    LOGGER.info("[gif] assembling %d frames (%d/%d fps) -> %s",
                len(selected), GIF_FPS, 50, out_gif.name)

    from PIL import Image

    images = [Image.open(p).convert("RGB") for p in selected]
    # shrink until the budget is met (adaptive palette keeps colors)
    width = images[0].width
    while True:
        scaled = [img.resize((width, round(img.height * width /
                                            img.width)),
                             Image.LANCZOS).quantize(colors=128,
                                                     method=Image.MEDIANCUT)
                  for img in images]
        scaled[0].save(out_gif, save_all=True, append_images=scaled[1:],
                       duration=round(1000 / GIF_FPS), loop=0,
                       optimize=True)
        size = out_gif.stat().st_size
        if size <= GIF_SIZE_BUDGET or width <= 360:
            break
        LOGGER.info("[gif] %d MB > budget — downscaling to %d px",
                    size // 1048576, int(width * 0.8))
        width = int(width * 0.8)
    LOGGER.info("[gif] written %s (%.1f MB, %d frames)",
                out_gif, size / 1048576, len(scaled))
    shutil.rmtree(work, ignore_errors=True)
    return out_gif


def main():
    """Render the forward-direction showcase GIF of one model."""
    parser = argparse.ArgumentParser(
        description="Showcase simulation: a Maeda model speaks, the "
                    "patch places the coils on the contour "
                    "(forward direction).")
    parser.add_argument("--model", type=int, default=12,
                        help="model index X of the P0<X>.npy track "
                             "(default: 12)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(message)s",
                        datefmt="%H:%M:%S")
    gif_stage(args.model, model_npz(args.model))


if __name__ == "__main__":
    main()
