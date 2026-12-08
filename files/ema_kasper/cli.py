# SPDX-FileCopyrightText: 2026 Frédéric Berthommier
# SPDX-License-Identifier: MIT
# -*- coding: utf-8 -*-
"""
cli.py
======
``maeda-ema`` command-line interface — three subcommands, mirroring
the ``tract-to-ema*`` subcommands of the covtl-pipeline EMA patch::

    maeda-ema npz-to-ema        out/params_0001.npz -o out/x.ema.csv
    maeda-ema npz-to-ema-video  out/params_0001.npz out/synth_0001.wav -o out/x.ema.mp4
    maeda-ema npz-to-ema-report out/params_0001.npz out/x.ema.mp4 -o out/x.ema.html

Run from a timit-to-maeda checkout with ``python maeda-ema-kasper.py ...``
(or ``python -m ema_kasper.cli``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional


# ========================================================================== #
# Subcommand handlers                                                         #
# ========================================================================== #

def cmd_npz_to_ema(args: argparse.Namespace) -> int:
    """params_*.npz -> EMA coil trajectories (.csv/.json/.pos/.npy)."""
    from .ema import EmaExtractor
    from .ema_writer import write_ema

    path = Path(args.npz)
    if not path.exists():
        print(f'not found: {path}')
        return 1

    coils = list(args.coils.split(',')) if args.coils else None
    ext = EmaExtractor(coils=coils, mode=args.mode,
                       sample_rate=args.sample_rate)
    result = ext.extract_from_npz(path)

    out_path = Path(args.output) if args.output else \
        path.with_suffix(args.format)
    if not out_path.suffix:
        out_path = out_path.with_suffix(args.format)
    written = write_ema(result, out_path)

    print('=' * 60)
    print('SUCCESS (npz-to-ema)')
    print(f'  source    : {path}')
    print(f'  mode      : {result.mode}')
    print(f'  coils     : {result.coils}')
    print(f'  frames    : {result.n_frames} @ {result.sample_rate:.0f} Hz '
          f'({result.duration_s:.3f} s)')
    print(f'  output    : {written}')
    print('=' * 60)
    return 0


def cmd_npz_to_ema_video(args: argparse.Namespace) -> int:
    """params_*.npz (+ .wav) -> MP4 with EMA coil overlays (100 fps)."""
    from .ema_overlay import render_ema_overlay_video

    npz = Path(args.npz)
    if not npz.exists():
        print(f'not found: {npz}')
        return 1
    wav = Path(args.wav) if args.wav else None
    if wav is not None and not wav.exists():
        print(f'not found: {wav}')
        return 1
    out = Path(args.output) if args.output else \
        npz.with_suffix('.ema.mp4')
    written = render_ema_overlay_video(
        npz_path=npz, out_path=out, wav_path=wav,
        coils=list(args.coils.split(',')) if args.coils else None,
        fps=args.fps, mode=args.mode, ffmpeg=args.ffmpeg,
        tract_len_mm=args.tract_len_mm)
    print('=' * 60)
    print('SUCCESS (npz-to-ema-video)')
    print(f'  source    : {npz}')
    if wav is not None:
        print(f'  audio     : {wav}')
    print(f'  fps       : {args.fps}')
    print(f'  output    : {written}')
    print('=' * 60)
    return 0


def cmd_npz_to_ema_report(args: argparse.Namespace) -> int:
    """params_*.npz (+ .mp4) -> self-contained HTML report."""
    from .ema_report import generate_html_report

    npz = Path(args.npz)
    if not npz.exists():
        print(f'not found: {npz}')
        return 1
    mp4 = Path(args.mp4) if args.mp4 else None
    if mp4 is not None and not mp4.exists():
        print(f'warning: mp4 not found, skipping video block: {mp4}')
        mp4 = None
    out = Path(args.output) if args.output else \
        npz.with_suffix('.ema.html')
    written = generate_html_report(
        npz_path=npz, out_html=out, mp4_path=mp4,
        mode=args.mode,
        coils=list(args.coils.split(',')) if args.coils else None,
        text=args.text)
    print('=' * 60)
    print('SUCCESS (npz-to-ema-report)')
    print(f'  source    : {npz}')
    if mp4 is not None:
        print(f'  video     : {mp4}')
    print(f'  output    : {written}')
    print(f'  size      : {written.stat().st_size:,} bytes')
    print('=' * 60)
    return 0


# ========================================================================== #
# Parser                                                                      #
# ========================================================================== #

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog='maeda-ema-kasper',
        description='Maeda -> EMA simulation (timit-to-maeda patch): '
                    'params_*.npz -> coil trajectories / video / report',
    )
    sub = ap.add_subparsers(dest='command', required=True)

    # ---- npz-to-ema ------------------------------------------------------ #
    p = sub.add_parser(
        'npz-to-ema',
        help='params_*.npz -> EMA CSV/JSON/Posit/NPY trajectories')
    p.add_argument('npz', help='input params_XXXX.npz (Pval (T,7) @ 100 Hz)')
    p.add_argument('-o', '--output', default=None,
                   help='output file (format by extension; default: '
                        '<npz>.csv)')
    p.add_argument('--format', default='.csv',
                   help="default output extension: '.csv', '.json', "
                        "'.pos' or '.npy'")
    p.add_argument('--mode', default='contour',
                   choices=['contour', 'approx'],
                   help="extraction mode (default 'contour' = VLAM "
                        "sagittal outline, L3; 'approx' = affine "
                        'fallback)')
    p.add_argument('--coils', default=None,
                   help='comma-separated coil names (default: '
                        'T1,T2,T3,T4,UL,LL,JAW — Kasper et al. layout)')
    p.add_argument('--sample-rate', type=float, default=None,
                   help='output sample rate in Hz (default: 100, the '
                        'native tract rate; e.g. 50 to decimate)')
    p.set_defaults(func=cmd_npz_to_ema)

    # ---- npz-to-ema-video ------------------------------------------------ #
    p = sub.add_parser(
        'npz-to-ema-video',
        help='params_*.npz (+ wav) -> MP4 with EMA coil overlays')
    p.add_argument('npz', help='input params_XXXX.npz')
    p.add_argument('wav', nargs='?', default=None,
                   help='optional synth_XXXX.wav audio track (20 kHz)')
    p.add_argument('-o', '--output', default=None,
                   help='output MP4 (default: <npz>.ema.mp4)')
    p.add_argument('--fps', type=int, default=100,
                   help='output frame rate (default 100 = native tract '
                        'rate, smooth trajectories)')
    p.add_argument('--mode', default='contour',
                   choices=['contour', 'approx'],
                   help='landmark extraction mode (default contour)')
    p.add_argument('--coils', default=None,
                   help='comma-separated coil names')
    p.add_argument('--ffmpeg', default=None,
                   help='ffmpeg executable (default: PATH lookup)')
    p.add_argument('--tract-len-mm', type=float, default=195.0,
                   help='vocal-tract length in mm (default 195)')
    p.set_defaults(func=cmd_npz_to_ema_video)

    # ---- npz-to-ema-report ----------------------------------------------- #
    p = sub.add_parser(
        'npz-to-ema-report',
        help='params_*.npz (+ mp4) -> self-contained HTML report')
    p.add_argument('npz', help='input params_XXXX.npz')
    p.add_argument('mp4', nargs='?', default=None,
                   help='optional .ema.mp4 to embed as base64')
    p.add_argument('-o', '--output', default=None,
                   help='output HTML (default: <npz>.ema.html)')
    p.add_argument('--mode', default='contour',
                   choices=['contour', 'approx'],
                   help='extraction mode (default contour)')
    p.add_argument('--coils', default=None,
                   help='comma-separated coil names')
    p.add_argument('--text', default=None,
                   help='transcript (synthSYL notation) for the header')
    p.set_defaults(func=cmd_npz_to_ema_report)

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point (returns a process exit code)."""
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except RuntimeError as e:
        print(f'error: {e}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
