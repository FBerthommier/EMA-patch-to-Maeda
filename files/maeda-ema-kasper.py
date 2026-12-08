#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Frédéric Berthommier
# SPDX-License-Identifier: MIT
# -*- coding: utf-8 -*-
"""
maeda-ema-kasper.py — CLI launcher for the Maeda → EMA patch (timit-to-maeda)
======================================================================

Usage (from the timit-to-maeda repo root)::

    python maeda-ema-kasper.py npz-to-ema        out/params_0001.npz -o out/x.ema.csv
    python maeda-ema-kasper.py npz-to-ema-video  out/params_0001.npz out/synth_0001.wav -o out/x.ema.mp4
    python maeda-ema-kasper.py npz-to-ema-report out/params_0001.npz out/x.ema.mp4 -o out/x.ema.html

The file lives next to the ``ema_kasper`` package and ``vlam.py``;
running it as a script puts the repo root on ``sys.path``
automatically.
"""
import sys
from pathlib import Path

# Make the repo root importable when launched as `python maeda-ema-kasper.py`
# from another directory.
_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from ema_kasper.cli import main  # noqa: E402

if __name__ == '__main__':
    sys.exit(main())
