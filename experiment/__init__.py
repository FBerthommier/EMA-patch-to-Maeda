"""Patch-condition reproduction of the EMA-to-Maeda experiment.

Modules ported from the internal ``ema-ctw-work`` tree (frame
convention ``mirror+rot0``, 14-channel coil-space CTW comparison with
per-channel z-score only, no linear projection). External code and data
are never copied: the article repository (CTW chain, statistics, corpus,
model tracks) is imported by file path via :mod:`article_imports`, and
the patched timit-to-maeda checkout provides ``vlam`` + ``ema_kasper``.
"""

from . import paths

__all__ = ["paths"]
