# SPDX-FileCopyrightText: 2026 Frédéric Berthommier
# SPDX-License-Identifier: MIT
# -*- coding: utf-8 -*-
"""
ema_kasper — Maeda → EMA simulation patch for timit-to-maeda
===========================================================

Adapter package of the covtl-pipeline VTL→EMA patch family
(``ema-vtl-covtl`` / ``ema-vtl-native`` / ``ema-maeda`` — cf. the
transferability analysis, section 6). Purely additive: no existing
timit-to-maeda file is modified.

Quick use::

    from ema_kasper import EmaExtractor, read_maeda_npz, write_ema

    pval, sr = read_maeda_npz('maeda_params/params_0001.npz')
    result = EmaExtractor(mode='contour').extract_from_npz(
        'maeda_params/params_0001.npz')
    write_ema(result, 'out/x.ema.csv')
"""

from .ema import (
    EMA_COIL_CATALOG,
    EMA_COILS_DEFAULT,
    MAEDA_PARAM_NAMES,
    N_MAEDA_PARAMS,
    TRACT_SR_MAEDA,
    EmaExtractor,
    EmaResult,
    extract_ema_from_array,
    extract_ema_from_npz,
    get_outlines_maeda,
    is_vlam_available,
    read_maeda_npz,
)
from .ema_writer import write_ema, write_csv, write_json, write_npy, write_posit

__version__ = '2.1.0-kasper'

__all__ = [
    'EmaExtractor',
    'EmaResult',
    'read_maeda_npz',
    'get_outlines_maeda',
    'extract_ema_from_npz',
    'extract_ema_from_array',
    'is_vlam_available',
    'write_ema',
    'write_csv',
    'write_json',
    'write_posit',
    'write_npy',
    'EMA_COIL_CATALOG',
    'EMA_COILS_DEFAULT',
    'MAEDA_PARAM_NAMES',
    'N_MAEDA_PARAMS',
    'TRACT_SR_MAEDA',
    'TONGUE_ARC_CM',
    '__version__',
]
