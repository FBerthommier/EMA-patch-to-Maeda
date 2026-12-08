#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Frédéric Berthommier
# SPDX-License-Identifier: MIT
"""
install.py — Maeda → EMA (Kasper) patch installer for timit-to-maeda
====================================================================

One-command installer that applies the **ema_kasper** patch on a clone
of FBerthommier/timit-to-maeda (the Maeda / VLAM articulatory model).
Cross-platform (Linux, macOS, Windows). No bash/bat scripts, no git
required, and the whole timit-to-maeda repository is NEVER copied:
the patch is **purely additive** (new files only — ``vlam.py`` and every
other upstream file are left untouched), so the install strategy is a
direct file copy from ``files/``:

  1. Locate the timit-to-maeda root (current dir, parents, or --repo).
     Detection keys on the presence of ``vlam.py`` + ``synthSYL/`` —
     NOT on the directory name (a clone may be named anything; lesson
     learned from the maeda-ema patch v1 installer).
  2. Verify the repo is intact (``vlam.py`` importable, ``synthSYL/``).
  3. Copy the patch payload from ``files/``::

       ema_kasper/{__init__,ema,ema_writer,ema_report,ema_overlay,cli}.py
       maeda-ema-kasper.py
       tests/test_ema_kasper.py
       docs/EMA-KASPER.md

  4. Run the patch test suite (``pytest tests/test_ema_kasper.py``)
     inside the target repo to verify the install.

The patch coexists with the 6-coil ``ema_maeda`` v1 patch (both are
additive and independent).

Usage:
  python install.py                   # auto-detect, in repo root
  python install.py --repo /path/to/timit-to-maeda
  python install.py --check           # check only, no changes
  python install.py --force           # re-copy even if already patched
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

# ---- Constants ----
FILES_DIR = 'files'

#: repo-relative destinations of every payload file
PAYLOAD = [
    'ema_kasper/__init__.py',
    'ema_kasper/ema.py',
    'ema_kasper/ema_writer.py',
    'ema_kasper/ema_report.py',
    'ema_kasper/ema_overlay.py',
    'ema_kasper/cli.py',
    'maeda-ema-kasper.py',
    'tests/test_ema_kasper.py',
    'docs/EMA-KASPER.md',
]

#: marker file used to detect an already-patched repo
PATCH_MARKER = 'ema_kasper/ema.py'


def looks_like_repo(p: Path) -> bool:
    """A timit-to-maeda checkout: vlam.py + synthSYL/ (+ README)."""
    return (p / 'vlam.py').is_file() and (p / 'synthSYL').is_dir()


def detect_repo_root() -> Path:
    """Auto-detect the timit-to-maeda root from CWD or parent dirs."""
    cwd = Path.cwd()
    for p in [cwd] + list(cwd.parents):
        if looks_like_repo(p):
            return p
    return cwd


def is_already_patched(repo: Path) -> bool:
    """Check if the patch is already applied."""
    return (repo / PATCH_MARKER).exists()


def copy_payload(repo: Path, src_files_dir: Path) -> bool:
    """Copy the patch files directly from files/ into the repo."""
    print('[*] installing by direct file copy (purely additive patch)')
    if not src_files_dir.exists():
        print(f'[-] source not found: {src_files_dir}')
        return False
    copied = 0
    for rel in PAYLOAD:
        s = src_files_dir / rel
        d = repo / rel
        if not s.exists():
            print(f'  [!] missing source: {s}')
            continue
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, d)
        copied += 1
    print(f'[+] copied {copied}/{len(PAYLOAD)} files')
    return copied == len(PAYLOAD)


def run_tests(repo: Path) -> bool:
    """Run pytest tests/test_ema_kasper.py to verify the install."""
    print('[*] running pytest tests/test_ema_kasper.py ...')
    r = subprocess.run(
        [sys.executable, '-m', 'pytest', 'tests/test_ema_kasper.py', '-q'],
        cwd=str(repo), capture_output=True, text=True)
    print(r.stdout[-3000:] if r.stdout else '(no stdout)')
    if r.returncode == 0:
        print('[+] tests: PASS')
        return True
    print('[-] tests: FAIL')
    if r.stderr:
        print(r.stderr[-800:])
    return False


def main() -> int:
    ap = argparse.ArgumentParser(
        description='Maeda -> EMA (Kasper) patch installer for '
                    'timit-to-maeda')
    ap.add_argument('--repo', type=Path, default=None,
                    help='path to the timit-to-maeda repo '
                         '(default: auto-detect)')
    ap.add_argument('--check', action='store_true',
                    help='check only, no changes')
    ap.add_argument('--force', action='store_true',
                    help='force re-copy even if already patched')
    ap.add_argument('--no-tests', action='store_true',
                    help='skip running the test suite at the end')
    args = ap.parse_args()

    installer_dir = Path(__file__).resolve().parent
    repo = args.repo.resolve() if args.repo else detect_repo_root()

    print(f'[*] installer dir : {installer_dir}')
    print(f'[*] target repo   : {repo}')

    if not looks_like_repo(repo):
        print(f'[-] {repo} does not look like timit-to-maeda '
              f'(no vlam.py / synthSYL/)')
        print('    Run this installer from inside the timit-to-maeda '
              'directory, or use --repo /path/to/timit-to-maeda')
        return 1

    if is_already_patched(repo) and not args.force:
        print('[*] patch already applied (ema_kasper/ema.py exists)')
        if not args.no_tests:
            run_tests(repo)
        return 0

    if args.check:
        print('[*] check mode: would install the patch here')
        return 0

    files_dir = installer_dir / FILES_DIR
    if not copy_payload(repo, files_dir):
        print('[-] install failed')
        return 1

    # No pip install needed: the patch adds a plain package at the
    # repo root; all commands run from the repo root (python
    # maeda-ema-kasper.py ... / import ema_kasper).
    print()
    print('[+] Maeda -> EMA (Kasper) patch installed successfully!')
    print()
    print('Quick test:')
    print(f'    cd {repo}')
    print('    python maeda-ema-kasper.py npz-to-ema '
          'maeda_params/params_0001.npz -o out/x.ema.csv')
    print('    python -c "from ema_kasper import EmaExtractor, '
          'is_vlam_available; '
          'print(\'vlam:\', is_vlam_available())"')

    if not args.no_tests:
        print()
        if not run_tests(repo):
            print()
            print('[!] tests failed, but files were installed.')
            print('    Most likely cause: numpy/pytest/tslearn not '
                  'installed for this interpreter.')
            return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
