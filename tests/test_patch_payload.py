"""Patch payload integrity: what install.py ships is complete, importable
and faithful to the documented patch (ema_kasper 2.0.0-kasper)."""

import importlib
import sys
from pathlib import Path

import pytest

WORK_ROOT = Path(__file__).resolve().parents[1]
FILES = WORK_ROOT / "files"

# install.py must ship exactly these files (install.PAYLOAD mirrors it)
EXPECTED_PAYLOAD = [
    "ema_kasper/__init__.py",
    "ema_kasper/ema.py",
    "ema_kasper/ema_writer.py",
    "ema_kasper/ema_report.py",
    "ema_kasper/ema_overlay.py",
    "ema_kasper/cli.py",
    "maeda-ema-kasper.py",
    "tests/test_ema_kasper.py",
    "docs/EMA-KASPER.md",
]


def test_payload_complete():
    """Every file declared by install.PAYLOAD exists in files/."""
    import install

    assert install.PAYLOAD == EXPECTED_PAYLOAD
    for rel in install.PAYLOAD:
        assert (FILES / rel).is_file(), f"missing payload file {rel}"


def test_payload_imports(tmp_path):
    """The shipped ema_kasper package imports cleanly from files/ and
    exposes the documented API surface."""
    sys.path.insert(0, str(FILES))
    try:
        for name in list(sys.modules):
            if name.startswith("ema_kasper"):
                del sys.modules[name]
        sys.modules.pop("ema_kasper", None)
        pkg = importlib.import_module("ema_kasper")
    finally:
        sys.path.remove(str(FILES))
    assert pkg.__version__ == "2.1.0-kasper"
    for attr in ("EmaExtractor", "EmaResult", "read_maeda_npz",
                 "write_ema", "extract_ema_from_array",
                 "is_vlam_available"):
        assert hasattr(pkg, attr), f"ema_kasper missing {attr}"


def test_payload_patch_is_additive_only():
    """The payload declares no modification of any upstream file: every
    payload path is a NEW file in a timit-to-maeda checkout (the
    upstream tree files are never in the payload)."""
    import install

    upstream_files = {"vlam.py", "ema_maeda/ema.py", "README.md",
                      "requirements.txt"}
    for rel in install.PAYLOAD:
        assert rel not in upstream_files, (
            f"{rel} is an upstream file — the patch must be purely "
            f"additive")


def test_patch_documented_calibration():
    """The corpus-calibrated tongue arc distances are the documented
    1.7 / 3.6 / 4.9 cm (channel-comparison foundation)."""
    sys.path.insert(0, str(FILES))
    try:
        sys.modules.pop("ema_kasper", None)
        ema = importlib.import_module("ema_kasper.ema")
    finally:
        sys.path.remove(str(FILES))
    arcs = dict(ema.TONGUE_ARC_CM)
    assert arcs == {"T2": 1.7, "T3": 3.6, "T4": 4.9}, \
        f"unexpected arc distances {arcs}"


@pytest.mark.parametrize("module", ["ema", "ema_writer", "ema_report",
                                    "ema_overlay", "cli"])
def test_payload_modules_compiles(module):
    """Each payload module compiles (syntax) without execution."""
    import py_compile

    py_compile.compile(str(FILES / "ema_kasper" / f"{module}.py"),
                       doraise=True)
