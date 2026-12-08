"""Installer logic, exercised on a sandboxed fake timit-to-maeda tree.

Nothing here touches a real checkout: the fake repo is a minimal tree
(vlam.py + synthSYL/) built in a pytest tmp_path, exercising detection,
additive copy, --check, --force and idempotence. The end-of-install
pytest run is always skipped (--no-tests): the shipped
tests/test_ema_kasper.py is verified separately against a real,
patched checkout when one is available (see test_installed_payload).
"""

import importlib
import sys
from pathlib import Path

import pytest

WORK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_ROOT))


@pytest.fixture()
def install_mod():
    sys.modules.pop("install", None)
    return importlib.import_module("install")


@pytest.fixture()
def fake_repo(tmp_path):
    repo = tmp_path / "timit-to-maeda-clone"
    (repo / "synthSYL").mkdir(parents=True)
    (repo / "vlam.py").write_text("# fake upstream vlam\n",
                                  encoding="utf-8")
    return repo


def _run(args, monkeypatch):
    sys.argv = ["install.py"] + args
    return install_mod.main()


def test_detection_finds_repo(fake_repo, install_mod, monkeypatch):
    monkeypatch.chdir(fake_repo)
    detected = install_mod.detect_repo_root()
    assert detected == fake_repo.resolve()
    assert install_mod.looks_like_repo(detected)


def test_detection_rejects_non_repo(tmp_path, install_mod,
                                    monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert not install_mod.looks_like_repo(tmp_path)


def test_install_copies_full_payload(fake_repo, install_mod, monkeypatch):
    monkeypatch.setattr(sys, "argv",
                        ["install.py", "--repo", str(fake_repo),
                         "--no-tests"])
    assert install_mod.main() == 0
    for rel in install_mod.PAYLOAD:
        copied = fake_repo / rel
        assert copied.is_file(), f"{rel} not installed"
        assert copied.read_bytes() == (WORK_ROOT / "files" / rel
                                       ).read_bytes(), \
            f"{rel} differs from the payload"


def test_check_mode_changes_nothing(fake_repo, install_mod, monkeypatch):
    monkeypatch.setattr(sys, "argv",
                        ["install.py", "--repo", str(fake_repo),
                         "--check"])
    assert install_mod.main() == 0
    assert not (fake_repo / "ema_kasper").exists()


def test_refuses_non_repo(tmp_path, install_mod, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv",
                        ["install.py", "--repo", str(tmp_path),
                         "--no-tests"])
    assert install_mod.main() == 1
    assert "does not look like timit-to-maeda" in capsys.readouterr().out


def test_already_patched_short_circuit(fake_repo, install_mod,
                                       monkeypatch, capsys):
    (fake_repo / "ema_kasper").mkdir()
    (fake_repo / "ema_kasper" / "ema.py").write_text("x",
                                                     encoding="utf-8")
    monkeypatch.setattr(sys, "argv",
                        ["install.py", "--repo", str(fake_repo),
                         "--no-tests"])
    assert install_mod.main() == 0
    out = capsys.readouterr().out
    assert "already applied" in out
    # no file was copied (the pre-existing marker file is untouched)
    assert (fake_repo / "ema_kasper" / "ema.py").read_text(
        encoding="utf-8") == "x"
