"""Regression checks for the standalone certificate-verifier entry points."""

import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
TEMPORAL = ROOT / "research/temporal_channel"
SCAN_CASES = {
    "coset128_T4", "coset128_T8", "coset128_T12", "coset128_T16",
    "coset128_T20", "coset128_T24",
    "lp20_T4", "lp20_T8", "lp20_T12", "lp20_T16", "lp20_T20", "lp20_T24",
    "mitten540_T4", "mitten540_T8", "mitten540_T12", "mitten540_T16",
    "mitten540_T18", "mitten540_T20", "mitten540_T24",
}
UNIT_CASES = SCAN_CASES | {
    "bb144_T12", "bb72_T6", "original_coset128_T12", "original_kasai_T12",
    "original_lp20_T20", "original_mitten540_T18",
}
VERIFIERS = [
    ("scan/verify.py", "certificates", SCAN_CASES),
    ("scan/verify_signed.py", "signed", SCAN_CASES),
    ("memory/verify.py", "certificates", UNIT_CASES),
]


def run_verifier(tmp_path, relative, folder, cases, optimize):
    script = tmp_path / relative
    script.parent.mkdir(parents=True)
    shutil.copyfile(TEMPORAL / relative, script)
    inventory = script.parent / folder
    inventory.mkdir()
    for case in cases:
        directory = inventory / case
        directory.mkdir()
    # Execute by absolute path from outside the script directory.
    command = [sys.executable, "-B"]
    if optimize:
        command.append("-O")
    command.append(str(script))
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0
    assert not result.stdout.strip()
    assert not list(script.parent.glob("*verification.json"))
    return result


@pytest.mark.parametrize("relative,folder,expected", VERIFIERS)
@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("change", ["empty", "missing", "extra", "replacement"])
def test_incomplete_inventory_fails_before_verification(
    tmp_path, relative, folder, expected, optimize, change
):
    cases = set(expected)
    if change == "empty":
        cases.clear()
    if change in {"missing", "replacement"}:
        cases.remove("coset128_T12")
    if change in {"extra", "replacement"}:
        cases.add("unexpected_T12")
    result = run_verifier(tmp_path, relative, folder, cases, optimize)
    assert "inventory mismatch" in result.stderr
    if change in {"empty", "missing", "replacement"}:
        assert "coset128_T12" in result.stderr
    if change in {"extra", "replacement"}:
        assert "unexpected_T12" in result.stderr


@pytest.mark.parametrize("relative,folder,expected", VERIFIERS)
@pytest.mark.parametrize("optimize", [False, True])
def test_complete_directories_with_missing_metadata_fail(
    tmp_path, relative, folder, expected, optimize
):
    result = run_verifier(tmp_path, relative, folder, expected, optimize)
    assert "FileNotFoundError" in result.stderr
    assert "result.json" in result.stderr


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("case,declared", [("coset128_T12", False), ("coset128_T16", True)])
def test_signed_certificate_cannot_be_reclassified(tmp_path, optimize, case, declared):
    # Call the per-case verifier so each changed flag reaches its identity gate
    # before loading graph or certificate arrays.
    renamed = tmp_path / "signed_case"
    renamed.mkdir()
    script = TEMPORAL / "scan/verify_signed.py"
    directory = renamed / case
    directory.mkdir()
    (directory / "result.json").write_text(json.dumps({"certificate": declared}))
    command = [sys.executable, "-B"]
    if optimize:
        command.append("-O")
    command.extend([
        "-c",
        "import runpy,sys; from pathlib import Path; "
        "module=runpy.run_path(sys.argv[1]); module['verify'](Path(sys.argv[2]))",
        str(script), str(directory),
    ])
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0
    assert "Signed certificate inventory mismatch" in result.stderr
    assert case in result.stderr
