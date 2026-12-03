"""CLI smoke tests via Typer CliRunner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import stim
from typer.testing import CliRunner

from hyperdem.cli import app

runner = CliRunner()


@pytest.mark.unit
def test_cli_version_and_compile_dem(tmp_path: Path, rsc_d3_dem: stim.DetectorErrorModel) -> None:
    res_ver = runner.invoke(app, ["version"])
    assert res_ver.exit_code == 0
    assert "hyperdem" in res_ver.stdout

    dem_file = tmp_path / "test.dem"
    dem_file.write_text(str(rsc_d3_dem), encoding="utf-8")
    res_compile = runner.invoke(app, ["compile-dem", str(dem_file)])
    assert res_compile.exit_code == 0
    payload = json.loads(res_compile.stdout)
    assert payload["num_detectors"] == rsc_d3_dem.num_detectors
    assert len(payload["dem_topology_sha256"]) == 64


@pytest.mark.unit
def test_cli_inspect_ckpt_and_verify_ledger(rsc_d3_artifact: Path, tmp_path: Path) -> None:
    res_ckpt = runner.invoke(app, ["inspect-ckpt", str(rsc_d3_artifact)])
    assert res_ckpt.exit_code == 0
    data = json.loads(res_ckpt.stdout)
    assert data["manifest"]["architecture"] == "prior_baseline"

    empty_ledger = tmp_path / "ledger.jsonl"
    empty_ledger.write_text("", encoding="utf-8")
    res_ledger = runner.invoke(app, ["verify-ledger", "--ledger-path", str(empty_ledger)])
    assert res_ledger.exit_code == 0
