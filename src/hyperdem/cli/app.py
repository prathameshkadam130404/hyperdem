"""Typer CLI entrypoints for hyperdem."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
from typing import Annotated

import stim
import typer

from hyperdem.artifacts.io import inspect_safetensors_header
from hyperdem.artifacts.manifest import ArtifactManifest
from hyperdem.dem.graph import compile_dem
from hyperdem.evaluation.ledger import LedgerEntry, LedgerWriter

app = typer.Typer(
    name="hyperdem",
    help="DEM-native neural QEC decoder CLI for Stim & Sinter.",
    no_args_is_help=True,
)


@app.command()
def version() -> None:
    """Print installed hyperdem version."""
    try:
        ver = importlib.metadata.version("hyperdem")
    except importlib.metadata.PackageNotFoundError:
        ver = "0.1.0"
    typer.echo(f"hyperdem {ver}")


@app.command("compile-dem")
def compile_dem_cmd(
    dem_path: Annotated[
        Path,
        typer.Argument(..., exists=True, dir_okay=False, help="Path to .dem file"),
    ],
    absorb_trivial_deg1: Annotated[
        bool,
        typer.Option(help="Absorb L_k=empty deg-1 faults."),
    ] = True,
) -> None:
    """Compile a Stim DEM and print tripartite graph statistics and canonical hashes."""
    dem = stim.DetectorErrorModel.from_file(dem_path)
    compiled = compile_dem(dem, absorb_trivial_deg1=absorb_trivial_deg1)
    summary = {
        "num_detectors": compiled.num_detectors,
        "num_observables": compiled.num_observables,
        "num_faults": compiled.num_faults,
        "num_absorbed_deg1": compiled.num_absorbed_deg1,
        "num_df_edges": int(compiled.df_edge_det.size),
        "num_fl_edges": int(compiled.fl_edge_fault.size),
        "dem_topology_sha256": compiled.fingerprint.dem_topology_sha256,
        "dem_exact_sha256": compiled.fingerprint.dem_exact_sha256,
    }
    typer.echo(json.dumps(summary, indent=2))


@app.command("inspect-ckpt")
def inspect_ckpt_cmd(
    artifact_dir: Annotated[
        Path,
        typer.Argument(..., exists=True, file_okay=False, help="Artifact directory"),
    ],
) -> None:
    """Inspect a hyperdem artifact manifest and safetensors header zero-copy."""
    manifest_path = artifact_dir / "manifest.json"
    if not manifest_path.is_file():
        typer.echo(f"Missing manifest.json in {artifact_dir}", err=True)
        raise typer.Exit(code=1)
    manifest = ArtifactManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    header = inspect_safetensors_header(artifact_dir / manifest.weights_file)
    typer.echo(
        json.dumps(
            {"manifest": manifest.model_dump(mode="json"), "safetensors_header": header},
            indent=2,
        )
    )


@app.command("verify-ledger")
def verify_ledger_cmd(
    ledger_path: Annotated[
        Path,
        typer.Option(help="Path to JSONL ledger"),
    ] = Path("results/ledger.jsonl"),
) -> None:
    """Validate every entry in ``results/ledger.jsonl`` against ``LedgerEntry``."""
    if not ledger_path.is_file():
        typer.echo(f"Ledger file not found: {ledger_path}", err=True)
        raise typer.Exit(code=1)
    lines = [ln for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for idx, line in enumerate(lines, start=1):
        try:
            LedgerEntry.model_validate_json(line)
        except Exception as exc:
            typer.echo(f"Invalid ledger entry at line {idx}: {exc}", err=True)
            raise typer.Exit(code=1) from exc
    typer.echo(f"Verified {len(lines)} ledger entries in {ledger_path}.")


@app.command("export-ledger-schema")
def export_ledger_schema_cmd(
    output: Annotated[
        Path,
        typer.Option(help="Output schema JSON"),
    ] = Path("results/schemas/ledger.schema.json"),
) -> None:
    """Export JSON Schema for ``LedgerEntry``."""
    LedgerWriter.export_schema(output)
    typer.echo(f"Exported ledger JSON schema to {output}.")
