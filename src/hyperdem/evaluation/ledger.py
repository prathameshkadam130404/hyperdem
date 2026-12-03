"""Pydantic-validated append-only JSONL experiment & benchmark ledger."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class LedgerEntry(BaseModel):
    """Schema for one immutable row in ``results/ledger.jsonl``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "1.0"
    run_id: str = Field(min_length=1)
    timestamp_utc: str = Field(min_length=1)
    kind: Literal["train", "eval", "ablation", "baseline", "theorem", "negative_result", "crash"]
    git_sha: str = Field(min_length=1)
    git_dirty: bool
    config_hash: str = Field(min_length=1)
    dem_hash: str = Field(min_length=1)
    seed: int = Field(ge=0)
    hardware: dict[str, Any] = Field(default_factory=dict)
    vram_peak_mb: float | None = Field(default=None, ge=0.0)
    shots: int = Field(ge=0)
    errors: int = Field(ge=0)
    ler: float | None = Field(default=None, ge=0.0, le=1.0)
    ci95_wilson: tuple[float, float] | None = None
    ci95_clopper_pearson: tuple[float, float] | None = None
    throughput_shots_per_s: float | None = Field(default=None, ge=0.0)
    artifact_sha256: str | None = None
    gate_id: str | None = None
    gate_passed: bool | None = None
    supersedes_run_id: str | None = None
    notes: str = ""


class LedgerWriter:
    """Strictly append-only writer for ``results/ledger.jsonl``."""

    def __init__(self, ledger_path: Path | str) -> None:
        self._path = Path(ledger_path)

    @property
    def path(self) -> Path:
        """Return target JSONL ledger path."""
        return self._path

    def append(self, entry: LedgerEntry) -> None:
        """Validate and append one ``LedgerEntry`` line without modifying prior rows."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        line = entry.model_dump_json() + "\n"
        with self._path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line)
            handle.flush()

    @staticmethod
    def export_schema(schema_path: Path | str) -> None:
        """Write JSON Schema for ``LedgerEntry`` to ``schema_path``."""
        target = Path(schema_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        schema = LedgerEntry.model_json_schema()
        target.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
