"""Unit tests for .agents/hooks/ engineering guards and session grounding."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _run_hook(
    script: Path,
    payload: dict[str, object],
    env_override: dict[str, str] | None = None,
) -> dict[str, object]:
    env = os.environ.copy()
    if env_override:
        env.update(env_override)
    proc = subprocess.run(  # noqa: S603
        [sys.executable, str(script)],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        env=env,
        check=True,
    )
    return json.loads(proc.stdout)  # type: ignore[no-any-return]


@pytest.mark.unit
def test_session_grounding_hook_runs_cleanly() -> None:
    root = Path(__file__).resolve().parents[2]
    res = _run_hook(root / ".agents" / "hooks" / "session_grounding.py", {"cwd": str(root)})
    assert "additionalContext" in res
    assert "[hyperdem grounding]" in str(res["additionalContext"])


@pytest.mark.unit
def test_guard_blocks_c_drive_and_unisolated_uv() -> None:
    root = Path(__file__).resolve().parents[2]
    guard = root / ".agents" / "hooks" / "guard_engineering.py"

    # Blocks C:\ project write
    d_c_write = _run_hook(
        guard,
        {
            "cwd": str(root),
            "toolName": "write_file",
            "toolInput": {"Path": "C:\\temp\\leak.py", "Content": "x = 1"},
        },
    )
    assert d_c_write["decision"] == "deny"

    # Blocks weights_only=False in src/
    d_pickle = _run_hook(
        guard,
        {
            "cwd": str(root),
            "toolName": "write_file",
            "toolInput": {
                "Path": str(root / "src" / "hyperdem" / "bad.py"),
                "Content": "torch.load(p, weights_only=False)",
            },
        },
    )
    assert d_pickle["decision"] == "deny"

    # Blocks uv without D:\ env isolation
    d_uv = _run_hook(
        guard,
        {
            "cwd": str(root),
            "toolName": "run_command",
            "toolInput": {"CommandLine": "uv sync"},
        },
        env_override={"UV_CACHE_DIR": "C:\\Users\\test\\uv", "TEMP": "C:\\Temp"},
    )
    assert d_uv["decision"] == "deny"

    # Allows uv when prefixed by scripts/env.ps1
    a_uv = _run_hook(
        guard,
        {
            "cwd": str(root),
            "toolName": "run_command",
            "toolInput": {"CommandLine": ". .\\scripts\\env.ps1; uv run pytest"},
        },
    )
    assert a_uv["decision"] == "allow"

    # Protects immutable ADR & ledger overwrite
    d_adr = _run_hook(
        guard,
        {
            "cwd": str(root),
            "toolName": "edit_file",
            "toolInput": {
                "Path": str(root / "docs" / "adr" / "0001-two-stream-tripartite-architecture.md")
            },
        },
    )
    assert d_adr["decision"] == "deny"

    d_ledger = _run_hook(
        guard,
        {
            "cwd": str(root),
            "toolName": "write_file",
            "toolInput": {"Path": str(root / "results" / "ledger.jsonl"), "Overwrite": True},
        },
    )
    assert d_ledger["decision"] == "deny"
