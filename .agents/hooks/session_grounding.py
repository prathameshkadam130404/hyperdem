"""SessionStart hook injecting live hyperdem state, ADR counts, and D-drive policy."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

FRONTMATTER_KV_RE = re.compile(r"^([A-Za-z0-9_]+)\s*:\s*(.+?)\s*$")


def _resolve_root(payload: dict[str, Any]) -> Path:
    for key in ("workspacePaths",):
        vals = payload.get(key)
        if isinstance(vals, list):
            for entry in vals:
                if isinstance(entry, str) and Path(entry).exists():
                    return Path(entry).resolve()
    cwd_val = payload.get("cwd")
    if isinstance(cwd_val, str) and Path(cwd_val).exists():
        return Path(cwd_val).resolve()
    return Path(__file__).resolve().parents[2]


def _parse_frontmatter(path: Path, max_lines: int = 40) -> dict[str, str]:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[:max_lines]
    except OSError:
        return {}
    if not lines or lines[0].strip() != "---":
        return {}
    out: dict[str, str] = {}
    for line in lines[1:]:
        s = line.strip()
        if s == "---":
            return out
        if not s or s.startswith("#"):
            continue
        m = FRONTMATTER_KV_RE.match(s)
        if m:
            out[m.group(1).strip().lower()] = m.group(2).strip().strip("\"'")
    return {}


def _git_info(root: Path) -> str:
    git_exe = shutil.which("git")
    if git_exe is None:
        return "git-unavailable"
    try:
        res = subprocess.run(
            [git_exe, "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        branch = res.stdout.strip() if res.returncode == 0 else "uninitialized"
        sha_res = subprocess.run(
            [git_exe, "rev-parse", "--short", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        sha = sha_res.stdout.strip() if sha_res.returncode == 0 else "none"
        return f"{branch}@{sha}"
    except OSError:
        return "git-unavailable"


def main() -> int:
    try:
        raw = sys.stdin.read()
        payload: dict[str, Any] = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        payload = {}

    root = _resolve_root(payload)
    state_path = root / "docs" / "STATE.md"
    phase = "UNKNOWN"
    milestone = "UNKNOWN"
    if state_path.is_file():
        for line in state_path.read_text(encoding="utf-8", errors="replace").splitlines():
            clean = line.strip()
            low = clean.lower()
            if low.startswith("- **current phase**:"):
                phase = clean.split(":", 1)[1].strip()
            elif low.startswith("- **active milestone**:"):
                milestone = clean.split(":", 1)[1].strip()

    adr_dir = root / "docs" / "adr"
    accepted_adrs = 0
    rejected_adrs = 0
    if adr_dir.is_dir():
        for md in adr_dir.glob("*.md"):
            if md.name.startswith(("0000", "INDEX")):
                continue
            status = _parse_frontmatter(md).get("status", "").lower()
            if status == "accepted":
                accepted_adrs += 1
            elif status == "rejected":
                rejected_adrs += 1

    ledger_path = root / "results" / "ledger.jsonl"
    ledger_rows = 0
    if ledger_path.is_file():
        ledger_rows = sum(
            1
            for ln in ledger_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.strip()
        )

    brief = (
        f"[hyperdem grounding] git={_git_info(root)} | phase={phase} | "
        f"milestone={milestone} | ADRs={accepted_adrs} accepted, {rejected_adrs} rejected | "
        f"ledger_rows={ledger_rows} | D-drive cache: source scripts/env.ps1 before uv."
    )
    print(json.dumps({"additionalContext": brief}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
