"""PreToolUse integrity guard for hyperdem.

Enforces:
1. results/ledger.jsonl is strictly append-only.
2. docs/specs/*.md with status: LOCKED are immutable.
3. docs/adr/*.md with status: accepted or rejected are immutable.
4. No weights_only=False in src/hyperdem/.
5. D-drive isolation: blocks project writes targeting C:\\ and blocks uv/pip/pre-commit/hf
   commands missing D:\\ cache/TEMP redirection.

Pure Python 3.13 stdlib, zero network calls, JSON-only stdout.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

FRONTMATTER_KV_RE = re.compile(r"^([A-Za-z0-9_]+)\s*:\s*(.+?)\s*$")
PATH_ARG_KEYS = ("Path", "TargetFile", "path", "target_file", "file_path", "FilePath")
CONTENT_ARG_KEYS = ("Content", "Replacement", "content", "replacement")

DESTRUCTIVE_RE = re.compile(
    r"(?:^|[;&|\s\"'`(])(?:rm|del|erase|rmdir|remove-item|clear-content|set-content|truncate)(?:\s|$)",
    re.IGNORECASE,
)
CACHE_TOOL_RE = re.compile(
    r"(?:^|[;&|\s\"'`(])(?:uv|pip|pip3|pre-commit|huggingface-cli|hf)(?:\s|$)",
    re.IGNORECASE,
)
ENV_BOOTSTRAP_RE = re.compile(
    r"(?:scripts[\\/]env\.ps1|UV_CACHE_DIR\s*=\s*[\"']?D:)", re.IGNORECASE
)
WEIGHTS_ONLY_FALSE_RE = re.compile(r"weights_only\s*=\s*False")


def _norm(path: Path) -> str:
    return os.path.normcase(str(path.resolve()))


def _is_within(target: Path, parent: Path) -> bool:
    try:
        Path(_norm(target)).relative_to(Path(_norm(parent)))
        return True
    except ValueError:
        return False


def _resolve_root(payload: dict[str, Any]) -> Path:
    vals = payload.get("workspacePaths")
    if isinstance(vals, list):
        for entry in vals:
            if isinstance(entry, str) and Path(entry).exists():
                return Path(entry).resolve()
    cwd_val = payload.get("cwd")
    if isinstance(cwd_val, str) and Path(cwd_val).exists():
        return Path(cwd_val).resolve()
    return Path(__file__).resolve().parents[2]


def _resolve_target(raw_path: str, root: Path, cwd: Path | None) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate.resolve()
    if cwd is not None:
        cwd_candidate = (cwd / candidate).resolve()
        if cwd_candidate.exists() or _is_within(cwd_candidate, root):
            return cwd_candidate
    return (root / candidate).resolve()


def _read_status(path: Path, max_lines: int = 40) -> str | None:
    if not path.is_file():
        return None
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[:max_lines]
    except OSError:
        return None
    if not lines or lines[0].strip() != "---":
        return None
    for line in lines[1:]:
        s = line.strip()
        if s == "---":
            return None
        if not s or s.startswith("#"):
            continue
        m = FRONTMATTER_KV_RE.match(s)
        if m and m.group(1).strip().lower() == "status":
            return m.group(2).split("#", 1)[0].strip().strip("\"'").upper()
    return None


def _allow() -> dict[str, Any]:
    return {"decision": "allow"}


def _deny(reason: str) -> dict[str, Any]:
    return {"decision": "deny", "reason": reason}


def _check_file_tool(
    tool_name: str, args: dict[str, Any], root: Path, cwd: Path | None
) -> dict[str, Any]:
    raw_path: str | None = None
    for k in PATH_ARG_KEYS:
        val = args.get(k)
        if isinstance(val, str) and val.strip():
            raw_path = val.strip()
            break
    if raw_path is None:
        return _allow()

    target = _resolve_target(raw_path, root, cwd)

    # Enforce D-drive isolation for all workspace writes (allow Antigravity brain scratch/artifacts)
    target_str = str(target)
    if (
        target_str.upper().startswith("C:\\")
        and ".gemini\\antigravity\\brain" not in target_str.lower()
    ):
        return _deny(
            f"D-Drive Isolation Policy: Refusing write to C: path '{target}'. "
            "All project files, caches, checkpoints, and outputs must reside strictly on D:\\QMLA."
        )

    ledger_path = (root / "results" / "ledger.jsonl").resolve()
    if _norm(target) == _norm(ledger_path):
        is_append = (
            tool_name in {"write_file", "write_to_file"}
            and args.get("Append") is True
            and args.get("Overwrite") is not True
        )
        if is_append:
            return _allow()
        return _deny(
            "Integrity Lock: results/ledger.jsonl is strictly append-only. "
            "Use hyperdem.evaluation.ledger.LedgerWriter or Append=True."
        )

    specs_dir = (root / "docs" / "specs").resolve()
    if (
        _is_within(target, specs_dir)
        and target.suffix.lower() == ".md"
        and _read_status(target) == "LOCKED"
    ):
        return _deny(
            f"Integrity Lock: Spec '{target.name}' has status: LOCKED and is immutable. "
            "Propose an ADR or increment spec version in a new amendment."
        )

    adr_dir = (root / "docs" / "adr").resolve()
    if _is_within(target, adr_dir) and target.suffix.lower() == ".md":
        status = _read_status(target)
        if status in {"ACCEPTED", "REJECTED"}:
            return _deny(
                f"Integrity Lock: ADR '{target.name}' has status: {status} and is immutable. "
                "Create a new superseding ADR instead of rewriting history."
            )

    src_dir = (root / "src").resolve()
    if _is_within(target, src_dir) and target.suffix.lower() == ".py":
        for ck in CONTENT_ARG_KEYS:
            body = args.get(ck)
            if isinstance(body, str) and WEIGHTS_ONLY_FALSE_RE.search(body):
                return _deny(
                    "Security Policy: weights_only=False is forbidden in src/. "
                    "Use safetensors + weights_only=True optimizer tensors."
                )

    return _allow()


def _check_command(args: dict[str, Any]) -> dict[str, Any]:
    cmd = args.get("CommandLine") or args.get("command") or ""
    if not isinstance(cmd, str) or not cmd.strip():
        return _allow()

    # Protect ledger/specs/ADRs from destructive shell edits
    if "ledger.jsonl" in cmd.lower() and (
        DESTRUCTIVE_RE.search(cmd) or (">" in cmd and ">>" not in cmd)
    ):
        return _deny(
            "Integrity Lock: Destructive/overwrite shell operations on results/ledger.jsonl "
            "are blocked."
        )

    # Enforce D-drive cache isolation on uv/pip/pre-commit/hf invocations
    if CACHE_TOOL_RE.search(cmd):
        env_uv = os.environ.get("UV_CACHE_DIR", "").upper()
        env_tmp = os.environ.get("TEMP", "").upper()
        if not (
            env_uv.startswith("D:") and env_tmp.startswith("D:")
        ) and not ENV_BOOTSTRAP_RE.search(cmd):
            return _deny(
                "D-Drive Isolation Policy: Prefix uv/pip/pre-commit/hf commands with "
                "'. .\\scripts\\env.ps1;' so caches and TEMP never write to C:."
            )

    return _allow()


def main() -> int:
    try:
        raw = sys.stdin.read()
        payload: dict[str, Any] = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        payload = {}

    root = _resolve_root(payload)
    cwd_raw = payload.get("cwd")
    cwd = Path(cwd_raw).resolve() if isinstance(cwd_raw, str) and cwd_raw.strip() else None
    tool_name = str(payload.get("toolName") or payload.get("tool_name") or "")
    args = payload.get("toolInput") or payload.get("arguments") or {}
    if not isinstance(args, dict):
        args = {}

    if tool_name == "run_command":
        decision = _check_command(args)
    elif tool_name in {
        "write_file",
        "write_to_file",
        "edit_file",
        "replace_file_content",
        "multi_replace_file_content",
    }:
        decision = _check_file_tool(tool_name, args, root, cwd)
    else:
        decision = _allow()

    print(json.dumps(decision))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
