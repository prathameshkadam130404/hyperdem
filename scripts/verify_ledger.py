"""CI verification script for strictly append-only results/ledger.jsonl."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from pydantic import ValidationError

from hyperdem.evaluation.ledger import LedgerEntry


def _git_show_file(repo_root: Path, base_ref: str, rel_path: str) -> str | None:
    git_exe = shutil.which("git") or "git"
    res = subprocess.run(
        [git_exe, "show", f"{base_ref}:{rel_path}"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return None
    return res.stdout


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify results/ledger.jsonl schema and append-only invariant."
    )
    parser.add_argument("--ledger", type=Path, default=Path("results/ledger.jsonl"))
    parser.add_argument(
        "--base",
        type=str,
        default=None,
        help="Optional git base ref for append-only diff check.",
    )
    args = parser.parse_args()

    ledger_path = args.ledger.resolve()
    if not ledger_path.is_file():
        print(f"ERROR: Ledger file not found: {ledger_path}", file=sys.stderr)
        return 1

    raw_text = ledger_path.read_text(encoding="utf-8")
    lines = [ln for ln in raw_text.splitlines() if ln.strip()]
    for idx, line in enumerate(lines, start=1):
        try:
            entry = LedgerEntry.model_validate_json(line)
        except ValidationError as exc:
            print(f"ERROR: Ledger line {idx} failed schema validation: {exc}", file=sys.stderr)
            return 1
        if entry.gate_passed and entry.git_dirty:
            print(
                f"ERROR: Ledger line {idx} ({entry.run_id}) has gate_passed=True & git_dirty=True.",
                file=sys.stderr,
            )
            return 1

    if args.base:
        repo_root = Path.cwd().resolve()
        try:
            rel_posix = ledger_path.relative_to(repo_root).as_posix()
        except ValueError:
            rel_posix = "results/ledger.jsonl"
        old_text = _git_show_file(repo_root, args.base, rel_posix)
        if old_text is not None:
            old_lines = [ln for ln in old_text.splitlines() if ln.strip()]
            if len(lines) < len(old_lines) or lines[: len(old_lines)] != old_lines:
                print(
                    f"ERROR: Append-only violation in {rel_posix} relative to {args.base}.",
                    file=sys.stderr,
                )
                return 1

    print(f"OK: {ledger_path} validated ({len(lines)} entries).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
