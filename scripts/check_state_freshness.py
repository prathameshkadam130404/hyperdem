"""CI check enforcing docs/STATE.md line budget (<= 200 lines) and required sections."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REQUIRED_SECTIONS = (
    "## Phase Checklist",
    "## Verified Metrics Snapshot",
    "## Open Blockers & Risks",
    "## Exact Next Command & Entrypoint",
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate docs/STATE.md freshness and line budget."
    )
    parser.add_argument("--state", type=Path, default=Path("docs/STATE.md"))
    parser.add_argument("--max-lines", type=int, default=200)
    args = parser.parse_args()

    state_path = args.state.resolve()
    if not state_path.is_file():
        print(f"ERROR: Missing state file: {state_path}", file=sys.stderr)
        return 1

    text = state_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if len(lines) > args.max_lines:
        print(
            f"ERROR: {state_path} has {len(lines)} lines (max {args.max_lines}).",
            file=sys.stderr,
        )
        return 1

    missing = [sec for sec in REQUIRED_SECTIONS if sec not in text]
    if missing:
        print(f"ERROR: {state_path} missing required sections: {missing}", file=sys.stderr)
        return 1

    print(f"OK: {state_path} valid ({len(lines)}/{args.max_lines} lines).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
