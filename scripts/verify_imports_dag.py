"""AST-based static check enforcing the strict acyclic import DAG inside src/hyperdem/."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

# Layer ranks: imports may only point strictly downward (from higher rank -> lower rank)
# exceptions(0), config(0) -> dem(1) -> data(2), nn(2) -> artifacts(3) -> training(4), inference(4)
# -> sinter(5) -> evaluation(6) -> cli(7)
LAYER_RANK: dict[str, int] = {
    "exceptions": 0,
    "config": 0,
    "dem": 1,
    "data": 2,
    "nn": 2,
    "artifacts": 3,
    "training": 4,
    "inference": 4,
    "sinter": 5,
    "evaluation": 6,
    "cli": 7,
}

# Explicit cross-branch prohibitions within the same tier or forbidden external imports
FORBIDDEN_PAIRWISE: set[tuple[str, str]] = {
    ("data", "nn"),
    ("nn", "data"),
    ("training", "inference"),
    ("inference", "training"),
}


def _module_layer(rel_parts: tuple[str, ...]) -> str | None:
    if not rel_parts:
        return None
    head = rel_parts[0]
    if head.endswith(".py"):
        head = head[:-3]
    if head == "__init__":
        return None
    return head


def _imported_hyperdem_layers(tree: ast.AST) -> set[str]:
    layers: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] == "hyperdem" and len(parts) > 1:
                    layers.add(parts[1])
        elif isinstance(node, ast.ImportFrom) and node.module:
            parts = node.module.split(".")
            if parts[0] == "hyperdem" and len(parts) > 1:
                layers.add(parts[1])
    return layers


def _check_nn_sinter_isolation(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "sinter" or alias.name.startswith("sinter."):
                    return False
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and (node.module == "sinter" or node.module.startswith("sinter."))
        ):
            return False
    return True


def main() -> int:
    src_pkg = Path("src/hyperdem").resolve()
    if not src_pkg.is_dir():
        print(f"ERROR: Package directory not found: {src_pkg}", file=sys.stderr)
        return 1

    violations: list[str] = []
    checked_files = 0
    for py_file in sorted(src_pkg.rglob("*.py")):
        checked_files += 1
        rel = py_file.relative_to(src_pkg)
        src_layer = _module_layer(rel.parts)
        if src_layer is None:
            continue
        if src_layer not in LAYER_RANK:
            violations.append(f"{rel}: unknown subpackage '{src_layer}' not in LAYER_RANK")
            continue

        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        if src_layer == "nn" and not _check_nn_sinter_isolation(tree):
            violations.append(f"{rel}: nn/ must NEVER import sinter")

        src_rank = LAYER_RANK[src_layer]
        for target_layer in sorted(_imported_hyperdem_layers(tree)):
            if target_layer not in LAYER_RANK:
                violations.append(f"{rel}: imports unknown subpackage '{target_layer}'")
                continue
            if target_layer == src_layer:
                continue
            target_rank = LAYER_RANK[target_layer]
            if target_rank > src_rank:
                violations.append(
                    f"{rel}: upward import {src_layer}(rank {src_rank}) -> "
                    f"{target_layer}(rank {target_rank})"
                )
            elif (src_layer, target_layer) in FORBIDDEN_PAIRWISE:
                violations.append(
                    f"{rel}: forbidden cross-branch import {src_layer} -> {target_layer}"
                )

    if violations:
        for v in violations:
            print(f"DAG VIOLATION: {v}", file=sys.stderr)
        return 1

    print(f"OK: Verified acyclic import DAG across {checked_files} files in src/hyperdem/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
