#!/usr/bin/env python3
"""
CI guard: vendor lock-in and cross-namespace trust joins.

Two invariants the project cannot enforce by convention alone, because both
fail silently and both are expensive to undo:

  1. HARDWARE PORTABILITY. Vendor names (cuda/rocm/vulkan/nvidia/amd/metal/
     sycl) may appear ONLY inside genesis/backends/. Everything above the
     boundary speaks in aliases and capabilities. A single `.cuda()` outside
     that directory is how a portable engine quietly becomes an NVIDIA one.

  2. TRUST NAMESPACE SEPARATION. `source_trust` (accuracy) and
     `holder_authority` (authoritativeness-for-a-population) must never be
     joined. They mean different things: merging them silently ranks moral
     traditions by truthfulness.

Exit 1 on violation. Run in CI and pre-commit.

    python tools/lint_vendor_strings.py [root]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# Directories where vendor names are legitimate — the abstraction boundary.
ALLOWED_VENDOR_DIRS = ("genesis/backends", "tools", "tests", "docs")

VENDOR = re.compile(
    r"\b(cuda|rocm|hip|vulkan|nvidia|nvidia-smi|amd|metal|sycl|mps|"
    r"bitsandbytes|torch\.cuda|\.cuda\(\))\b",
    re.IGNORECASE,
)

# Torch/device leakage above the boundary.
DEVICE_LEAK = re.compile(r"\b(torch\.Tensor|\.to\(device|device_map|\.half\(\))")

# A query touching both trust tables in one statement.
TRUST_JOIN = re.compile(
    r"source_trust[\s\S]{0,400}?holder_authority"
    r"|holder_authority[\s\S]{0,400}?source_trust",
    re.IGNORECASE,
)

SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache"}


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _package_rel(path: Path, root: Path) -> str:
    """Path relative to the PACKAGE root, not to wherever the linter was run.

    `_vendor_allowed` matched `rel.startswith("genesis/backends/")`, so
    running this from the repository root --
    `python genesis-v2/tools/lint_vendor_strings.py .` -- prefixed every path
    with `genesis-v2/`, nothing matched the allowlist, and the linter
    reported 44 false violations including every backend file and itself.
    A guard that cries wolf from the obvious invocation gets ignored, which
    is the same as not having one.

    The package root is the directory containing `pyproject.toml` or the
    `genesis/` package; anchor on that and the answer stops depending on the
    caller's working directory.
    """
    for parent in [path.parent, *path.parents]:
        if (parent / "pyproject.toml").exists() or (parent / "genesis").is_dir():
            try:
                return path.relative_to(parent).as_posix()
            except ValueError:
                break
    return _rel(path, root)


def _vendor_allowed(rel: str) -> bool:
    return any(rel.startswith(d + "/") or rel == d for d in ALLOWED_VENDOR_DIRS)


def check(root: Path) -> list[str]:
    problems: list[str] = []

    for path in sorted(root.rglob("*.py")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        rel = _rel(path, root)
        pkg_rel = _package_rel(path, root)
        if pkg_rel == "tools/lint_vendor_strings.py":
            continue                       # this file names them by necessity

        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            problems.append(f"{rel}: unreadable ({exc})")
            continue

        # 2. Trust-namespace join — checked everywhere, including tests.
        #
        # The escape marker is LINE-SCOPED. It used to be file-wide: one
        # `lint:allow-trust-join` anywhere disabled the check for that whole
        # file forever, including violations added later. tests/
        # test_backends.py already carried one, so any real join added to
        # that 295-line file was invisible. The marker must now sit on the
        # matching line, or on the line above it.
        lines = text.splitlines()
        for match in TRUST_JOIN.finditer(text):
            lineno = text.count("\n", 0, match.start()) + 1
            # The matching line plus the three above it, so a marker can sit
            # on the line or in a short comment introducing it. Still a
            # world away from file-wide, which waved through a whole
            # 295-line file on one marker in its docstring.
            window = lines[max(0, lineno - 4):lineno + 1]
            if any("lint:allow-trust-join" in ln for ln in window):
                continue
            problems.append(
                f"{rel}:{lineno}: joins source_trust with holder_authority. "
                f"These namespaces mean different things (accuracy vs "
                f"authoritativeness-for-a-population); merging them ranks "
                f"moral traditions by truthfulness. See docs/v2/EPISTEMICS.md. "
                f"If this is genuinely not a join, put lint:allow-trust-join "
                f"on it or just above it.")

        if _vendor_allowed(pkg_rel):
            continue

        # 1. Vendor strings / device leakage above the boundary.
        for lineno, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#") or "lint:allow-vendor" in line:
                continue
            m = VENDOR.search(line)
            if m:
                problems.append(
                    f"{rel}:{lineno}: vendor string {m.group(0)!r} outside "
                    f"genesis/backends/. Callers use aliases and capabilities, "
                    f"never hardware names.")
            d = DEVICE_LEAK.search(line)
            if d:
                problems.append(
                    f"{rel}:{lineno}: device/tensor leak {d.group(0)!r} outside "
                    f"genesis/backends/. Only plain Python and numpy cross the "
                    f"boundary.")
    return problems


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    problems = check(root)
    if problems:
        print(f"FAIL: {len(problems)} portability/namespace violation(s)\n")
        for p in problems:
            print("  " + p)
        print("\nSee docs/v2/ARCHITECTURE_V2.md §2 and docs/v2/EPISTEMICS.md §3d.")
        return 1
    print("OK: no vendor strings outside backends/, no cross-namespace trust joins.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
