"""Build the native pieces.

    python scripts/build_native.py           # everything
    python scripts/build_native.py edge      # just bin/edge (Go)

* edge: `go build` of edge/ into bin/edge. Only the Go standard library, so
  no module downloads and the build works offline.

Each builder raises NativeBuildError with an actionable message when its
toolchain is missing, so scripts/cluster.py can show it instead of a traceback.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EDGE_BIN = ROOT / "bin" / "edge"


class NativeBuildError(RuntimeError):
    pass


def find_go() -> str | None:
    # Homebrew and the official installer put Go in places a non-login shell
    # (or an IDE's) might not have on PATH.
    for candidate in (shutil.which("go"), "/opt/homebrew/bin/go", "/usr/local/go/bin/go", "/usr/local/bin/go"):
        if candidate and os.access(candidate, os.X_OK):
            return candidate
    return None


def build_edge() -> Path:
    go = find_go()
    if go is None:
        raise NativeBuildError("bin/edge needs Go to build, and `go` wasn't found. Install Go "
                               "(https://go.dev/dl/ or `brew install go`), then run: python scripts/build_native.py edge")
    EDGE_BIN.parent.mkdir(exist_ok=True)
    r = subprocess.run([go, "build", "-o", str(EDGE_BIN), "."], cwd=ROOT / "edge", capture_output=True, text=True)
    if r.returncode != 0:
        raise NativeBuildError(f"go build failed:\n{r.stderr}")
    return EDGE_BIN


BUILDERS = {"edge": build_edge}


def main() -> None:
    targets = sys.argv[1:] or list(BUILDERS)
    for t in targets:
        if t not in BUILDERS:
            raise SystemExit(f"unknown target {t!r}; choose from {', '.join(BUILDERS)}")
        try:
            print(f"built {t}: {BUILDERS[t]().relative_to(ROOT)}")
        except NativeBuildError as e:
            raise SystemExit(str(e))


if __name__ == "__main__":
    main()
