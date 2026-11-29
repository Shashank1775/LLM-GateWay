"""Build the native pieces.

    python scripts/build_native.py           # everything
    python scripts/build_native.py edge      # just bin/edge (Go)
    python scripts/build_native.py walstore  # just the C++ WAL extension

* edge: `go build` of edge/ into bin/edge. Only the Go standard library, so
  no module downloads and the build works offline.
* walstore: native/walstore/walstore.cpp -> llmgw/native/walstore.<abi>.so,
  C++17 -O2, via pybind11.setup_helpers. pybind11 is header-only, so the only
  thing linked is the C++ standard library.

Each builder raises NativeBuildError with an actionable message when its
toolchain is missing, so scripts/cluster.py can show it instead of a traceback.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import sysconfig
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


WALSTORE_SRC = "native/walstore/walstore.cpp"
NATIVE_PKG = ROOT / "llmgw" / "native"


def walstore_path() -> Path | None:
    """The built extension for *this* interpreter (the suffix encodes the Python version and platform)."""
    p = NATIVE_PKG / ("walstore" + sysconfig.get_config_var("EXT_SUFFIX"))
    return p if p.exists() else None


def build_walstore() -> Path:
    try:
        import pybind11
    except ImportError:
        raise NativeBuildError("the WAL extension needs pybind11: pip install -r requirements.txt")
    cxx = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        raise NativeBuildError("no C++ compiler found. Install one (macOS: `xcode-select --install`; "
                               "Debian/Ubuntu: `apt install g++`), then run: python scripts/build_native.py walstore")
    try:
        import setuptools  # noqa: F401
    except ImportError:
        return _build_walstore_direct(cxx, pybind11.get_include())
    return _build_walstore_setuptools()


def _build_walstore_setuptools() -> Path:
    # The standard route: pybind11's helper sets the right flags for this
    # platform (visibility, -undefined dynamic_lookup on macOS, the deployment
    # target) and the right file name for this interpreter.
    from pybind11.setup_helpers import Pybind11Extension, build_ext
    from setuptools import Distribution

    ext = Pybind11Extension("llmgw.native.walstore", [WALSTORE_SRC], cxx_std=17, extra_compile_args=["-O2"])
    dist = Distribution({"name": "llmgw-native", "ext_modules": [ext], "cmdclass": {"build_ext": build_ext}})
    dist.script_args = ["build_ext", "--inplace", "--build-temp", str(ROOT / "build" / "walstore")]
    cwd = os.getcwd()
    os.chdir(ROOT)  # --inplace writes relative to the package layout
    try:
        dist.parse_command_line()
        dist.run_commands()
    except BaseException as e:  # distutils reports compile errors as SystemExit / CompileError
        raise NativeBuildError(f"compiling the WAL extension failed: {e}")
    finally:
        os.chdir(cwd)
    built = walstore_path()
    if built is None:
        raise NativeBuildError("the WAL build finished but produced no extension module")
    return built


def _build_walstore_direct(cxx: str, pybind_include: str) -> Path:
    # Same flags as the setuptools route, for environments without setuptools
    # (Python 3.12+ venvs no longer include it).
    out = NATIVE_PKG / ("walstore" + sysconfig.get_config_var("EXT_SUFFIX"))
    cmd = [cxx, "-O2", "-std=c++17", "-shared", "-fPIC", "-fvisibility=hidden", "-Wall",
           "-I", pybind_include, "-I", sysconfig.get_paths()["include"], str(ROOT / WALSTORE_SRC), "-o", str(out)]
    if sys.platform == "darwin":
        # Python symbols are resolved from the interpreter at import time.
        cmd += ["-undefined", "dynamic_lookup"]
    else:
        cmd += ["-pthread"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise NativeBuildError(f"compiling the WAL extension failed:\n{r.stderr}")
    return out


BUILDERS = {"edge": build_edge, "walstore": build_walstore}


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
