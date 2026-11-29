"""Builds the Unlimited-OCR-2 custom op library (libuocr_ops.so) for Linux x86_64.

`crates/adapters/ocr/unlimited-ocr/cuda/uocr_ops.cu` is an ONNX Runtime custom
op library (domain `local.uocr`, CUDA kernels). The export script builds it
into the package; the adapter and the Python runtime register it on their
sessions.

Needs nvcc 13.x (12.x works too) and a host compiler it supports (both
`nix develop` shells set NVCC and NVCC_CCBIN). The CUDA runtime is linked
statically, so the library needs only the driver: it loads in the worker and
in the onnxruntime-gpu wheel alike. ONNX Runtime's C/C++ API headers come from the
official Microsoft.ML.OnnxRuntime NuGet package of the pinned version (its
SHA-256 is checked; GitHub no longer serves the release archives).

    python -m scripts.local.uocr_ops_build --out <dir>/libuocr_ops.so
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from .paths import repo_root

ORT_VERSION = "1.31.0"
NUGET_URL = (
    f"https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/{ORT_VERSION}/"
    f"microsoft.ml.onnxruntime.{ORT_VERSION}.nupkg"
)
NUGET_SHA256 = "7e35fdb4f5adb62f01e60798e2e5ed05108f5fbbe1cca03fbcc37903cf7c5e3b"
SOURCE = Path("crates/adapters/ocr/unlimited-ocr/cuda/uocr_ops.cu")
# Turing to Blackwell, plus PTX of the newest for later GPUs.
ARCHS = ("75", "80", "86", "89", "90", "120")


def default_cache() -> Path:
    env = os.environ.get("LMI_ORT_CACHE")
    if env:
        return Path(env)
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "local-multimodal-infra" / "ort-cache"


def ort_headers(cache: Path, dest: Path) -> Path:
    """Extracts `build/native/include/*.h` of the pinned NuGet package into `dest`."""
    package = cache / NUGET_URL.rsplit("/", 1)[1]
    data = package.read_bytes() if package.is_file() else b""
    if hashlib.sha256(data).hexdigest() != NUGET_SHA256:
        print(f"[uocr_ops] downloading {NUGET_URL}", flush=True)
        with urllib.request.urlopen(NUGET_URL, timeout=600) as response:
            data = response.read()
        digest = hashlib.sha256(data).hexdigest()
        if digest != NUGET_SHA256:
            raise SystemExit(f"[uocr_ops] SHA-256 mismatch for {NUGET_URL}: {digest} != {NUGET_SHA256}")
        cache.mkdir(parents=True, exist_ok=True)
        package.write_bytes(data)
    include = dest / "include"
    include.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name in archive.namelist():
            if name.startswith("build/native/include/") and not name.endswith("/"):
                (include / Path(name).name).write_bytes(archive.read(name))
    return include


def find_nvcc() -> str:
    nvcc = os.environ.get("NVCC") or shutil.which("nvcc")
    if not nvcc:
        raise SystemExit("[uocr_ops] nvcc not found: run in `nix develop` or set NVCC")
    return nvcc


def preflight(cache: Path | None = None) -> None:
    """Checks what `build` needs (nvcc, the ONNX Runtime headers) up front."""
    find_nvcc()
    with tempfile.TemporaryDirectory() as scratch:
        ort_headers(cache or default_cache(), Path(scratch))


def build(out: Path, cache: Path | None = None) -> Path:
    nvcc = find_nvcc()
    source = repo_root() / SOURCE
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        include = ort_headers(cache or default_cache(), Path(scratch))
        cmd = [nvcc, "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC,-fvisibility=hidden",
               "-cudart", "static", "-I", str(include)]
        cuda_home = os.environ.get("CUDA_HOME")
        if cuda_home:  # nvcc finds its headers relative to its own store path otherwise
            cmd += ["-I", str(Path(cuda_home) / "include"), "-L", str(Path(cuda_home) / "lib")]
        ccbin = os.environ.get("NVCC_CCBIN")
        if ccbin:
            cmd += ["-ccbin", ccbin]
        for arch in ARCHS:
            cmd += ["-gencode", f"arch=compute_{arch},code=sm_{arch}"]
        cmd += ["-gencode", f"arch=compute_{ARCHS[-1]},code=compute_{ARCHS[-1]}"]
        cmd += [str(source), "-o", str(out)]
        print("[uocr_ops] " + " ".join(cmd), flush=True)
        # Nix's compiler wrapper adds /nix/store runpaths; the library must
        # load on any glibc 2.34+ system with the loader's default paths.
        env = dict(os.environ, NIX_DONT_SET_RPATH="1", NIX_DONT_SET_RPATH_FOR_BUILD="1")
        env.pop("NIX_LDFLAGS", None)  # mkShell's `-rpath $out/lib`
        subprocess.run(cmd, check=True, env=env)
    print(f"[uocr_ops] wrote {out}", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="library to write (libuocr_ops.so)")
    parser.add_argument("--cache", type=Path, default=None, help="NuGet download cache (default: the ORT cache)")
    args = parser.parse_args(argv)
    if sys.platform != "linux":
        print("[uocr_ops] only Linux builds are supported", file=sys.stderr)
        return 1
    build(args.out, args.cache)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
