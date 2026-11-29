"""Fetches the pinned ONNX Runtime the services load at run time.

The worker loads ONNX Runtime dynamically (ort `load-dynamic`): the library
must sit beside the binaries or be named by ORT_DYLIB_PATH. This downloads
the pinned 1.31.0 build for this platform, checks its SHA-256 and copies the
libraries into each destination (default: target/release and target/debug).

- The official NuGet packages (flake.nix pins the same ones for the Nix shell
  and the container images):
  Microsoft.ML.OnnxRuntime (CPU) and Microsoft.ML.OnnxRuntime.Gpu.Linux /
  .Gpu.Windows (CUDA 13 builds, built with CUDA 13.0; they need cuBLAS 13,
  cuRAND 10, cuDNN 9 for CUDA 13 and a driver for CUDA 13, 580+). On Windows
  put a CUDA 13 runtime and cuDNN 9 (cu13) on PATH. GitHub no longer serves the
  release archives (github.com/microsoft/onnxruntime answers 404 since
  November 2026).
- The libraries are also accepted as an extracted copy:
  ``<cache>/<package name without .nupkg>/`` or ``--from-dir DIR`` holding
  them, each checked against its own SHA-256.

    python -m scripts.local.fetch_onnxruntime [--cpu] [--dest DIR ...] [--cache DIR] [--from-dir DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import platform
import shutil
import sys
import tarfile
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from .paths import repo_root

ORT_VERSION = "1.31.0"


@dataclass(frozen=True)
class Package:
    url: str
    sha256: str
    # Member path suffixes to extract (matched against archive names).
    members: tuple[str, ...]
    # SHA-256 of each extracted library, for an unpacked copy of the archive.
    extracted: tuple[tuple[str, str], ...] = ()


NUGET = "https://api.nuget.org/v3-flatcontainer"


def nuget(package: str) -> str:
    package = package.lower()
    return f"{NUGET}/{package}/{ORT_VERSION}/{package}.{ORT_VERSION}.nupkg"


CPU_PACKAGE = nuget("Microsoft.ML.OnnxRuntime")
CPU_SHA256 = "7e35fdb4f5adb62f01e60798e2e5ed05108f5fbbe1cca03fbcc37903cf7c5e3b"
PACKAGES = {
    ("Windows", "cuda"): Package(
        nuget("Microsoft.ML.OnnxRuntime.Gpu.Windows"),
        "6ef71832859a6fa1cdbd51d36be301641b6de609c72a2ab206b32f6cc209959d",
        (
            "runtimes/win-x64/native/onnxruntime.dll",
            "runtimes/win-x64/native/onnxruntime_providers_shared.dll",
            "runtimes/win-x64/native/onnxruntime_providers_cuda.dll",
        ),
        (
            ("onnxruntime.dll", "00a206c08241370fdc363887428238fab1d926e9eef2539751c07c6e26059f01"),
            ("onnxruntime_providers_shared.dll", "389a67bd9dd3a2647ad51392fce073a7886466344da43250ff24f9df89f8201c"),
            ("onnxruntime_providers_cuda.dll", "198309952e14aefc28c155de035df3e8c10252defb49b65a65ab122362e9e293"),
        ),
    ),
    ("Windows", "cpu"): Package(
        CPU_PACKAGE,
        CPU_SHA256,
        ("runtimes/win-x64/native/onnxruntime.dll", "runtimes/win-x64/native/onnxruntime_providers_shared.dll"),
        (
            ("onnxruntime.dll", "0c42dc4e278f0968fdf9ebf1b1e54a74c657a9942e70803e453c91993451cf4c"),
            ("onnxruntime_providers_shared.dll", "e45d471ea2a842b268c51291b96d53568b0dae10807f43d1fb7dc0eb84e83723"),
        ),
    ),
    ("Linux", "cuda"): Package(
        nuget("Microsoft.ML.OnnxRuntime.Gpu.Linux"),
        "7cd256a2b6a0713a55bbb7f60b175ff004d462d56a07572a15a2ed07456514d7",
        (
            "runtimes/linux-x64/native/libonnxruntime.so",
            "runtimes/linux-x64/native/libonnxruntime_providers_shared.so",
            "runtimes/linux-x64/native/libonnxruntime_providers_cuda.so",
        ),
        (
            ("libonnxruntime.so", "7a7a2cfec3da75774dd8116e6a31fe466b46f5f6901e3fa87350d9391a840bfa"),
            ("libonnxruntime_providers_shared.so", "c6a12593396095f5670160e284c35d1700b7708cf3037b7042e2a5200ccae772"),
            ("libonnxruntime_providers_cuda.so", "5ea2ec896db647cd9bb1ab08e943cda07d497975b6d6b967a2bd88b8a1303f00"),
        ),
    ),
    ("Linux", "cpu"): Package(
        CPU_PACKAGE,
        CPU_SHA256,
        ("runtimes/linux-x64/native/libonnxruntime.so", "runtimes/linux-x64/native/libonnxruntime_providers_shared.so"),
        (
            ("libonnxruntime.so", "469849977cb60744ea160927e1a3a0643fd4c55c0aff743251c6d293402e334e"),
            ("libonnxruntime_providers_shared.so", "086ec1d5388f64153d9c63470d126693db9a182c8ce236d3a1119068471b8a0d"),
        ),
    ),
}


def download(package: Package, cache: Path) -> bytes:
    path = cache / package.url.rsplit("/", 1)[1]
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == package.sha256:
        return path.read_bytes()
    cache.mkdir(parents=True, exist_ok=True)
    url = package.url
    data = b""
    attempts = 6
    for attempt in range(1, attempts + 1):
        print(f"[ort] downloading {url}")
        try:
            with urllib.request.urlopen(url, timeout=600) as response:
                data = response.read()
            break
        except OSError as exc:
            if attempt == attempts:
                raise SystemExit(f"[ort] download failed: {exc}") from exc
            print(f"[ort] retrying in {5 * attempt} s after: {exc}")
            time.sleep(5 * attempt)
    digest = hashlib.sha256(data).hexdigest()
    if digest != package.sha256:
        raise SystemExit(f"[ort] SHA-256 mismatch for {url}: {digest} != {package.sha256}")
    path.write_bytes(data)
    return data


def extract(package: Package, data: bytes) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    if package.url.endswith((".nupkg", ".zip", ".whl")):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for name in archive.namelist():
                if name in package.members:
                    files[Path(name).name] = archive.read(name)
    else:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            for member in archive.getmembers():
                if member.isfile() and any(member.name.endswith(m) for m in package.members):
                    files[Path(member.name).name] = archive.extractfile(member).read()
    missing = [m for m in package.members if Path(m).name not in files]
    if missing:
        raise SystemExit(f"[ort] {package.url} lacks {missing}")
    return files


def archive_stem(package: Package) -> str:
    name = package.url.rsplit("/", 1)[1]
    for suffix in (".nupkg", ".tgz", ".zip"):
        name = name.removesuffix(suffix)
    return name


def from_extracted(package: Package, directory: Path) -> dict[str, bytes]:
    """The libraries of an unpacked archive, each checked against its pin."""
    if not package.extracted:
        raise SystemExit(f"[ort] no per-file pins for {package.url}; an extracted copy cannot be checked")
    files: dict[str, bytes] = {}
    for name, digest in package.extracted:
        path = directory / name
        if not path.is_file():
            raise SystemExit(f"[ort] {path} is missing")
        data = path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != digest:
            raise SystemExit(f"[ort] SHA-256 mismatch for {path}: {actual} != {digest}")
        files[name] = data
    print(f"[ort] using the extracted libraries in {directory}")
    return files


def install(files: dict[str, bytes], dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        target = dest / name
        # Never write through a link (e.g. one into a download cache).
        if target.is_symlink() or target.exists():
            target.unlink()
        target.write_bytes(data)
        print(f"[ort] {target}")
    if "libonnxruntime.so" in files:
        # Its soname, for a loader that asks for it.
        link = dest / "libonnxruntime.so.1"
        if link.is_symlink() or link.exists():
            link.unlink()
        shutil.copyfile(dest / "libonnxruntime.so", link)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cpu", action="store_true", help="the CPU-only build")
    parser.add_argument(
        "--dest",
        action="append",
        type=Path,
        help="directory to copy the libraries into (repeatable; default target/release and target/debug)",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=None,
        help="download cache (default target/ort-cache); an archive already there is used if its digest matches",
    )
    parser.add_argument(
        "--from-dir",
        type=Path,
        default=None,
        help="directory with the already extracted libraries (checked file by file) instead of the archive",
    )
    args = parser.parse_args(argv)
    system = platform.system()
    key = (system, "cpu" if args.cpu else "cuda")
    if key not in PACKAGES or platform.machine().lower() not in ("amd64", "x86_64"):
        print(f"[ort] no pinned ONNX Runtime for {system} {platform.machine()}", file=sys.stderr)
        return 1
    root = repo_root()
    package = PACKAGES[key]
    cache = args.cache or root / "target" / "ort-cache"
    unpacked = cache / archive_stem(package)
    if args.from_dir is not None:
        files = from_extracted(package, args.from_dir)
    elif package.extracted and unpacked.is_dir():
        files = from_extracted(package, unpacked)
    else:
        try:
            files = extract(package, download(package, cache))
        except SystemExit as error:
            if not package.extracted:
                raise
            raise SystemExit(f"{error}\n[ort] or put the extracted libraries in {unpacked} (or pass --from-dir)") from None
    for dest in args.dest or [root / "target" / "release", root / "target" / "debug"]:
        install(files, dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
