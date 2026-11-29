"""Builds the container images with Nix and loads them into Docker.

The images are flake outputs (`flake.nix`): `image-cpu` is
`local-multimodal-infra:local` (controller and CPU worker) and `image-cuda` is
`local-multimodal-infra:nvidia-cuda13` (the CUDA 13 worker). Each is a
`dockerTools.streamLayeredImage` script that writes the image as a tar
stream, which goes straight into `docker load`.

With Nix on the host, the host's Nix builds them. Without it (a Docker-only
server), they are built in the official `nixos/nix` container, whose store is
kept in the Docker volume `lmi-nix-store` so later builds reuse it; the
container gets a copy of the checkout's files (tracked and untracked, not
ignored), so worktrees and uncommitted changes build too:

    python -m scripts.local.build_images                 # both images
    python -m scripts.local.build_images --image cuda    # the GPU worker only
    python -m scripts.local.build_images --in-container  # even with Nix on the host

`--substituters` adds binary caches (e.g. a closer mirror of cache.nixos.org);
HTTP(S)_PROXY / NO_PROXY are passed into the container.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .paths import repo_root

IMAGES = {"cpu": "image-cpu", "cuda": "image-cuda"}
NIX_IMAGE = "nixos/nix:2.35.6"
STORE_VOLUME = "lmi-nix-store"
# CUDA and cuDNN are unfree, so cache.nixos.org does not carry them.
CUDA_CACHE = "https://cache.nixos-cuda.org"
CUDA_CACHE_KEY = "cache.nixos-cuda.org:74DUi4Ye579gUqzH4ziL9IyiJBlDpMRn9MBN8oNan9M="
PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy")


def nix_options(substituters: list[str]) -> list[str]:
    caches = " ".join([*substituters, CUDA_CACHE])
    return [
        "--extra-experimental-features", "nix-command flakes",
        "--option", "extra-substituters", caches,
        "--option", "extra-trusted-public-keys", CUDA_CACHE_KEY,
    ]


def snapshot(dest: Path) -> None:
    """Copies the checkout's tracked and untracked (not ignored) files."""
    root = repo_root()
    listing = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=root, check=True, capture_output=True,
    ).stdout.decode()
    for name in filter(None, listing.split("\0")):
        source = root / name
        if source.is_file():
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)


def stream_command(attr: str, source: Path | None, substituters: list[str]) -> list[str]:
    """A command that builds the image and writes its tar to stdout: with the
    host's nix (`.#attr`), or in the nix container on a copy (`source`)."""
    if source is None:
        build = ["nix", *nix_options(substituters), "build", "--no-link", "--print-out-paths", f".#{attr}"]
        return ["sh", "-c", f'"$({" ".join(_quote(a) for a in build)})"']
    build = ["nix", *nix_options(substituters), "build", "--no-link", "--print-out-paths", f"path:/src#{attr}"]
    env = [arg for var in PROXY_VARS if os.environ.get(var) for arg in ("-e", var)]
    return [
        "docker", "run", "--rm", "--network", "host", *env,
        "-v", f"{STORE_VOLUME}:/nix",
        "-v", f"{source}:/src:ro", "-w", "/src",
        NIX_IMAGE, "sh", "-c", f'"$({" ".join(_quote(a) for a in build)})"',
    ]


def _quote(arg: str) -> str:
    return "'" + arg.replace("'", "'\\''") + "'"


def build_and_load(attr: str, source: Path | None, substituters: list[str]) -> None:
    command = stream_command(attr, source, substituters)
    print(f"[images] building .#{attr} ({'host nix' if source is None else 'in ' + NIX_IMAGE})", flush=True)
    with subprocess.Popen(command, stdout=subprocess.PIPE) as producer:
        loaded = subprocess.run(["docker", "load"], stdin=producer.stdout, check=False)
        producer.stdout.close()
        producer.wait()
    if producer.returncode != 0 or loaded.returncode != 0:
        raise SystemExit(f"[images] .#{attr} failed (build {producer.returncode}, docker load {loaded.returncode})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", choices=(*IMAGES, "all"), default="all")
    parser.add_argument("--in-container", action="store_true", help=f"build in {NIX_IMAGE} even if nix is installed")
    parser.add_argument("--substituters", nargs="*", default=[], help="extra binary caches")
    args = parser.parse_args(argv)
    if shutil.which("docker") is None:
        print("[images] docker is required to load the images", file=sys.stderr)
        return 1
    in_container = args.in_container or shutil.which("nix") is None
    names = list(IMAGES) if args.image == "all" else [args.image]
    with tempfile.TemporaryDirectory(prefix="lmi-image-src-") as scratch:
        source = None
        if in_container:
            source = Path(scratch)
            snapshot(source)
        for name in names:
            build_and_load(IMAGES[name], source, args.substituters)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
