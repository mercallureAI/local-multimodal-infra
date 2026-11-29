# Getting started

Two services: the **controller** (API, MCP, model catalog, task scheduling;
`:17890`, MCP on `:17892`) and one or more **workers** (load the models and
run them; `:17891`). Runtime data lives in `workdir/`: models in
`workdir/models`, SQLite, uploads, results and logs in `workdir/data`. Models
are never baked into images.

## Docker

Needs Docker with Compose v2.

```bash
cp .env.example .env
```

Replace the placeholders in `.env`:

| Variable | Purpose |
| --- | --- |
| `LOCAL_WORKER_REGISTRATION_TOKEN` | shared by controller and worker |
| `LOCAL_UPLOAD_SIGNING_SECRET` | signs upload URLs (random per process if unset: old URLs fail after a restart) |
| `LOCAL_ADMIN_TOKEN` | required by the admin API and MCP (`/rpc/admin`, `/mcp/admin`) |
| `LOCAL_MCP_INFER_TOKENS` | comma-separated inference tokens; empty = inference is unauthenticated |
| `LOCAL_PUBLIC_BASE_URL` | the controller URL clients see, used in upload URLs |

The images are built with Nix from `flake.nix` (no Dockerfiles), then run by
Compose. `scripts/local/build_images.py` builds them and loads them into
Docker; on a host without Nix it builds in the official `nixos/nix` container
(the first build downloads a few GB into the Docker volume `lmi-nix-store`;
`--substituters <cache URL>` adds a closer binary cache, and HTTP(S)_PROXY is
passed through).

CPU:

```bash
python3 -m scripts.local.build_images --image cpu
docker compose up -d
curl --fail http://127.0.0.1:17890/health
```

NVIDIA GPU (Linux x86_64; NVIDIA driver for CUDA 13 (580+), NVIDIA Container Toolkit,
Compose 2.30+). Only the worker gets the GPU; the controller is the CPU image:

```bash
python3 -m scripts.local.build_images          # both images
docker compose -f docker-compose-nvidia.yml up -d
```

With Nix on the host the same images are `nix build .#image-cpu` /
`.#image-cuda`; each result is a script that writes the image:
`./result | docker load`.

`/health` says the services are up, not that a model runs on the GPU: the
worker's `lazy loading model` log line shows the providers a model uses.

**Network exposure.** The Compose files publish the controller (`17890`) and
worker (`17891`) on all interfaces and MCP (`17892`) on loopback only. For
local use change them to `127.0.0.1:17890:17890` and `127.0.0.1:17891:17891`.
`/v1/models`, `/health` and some asset routes are outside the inference token,
so protect the controller port with network access control too.

## Models

Download the published ones and export the rest; see [models](models/README.md).
For example:

```bash
curl --fail-with-body http://127.0.0.1:17890/rpc/admin \
  -H 'content-type: application/json' -H "x-local-admin-token: $LOCAL_ADMIN_TOKEN" \
  --data '{"jsonrpc":"2.0","id":1,"method":"download_model","params":{"id":"yolo11n.onnx"}}'
```

## From source

Rust 1.92 or newer. ONNX Runtime is loaded at run time (the official 1.31
build; see [implementation notes](implementation-notes.md#ort-only-boundary)),
so building needs none:

```bash
cargo build --release --bins                 # CPU
cargo build --release --bins --features cuda # NVIDIA GPU
python -m scripts.local.fetch_onnxruntime    # ONNX Runtime 1.31 beside the binaries (--cpu for the CPU build)
```

Then start both (in the background; they serve until stopped):

```bash
target/release/controller configs/controller.yaml --workdir ./workdir --model-dir ./workdir/models
target/release/worker configs/worker.yaml --workdir ./workdir --model-dir ./workdir/models
```

with the same `LOCAL_*` variables as above in their environment. The worker
loads `ORT_DYLIB_PATH` if set, else the ONNX Runtime beside it; on Windows
never let it pick up `C:\Windows\System32\onnxruntime.dll`.

Each model category is a cargo feature of the binaries (all on by default):
an audio-only worker is `--no-default-features --features audio,cuda`.

### Nix (NixOS / Linux x86_64)

`flake.nix` has two shells (nixpkgs pinned to the workstation's commit), the
container images (above) and their parts (`.#onnxruntime-cuda`,
`.#onnxruntime-cpu`, `.#services`, `.#worker-cuda`):

```bash
nix develop              # Rust 1.99, Python 3.11 + uv, CUDA 13.0 + cuDNN 9.27 on LD_LIBRARY_PATH,
                         # nvcc 13.0, ORT_DYLIB_PATH = the flake's ONNX Runtime 1.31 (CUDA 13)
nix develop .#ocr-export # the same tools plus .venv-ocr-export (torch / onnxruntime-gpu CUDA 13
                         # wheels, scripts/local/requirements/unlimited-ocr-export.txt) for the
                         # Unlimited-OCR export and parity scripts; reinstalled when the file changes
```

`fetch_onnxruntime` (for builds outside Nix, e.g. Windows) keeps its download
cache in `target/ort-cache` (or `--cache`); when the NuGet package cannot be
downloaded it accepts the libraries unpacked in
`<cache>/microsoft.ml.onnxruntime.gpu.linux.1.31.0/` (or `--from-dir`) and
checks each one's SHA-256. In a fresh worktree, `git add flake.nix flake.lock` first: flakes only
see tracked files.

## Checking a deployment

The smoke harness builds, starts both services, sends real requests and
cleans up:

```bash
python -m scripts.local.smoke --tests rpc --workdir ./workdir --model-dir ./workdir/models
python -m scripts.local.smoke --tests mcp --workdir ./workdir --model-dir ./workdir/models  # needs the Python `mcp` SDK
```

`--skip-build --release` reuses `cargo build --release --bins`. Tests whose
models are missing are skipped; `python -m scripts.local.smoke --help` lists
them all (`ocr`, `ppocr`, `depth`, `moderation`, ...).
