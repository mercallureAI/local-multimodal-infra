# AGENTS.md

Repo-specific instructions for future OpenCode agents. Higher-priority user instructions override.

## Architecture boundaries

- Crate layout under `crates/`: `foundation/` (core, error, config, telemetry, hardware, files), `service/` (cli, controller, worker, scheduler, registry, model-store), `api/`, `inference/` (runtime, backend-ort, voice-cascade), `text/` (jieba, wetext, zh-tts-frontend), and `adapters/<category>/<model>` with the categories of `configs/providers/` plus `vad`. Directory names drop the `adapter-`/`api-` prefix; package names keep it (`local-adapter-yolo` lives in `adapters/detect/yolo`). Internal crates are declared once in the root `[workspace.dependencies]` and used as `local-x.workspace = true`.
- Rust Cargo workspace. Service bins `controller` and `worker` live in `crates/service/cli`; the `local-multimodal-infra` main only prints a hint.
- `crates/service/controller` may depend on API/files/model-store/registry/scheduler, but must not depend on runtime/backend-ort/adapters. It schedules/forwards and does not load models.
- `crates/service/worker` registers, heartbeats, and exposes protected `/internal/infer`.

## Naming rules

- Avoid generic capability-only names and broad family-only names when the adapter is task-specific.

## Config, routes, and storage

- Default configs: `configs/controller.yaml`, `configs/worker.yaml`; model specs: `configs/providers/<category>/*.yaml` (`asr tts chat embedding rerank detect ocr moderation realtime`; a spec must sit under its adapter's category). User docs per model category live in `docs/models/` and the model tables in `README.md` / `README.en.md`: update them when a spec, export command or endpoint changes, and keep the READMEs short (details go in `docs/`). Each category is also a cargo feature of the `cli` bins (all on by default); an audio-only worker is `cargo build --bins --no-default-features --features audio`.
- Default addresses: controller HTTP API and legacy JSON-RPC `127.0.0.1:17890`, worker `127.0.0.1:17891`, standard MCP admin `127.0.0.1:17892/mcp/admin`, standard MCP inference `127.0.0.1:17892/mcp/infer`.
- Admin MCP/RPC requires `LOCAL_ADMIN_TOKEN`; MCP, RPC, and OpenAI-compatible inference routes share the optional comma-separated `LOCAL_MCP_INFER_TOKENS` list. Keep the host publish loopback-only by default.
- Start services with explicit storage args: `--workdir ./workdir --model-dir ./workdir/models`.
- Runtime artifacts: real models only in `workdir/models`; data/logs/uploads/generated/temp only in `workdir/data`; SQLite default `workdir/data/local.db`. Do not commit or delete `workdir/`; do not commit `target/`.
- Controller routes worth remembering: `/health`, `/assets`, `/assets/sign`, `/files/upload/...`, authenticated legacy JSON-RPC at `POST /rpc/admin` and optionally authenticated `POST /rpc/infer`, standard MCP at `127.0.0.1:17892/mcp/admin` and `/mcp/infer`, open OpenAI catalog `GET /v1/models`, OpenAI inference `POST /v1/audio/transcriptions`, `POST /v1/audio/speech`, `POST /v1/embeddings`, `POST /v1/chat/completions`, PP-OCRv5 text lines `POST /v1/ocr/lines` and YOLO objects `POST /v1/detect/objects` and Depth Anything V2 metric depth `POST /v1/depth` (image as the body), OpenAI-style content moderation `POST /v1/moderations` (Qwen3Guard text, NSFW classifier and PP-OCRv5 for images as base64 `data:` URLs; see `docs/moderation.md`), the realtime voice WebSocket `GET /v1/realtime` (forwarded to the worker's `/internal/realtime`; see `docs/realtime-voice.md`, e2e: `python -m scripts.local.realtime_e2e`), and `/rerank`, `/v1/rerank`, `/v2/rerank` guarded by the same inference-token policy.

## Service execution rules

- Never run controller/worker/dev/HTTP services as blocking foreground commands; background them, set explicit command timeouts, poll readiness with a bounded deadline, collect logs on timeout, and clean up.
- Do not use PowerShell to start/manage/stop services or bypass smoke harnesses with `curl`/`Invoke-WebRequest`. PowerShell is okay only for short non-service commands unless the user forbids it. Every shell command needs an explicit timeout.
- Manual service forms exist, but must be run only under the async/cleanup rules above: `cargo run --bin controller -- configs/controller.yaml --workdir ./workdir --model-dir ./workdir/models ...`; `cargo run --bin worker -- configs/worker.yaml --workdir ./workdir --model-dir ./workdir/models ...`.
- After tests, verify ports `17890`, `17891`, and `17892` are no longer listening, or stop only the processes started for the test.

## Smoke harness

- Prefer the harness over one-off scripts/curl for service/API/MCP smoke. Primary local smoke: `python -m scripts.local.smoke --tests yolo,sensevoice-asr,indextts --workdir ./workdir --model-dir ./workdir/models`.
- Other useful harness commands:
  - `python -m scripts.local.smoke --tests mcp --workdir ./workdir --model-dir ./workdir/models` (standard MCP SDK group on the isolated `/mcp/admin` and `/mcp/infer` endpoints)
  - `python -m scripts.local.smoke --tests all --workdir ./workdir --model-dir ./workdir/models` (both groups; skip flags still apply)
  - `python -m scripts.local.smoke --tests assets,yolo,sensevoice-asr,indextts --workdir ./workdir --model-dir ./workdir/models`
  - `python -m scripts.local.smoke --tests indextts_asr --indextts-frontend auto --workdir ./workdir --model-dir ./workdir/models`
  - `python -m scripts.local.smoke --skip-build --release --tests ocr --workdir ./workdir --model-dir ./workdir/models --request-timeout 300` (Unlimited-OCR-2 `unlimited-ocr-2-onnx`: generic task flow with one page, two uploads in `mode: pages`, legacy RPC `ocr_recognize` with `image` and with a two-page `documents`, on `scripts/assets/ocr-input.png`; build first with `cargo build --release --bins -p local-cli --features cuda`, the int8 package runs only on CUDA; the `mcp_standard` group also runs a two-document task, through `uv run --no-project --with mcp python -m scripts.local.smoke ...` when the interpreter lacks the `mcp` SDK)
  - `python -m scripts.local.smoke --tests ppocr --workdir ./workdir --model-dir ./workdir/models` (PP-OCRv5 mobile: `POST /v1/ocr/lines` on `scripts/assets/ppocr-input.png`, its token check, and the generic `ocr.lines` task); `--tests depth` does the same for `POST /v1/depth` and `depth.estimate` on `scripts/assets/depth-input.jpg`
  - `python -m scripts.local.smoke --tests moderation --workdir ./workdir --model-dir ./workdir/models` (`POST /v1/moderations` on texts and on `ppocr-input.png` + `yolo-input.jpg` as `data:` URLs, its token check, and the generic `text.moderate` task; needs the local exports `qwen3guard-gen-0.6b-int4-onnx` and `freepik-nsfw-image-detector-onnx`)
  - `python scripts/smoke_api_mcp.py --tests yolo,sensevoice-asr --workdir ./workdir --model-dir ./workdir/models`
  - `python -m scripts.local.smoke --tests mcp_standard --workdir ./workdir --model-dir ./workdir/models`
- Use `--skip-build` only when existing `target/debug/controller(.exe)` and `target/debug/worker(.exe)` are valid.
- `scripts/smoke_api_mcp.py` is a thin compatibility entrypoint; implementation is under `scripts/local/` (`smoke.py`, `processes.py`, `http_client.py`, `paths.py`). The harness builds via `cargo build --bins` unless skipped, starts services with Python `subprocess.Popen`, prints PIDs, writes `workdir/data/*.{stdout,stderr}.log`, waits for `/health`, and cleans up.
- Harness defaults: controller URL `http://127.0.0.1:17890`, standard MCP admin/inference URLs under `http://127.0.0.1:17892/mcp/`, worker URL `http://127.0.0.1:17891`, smoke registration/admin/inference env tokens.
- Update `scripts/local/smoke.py` when endpoints, legacy RPC methods, standard MCP tools, OpenAI APIs, task upload, or assets behavior changes.

## Tokens, uploads, and task flow

- Controller and worker must share a registration token: controller `--worker-registration-token`, worker `--registration-token`, or `LOCAL_WORKER_REGISTRATION_TOKEN`.
- Upload URLs derive from `--public-base-url` / `public_base_url` / `LOCAL_PUBLIC_BASE_URL`; local default is `http://127.0.0.1:17890`.
- Signed upload HMAC uses `--upload-signing-secret` / `upload_signing_secret` / `LOCAL_UPLOAD_SIGNING_SECRET`; if absent, a random per-process secret makes old upload URLs fail after restart.
- Generic legacy RPC upload flow: `create_task` via `/rpc/infer` -> raw-byte `POST /files/upload/<task_id>/<slot>?expires=...&sig=...` -> `start_task` / `wait_task`.
- Standard MCP inference catalog (`/mcp/infer`) is generic tasks only: `list_models` (installed models, their task kinds and a per-kind guide of files/params/output, `task_kind_guide` in `standard_mcp.rs`), `run_task`, `create_task`, `start_task`, `wait_task`, `get_task`, `sign_assets`. Keep `task_kind_guide` in step with `inference_task_from_status` when a task kind or its params change. Task results re-sign every `assets://` file URL on return. The upload flow uses these tools through the official SDK; raw HTTP is acceptable only for data transfer to signed `upload_url` / `download_url`, not for MCP protocol calls. Legacy RPC `/rpc/infer` keeps its direct methods.

## Verification commands

- On NixOS use the flake shells: `nix develop` (Rust, CUDA 12.8 + cuDNN 9.27 on `LD_LIBRARY_PATH`, ONNX Runtime fetched into `target/{release,debug}` with `ORT_DYLIB_PATH` set) and `nix develop .#ocr-export` (adds `.venv-ocr-export` for the Unlimited-OCR export/parity Python tools); see `docs/getting-started.md#nix-nixos--linux-x86_64`. Run cargo, tests and the smoke harness inside the default shell.
- ONNX Runtime 1.31 is loaded at run time (ort `load-dynamic`): run `python -m scripts.local.fetch_onnxruntime` (if GitHub downloads fail, put the release archive in `target/ort-cache`; its digest is still checked) to put the pinned libraries beside `target/{release,debug}` binaries; tests that create ORT sessions also need `ORT_DYLIB_PATH=<that onnxruntime.dll/.so>` because test binaries run from `target/<profile>/deps`. On Windows never let it fall back to `System32\onnxruntime.dll`.
- Cheap/default Rust checks: `cargo check --workspace --all-targets`, `cargo build --bins`, `cargo test --workspace`.
- Opt-in real Unlimited-OCR-2 tests (CUDA): `LOCAL_UNLIMITED_OCR_MODEL_DIR=<absolute path>/workdir/models/unlimited-ocr-2-onnx cargo test --release -p local-adapter-unlimited-ocr --features cuda real_model_smoke_if_env_set -- --nocapture`; `pages_dir_if_env_set` with `LOCAL_UNLIMITED_OCR_PAGES_DIR=<dir of page images>` times them as one document and as parallel one-page documents; `python_runtime_parity_if_env_set` with `LOCAL_UNLIMITED_OCR_REFERENCE=<ids from unlimited_ocr_export parity --json>` and `LOCAL_UNLIMITED_OCR_REFERENCE_CASES=<upstream reference json>` (same `LOCAL_UNLIMITED_OCR_MAX_BATCH` as the Python run) checks the Rust runtime against the Python one.
- Opt-in real PP-OCRv5 mobile test: `LOCAL_PPOCR_MODEL_DIR=workdir/models/ppocrv5-mobile-onnx cargo test -p local-adapter-ppocrv5-mobile real_model -- --nocapture` (`--release --features cuda` with `LOCAL_TEST_PROVIDER_ORDER=cuda,cpu` for the GPU); per-stage timings: `LOCAL_PPOCR_TIMING=1` and the test `stage_timings_if_env_set` (`LOCAL_PPOCR_IMAGE`, `LOCAL_PPOCR_DET_LIMIT`, `LOCAL_PPOCR_REC_BATCH` optional).
- Opt-in real FunASR pipeline test: `LOCAL_SENSEVOICE_ASR_MODEL_DIR=workdir/models/sensevoice-small-onnx cargo test -p local-adapter-sensevoice-asr real_model_smoke_if_env_set -- --nocapture` (add `--features cuda` to require the CUDA provider; do not use PowerShell if the user forbids it). Per-stage timings (VAD, features, SenseVoice): `LOCAL_SENSEVOICE_ASR_STAGE_TIMING=1` with the model dir, `--release --features cuda`, test `real_model_stage_timing_if_env_set`; `LOCAL_SENSEVOICE_ASR_MODEL_FILE=model_gpu_int8.onnx` with `workdir/models/sensevoice-small-int8-gpu-onnx` times the GPU int8 graph (`python -m scripts.local.sensevoice_cuda_export --help`); `LOCAL_SENSEVOICE_ASR_CUDA_GRAPH_FRAMES=64,128,256,352` turns its CUDA graph buckets on, and test `real_cuda_graph_matches_session_if_env_set` (same model dir and file, `--release --features cuda`) checks they decode as the plain session does. Streamed VAD against one whole-recording run: test `real_vad_stream_matches_one_shot_if_env_set` (`LOCAL_SENSEVOICE_ASR_TEST_AUDIO` for a long file). Long-audio time and peak memory: `cargo run --release -p local-adapter-sensevoice-asr --features cuda --example long_audio -- <model dir> <audio> [out.json]` (any format symphonia reads: WAV, FLAC, MP3, AAC/M4A/.m4s, Ogg Vorbis).
- Opt-in real Fun-ASR-Nano test (CUDA only): `LOCAL_FUN_ASR_NANO_MODEL_DIR=<absolute path>/workdir/models/fun-asr-nano-onnx cargo test --release -p local-adapter-fun-asr-nano --features cuda real_model_smoke_if_env_set -- --nocapture` (the whole smoke WAV as one segment must match the PyTorch model's text; then the VAD pipeline, and again with CUDA graph buckets). Side by side with SenseVoice on a file list: `FUN_ASR_NANO_COMPARE_SENSEVOICE=<sensevoice-small-int8-gpu-onnx dir> cargo run --release -p local-adapter-fun-asr-nano --features cuda --example fun_asr_nano_transcribe -- <package dir> @<list>`.
- Opt-in real moderation tests: `LOCAL_QWEN3GUARD_MODEL_DIR=workdir/models/qwen3guard-gen-0.6b-onnx cargo test --release -p local-adapter-qwen3guard --features cuda real_model -- --nocapture` (the FP16 export: verdict probabilities against the Python onnxruntime-genai reference, categories, long-text windows) and `LOCAL_NSFW_VIT_MODEL_DIR=workdir/models/freepik-nsfw-image-detector-onnx cargo test -p local-adapter-nsfw-vit real_model -- --nocapture`; both take `LOCAL_TEST_PROVIDER_ORDER=cuda,cpu`.
- Opt-in real Depth Anything V2 test: `LOCAL_DEPTH_ANYTHING_MODEL_DIR=workdir/models/depth-anything-v2-metric-indoor-small-onnx cargo test -p local-adapter-depth-anything-v2 real_model -- --nocapture` (`LOCAL_TEST_PROVIDER_ORDER=cuda,cpu` with `--release --features cuda` for the GPU).

## Script entrypoints

- Help: `python -m scripts.local.fetch_onnxruntime --help`, `python -m scripts.local.smoke --help`, `python -m scripts.local.indextts_export --help`, `python scripts/indextts_export.py --help`, `python -m scripts.local.unlimited_ocr_export --help`.
- Unlimited-OCR-2 package (in `nix develop .#ocr-export`): `python -m scripts.local.unlimited_ocr_export export --source <baidu/Unlimited-OCR-2 checkout at cb16b920> --out workdir/models/unlimited-ocr-2-onnx`; the export also builds the package's CUDA custom op library (`python -m scripts.local.uocr_ops_build --out <dir>/libuocr_ops.so` alone; `python -m scripts.local.uocr_ops_check --library <so>` checks its ops against the torch reference); `run --package <dir> --doc a.png,b.png --doc c.png` decodes documents with the Python mirror of the runtime, `reference --source <checkout> --doc ... --out ref.json` saves upstream `infer` tokens, `parity --package <dir> --reference ref.json` compares with them (text with boxes ignored).
- Standard MCP validation client: `python -m scripts.local.mcp_standard_client --admin-token <token> --full` (requires the official Python `mcp` SDK in that interpreter).
- IndexTTS export top-level entrypoint `scripts/indextts_export.py` delegates to `scripts.local.indextts_export`; do not use old `tools/indextts` paths.
- NSFW classifiers: `python -m scripts.local.nsfw_export {freepik,falconsai,marqo} --output-dir <dir>` (needs torch, timm, transformers, onnx, onnxruntime, safetensors, huggingface_hub).
- Fun-ASR-Nano: `python -m scripts.local.fun_asr_nano_export export --source-model-dir <ModelScope FunAudioLLM/Fun-ASR-Nano-2512 snapshot> --base-dir workdir/models/sensevoice-small-onnx --output-dir workdir/models/fun-asr-nano-onnx --builder-python <onnxruntime-genai interpreter>` (Python 3.12 with torch>=2.9, funasr>=1.3.26, transformers>=4.51, onnx, onnxruntime>=1.30, safetensors); `parity --provider cuda --source-model-dir ... --package-dir ... <audio>...` (onnxruntime-gpu) compares the package with the PyTorch model token by token.
- Qwen3-TTS: `python -m scripts.local.qwen3_tts_export --help` (export; needs torch + qwen-tts, and an onnxruntime-genai interpreter via `--builder-python`), `python -m scripts.local.qwen3_tts_onnx_run --help` (Python reference pipeline); design, numbers and checks in `docs/qwen3-tts.md`.

Release smoke examples:

```bash
cargo build --release --bins
python -m scripts.local.smoke --skip-build --release --tests mcp --workdir ./workdir --model-dir ./workdir/models --ready-timeout 60 --request-timeout 600
python -m scripts.local.smoke --skip-build --release --tests rpc --workdir ./workdir --model-dir ./workdir/models --ready-timeout 60 --request-timeout 600
```
