# Implementation notes

## ORT-only boundary

This MVP intentionally implements only the ORT backend seam. Candle, Python, C++, sidecar, and external-process alternatives are not implemented. If a path would require a non-ORT backend it must return `Unsupported`, `NeedUserConfirmation`, or `NeedImplementation`.

ONNX Runtime is loaded at run time (the `ort` crate's `load-dynamic` feature), so building and checking need no ONNX Runtime at all. The worker loads the library named by `ORT_DYLIB_PATH`, else `onnxruntime.dll` / `libonnxruntime.so` beside its executable, else from the library search path. The supported runtime is the official ONNX Runtime **1.31.0** (the `ort` 2.0.0-rc.14 bindings request C API 24, which newer runtimes keep serving; every session is built in one process-wide `Environment`, `backend-ort`'s `ort_environment`): the container images (built with Nix, see below) carry the official CPU build and the official CUDA 13 build, both from the official NuGet packages pinned by digest (GitHub has answered 404 for github.com/microsoft/onnxruntime since November 2026), and set `ORT_DYLIB_PATH`. At least 1.30 is required: the onnxruntime-genai decoder exports used for chat (GroupQueryAttention with a shared past/present buffer, shared quantized embeddings) produce wrong tokens on CUDA with the 1.24.x build `ort` used to bundle and with 1.28, and correct ones with 1.30 and 1.31. Against 1.30, 1.31 runs IndexTTS-2.5 about 14% faster (RTF 0.317 -> 0.271 on an RTX 4090) and the other models within 2%, with the same outputs; its CUDA 13 build was no faster on the RTX 4090 than the CUDA 12 one (within 2-5%). Since 2026-11 the CUDA 13 build is used: it is the one the NuGet and PyPI packages carry, it adds sm_120 (Blackwell) kernels, and the export tools (torch, onnxruntime-gpu wheels) are CUDA 13 already. The backend remains ORT-specific at the API/config layer; CUDA/DML provider features are opt-in and must be validated against the active ORT execution providers before use. The images are Nix builds: the crate sources are vendored from `Cargo.lock`, and an unchanged input is not built again.

On Windows, never rely on the search path: `C:\Windows\System32\onnxruntime.dll` (an older Windows ML copy) would be found. Put the 1.31 DLLs beside `worker.exe` or set `ORT_DYLIB_PATH`; `cargo test` binaries run from `target/<profile>/deps`, so tests that create sessions need `ORT_DYLIB_PATH`. `fetch_onnxruntime` takes the official Microsoft.ML.OnnxRuntime.Gpu.Windows NuGet package, a CUDA 13 build (built with CUDA 13.0): put a CUDA 13 runtime (cudart, cuBLAS, cuRAND) and cuDNN 9 for CUDA 13 on `PATH`, or the CUDA provider fails to load and models run on the CPU.


## Providers: CPU, CUDA, DML, TensorRT

`backend-ort` exposes `ProviderKind::{Cpu,Cuda,Dml,Trt}`, `ProviderOptions`, and `ProviderSelection`.

- CPU: the portable fallback in the shared checked-in model specs.
- CUDA: preferred by shared YOLO, SenseVoice ASR, IndexTTS, E5 embedding, and mMARCO reranker specs when runtime availability confirms it.
- DML: configurable as an opt-in provider on Windows builds with the backend feature enabled. Failures return an explicit reason and can fall back to CPU when configured.
- TensorRT: an existing optional backend feature, but it is not enabled, configured, or included by the NVIDIA Compose deployment.

Model/provider differences are handled by model config `runtime.provider_order`. CPU and NVIDIA Compose use the sole `configs/providers` catalog, where all supported models express `[cuda, cpu]`. Before any adapter/session is constructed, runtime availability resolution filters providers against actual ORT usability: no CUDA feature becomes `[cpu]` immediately; a CUDA build performs and caches one process-level probe that registers the CUDA EP and creates a tiny in-memory FP32 session. Missing CUDA runtime dependencies, driver/device access, or provider registration therefore becomes `[cpu]` without a model CUDA load attempt, while a successful probe preserves `[cuda, cpu]`. E5 prefers a derived pooled qint8 graph when CPU is effective or a derived pooled O4 graph when CUDA remains first; if those files have not been generated, it falls back to the official graph and host pooling. mMARCO selects its official quantized graph when CPU is effective or its official O4 graph on CUDA. The tiny probe does not validate every model/operator or prove graph-node CUDA placement. If a particular CUDA model session subsequently fails, the backend's existing provider loop selects CPU and records `cpu_fallback_used=true`. TensorRT is unsupported and out of scope for this deployment.

## Text embedding and reranking

`multilingual-e5-small-onnx` implements `text.embed` with E5 `query:`/`passage:` prefixes, attention-mask average pooling, and L2 normalization. `scripts/local/e5_pooling_export.py` appends the masked mean and normalization operations to both the official qint8 and O4 graphs, changes the graph output from `[batch, sequence, 384]` to `[batch, 384]`, and leaves the upstream files intact. The adapter prefers these `_pooled.onnx` files and retains host pooling as a compatibility fallback. CUDA pooled inference uses reusable pinned-host I64 input buffers and a pinned FP32 output through ORT I/O binding; the binding is recreated when batch/sequence shape changes. `/v1/embeddings` accepts OpenAI string or string-array input and returns the OpenAI list/item/usage envelope. The output dimension is fixed at 384.

Run `python -m scripts.local.benchmark_text_embeddings` with the CPU and CUDA release workers to compare batch `1/8/32/128` over short and tokenizer-truncated 512-token inputs. Reports include HTTP end-to-end latency, throughput, token counts, norms, samples, and a first vector for cross-provider parity checks.

`mmarco-minilm-l12-onnx` implements `text.rerank` by pair-tokenizing each query/document, applying sigmoid to the single cross-encoder logit, sorting descending, and applying optional `top_n`. `/rerank`, `/v1/rerank`, and `/v2/rerank` return the vLLM-compatible `id`, `model`, `usage.total_tokens`, and `results[{index,document:{text},relevance_score}]` envelope. Both capabilities are also available through generic tasks and direct MCP/legacy-RPC methods `text_embed` and `text_rerank`.

### Container images (Nix) and ORT binary compatibility

`Dockerfile` (`local-multimodal-infra:local`: controller and worker, CPU) and
`Dockerfile.nvidia` (`local-multimodal-infra:nvidia-cuda13`: the worker with
`--features cuda`) build with Nix: their builder stage is the official
`nixos/nix` image (pinned by digest), which builds the flake's `.#rootfs-cpu` /
`.#rootfs-cuda` and copies it with its closure (`nix-store -qR`) into a
`FROM scratch` image. The containers therefore run on Nix's glibc and libraries
only. Every input is pinned by `flake.lock`, `Cargo.lock` and the NuGet
digests; nothing comes from apt, rustup or GitHub. The builder copies the
inputs in steps (flake, then `Cargo.lock`, then the sources), so a code change
reuses the Docker layers holding nixpkgs, ONNX Runtime, CUDA and the vendored
crates and only compiles the workspace again. `NIX_SUBSTITUTERS` adds binary
caches; cache.nixos-cuda.org is always on (CUDA and cuDNN are unfree, so
cache.nixos.org has no builds of them). Only the worker of `docker-compose-nvidia.yml` asks for
the GPU (`deploy.resources.reservations.devices`, NVIDIA driver); it is constrained to
Linux x86_64, the target of the official CUDA build.

Layout, as the Compose files expect: binaries in `/usr/local/bin`, ONNX
Runtime linked into `/usr/local/lib` (`ORT_DYLIB_PATH=/usr/local/lib/libonnxruntime.so`),
model specs in `/app/configs`, working directory `/app`, `/app/workdir`
mounted; no package manager, and no shell except in the CUDA image (the
worker wrapper below). ONNX Runtime comes from the official NuGet packages:
`Microsoft.ML.OnnxRuntime` 1.31.0 (CPU, SHA-256
`7e35fdb4f5adb62f01e60798e2e5ed05108f5fbbe1cca03fbcc37903cf7c5e3b`) and
`Microsoft.ML.OnnxRuntime.Gpu.Linux` 1.31.0 (the CUDA 13 build, built with
CUDA 13.0; SHA-256
`7cd256a2b6a0713a55bbb7f60b175ff004d462d56a07572a15a2ed07456514d7`; its
nuspec names commit `402979ac1bef89dcd55add41eaa7277c407599eb`), the
`runtimes/linux-x64/native` libraries patched (autoPatchelf) to load Nix's
libstdc++ and, for the CUDA provider, CUDA 13.0 cuBLAS 13 / cuRAND 10 / cudart
13 and cuDNN 9.27 from nixpkgs (on its runpath; cuDNN is loaded with dlopen).
The CUDA provider carries kernels
for sm_75 to sm_120. ONNX Runtime's CUDA EP documentation states that CUDA
builds are compatible within their major family while cuDNN major versions
must match. The `nix develop` shell uses the same ONNX Runtime package.

The driver's `libcuda.so.1` comes from the host: the NVIDIA container runtime
mounts it into `/usr/lib/x86_64-linux-gnu`, `/usr/lib64` or `/usr/lib` (Arch)
(or, with CDI on a NixOS host, into `$NVIDIA_CTK_LIBCUDA_DIR` or
`/run/opengl-driver/lib`) and writes an `ld.so.cache`, which
Nix's loader does not read; so the image's `/usr/local/bin/worker` is a small
wrapper that puts those directories on `LD_LIBRARY_PATH`, links
`libcuda.so.1` in `/tmp` when the runtime left only `libcuda.so.<version>`,
and prints a warning when it finds no libcuda at all. Without it the CUDA
probe fails and every model silently runs on the CPU. Verified 2026-11-29 on an
RTX 4090 (NixOS host, CDI `--device nvidia.com/gpu=all`): the whole smoke suite
(`--tests all`) against the two images, every model on the CUDA provider (with
the images built by `docker compose -f docker-compose-nvidia.yml build`).

Evidence:

- ONNX Runtime 1.31.0 NuGet packages: <https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime.Gpu.Linux/1.31.0>, <https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime/1.31.0>
- ONNX Runtime CUDA/cuDNN compatibility: <https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements>
- NVIDIA CUDA minor-version/driver compatibility: <https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html>

Reproducible inspection:

```bash
curl -fsSLO https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.linux/1.31.0/microsoft.ml.onnxruntime.gpu.linux.1.31.0.nupkg
sha256sum microsoft.ml.onnxruntime.gpu.linux.1.31.0.nupkg
unzip -p microsoft.ml.onnxruntime.gpu.linux.1.31.0.nupkg '*.nuspec' | grep repository
nix build .#onnxruntime-cuda && readelf -d result/lib/libonnxruntime_providers_cuda.so | grep -E 'NEEDED|RUNPATH'
```

The host needs an NVIDIA driver compatible with CUDA 13 (NVIDIA documents
driver 580 or newer for the CUDA 13 family; CUDA 13 also drops GPUs older than
Turing, sm_75) and NVIDIA Container Toolkit. `/health` proves only service
health. The image has no `nvidia-smi` that runs (the host's binary needs the
host's libc): watch the GPU with `nvidia-smi` on the host, then run a real YOLO
request against the running Compose deployment:

```bash
mkdir -p workdir/data
cp scripts/assets/yolo-input.jpg workdir/data/yolo-input.jpg
curl --fail-with-body http://127.0.0.1:17890/rpc/infer \
  -H 'content-type: application/json' \
  --data '{"jsonrpc":"2.0","id":"gpu-yolo","method":"object_detect","params":{"model":"yolo11n.onnx","image":{"path":"/app/workdir/data/yolo-input.jpg","mime":"image/jpeg"}}}'
docker compose -f docker-compose-nvidia.yml logs worker |
  grep -E 'lazy loading model|provider='
```

This requires downloaded/enabled YOLO artifacts. Run `nvidia-smi dmon -s pucvmet` on the host
concurrently to sample GPU activity. The lazy-load log exposes the effective
provider order and dmon can show activity, but neither proves per-node GPU
placement. IndexTTS CUDA policy is enabled because all six A, B, C, D, E, and F
sessions (E also performs the prompt prefill with empty KV caches)
are created from the same provider selection and no concrete code/operator
blocker is known; real NVIDIA artifact smoke remains unverified. TensorRT is not
built or configured. The control-plane hardware snapshot still reports
`has_cuda: false` because it does not probe NVML; that reporting limitation is
independent of actual ORT EP selection.


## Speech recognition (Fun-ASR-Nano)

`fun-asr-nano-onnx` serves `asr.transcribe` through `crates/adapters/asr/fun-asr-nano`. The FunASR pipeline of the SenseVoice crate (streamed audio decoding, FSMN-VAD, FBANK/LFR features, CAM++ speakers, the timeline) is `local_adapter_sensevoice_asr::SpeechPipeline`; a recognizer plugs into it through `SegmentRecognizer` (SenseVoice's own is the CTC graph with its CUDA graph buckets). Fun-ASR-Nano's recognizer runs, per speech segment:

- `asr/audio_encoder.onnx`: SenseVoice's encoder, the adaptor and the CTC decoder, from LFR features (no CMVN). Weight-only int8 with float32 activations, weights uploaded once and shared by fixed-length sessions replayed as CUDA graphs, as for SenseVoice. The CTC head stays float32: for more than one row the CUDA `MatMulNBits` kernel dequantizes its whole weight into a float32 scratch buffer (2 x 118 MB for 512 x 60515), which every bucket's arena would keep.
- `asr/llm.onnx`: Qwen3-0.6B from the onnxruntime-genai builder (`exclude_embeds`, `exclude_lm_head`; FP16, int8 `MatMulNBits`), with the tied LM head and an argmax at the last position. The prompt is upstream's (`语音转写：`, or the hotword/language variant tokenized at request time), its embeddings looked up on the host (`asr/embed_tokens.f16`) with the first `fake_token_len` (~1/8) adaptor frames in place of the placeholders. The KV cache is a `StaticIoBinding` (past and present shared); prefill binds host inputs, each decode step only the token's embedding and the attention mask, replayed as a CUDA graph. The residual stream runs scaled by 1/8 (embeddings and the o_proj/down_proj weights): Qwen3's layer 2 writes ~1.25e5 at the first token, past FP16, and RMSNorm makes the scale invisible elsewhere. The builder fuses the q/k norms into `GroupQueryAttention`, which only CUDA implements: the adapter refuses other providers.

The CTC greedy text guards the LLM: no CTC text, no segment (`SegmentRecognizer::recognize` gives `None`, so it gets no timeline entry or speaker time); an LLM output that hits the token limit (16 + 12 per second) is replaced by the CTC text. Accuracy, latency and memory against SenseVoice are in [docs/models/speech-recognition.md](models/speech-recognition.md).

Memory (RTX 4090, ORT arena logs): the shared audio weights take 399 MB (plus a 16 MB upload staging buffer, see `backend-ort`'s packed upload), the four buckets ~330 MB of arena, the LLM 587 MB of weights plus the 112 MB KV cache, and each CUDA session its own cuBLAS/cuDNN handles: ~2.5 GB for the process against ~1.7 GB for `sensevoice-small-int8-gpu-onnx`.

Shared initializers (`OrtBackend::upload_initializers`, packed path) go into one device buffer from the allocator of a session of their own (exact-size arena; a one-node identity graph whose CUDA EP lives as long as the weights), filled in 16 MB pieces. ort's `Tensor::to` copies through a process-wide identity session whose arena keeps both the copy and its staging buffer for good: SenseVoice's weights took 2 x 266 MB that way and stayed allocated after the model was unloaded.

## Document OCR (Unlimited-OCR-2)

`unlimited-ocr-2-onnx` serves `ocr.recognize` (generic task flow with one upload per page over standard MCP or legacy RPC, and legacy RPC `ocr_recognize`) through `crates/adapters/ocr/unlimited-ocr`. The model is baidu/Unlimited-OCR-2: the DeepSeek-OCR DeepEncoder (SAM ViT-B + CLIP-L, linear projector) and a 12-layer DeepSeek-V2 MoE decoder (64 routed experts, top-6, 2 shared) whose attention is SR-SWA (Sparse Reference Sliding Window Attention). It is Unlimited-OCR with a router added to every attention layer; upstream's own speed-up is per decode step on long documents (7x over full attention at 100 pages), one page costs the same as v1.

Package (`scripts/local/unlimited_ocr_export.py export`, traced from the PyTorch checkpoint with the upstream module code; schema `local.unlimited_ocr.package.v2`):

- `unlimited_ocr_vision.onnx`: `pixel_values [N,3,1024,1024]` to the 273 image-token embeddings per page (16x16 projected features, an `image_newline` per row, a `view_seperator`). `unlimited_ocr_vision_tile.onnx`: gundam tiles `[N,3,640,640]` to `[N,100,1280]` projected features. FP16 with normalization layers in FP32. The two graphs share their weights (`unlimited_ocr_vision.data`, `vision_shared_initializers`, uploaded once): the export matches tensors by content, since tracing names folded constants per graph. At 640 SAM's and CLIP's position embeddings are resized with an antialiased bicubic interpolation ONNX has no operator for, so the export computes them eagerly and traces them as constants.
- `unlimited_ocr_prefill.onnx` (L prompt tokens of one cache row, image embeddings spliced in by `images_seq_mask`) and `unlimited_ocr_decode.onnx` (one token of each of B rows). Both reference the same weights in `unlimited_ocr_llm.data`, listed under `device_shared_initializers`. Outputs are the 32 best logits per row (`top_values`, `top_ids`): greedy decoding with the n-gram ban and the page guard needs no more, and the batch never copies a vocabulary of logits to the host.
- Weights: linear layers FP16 (q, k, v and the router's q/k in one projection), residual stream, norms and router FP32, attention GEMMs FP16 with FP32 accumulation and an FP16 masked softmax; routed experts int4, block-wise along K with block 64 (`com.microsoft.QMoE`, CUTLASS-prepacked, symmetric FP16 scales), CUDA only; LM head int8 (weight-only `MatMulNBits`, block 128). The token embedding table stays in host memory (`unlimited_ocr_embed.f16`): the LLM graphs take FP16 embeddings, which the runtime looks up. Measured on 15 public pages against upstream bf16 (character error rate without boxes, layout blocks found): int8 experts 0.15% / 94.5%; int4 per channel 0.71%; int4 block 128 0.56%; block 64 0.24%; block 32 0.55%; int8 LM head +0.03%; int4 LM head 0.94%. Default int4-b64 + int8 head: 0.22%, decode memory 5.2 -> 3.8 GB, ~15% faster decode (less weight to read). `--expert-precision` / `--lm-head-precision` / `--embeddings` select others.
- `libuocr_ops.so`: ONNX Runtime custom ops (domain `local.uocr`, CUDA kernels, `crates/adapters/ocr/unlimited-ocr/cuda/uocr_ops.cu`), built into the package by `scripts/local/uocr_ops_build.py` (nvcc 13.0 in `nix develop` or `nix develop .#ocr-export`, CUDA runtime linked statically so it needs only the driver, ORT headers from the official 1.31.0 NuGet package, no RUNPATH, glibc 2.34+). `QkvRope` turns the projection into q (pre-scaled), k, v (FP16, head-major) and the RMS-normalized router q/k, all with the page-2D RoPE; `RouterMask` is the router (block summaries, scores, top-16, entmax, top-12, bias) written straight into the FP16 attention mask. Together they replaced ~75 ONNX ops per layer and step. `scripts/local/uocr_ops_check.py` compares both with the torch reference the export traces (also under a CUDA graph). The adapter registers the library on every session; packages with it need CUDA.

Prompt and page coordinates (upstream `infer`): `[BOS] + ("<PAGE>" + image tokens) per page + "Multi page parsing."`; a base page has 273 image tokens, a gundam page of w x h tiles 273 + (10w+1) x 10h. Gundam (upstream crop mode): the tile grid is upstream's `dynamic_preprocess` (2-16 tiles of 640, the aspect ratio closest to the page's, pages within one tile get none); the page is resized to 640w x 640h (bicubic) and cut up; features are laid out as upstream does, tile rows first (10 features per tile and row, the newline feature after each row of the grid), then the global view and the separator. Both the attention and the router use a 2-axis RoPE: the position inside the token's page bucket (63 frequency pairs, theta 1e4) and its page folded mod 2 (one pair). Prompt tokens of page k are in bucket k, BOS and the instruction in bucket 0; generated text continues its page's bucket after that page's prompt tokens. Decode advances the coordinates on every `<PAGE>` the model emits (`sequence.rs`, a port of upstream's state machine).

SR-SWA: keys are cut into 32-token blocks. Each query reads its 128-token local window without bias and the 12 best remote blocks (at least 4 blocks back) among its candidates: the image blocks of the query's page (Page Gate), or every remote block when its page has none. A block's summary is the `head_cls` softmax pooling of the router keys in it; the router scores the summaries with its own query, takes the top 16, runs 1.5-entmax over them and reads the first 12 candidates with a mean-centered `log(prior)` bias (upstream's inference router, the snapshot of `sparse_attention_config` in the checkpoint's config.json: constructing the model rewrites the live config with the training router's state). The runtime builds the candidate masks (`remote_mask`), the local windows (`local_mask`) and the RoPE cos/sin (`rope_cos`/`rope_sin`, from the manifest's `rope_inv_freq`); the graphs do the rest.

Cache: per layer `key`/`value` `[B,10,C,128]` FP16 and `router` `[B,1,C,128]` FP32, one store bound in place to both sessions (`SharedKvLayer`: a shape and element type per cache tensor, several host outputs). Prefill writes its row with `ScatterND` at `(row, head, slot)`, decode every row's slot with `ScatterElements` along the slot axis (6 µs against 1.7 µs per write on the GPU). `C = R + 128`: slots `[0, R)` keep positions `[0, R)` of each row (the prompt rounded up to a block, so the generated tokens that complete the prompt's last block stay readable as part of it), the last 128 generated positions share a ring. Remote candidates are prompt blocks, so this holds everything upstream reads except one case: a query with no page (the model not starting with `<PAGE>`) may select generated-text blocks upstream keeps and the ring does not. `R` is at least 16 blocks, so the router's top-16 has fixed shapes.

Vision mode and repetition guard. `vision_mode` (`auto` by default): `base`, `gundam`, or `auto` = gundam for one-page documents with something to tile, base for longer ones. Every 16 generated tokens the adapter looks for a loop in the document's content tokens (vocabulary entries with a letter and not added specials, so box coordinates and markup are skipped): in the last 256 content tokens, a tail of at least 96 of which 80% end a 6-gram already seen in the window (`repetition.rs`; loops seldom repeat exactly, blocks break off at different points). Tuned on 219 outputs of 18 public pages: every loop found 400-1000 tokens in (upstream's own outputs on old newspapers loop to the 8192-token cap), no ordinary page flagged; a model counting table rows forever counts as a loop. In `auto` mode a base-mode loop ends the document and a second pass reads it again with tiles (the passes size their own caches); otherwise the loop is cut out of the output (from the first repeated token) and the page closed: `<PAGE>` is forced while pages remain, else EOS, and decoding goes on from the model's state; `finish_reason` `repetition`. Upstream in FP32 and BF16 differs by 28-75% on such pages; ours (int8) matches FP32 within 0.9% on one of them, and an unquantized package loops like the int8 one, so the loops are the model's, not the export's.

Decode as CUDA graphs: a decode step is ~480 small kernels, so launching them cost more than running them. The adapter loads the decode graph per bucket with its free dimensions (`batch`, `capacity`, `blocks`) fixed, so ORT folds every shape computation and all nodes run on the GPU, and replays it as a CUDA graph (`gpu_graph_id`) from fixed device buffers (`StaticIoBinding`) whose KV tensors are views of the prefill session's store (`create_static_binding_on_kv`). Buckets are powers of two: rows up to `max_batch`, block regions from 512 slots (unused rows and slots are masked). A session keeps every graph it captured until it is dropped, and a new cache (new addresses) needs a new graph, so each cache gets a fresh decode session (~70 ms, the weights are shared) instead of another graph in the old one: alternating cache shapes grew memory by ~8 MB per change before (3794 -> 4352 MiB over 12 alternations), now flat. `cuda_graph: false` in the spec (or `LOCAL_UNLIMITED_OCR_CUDA_GRAPH=0`) runs the dynamic-shape decode session instead.

Scheduling: a request's documents share one cache of `rows = bucket(min(max_batch, documents, max_batch_slots / C))` rows when that gives each document a row (up to `max_batch`); otherwise (one long document would leave the short ones too few rows) they decode in groups of one cache size each, one group after the other. A row's cache is capped at what the longest base document (`max_pages_per_document`) or one page with the most tiles takes: an explicit gundam request beyond it is refused, and in auto mode such a document is not read again with tiles (its loop is cut instead). A free row takes the next document: its pages go through the vision graph one at a time, the prompt is prefilled in chunks of 1024 tokens into that row, and the first token is picked; then every decode step runs all rows (an idle row reads and writes only its own last slot). Rows are independent, so the order of documents does not change their text beyond box-coordinate noise (batched GEMMs). Sampling per row follows upstream: greedy, the 35-gram ban over the generated ids (window 128 for one page, 1024 for several), the page-count guard (EOS banned until every page was opened, forced after the last page or when a page reaches `max_page_tokens`).

Accuracy and speed (RTX 4090, ORT 1.31; measured with the CUDA 12 build, the CUDA 13 build is within run-to-run noise): on the smoke page, page 1 of the Unlimited-OCR-2 paper and 2- and 3-page documents, the text equals upstream's bf16 `infer` with box coordinates ignored (same token counts); coordinates differ by 1/1000 at times, also between runs (non-deterministic CUDA kernels). The Rust runtime and the Python one of the export script (`OnnxPackage`) agree the same way. One row decodes ~465 tokens/s on one-page documents (~425 on a 5-page one, its cache is larger), against ~400 for v1's package on the same machine; a decode step is 1.9-2.0 ms under the CUDA graph (2.2 ms without, v1 2.4-2.5 ms) with ~1.9 ms of GPU work. Before the custom ops and the CUDA graph it was 5.2 ms (~2770 nodes, ~180 tokens/s). Five one-page documents in parallel (8-row bucket) run at ~790 tokens/s: 3.7 s for five pages of the paper plus the smoke page, against 8.5 s for v1 page by page and 8.7 s as one 5-page document. A decode step reads the whole cache (masked), so it grows with `C`; reading only the selected blocks would keep it flat for long documents. The first prefill of a new prompt length is slow (~0.8 s, ORT's MoE kernels tune for each new token count); later ones take ~13 ms per page. GPU memory: ~6.7 GB peak (vision encoder), ~5.8 GB decoding.

## Chat completion (Qwen3)

`qwen3-4b-instruct-2507-int4-onnx` implements `chat.complete` with the `qwen3_chat` adapter on decoder graphs exported by the onnxruntime-genai model builder:

```bash
python -m onnxruntime_genai.models.builder -i Qwen/Qwen3-4B-Instruct-2507 -o <dir>   -p int4 -e cuda --extra_options int4_algo_config=rtn_last prune_lm_head=true
```

The directory (`<model_dir>/qwen3-4b-instruct-2507-int4-onnx`, downloaded from [ModaLeap/qwen3-4b-instruct-2507-onnx](https://huggingface.co/ModaLeap/qwen3-4b-instruct-2507-onnx), which names the graph `model_int4.onnx`) holds the decoder graph named by `genai_config.json` (default `model.onnx`) and its `.data`, `genai_config.json` (layer/KV-head/head-size, input and output names, EOS ids), `tokenizer.json` and `chat_template.jinja` (or `tokenizer_config.json`). `rtn_last` keeps the LM head in int8 and shares it with the embedding (2.5 GB); with `k_quant*` the model tends to end tool calls without `</tool_call>`. Other Qwen3-family decoder exports with the same I/O work the same way, Hy-MT2-1.8B (`hy-mt2-1.8b-int4-onnx`) among them. `complete_after` prefills a given start of the assistant turn (forced, not sampled) and continues it; deltas and the content hold only the continuation.

- **Prompt**: the model's own Jinja chat template is rendered with minijinja as Hugging Face does (trim/lstrip blocks, `tojson` with Python separators and key order), including tools, assistant tool calls and tool results. `chat_template.jinja` is read with universal newlines as Python reads it: the builder writes it with CRLF on Windows, which otherwise puts `
` into every prompt (Qwen3Guard's verdicts moved by up to 0.06).
- **KV cache**: `SharedKvBinding` (backend-ort) allocates one `[1, kv_heads, max_context, head_size]` tensor per layer once, on the session's device, and binds it both as `past_*` input and `present_*` output, so GroupQueryAttention updates it in place; the valid length is the `attention_mask` length. `metadata.max_context` sets the capacity (default 8192 tokens, ~144 KB/token for Qwen3-4B).
- **Prefix reuse**: the adapter remembers which tokens the cache holds; a request prefills only the tokens after its common prefix with them (system prompt, tools and earlier turns of a conversation), then decodes token by token. `usage.prompt_tokens_details.cached_tokens` reports the reused part.
- **Decoding**: temperature (0 = greedy), top-k, top-p, presence/frequency penalty, seed, stop strings, OpenAI `logit_bias`, and two extensions: `tool_call_bias` (offset on the `<tool_call>` token) and `tool_bias` (tool name -> offset on the first token of that name when the model names the tool).
- **Tool calls**: `<tool_call>{"name", "arguments"}</tool_call>` blocks become OpenAI `tool_calls` (finish reason `tool_calls`); a call ending right after complete JSON still counts.
- **Streaming**: `stream: true` answers with server-sent events (`chat.completion.chunk`, then `[DONE]`; `stream_options.include_usage` adds a usage chunk; the final chunk carries `timings` with `prefill_ms`, `first_token_ms`, `decode_ms`). Internally the controller forwards to the worker's `/internal/infer_stream` (newline-delimited `InferenceEvent`s) and the runtime passes each token to a sink while the model is held; when the client disconnects, the worker's sink fails and generation stops at the next token (finish reason `cancelled`), freeing the model for the next request.
- Generic tasks accept `chat.complete` with `params.messages`, `params.tools` and `params.options` (`ChatOptions`).

Opt-in real-model test: `LOCAL_QWEN3_CHAT_MODEL_DIR=<dir> ORT_DYLIB_PATH=<onnxruntime 1.31> cargo test --release -p local-adapter-qwen3-chat --features cuda real_model -- --nocapture`.

## Streaming TTS (Qwen3-TTS) and the GPU gate

`qwen3-tts-0.6b-onnx` implements `tts.synthesize` with the `qwen3_tts` adapter on our own export of Qwen/Qwen3-TTS-12Hz-0.6B-Base (`scripts/local/qwen3_tts_export.py`; a `local` artifact): a talker frame graph (INT8 weights, in-graph sampling, code predictor unrolled) replayed as a CUDA graph through `StaticIoBinding`, and a vocoder that streams exactly in fixed 4-frame chunks. `RuntimeManager::infer_streaming` sends each chunk as `InferenceEvent::AudioChunk`; `infer_streaming_text` takes the text as `TextPiece`s while it is written (the realtime cascade streams a reply's first clause that way). Design, checks and numbers: `docs/qwen3-tts.md`.

ORT keeps CUDA graphs per thread, so the adapter runs its sessions on a thread of its own. A capture runs in CUDA's global mode, where a synchronizing CUDA call on any other thread (allocation, blocking copy, free) fails and invalidates it, so `backend-ort` has one process-wide gate (`gpu_gate.rs`): a graph's first runs hold it exclusively, and every other call that allocates, copies, frees or runs on the device holds it shared, in every adapter. Rules for new backend code:

- Take `gpu_shared()` around such calls; binding a host input counts (ORT copies it to the device when it is bound), binding a tensor already on the session's device does not.
- A type that owns device memory or a session ends with a `DropGate` field and implements `Drop` to fill it, so its memory is released under the gate.
- Never drop such a type while the same thread holds a guard (the std `RwLock` is not re-entrant: a second read can wait behind a queued writer forever): build output tensors after the guard of the run is released.

Opt-in real-model test: `LOCAL_QWEN3_TTS_MODEL_DIR=<abs dir> LOCAL_QWEN3_TTS_REFERENCE=<abs wav> ORT_DYLIB_PATH=<onnxruntime 1.31> cargo test --release -p local-adapter-qwen3-tts --features cuda real_model_smoke_if_env_set -- --nocapture`.

## IndexTTS FP32 and text normalization boundary

IndexTTS ONNX support uses root FP32 artifacts with CUDA-first, CPU-fallback intent. The default catalog downloads the explicit `IndexTTS_A.onnx` through `IndexTTS_F.onnx` (no separate E-prefill graph: `IndexTTS_E.onnx` performs the prompt prefill when fed zero-length KV caches), `bpe.model`, and manifest files from `ModaLeap/indextts-1.5-onnx` into `workdir/models/indextts-1.5-onnx`; export/package tooling can also write the same root layout. Runtime validation loads that root directly and no longer auto-selects `fp16/` for CUDA or `q4/` for CPU. Existing `q4/` or `fp16/` model caches may remain on disk but are ignored by current code and docs. All six A, B, C, D, E, and F sessions are loaded from one `OrtBackend` built from `spec.runtime.provider_order` and are included in its provider report; code/policy support is present, while real NVIDIA hardware validation is not.

The official IndexTTS 1.5 frontend (`workdir/models/index-tts-v1.5/indextts/utils/front.py` and `common.py`) uses WeTextProcessing/pynini TN when available, but its tokenizer path does **not** convert arbitrary Hanzi to pinyin. It protects explicit tone-number pinyin and Chinese-name placeholders around TN, expands a small English `'s` contraction pattern, applies a punctuation replacement map, then calls `tokenize_by_CJK_char`, which splits each CJK character and uppercases non-CJK segments before SentencePiece.

The default runtime path is the Rust frontend plus local SentencePiece. Explicit token ids (`text_token_ids`, `pretokenized_text_ids`, or `indextts_text_token_ids`) remain available for oracle/debug use; when present, the adapter validates a non-empty integer list in a sane range and feeds those ids to graph B directly, skipping local tokenization but preserving the A/B/C/D/E/F graph flow.

Long input is planned into ordered, punctuation-aware segments (120 model tokens by default, with a hard token split when no punctuation is available). Graph A processes the reference once per request; graphs B-F process each segment, and successful waveforms are joined with 200 ms of silence only between segments. Manifest/model metadata may override `max_text_tokens_per_segment`, `inter_segment_silence_ms`, `max_generate_length`, and generation start/stop tokens; old manifests retain the defaults. Artifact manifest values are loaded first and explicit model metadata is applied second, so deployment metadata intentionally has final precedence. The checked-in catalog does not redundantly set generation values, allowing an artifact's exported safety limits (for example, its `max_generate_length`) to take effect. Every present canonical or alias field must be a representable integer or integer string; malformed values fail model loading rather than silently reverting to a default.

On CPU-only Arch Linux, IndexTTS sessions use sequential ORT graph execution and a bounded intra-op pool. `LOCAL_INDEXTTS_ORT_INTRA_THREADS` overrides its default of `min(logical CPUs, 8)`, and `LOCAL_INDEXTTS_ORT_INTER_THREADS` overrides the default `1`; invalid or zero values fail model loading clearly. These settings apply only to IndexTTS-created CPU sessions and make no Intel/CUDA assumptions. For a Ryzen 7 5800H (16 logical CPUs), start with:

```bash
LOCAL_INDEXTTS_ORT_INTRA_THREADS=8 LOCAL_INDEXTTS_ORT_INTER_THREADS=1 <service command>
```

Benchmark representative short, punctuation-rich long, and punctuation-free long inputs after warm-up, recording wall time, generated audio duration, real-time factor, and CPU utilization. Compare nearby intra-op values such as 6, 8, and 10 one at a time; topology, thermals, memory bandwidth, and ORT builds vary, so no throughput gain is promised without measurement on the target machine.

The Rust adapter frontend follows the official structure without vendoring pynini: `OfficialLike` ports `tokenize_by_CJK_char`/`de_tokenized_by_CJK_char`, official punctuation replacement maps/order, the official English contraction subset, tone-number pinyin protection/correction (`<pinyin_a>`, `ju4` -> `JV4`), name placeholders (`<n_a>`), TextTokenizer-style encode/decode and sentence split helpers. It deliberately leaves Hanzi as Hanzi by default (`你好` -> `你 好`). Placeholder names match official `a..z`; beyond 26 protected items Rust uses a collision-safe alphabetic extension instead of Python's `chr(ord('a') + i)` punctuation spillover. Lightweight TN now covers fullwidth ASCII, Chinese/Arabic digit runs, `YYYY年MM月DD日`, `YYYY/MM/DD`, `HH:MM` with optional AM/PM, percentages, currency signs, email protection, plus forms, and common units such as `km/h`, `km`, `kg`, `g`, `GB/MB`, `m/s`, and `℃`. Remaining gaps are concrete WeTextProcessing/pynini FST classes: exhaustive Chinese/English cardinal/ordinal morphology, phone/address/fraction rules, rich currency expressions (`RMB 20`, ranges, cents), context-sensitive abbreviation expansion, and locale-specific cases from the official TN graphs. The old deterministic Hanzi-to-pinyin behavior remains available only for experiments via `LOCAL_INDEXTTS_TEXT_FRONTEND=pinyin_explicit` or `preprocess_text_for_index_tts_with_mode(..., PinyinExplicit)`; it uses the `pinyin` crate (`with_tone_num_end`, no default feature set) and has the known single-reading/polyphone limitation.

For official parity research without starting services, run `python -m scripts.local.indextts_text_parity --text "你好 OpenAI"`. The helper imports the official source tree from `workdir/models/index-tts-v1.5`, prefers `workdir/models/IndexTTS-1.5/bpe.model` and falls back to `workdir/models/indextts-1.5-onnx/bpe.model`, runs the non-service Rust dump binary, and writes normalized/tokenized/token-id equality plus summary counts under `workdir/data/indextts-text-parity-<timestamp>.json`. It supports repeated `--text`, `--input-json` (including stdin with `-`), and `--batch-file`; use `--no-rust-frontend` to skip the Rust comparator. If dependencies are missing, normal runs still write a missing-dependency report with setup hints; use `--fail-on-missing` in CI. On Windows, `pynini`/WeTextProcessing installation is commonly limited, so prefer Linux/WSL or conda-forge (`conda install -c conda-forge pynini`, then install the official project requirements) when exact official TN is required.

Optional IndexTTS ASR cross-validation lives in the Python harness, not in ad-hoc curl scripts. Run `python -m scripts.local.smoke --tests indextts_asr --indextts-frontend auto --workdir ./workdir --model-dir ./workdir/models` or add `--indextts-asr-check` to an existing smoke run. The flow enables IndexTTS, uses the Rust frontend by default (official Python only when explicitly requested), synthesizes a WAV through generic `create_task`/upload/`start_task`, transcribes that WAV with the SenseVoice ASR generic task path, and saves `workdir/data/smoke-indextts-asr-<timestamp>.json` containing the source text, frontend mode, token-id source, normalized expected text, WAV path/URL, ASR text, simple similarity/coverage, and missing/extra character summaries.

## Mandarin text frontend (zh-tts-frontend)

Three workspace crates replace the lightweight TN rules and add polyphone readings for IndexTTS 1.5 and 2.5:

- `crates/text/wetext` (`local-wetext`): wetext-rs vendored (Apache-2.0) and fixed to match Python `wetext` 0.1.0 exactly (arc-sorted FSTs, exact tropical-weight shortest path, Unicode digits); `tests/parity_test.rs` checks 271 WeTextProcessing cases.
- `crates/text/jieba` (`local-jieba`, lib `jieba_rs`): jieba-rs 0.11 vendored (MIT) with `Jieba::posseg_cut`, a literal port of Python `jieba.posseg` including its Viterbi (see its `NOTICE.md`).
- `crates/text/zh-tts-frontend`: PaddleSpeech's g2pW Mandarin frontend in Rust (clause split, posseg, `pre_merge_for_modify`, whole-clause g2pW INT8 on CPU with the pypinyin fallback, `polyphonic.yaml`, `ToneSandhi`), plus a Mainland layer: g2pW's labels and single-reading table come from a Taiwan dictionary (星期 `qi2`, 垃圾 `le4 se4`, 危 `wei2`, 着急 `zhao1`), so in Mainland mode characters g2pW does not disambiguate take pypinyin's reading, its predictions are mapped onto the standard readings of 通用规范汉字字典/现代汉语词典 (`mainland/readings.tsv`), and g2p-mix's corrections and 738 phrase readings apply. Against a Python replay of PaddleSpeech (`scripts/local/zh_frontend_oracle.py`) it matches 19,969 of 19,969 characters (`tests/parity_test.rs`). On the clean CPP polyphone test (8,935 targets, `examples/cpp_bench.rs`) it scores 95.22% with the Mainland layer and 88.10% without (pypinyin alone: 89.38%; CPP only scores polyphones, so the Taiwan readings of everyday characters above do not show in it).

The IndexTTS 1.5 and 2.5 specs download the published assets, [ModaLeap/zh-tts-frontend](https://huggingface.co/ModaLeap/zh-tts-frontend), into `zh-tts-frontend/` inside their model directories (a Hugging Face artifact's `path` names a subdirectory of the model directory). Rebuild the assets (about 170 MB) with `python -m scripts.local.zh_frontend_export --paddlespeech <checkout> --g2pw-model-dir <ModelScope pengzhendong/g2pw> --g2pw-package-dir <site-packages/g2pw> --g2p-mix <checkout> --out workdir/models/zh-tts-frontend` in an environment with jieba, pypinyin, pypinyin-dict, pyyaml and wetext; it also copies in the release files (model card, `NOTICE`, `LICENSES/`, per-file licenses in `manifest.json`) from `scripts/local/zh_frontend_release/`, and `python -m scripts.local.zh_frontend_release <dir>` adds them to an existing export. Both IndexTTS adapters load them from `LOCAL_ZH_TTS_FRONTEND_DIR`, else from `zh-tts-frontend` inside their artifact directory, else from `zh-tts-frontend` next to it (`<model_dir>/zh-tts-frontend`); without them, or with `LOCAL_ZH_TTS_FRONTEND=off`, they keep the built-in rules.

With the frontend, `normalize_text` runs WeText `zh`/`en` TN (IndexTTS `TextNormalizer` settings) in place of the lightweight pass, then writes each Chinese character whose reading in context differs from its dictionary reading as pinyin: inline for 1.5 (`银 HANG2`), `<行|HANG2>` for 2.5. Readings use citation tones except neutral-tone words (`东西` -> `XI5`); third-tone and 一/不 sandhi are left to the model. Deployments can fix word readings in `<frontend dir>/user_phrases.tsv` (`word<TAB>pin1 yin1` per line, `#` comments); these words are added to the segmenter and override every other stage.

Opt-in checks: `LOCAL_ZH_TTS_FRONTEND_DIR=<dir> ORT_DYLIB_PATH=<onnxruntime> cargo test -p local-adapter-index-tts --test mandarin_frontend -- --nocapture`, and for audio `LOCAL_INDEXTTS2_AB_DIR=<out dir>` with the IndexTTS-2.5 real-model variables runs `mandarin_frontend_ab_if_env_set`, which writes the same sentences read with and without the frontend; `cargo run --release -p local-adapter-sensevoice-asr --example transcribe -- <sensevoice dir> <wav>...` transcribes them.



## Legacy JSON-RPC API

The controller exposes the legacy JSON-RPC API on port `17890` only at canonical `POST /rpc/admin` for admin/model operations and canonical `POST /rpc/infer` for inference/task operations. `/rpc/admin` requires `LOCAL_ADMIN_TOKEN`; `/rpc/infer` is open when `LOCAL_MCP_INFER_TOKENS` is empty and otherwise accepts any token in that comma-separated list. The same inference-token policy guards OpenAI-compatible ASR, TTS, embeddings, and all rerank aliases; `GET /v1/models` remains an open catalog route. These legacy JSON-RPC routes are not the standard MCP protocol.

```json
{"jsonrpc":"2.0","id":1,"result":{}}
```

Errors use:

```json
{"jsonrpc":"2.0","id":1,"error":{"code":-32000,"message":"..."}}
```


The API accepts core `ModelSpec` JSON, not MCP/OpenAI-specific schemas. `list_models` and `get_model` add the computed `downloaded` and `download_state` fields without persisting those runtime fields into `ModelSpec`. `download_model` only queues background work and immediately returns `accepted`, `deduplicated`, and the aggregate status. Calls for the same model are deduplicated while a download is active, and calls for an already complete model do not start another task. Query `get_model_download_status` on either the admin MCP catalog or legacy `/rpc/admin` for aggregate and per-artifact state. Status (`list_models`, `get_model`, `get_model_download_status`, startup) never hashes: an artifact counts as downloaded with a matching completion record, or when its file is present with the spec's pinned `size` (URL artifacts pin `sha256` and `size`; a present file of another size is `failed`, and `download_model` replaces it); a present file with no pinned size counts as present. `download_model` itself verifies the configured SHA-256 when it writes a file or reuses an existing one; partial URL downloads are written to a side file and replaced only after the complete response is durable. Artifact configuration changes transactionally invalidate obsolete download rows, and successful files remain reusable when a failed multi-file download is retried.

## Standard MCP Streamable HTTP API

The controller also starts official SDK-backed standard MCP services on a separate bind: admin tools at `http://127.0.0.1:17892/mcp/admin` and inference tools at `http://127.0.0.1:17892/mcp/infer`. The catalogs are disjoint and cross-catalog `tools/call` requests are rejected. Override only the bind with `--mcp-bind` or `LOCAL_MCP_BIND`.


Authentication is shared across standard MCP, legacy RPC, and OpenAI-compatible inference routes. Admin always requires `LOCAL_ADMIN_TOKEN`. Inference optionally uses the comma-separated `LOCAL_MCP_INFER_TOKENS`; a configured non-empty list is enforced everywhere. Both support Bearer authentication plus their dedicated `x-local-admin-token` / `x-local-infer-token` headers. Keep the host publish loopback-only unless the surrounding network policy is intentional.

Validate a running controller with the official Python SDK client. Do not validate this endpoint with raw HTTP JSON-RPC; use official Python MCP SDK or rmcp client semantics for MCP protocol calls. Raw `urllib`/HTTP is used by the smoke client only for asset bytes uploaded/downloaded through signed URLs returned by MCP tools.

```bash
python -m scripts.local.mcp_standard_client --admin-token "$LOCAL_ADMIN_TOKEN" --full
```

The smoke harness has aliases that start controller/worker and run the same client or the legacy RPC helpers:

```bash
python -m scripts.local.smoke --tests rpc --workdir ./workdir --model-dir ./workdir/models
python -m scripts.local.smoke --tests mcp --workdir ./workdir --model-dir ./workdir/models
python -m scripts.local.smoke --tests all --workdir ./workdir --model-dir ./workdir/models
```




- `mcp` expands to standard MCP SDK coverage on `/mcp/admin` and `/mcp/infer`: authentication, isolated tool listings, admin/catalog/assets, generic task flow, and direct inference where local resources/artifacts are available.
- `all` expands both groups and still respects sensible skip flags.
- `sensevoice-asr` is the SenseVoice ASR smoke test.


```bash
python -m scripts.local.smoke --tests sensevoice-asr --workdir ./workdir --model-dir ./workdir/models
```

## Model catalog, SQLite, and workdir layout

Startup initializes a SQLite store at `workdir/data/local.db` by default and creates `workdir/models` for artifacts. The controller and worker accept `--workdir` and `--model-dir` while preserving the existing positional config path. Config files may also set `workdir`, `data_dir`, `database_path`, `model_dir`, and `providers_conf_dir` (formerly `models_conf_dir`, still accepted).

Built-in defaults are code-defined in `local-registry` and seeded into SQLite first. YAML specs from `configs/providers/<category>/` (flat YAML files right in that directory are read too) are loaded afterwards and upsert by id, so they override or extend the built-in catalog. Existing database enabled/disabled state is preserved when built-ins are re-seeded, while YAML/admin upserts can explicitly change the enabled flag.

Model upserts are normalized by `SqliteModelStore` before persistence. The adapter-facing `ModelArtifact.path` is always forced under `model_dir/<model_id>/...`:

- Local external paths are preserved as `ModelArtifact.source_path` and imported/copied into the stable destination by `download_model`.
- Hugging Face multi-file artifacts use `model_dir/<model_id>` as the root and download matched/explicit files below it while preserving repo-relative file paths. Single-file HF artifacts use `model_dir/<model_id>/<filename>`.
- URL artifacts use `model_dir/<model_id>/<relative-path-or-url-basename>`.

Destination components reject absolute paths, `.` and `..` traversal. Absolute paths are accepted only as Local `source_path` values. `download_model` rewrites and persists the normalized spec before doing any artifact work, so subsequent controller/worker startups use stable paths.

Persisted tables cover:

- `models`: `ModelSpec` JSON plus an indexed enabled column.
- `artifact_downloads`: per-artifact download state, path, optional expected sha256, and message.
- `workers`: last registered/heartbeat `NodeStatus` JSON.
- `jobs`: minimal task/job state (`queued`, `running`, `succeeded`, `failed`) keyed by `InferenceTask.id`.

The controller depends on the store for metadata/status only. It still does not depend on runtime or adapters and does not load models.

## Default model choices

Every model in `configs/providers`, with its source, revision, export command and options, is described per category in [`docs/models/`](models/README.md).

Remote downloads use Hugging Face resolve URLs or direct URLs. `HF_TOKEN`/`HUGGINGFACE_HUB_TOKEN` is used for Hugging Face metadata and file requests when present. Explicit HF `files` remain supported; `allow_patterns` are expanded by reading HF model metadata siblings and matching simple `*`/`?` globs. SHA-256 is verified by downloads only when configured; otherwise status records that verification was skipped. IndexTTS 1.5 likewise hashes only its two manifests at load and checks the 1.9 GB `IndexTTS_E.onnx` by the size its (hashed) `manifest.json` gives it. No Candle/Python/C++/sidecar path is implemented.

Release smoke examples:

```bash
cargo build --release --bins
python -m scripts.local.smoke --skip-build --release --tests mcp --workdir ./workdir --model-dir ./workdir/models --ready-timeout 60 --request-timeout 600
python -m scripts.local.smoke --skip-build --release --tests rpc --workdir ./workdir --model-dir ./workdir/models --ready-timeout 60 --request-timeout 600
```
