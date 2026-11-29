# API

The controller serves every interface; requests are forwarded to a worker that
has the model.

| Interface | Address | Auth |
| --- | --- | --- |
| `lmi` command line | `LOCAL_INFRA_URL` (default `http://127.0.0.1:17890`) | inference token (`LOCAL_INFRA_TOKEN`), if configured |
| Standard MCP, inference tools | `http://127.0.0.1:17892/mcp/infer` | inference token, if configured |
| Standard MCP, admin tools | `http://127.0.0.1:17892/mcp/admin` | admin token |
| OpenAI-compatible | `http://127.0.0.1:17890/v1` | inference token, if configured (`GET /v1/models` is open) |
| JSON-RPC (legacy) | `POST /rpc/infer`, `POST /rpc/admin` | inference / admin token |

**Tokens.** `LOCAL_ADMIN_TOKEN` is always required for admin calls.
`LOCAL_MCP_INFER_TOKENS` (comma-separated) guards every inference route when
it is not empty. Send either as `Authorization: Bearer <token>`; JSON-RPC and
the OpenAI routes also take `x-local-infer-token`, admin routes
`x-local-admin-token`.
`GET /assets` (every asset) needs the admin token and `POST /assets/sign` an
inference token, as the MCP `sign_assets` does; the signed upload and
download URLs they return carry their own signature.

## OpenAI-compatible and HTTP endpoints

| Endpoint | Task | Models |
| --- | --- | --- |
| `POST /v1/chat/completions` | chat, streaming (SSE), tool calls | [chat](models/chat.md) |
| `POST /v1/embeddings` | text embedding | [embedding](models/embedding-rerank.md) |
| `POST /rerank`, `/v1/rerank`, `/v2/rerank` | reranking (vLLM / Jina / Cohere style) | [rerank](models/embedding-rerank.md) |
| `POST /v1/audio/transcriptions` | speech recognition (JSON with a file path, returns `{"text"}`) | [ASR](models/speech-recognition.md) |
| `POST /v1/audio/speech` | speech synthesis (JSON, returns a WAV file ref) | [TTS](models/speech-synthesis.md) |
| `POST /v1/moderations` | text and image moderation | [moderation](moderation.md) |
| `GET /v1/realtime` | realtime voice WebSocket | [realtime voice](realtime-voice.md) |
| `POST /v1/ocr/lines` | text lines; image as the body | [OCR](models/ocr.md) |
| `POST /v1/detect/objects` | object detection; image as the body | [vision](models/vision.md) |
| `POST /v1/depth` | metric depth grid; image as the body | [vision](models/vision.md) |
| `GET /v1/inferences` | recent inferences and their timings | below |
| `GET /v1/models` | model list; besides the OpenAI fields each model has `name`, `task_kinds`, `enabled` and `downloaded` (its files are present) | |

Only these are implemented; it is not the full OpenAI API. Point an OpenAI
client at `http://127.0.0.1:17890/v1` with an inference token as the API key.

## MCP for agents

Give an agent the inference catalog only; add the admin catalog as a separate
server only if it must download or enable models.

```json
{
  "mcpServers": {
    "local-multimodal": {
      "type": "streamable-http",
      "url": "http://127.0.0.1:17892/mcp/infer",
      "headers": { "Authorization": "Bearer <inference token>" }
    }
  }
}
```

Drop `headers` when `LOCAL_MCP_INFER_TOKENS` is empty. Never use the admin
token for the inference server.

Every inference goes through generic tasks, so an agent learns one flow:

| Tool | Use |
| --- | --- |
| `list_models` | The installed models (enabled, files present), the task kinds each runs, and for every task kind the files and `params` it takes and the output it returns. Call it first. |
| `run_task` | Create, start and wait in one call: tasks without files (`text.embed`, `chat.complete`, `tts.synthesize` without a reference voice, ...) or with files given as `asset_uri`. |
| `create_task` | A task that takes files: returns `uploads[]`; POST each file's raw bytes to its `upload_url`. |
| `start_task` | Start it once uploaded; waits and returns the result by default. |
| `wait_task`, `get_task` | Wait for, or look at, a task's state, output and files. |
| `sign_assets` | Signed upload/download URLs for assets; an uploaded asset's `uri` can be a task file's `asset_uri`. |

```json
{"task_kind": "text.embed", "params": {"input": ["hello"], "input_type": "query"}}
{"task_kind": "object.detect", "model": "yolo11n.onnx",
 "files": [{"name": "photo.jpg", "role": "image", "mime": "image/jpeg", "required": true}]}
```

Task kinds: `asr.transcribe`, `tts.synthesize`, `chat.complete`, `text.embed`,
`text.rerank`, `object.detect`, `depth.estimate`, `ocr.recognize`,
`ocr.lines`, `text.moderate`, `image.nsfw` (the realtime voice is the
`/v1/realtime` WebSocket). The admin catalog has `list_models` (every
configured model), `get_model`, `add_model`, `upsert_model`, `download_model`,
`get_model_download_status`, `enable_model`, `disable_model`, `list_nodes`,
`get_cluster_status`, `list_assets`, `search_assets`.

**Results and files.** A task's `output.type` names its shape (as
`list_models` lists). Files a task produced, such as synthesized speech, carry
a signed download `url`, signed again each time the result is returned (they
last 10 minutes; ask again with `get_task` for a new one). URLs use
`LOCAL_PUBLIC_BASE_URL`: set it to an address the agent can reach (not
`127.0.0.1` when the agent runs elsewhere), and keep
`LOCAL_UPLOAD_SIGNING_SECRET` fixed so URLs survive a restart.

**Long results.** The task tools return every result whole, however long
(the OCR lines of a dense page, long transcripts, embeddings): a client that
keeps them out of its context writes them to a file itself, as `lmi` does by
default. (`with_url_result`, which replaced results over 1000 bytes with a
preview and a download URL, is gone; it is still accepted and ignored.)

Check a running controller with the official Python SDK:
`python -m scripts.local.mcp_standard_client --admin-token <token> --full`.

## Command line (lmi)

`lmi` (`crates/client/lmi`) runs the generic tasks from a shell, for agents
that have one (a sandbox) instead of MCP tools. It talks to `/rpc/infer`:
`create_task`, a raw-byte `POST` of each file to its signed upload URL,
`start_task` with `wait`, then it saves the files the result links (speech)
in `--out-dir`, with their local `path` in place of the URL, and the whole
result as JSON beside them (`<task_kind>-<task_id>.json`). On stdout it prints
a short summary: `result_file`, `task_id`, `state`, `output_type` and the
saved `files`; `--stdout` prints the whole result instead (`lmi models` always
prints). Without `-o` the files go to the working directory; when the result
file cannot be written there (read-only), the whole result is printed on
stdout instead, with the reason on stderr and exit code 1. Errors go to stderr with exit code 1 (2 for a malformed command line).
It runs inference only: admin work stays on `/mcp/admin`.

```bash
export LOCAL_INFRA_URL=http://127.0.0.1:17890 LOCAL_INFRA_TOKEN=<inference token>
lmi models                      # installed models; files, params and output of each task kind
lmi models ocr.recognize        # one task kind
lmi run object.detect -f photo.jpg                       # role omitted: the kind's first file role
lmi run ocr.lines -f screenshot.png -p max_side:=2048    # one image per task
lmi run ocr.recognize -f p1.png -f p2.png -p mode=pages  # repeat -f for pages, in order
lmi run asr.transcribe -f audio=talk.m4a -p hotwords:='["AstrBot"]'   # KEY=string, KEY:=JSON
lmi run chat.complete --params @request.json             # all params as one JSON object
```

`lmi models` is the RPC method `list_models`, the same listing and guide as
the inference MCP's `list_models`. Signed URLs carry the controller's
`public_base_url`; `lmi` keeps their path and query and sends them to
`LOCAL_INFRA_URL` (the route from the first `/assets/` on, so a path prefix
of `public_base_url` does not matter unless it contains `/assets/`), so the
controller may be reached under another name (a container network) without
changing its config. It never uses `HTTP(S)_PROXY`. Files stream both ways;
a result file that cannot be saved gets a `download_error` in place of its
`path`, the result is still saved, and the exit code is 1. `lmi` waits as long as the task runs, with
no overall timeout: `start_task` answers when the task is done, and stopping
`lmi` abandons the task.

**Sandboxes.** Give a sandbox an inference token of its own in
`LOCAL_MCP_INFER_TOKENS` (one entry of the list, revocable alone; never the
admin token) and set `LOCAL_INFRA_URL` / `LOCAL_INFRA_TOKEN` in its
environment: anything running there can read them. With
`docker-compose.sandbox.yml` the controller joins the sandboxes' Docker
network (`bay-network`, or `LOCAL_SANDBOX_NETWORK`) as `lmi-controller`, so
`LOCAL_INFRA_URL=http://lmi-controller:17890`. Every controller port is then
reachable from the sandboxes (MCP 17892 too, still behind its tokens), and a
recreated `bay-network` needs a controller restart to join again.

Build: `nix build .#lmi` (other flakes can take this one as an input and
use `packages.x86_64-linux.lmi`), or `cargo build --release --manifest-path
crates/client/lmi/Cargo.toml`: a workspace of its own with its own
`Cargo.lock`, excluded from the root one, so it vendors and builds only a few
HTTP/JSON crates.

## JSON-RPC (legacy)

`POST /rpc/infer` takes the generic task methods, `list_models` (as the
inference MCP's), and the direct methods
`asr_transcribe`, `tts_synthesize`, `object_detect`, `ocr_recognize`,
`text_embed`, `text_rerank` and `sign_asset_urls` (the MCP catalog no longer
has these); `POST /rpc/admin` the admin ones. `ocr_recognize` takes one
`image`, `images` with `mode` (`document` / `pages`) or `documents` (lists of
pages), decoded in parallel, and `vision_mode` (`auto` / `base` / `gundam`)
([OCR](models/ocr.md#calling)). Requests are plain
JSON-RPC 2.0:

```bash
curl --fail-with-body http://127.0.0.1:17890/rpc/admin \
  -H 'content-type: application/json' -H "x-local-admin-token: $LOCAL_ADMIN_TOKEN" \
  --data '{"jsonrpc":"2.0","id":1,"method":"list_models","params":{}}'
```

Generic task flow: `create_task` → raw-byte `POST` to
`/files/upload/<task_id>/<slot>?expires=...&sig=...` → `start_task` /
`wait_task`. Task kinds: `asr.transcribe`, `tts.synthesize`, `chat.complete`,
`text.embed`, `text.rerank`, `object.detect`, `depth.estimate`,
`ocr.recognize`, `ocr.lines`, `text.moderate`, `image.nsfw`.

## Recent inferences

`GET /v1/inferences[?limit=100&kind=&exclude=]` (inference token) lists the
latest inferences of every worker (each keeps 1000; 100 returned by default):
task kind, model, start and end (Unix ms), total time and stages (queue, load,
run, first output). Each realtime voice reply adds a `voice.turn` record from
the end of speech to the reply's first audio, split into `vad`, `asr`, `gate`
(wake word decision), `llm` (first text) and `tts` (first audio). `kind` keeps
only the given kinds, `exclude` drops kinds or models (comma-separated), such
as `exclude=ocr.lines`.
