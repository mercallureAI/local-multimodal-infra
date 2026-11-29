# OCR

| Model | For | Get it | Runs on |
| --- | --- | --- | --- |
| `ppocrv5-mobile-onnx` | text lines in photos, screens, game frames | download (~21 MB) | CPU or CUDA |
| `unlimited-ocr-2-onnx` | whole documents (one or more pages), with layout and tables; tiles for dense pages | local export | CUDA only (6 GB VRAM) |

## `ppocrv5-mobile-onnx`

PaddleOCR's PP-OCRv5 mobile detection and recognition (Chinese, English,
Japanese and more in one model, Apache-2.0) from
[ilaylow/PP_OCRv5_mobile_onnx](https://huggingface.co/ilaylow/PP_OCRv5_mobile_onnx)
at `f97b337b3ac256f9dffcac5fc53955082d919d58`, with the dictionary from
[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR/blob/a38c087bcb2579f9ccc2068aea02ec893b1c2311/ppocr/utils/dict/ppocrv5_dict.txt)
([spec](../../configs/providers/ocr/ppocrv5-mobile.yaml)). Lines come back
top to bottom, left to right.

```bash
curl --data-binary @frame.png -H "authorization: Bearer $TOKEN" \
  'http://127.0.0.1:17890/v1/ocr/lines?model=ppocrv5-mobile-onnx'
# {"lines": [{"text", "confidence", "bbox"}]}
```

Generic task: `ocr.lines` (upload one `image`: PNG, JPEG or BMP; render PDF
pages to images first; more than one file is refused, one task per image).
It also reads the text in images sent to [content moderation](moderation.md).

It is made for photos, screenshots, UI and game frames. Documents and scans
(dense or multi-column pages, several pages, scripts beyond Chinese, English
and Japanese) go to [`ocr.recognize`](#unlimited-ocr-2-onnx): on those this
mobile detector finds few lines, with low confidence. `max_side` (param, or
`?max_side=` on `/v1/ocr/lines`; 320 to 4096, default the spec's
`det_limit_side_len`) sets the longer side the image is scaled down to for
detection: raise it for small print on a large image, at more time.

| Metadata | Spec value | Meaning |
| --- | --- | --- |
| `det_limit_side_len` | 1280 | longest side for detection (adapter default 960); 1280 keeps far, small name tags in 720p frames |
| `rec_batch` | 32 | lines per recognition batch (adapter default 8) |
| `rec_batch_columns` | 6400 | padded columns per batch, bounds VRAM on text-dense screenshots |
| `det_thresh`, `box_thresh`, `unclip_ratio` | 0.3, 0.6, 1.5 | DB detection post-processing |
| `min_confidence` | 0.5 | lines below are dropped |

## `unlimited-ocr-2-onnx`

[baidu/Unlimited-OCR-2](https://huggingface.co/baidu/Unlimited-OCR-2) (DeepEncoder +
DeepSeek-V2 MoE decoder with SR-SWA attention) at
`cb16b920ec2249c4b280f3aa67942e00b5099122`
([spec](../../configs/providers/ocr/unlimited-ocr-2.yaml)). A request holds one
or more **documents**; the pages of a document are parsed together in one
sequence (cross-page context, as upstream's multi-page prompt), and the
documents of a request decode in parallel in one batch.

### How pages are read (`vision_mode`)

| `vision_mode` | Pages |
| --- | --- |
| `base` | each page padded to 1024×1024: 273 image tokens, fast |
| `gundam` | also as 640×640 tiles (2–16 per page, by its aspect ratio): 900–1800 image tokens; reads small and dense print |
| `auto` (default) | gundam for one-page documents (upstream's default for one image), base for longer ones; a document whose decoding loops in base mode is read again in gundam mode |

On a page it cannot read (small print scaled down, a poor scan) the model can
fall into a loop, repeating one phrase or block until the token budget runs
out. The worker watches every document as it decodes (every 16 tokens: does
most of the recent text repeat itself, box coordinates and markup aside). In
`auto` mode a loop in base mode sends the document to a second pass with tiles;
a loop in gundam mode (or with nothing to tile) is cut out of the text and its
page closed, and the document's `finish_reason` is `repetition`. On 18 public
pages (papers, Wikipedia, receipts, old newspapers) and 219 outputs, every loop
was found 400–1000 tokens in and no ordinary page was flagged. The check looks
at one page at a time, so a page that repeats the one before it is fine. A
document too long to read with tiles (its cache would exceed both that of the
longest base document and that of one page with the most tiles) is refused in `gundam` mode and not retried with tiles
in `auto` mode. A page with more
text than the per-page budget (a whole newspaper page) ends with `length`.

### Calling

The task `ocr.recognize` (standard MCP `create_task`/`run_task`, JSON-RPC
`create_task`): upload one file per page, in page order, and choose how they
form documents with `params`:

| Params | Documents |
| --- | --- |
| none, or `"mode": "document"` | all files are one document |
| `"mode": "pages"` | each file is its own document (pages decoded in parallel) |
| `"documents": [[0, 1, 2], [3]]` | explicit documents: indices of create_task's files (from 0), slot or file names; every uploaded file must be in a document |
| `"vision_mode": "auto"` / `"base"` / `"gundam"` | how the pages are read (above) |

JSON-RPC `ocr_recognize` takes file refs directly: `image` (one page),
`images` with `mode` as above, or `documents` (each a list of file refs or
`{"pages": [...]}`), and `vision_mode`:

```json
{"jsonrpc": "2.0", "id": 1, "method": "ocr_recognize", "params": {
  "model": "unlimited-ocr-2-onnx", "vision_mode": "auto",
  "documents": [[{"path": "/data/a1.png"}, {"path": "/data/a2.png"}], [{"path": "/data/b.png"}]]}}
```

The result is `ocr_text`: `text` (every document, a blank line between them)
and `documents[]`, each with `text`, `pages[]` (the text of each page),
`generated_tokens`, `finish_reason` (`stop`, `length` when the budget ran out,
`repetition` when a loop was cut out), `vision_mode` (`base` or `gundam`, as
read in the end) and `retried` (read again with tiles). A document's text starts
each page with `<PAGE>` and each layout block with
`<BLOCK>category[x1, y1, x2, y2]<FORK>` (coordinates 0–999, titles as
`title<LEVEL1>`...), tables as HTML; gundam mode also marks underlined text
(`$\underline{\text{...}}$`).

| Metadata | Spec value | Meaning |
| --- | --- | --- |
| `vision_mode` | auto | for requests that leave it `auto` |
| `max_new_tokens` | 8192 | decode budget per page (a document gets pages × this) |
| `max_page_tokens` | 8192 | a page this long is closed (the next `<PAGE>` is forced) |
| `max_batch` | 8 | documents decoded in the same steps |
| `max_batch_slots` | 16384 | cache slots of all rows (~66 KB each); a base page takes 640, a gundam page 1152–2176 |
| `max_pages_per_document` | 32 | longer documents are refused: split them |
| `max_pages_per_request` | 256 | pages of all documents of a request |
| `cuda_graph` | true | decode as CUDA graphs of bucketed shapes (rows and block region in powers of two) |

`LOCAL_UNLIMITED_OCR_MAX_BATCH` and `LOCAL_UNLIMITED_OCR_MAX_NEW_TOKENS` override
the first two for a worker.

### Export

In the `nix develop .#ocr-export` shell
([requirements](../../scripts/local/requirements/unlimited-ocr-export.txt): torch
2.10, transformers 4.52.1 as upstream, onnx, onnxruntime-gpu 1.31):

```bash
hf download baidu/Unlimited-OCR-2 --revision cb16b920ec2249c4b280f3aa67942e00b5099122 --local-dir <src>
python -m scripts.local.unlimited_ocr_export export --source <src> --out workdir/models/unlimited-ocr-2-onnx
python -m scripts.local.unlimited_ocr_export run --package workdir/models/unlimited-ocr-2-onnx \
  --doc page1.png,page2.png --doc other.png          # two documents, decoded together
```

The package: the vision graphs (1024 global view and 640 tile, one weight file
uploaded once), the LLM prefill and decode graphs, the CUDA custom op library
(`libuocr_ops.so`), the token embedding table (kept in host memory) and the
tokenizer. Defaults: routed experts int4 (block-wise, block 64), LM head int8
(weight-only), the rest FP16. `--expert-precision int8|int4|int4-b128|int4-b64|int4-b32|fp16`
and `--lm-head-precision fp16|int8|int4` choose others, `--embeddings device`
keeps the table in the graphs. The package runs only on CUDA (`--features cuda`).

`reference --source <src> --doc a.png,b.png --out ref.json` saves upstream
`infer`'s tokens (bf16 on CUDA), `parity --package <dir> --reference ref.json`
compares the package's text with them (box coordinates ignored), and
`python -m scripts.local.unlimited_ocr_eval --reference ref.json --package name=<dir> [--gundam]`
scores packages against upstream outputs (character error rate, layout blocks,
box error).

### Quality, speed, memory

On an RTX 4090 (ORT 1.31; measured with the CUDA 12 build, the CUDA 13 one
decodes within 2% of it), against upstream's bf16 `infer` on 15
public pages (text without boxes; pages upstream itself reads differently in
FP32 and BF16 left out):

| Package | Character error | Decode memory | One row | Five one-page documents |
| --- | --- | --- | --- | --- |
| int8 experts, FP16 head, device embeddings | 0.15% | 5.2 GB | ~400 tok/s | 739 tok/s |
| int4-b64 experts, int8 head, host embeddings (default) | ~0.22% | 3.8 GB | ~470 tok/s | 833 tok/s |

(Base mode. In gundam mode the default package decodes five one-page documents
in 5.2 s at ~900 tok/s and 18 mixed pages in 40 s; GPU memory peaks at ~5.8 GB
in the vision encoder, ~4.3 GB while decoding.) Box coordinates differ from
upstream by 1/1000 at times (also between upstream's own runs). Details:
[implementation notes](../implementation-notes.md#document-ocr-unlimited-ocr-2).
