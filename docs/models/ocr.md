# OCR

| Model | For | Get it | Runs on |
| --- | --- | --- | --- |
| `ppocrv5-mobile-onnx` | text lines in photos, screens, game frames | download (~21 MB) | CPU or CUDA |
| `unlimited-ocr-2-onnx` | whole documents (one or more pages), with layout and tables | local export | CUDA only (6 GB+ VRAM) |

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

Generic task: `ocr.lines` (upload `image`). It also reads the text in images
sent to [content moderation](moderation.md).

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
`cb16b920ec2249c4b280f3aa67942e00b5099122`, exported with int8 experts
([spec](../../configs/providers/ocr/unlimited-ocr-2.yaml)). Each page is padded
to 1024×1024 (base mode). A request holds one or more **documents**; the pages
of a document are parsed together in one sequence (cross-page context, as
upstream's multi-page prompt), and the documents of a request decode in
parallel in one batch.

Export, in the `nix develop .#ocr-export` shell
([requirements](../../scripts/local/requirements/unlimited-ocr-export.txt): torch
2.10, transformers 4.52.1 as upstream, onnx, onnxruntime-gpu 1.31):

```bash
hf download baidu/Unlimited-OCR-2 --revision cb16b920ec2249c4b280f3aa67942e00b5099122 --local-dir <src>
python -m scripts.local.unlimited_ocr_export export --source <src> --out workdir/models/unlimited-ocr-2-onnx
python -m scripts.local.unlimited_ocr_export run --package workdir/models/unlimited-ocr-2-onnx \
  --doc page1.png,page2.png --doc other.png          # two documents, decoded together
```

`reference --source <src> --doc a.png,b.png --out ref.json` saves upstream
`infer`'s tokens (bf16 on CUDA) and `parity --package <dir> --reference ref.json`
compares the package's text with them, box coordinates ignored. The int8
experts run only on the CUDA kernels, so the worker must be built with
`--features cuda`; `--expert-precision fp16` exports FP16 experts instead.

### Calling

The task `ocr.recognize` (standard MCP `create_task`/`run_task`, JSON-RPC
`create_task`): upload one file per page, in page order, and choose how they
form documents with `params`:

| Params | Documents |
| --- | --- |
| none, or `"mode": "document"` | all files are one document |
| `"mode": "pages"` | each file is its own document (pages decoded in parallel) |
| `"documents": [[0, 1, 2], [3]]` | explicit documents: upload indices (from 0), slot or file names |

JSON-RPC `ocr_recognize` takes file refs directly: `image` (one page),
`images` with `mode` as above, or `documents` (each a list of file refs or
`{"pages": [...]}`):

```json
{"jsonrpc": "2.0", "id": 1, "method": "ocr_recognize", "params": {
  "model": "unlimited-ocr-2-onnx",
  "documents": [[{"path": "/data/a1.png"}, {"path": "/data/a2.png"}], [{"path": "/data/b.png"}]]}}
```

The result is `ocr_text`: `text` (every document, a blank line between them)
and `documents[]`, each with `text`, `pages[]` (the text of each page),
`generated_tokens` and `finish_reason` (`stop`, or `length` when the budget ran
out). A document's text starts each page with `<PAGE>` and each layout block
with `<BLOCK>category[x1, y1, x2, y2]<FORK>` (coordinates 0–999, titles as
`title<LEVEL1>`...), tables as HTML.

| Metadata | Spec value | Meaning |
| --- | --- | --- |
| `max_new_tokens` | 8192 | decode budget per page (a document gets pages × this) |
| `max_page_tokens` | 8192 | a page this long is closed (the next `<PAGE>` is forced) |
| `max_batch` | 8 | documents decoded in the same steps |
| `max_batch_slots` | 16384 | cache slots of all rows (~66 KB each); a one-page document takes 640, a 10-page one 2880 |
| `max_pages_per_document` | 32 | longer documents are refused: split them |
| `max_pages_per_request` | 256 | pages of all documents of a request |
| `cuda_graph` | true | decode as CUDA graphs of bucketed shapes (rows and block region in powers of two) |

`LOCAL_UNLIMITED_OCR_MAX_BATCH` and `LOCAL_UNLIMITED_OCR_MAX_NEW_TOKENS` override
the first two for a worker.

On an RTX 4090 (CUDA 12.8 runtime), decode runs as CUDA graphs with the
package's custom ops (`libuocr_ops.so`, built by the export; the package needs
CUDA): one row decodes ~465 tokens/s (v1: ~400), and rows in parallel share the
step, so 5 one-page documents run at ~790 tokens/s (five pages of the paper plus
the smoke page: 3.7 s, against 8.7 s as one 5-page document and 8.5 s for v1
page by page). GPU memory peaks at ~6.7 GB (vision encoder), ~5.8 GB while
decoding. Text matches upstream's bf16 `infer` with boxes ignored; box
coordinates differ by 1/1000 at times (FP16, int8 experts, resampling, and
non-deterministic CUDA kernels). `cuda_graph: false` (or
`LOCAL_UNLIMITED_OCR_CUDA_GRAPH=0`) decodes without CUDA graphs.
Details: [implementation notes](../implementation-notes.md#document-ocr-unlimited-ocr-2).
