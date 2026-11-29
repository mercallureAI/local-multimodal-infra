"""Export baidu/Unlimited-OCR-2 from its PyTorch checkpoint to the LOCAL CUDA package.

The package read by ``crates/adapters/ocr/unlimited-ocr`` has three graphs:

* ``unlimited_ocr_vision.onnx``: ``pixel_values [N,3,1024,1024]`` (base mode,
  normalized with mean = std = 0.5) to ``image_features [N,273,1280]``: per
  page 16x16 projected SAM+CLIP features, an ``image_newline`` per row and a
  trailing ``view_seperator``.
* ``unlimited_ocr_prefill.onnx`` / ``unlimited_ocr_decode.onnx``: one step of
  the DeepSeek-V2 MoE decoder with SR-SWA attention, over ``L`` prompt tokens
  of one cache row (``row``), or over one token of each of ``B`` rows.

Cache. Every layer reads ``past.{l}.{key,value}`` ``[B,10,C,128]`` (FP16)
and ``past.{l}.router`` ``[B,1,C,128]`` (FP32) and writes ``present.*`` of the same
shape: prefill writes its row with ``ScatterND`` at ``(row, head, write_index)``,
decode every row's ``write_index`` with ``ScatterElements``, so the runtime binds
past and present to one device buffer shared by both graphs. ``C = R + 128``: slots ``[0, R)`` hold
the positions ``[0, R)`` of each row (its prompt, rounded up to a 32-token
block, and the first generated tokens that fall in that block), slots
``[R, R+128)`` a ring of the last 128 generated positions. ``R`` is a multiple
of 32 and at least 512 (16 blocks).

SR-SWA. Each query attends to its 128-token local window (``local_mask``,
no bias) and to the 12 best "remote" 32-token blocks of slots ``[0, R)``
among its candidates (``remote_mask``: blocks at least 4 blocks before the
query's own, restricted to image blocks of the query's page; the runtime
builds both masks, upstream's Page Gate). Block summaries are the
``head_cls`` softmax pooling of the router keys inside the block; the router
scores them with its own query, keeps the top 16, runs 1.5-entmax over them
and reads the first 12 candidates with a ``log(prior)`` bias (mean-centered),
which is upstream's inference router (vLLM ``unlimited_page2d_dash``). Both the
attention and the router use the page-2D RoPE: the runtime passes
``rope_cos`` / ``rope_sin`` ``[B, L, 128]`` of the angles (position inside the
page bucket and the page folded mod 2, times the manifest's ``rope_inv_freq``).

Outputs: ``top_values`` / ``top_ids`` ``[B,32]``, the 32 best logits of the
last position of each row (greedy decoding with the no-repeat-ngram ban and
the page-count guard needs no more).

The router of every layer is one custom op, ``local.uocr::RouterMask``
(``crates/adapters/ocr/unlimited-ocr/cuda/uocr_ops.cu``, built into the package
as ``libuocr_ops.so`` by ``scripts/local/uocr_ops_build.py``): its ~55 ONNX ops
per layer and step were most of the decode time.

Precision (defaults): LLM linear weights FP16 (FP16 GEMMs with FP32
accumulation), residual stream, norms, router and softmax FP32, KV cache FP16;
routed experts int4 block-wise (block 64, CUTLASS-prepacked by ONNX Runtime's
quantizer) through ``com.microsoft.QMoE``; LM head int8 (``MatMulNBits``); the
token embedding table in host memory. ``--expert-precision``,
``--lm-head-precision`` and ``--embeddings`` select others.

Gundam (upstream crop mode): ``unlimited_ocr_vision_tile.onnx`` reads 640x640
tiles; the runtime lays their features out before the global view's
(``page_features`` below is the reference).

The source is the ``baidu/Unlimited-OCR-2`` checkpoint, verified at revision
``cb16b920ec2249c4b280f3aa67942e00b5099122``.

``reference`` saves upstream ``infer``'s tokens for documents; ``parity`` runs
the package on them through the same host logic as the Rust runtime
(``Sequence`` / ``OnnxPackage.generate`` below) and compares the texts (box
coordinates ignored, they may differ by 1/1000); ``run`` decodes documents.

Environment: ``nix develop .#ocr-export`` (scripts/local/requirements/
unlimited-ocr-export.txt: torch 2.10, transformers 4.52.1 as upstream,
onnx, onnxruntime-gpu 1.31).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


ADAPTER = "unlimited_ocr"
MANIFEST_SCHEMA = "local.unlimited_ocr.package.v2"
SOURCE_REPO = "baidu/Unlimited-OCR-2"
SOURCE_REVISION = "cb16b920ec2249c4b280f3aa67942e00b5099122"
VISION_GRAPH = "unlimited_ocr_vision.onnx"
VISION_TILE_GRAPH = "unlimited_ocr_vision_tile.onnx"
VISION_DATA = "unlimited_ocr_vision.data"
NEWLINE = "unlimited_ocr_newline.f32"
# Gundam mode (upstream crop_mode): 640x640 tiles of 10x10 features beside the
# 1024 global view; 2..16 tiles, for pages larger than a tile.
TILE_SIZE = 640
TILE_GRID = 10
MIN_TILES = 2
MAX_TILES = 16
PREFILL_GRAPH = "unlimited_ocr_prefill.onnx"
DECODE_GRAPH = "unlimited_ocr_decode.onnx"
LLM_DATA = "unlimited_ocr_llm.data"
CUSTOM_OPS = "libuocr_ops.so"
EMBEDDINGS = "unlimited_ocr_embed.f16"
IMAGE_SIZE = 1024
GRID = 16  # 1024 / 16 (SAM patch) / 4 (downsample)
IMAGE_TOKENS = (GRID + 1) * GRID + 1
IMAGE_TOKEN_ID = 128815
PAGE_TOKEN_ID = 128827
BOS_TOKEN_ID = 0
EOS_TOKEN_ID = 1
INSTRUCTION = "Multi page parsing."
NO_REPEAT_NGRAM_SIZE = 35
NGRAM_WINDOW_PAGE = 128  # one page
NGRAM_WINDOW_DOCUMENT = 1024  # several pages (upstream's evaluation setup)
MAX_PAGE_TOKENS = 8192
# SR-SWA (config.sparse_attention_config, checked at export).
BLOCK = 32
LOCAL_BLOCKS = 4
LOCAL_WINDOW = BLOCK * LOCAL_BLOCKS
RING = LOCAL_WINDOW
TOP_M = 16
TOP_K = 12
MIN_BLOCKS = TOP_M
OUT_TOP = 32
OPSET = 18
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "config.json")
# Finite "minus infinity" for the attention mask (upstream _MASK_NEG) and the
# entmax input of non-candidates (upstream _ENTMAX_NEG).
MASK_NEG = -1.0e9
ENTMAX_NEG = -1.0e4
ACT_CLAMP = 1.0e4


def _lazy_imports():
    torch = importlib.import_module("torch")
    nn = importlib.import_module("torch.nn")
    functional = importlib.import_module("torch.nn.functional")
    return torch, nn, functional


# ---------------------------------------------------------------------------
# Upstream model
# ---------------------------------------------------------------------------


def load_upstream(source: Path, dtype: str = "fp32", device: str = "cpu"):
    torch, _, _ = _lazy_imports()
    transformers = importlib.import_module("transformers")
    model = transformers.AutoModel.from_pretrained(
        str(source),
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.float32 if dtype == "fp32" else torch.bfloat16,
        attn_implementation="eager",
    )
    model.eval()
    position_ids = model.model.vision_model.embeddings.position_ids
    if not torch.equal(position_ids.flatten().long(), torch.arange(position_ids.numel())):
        raise RuntimeError("CLIP position_ids buffer is not arange; the checkpoint loaded incorrectly")
    if device != "cpu":
        model = model.to(device)
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(source), trust_remote_code=True)
    return model, tokenizer


def sparse_settings(config) -> dict[str, Any]:
    """The SR-SWA inference settings; refuses checkpoints the graphs do not implement.

    Read from the checkpoint's own config.json: constructing the model rewrites
    ``config.sparse_attention_config`` with the training router's live state
    (upstream's inference uses a snapshot taken before, ``_CKPT_SP``).
    """
    sp = json.loads((Path(config._name_or_path) / "config.json").read_text(encoding="utf-8"))["sparse_attention_config"]
    expected = {
        "use_sparse_attention": True,
        "training_stage": "dash",
        "dash_stage0": "head_cls",
        "dash_image_only": True,
        "image_bucket_constraint": True,
        "sparse_block_size": BLOCK,
        "sparse_local_block": LOCAL_BLOCKS,
        "dash_topk_blocks": TOP_K,
        "sparse_index_dim": 128,
        "sparse_num_index_heads": 1,
        "sparse_main_rope_mode": "page2d",
        "sparse_rope_mode": "page2d",
        "sparse_rope_page_pairs": 1,
        "sparse_rope_page_mod": 2,
        "sparse_rope_page_span": 0,
        "sparse_rope_tok_freq_mode": "resample",
        "sparse_main_rope_tok_freq_mode": "resample",
        "image_token_id": IMAGE_TOKEN_ID,
        "page_token_id": PAGE_TOKEN_ID,
    }
    actual = {key: sp.get(key) for key in expected}
    if actual != expected:
        raise RuntimeError(f"unsupported sparse_attention_config {actual}; the export implements {expected}")
    if any(f != 1 for f in sp["sparse_attention_freq"]):
        raise RuntimeError("the export assumes SR-SWA in every layer")
    layers = config.num_hidden_layers
    scales = sp.get("dash_scale_per_layer") or [sp["dash_scaling_factor"]] * layers
    floors = sp.get("dash_floor_per_layer") or [sp["dash_prior_floor"]] * layers
    return {
        "tok_theta": float(sp["sparse_rope_tok_theta"]),
        "page_theta": float(sp["sparse_rope_page_theta"]),
        "sigma": float(sp.get("dash_sigma", 1.0)),
        "idx_scale": [float(s) / math.sqrt(128) for s in scales],
        "floor": [float(f) for f in floors],
    }


def check_routing(config) -> None:
    """The graphs implement upstream's ``greedy`` softmax MoE gate without
    top-k renormalization or scaling; refuse checkpoints configured otherwise."""
    expected = {
        "scoring_func": "softmax",
        "topk_method": "greedy",
        "norm_topk_prob": False,
        "routed_scaling_factor": 1.0,
    }
    actual = {key: getattr(config, key, value) for key, value in expected.items()}
    if actual != expected:
        raise RuntimeError(f"unsupported MoE routing {actual}; the export implements {expected}")


# ---------------------------------------------------------------------------
# Host logic (mirrored by the Rust runtime)
# ---------------------------------------------------------------------------


def page_image_tokens(grid: tuple[int, int] | None) -> int:
    """Image tokens of a page: the global view, plus (10w+1) x 10h tile tokens
    for a gundam page of w x h tiles."""
    if grid is None:
        return IMAGE_TOKENS
    w, h = grid
    return IMAGE_TOKENS + (TILE_GRID * w + 1) * TILE_GRID * h


def prompt_ids(tokenizer, pages) -> tuple[list[int], list[bool]]:
    """Upstream ``infer``: ``[BOS] + "<PAGE><image>" * pages + instruction``.
    ``pages``: a page count (base mode) or each page's image token count."""
    page = tokenizer.encode("<PAGE>", add_special_tokens=False)
    if page != [PAGE_TOKEN_ID]:
        raise RuntimeError(f"<PAGE> tokenizes to {page}")
    counts = [IMAGE_TOKENS] * pages if isinstance(pages, int) else list(pages)
    ids, mask = [BOS_TOKEN_ID], [False]
    for count in counts:
        ids += [PAGE_TOKEN_ID] + [IMAGE_TOKEN_ID] * count
        mask += [False] + [True] * count
    tail = tokenizer.encode(INSTRUCTION, add_special_tokens=False)
    return ids + tail, mask + [False] * len(tail)


def round_up(value: int, step: int) -> int:
    return -(-value // step) * step


class Sequence:
    """One document (one or more pages) decoded in one cache row.

    Holds everything upstream derives from the token ids: the page-2D RoPE
    coordinates and their decode state machine, the image page of every prompt
    block (Page Gate), the no-repeat-ngram and page-count state.
    """

    def __init__(self, ids: list[int], pages: int, max_page_tokens: int = MAX_PAGE_TOKENS,
                 max_new_tokens: int | None = None, ngram_window: int | None = None):
        self.ids = list(ids)
        self.pages = pages
        self.prompt = len(ids)
        self.block_region = round_up(self.prompt, BLOCK)
        p = self.prompt
        cum, c = [], 0
        for t in ids:
            c += t == PAGE_TOKEN_ID
            cum.append(c)
        last_img = max(i for i, t in enumerate(ids) if t == IMAGE_TOKEN_ID)
        self.prompt_pages = cum[last_img]
        in_prefill = [i <= last_img for i in range(p)]
        page = [max(0, cum[i] if in_prefill[i] else cum[i] - self.prompt_pages) for i in range(p)]
        self.n_pg = max(page) + 1
        counts = [0] * self.n_pg
        tok = []
        for k in page:
            tok.append(counts[k])
            counts[k] += 1
        self.pf_cnt = [0] * self.n_pg
        for i, k in enumerate(page):
            if in_prefill[i]:
                self.pf_cnt[k] += 1
        self.rope_tok = tok
        self.rope_page = page
        # Page of each prompt token as a query (upstream's page-scoped prefill):
        # image tokens and markers of page k -> k, BOS and the instruction -> -1.
        self.query_page = [
            (cum[i] - 1 if in_prefill[i] else cum[i] - 1 - self.prompt_pages) for i in range(p)
        ]
        self.query_page = [q if q >= 0 else -1 for q in self.query_page]
        # Image pages held by each prompt block (min, max), -1 for none.
        nblk = self.block_region // BLOCK
        self.block_pages: list[tuple[int, int]] = []
        for b in range(nblk):
            pg = [cum[i] - 1 for i in range(b * BLOCK, min(p, (b + 1) * BLOCK)) if ids[i] == IMAGE_TOKEN_ID]
            self.block_pages.append((min(pg), max(pg)) if pg else (-1, -1))
        # Decode state.
        self.state_page = page[-1]
        self.state_tok = tok[-1]
        self.marker_count = cum[-1]
        self.generated: list[int] = []
        self.max_page_tokens = max_page_tokens
        self.max_new_tokens = max_new_tokens or max_page_tokens * pages
        self.ngram_window = ngram_window or (NGRAM_WINDOW_DOCUMENT if pages > 1 else NGRAM_WINDOW_PAGE)
        self.guard = {"marker_cum": 0, "scanned": 0, "page_len": 0}
        self.done = False

    # -- positions and slots ---------------------------------------------
    def position(self) -> int:
        """Position of the next token fed to decode (the last generated one)."""
        return self.prompt + len(self.generated) - 1

    def slot(self, position: int, region: int) -> int:
        if position < self.block_region:
            return position
        return region + (position - self.block_region) % RING

    def local_slots(self, position: int, region: int) -> list[int]:
        lo = max(0, position - LOCAL_WINDOW + 1)
        return [self.slot(q, region) for q in range(lo, position + 1)]

    # -- Page Gate ---------------------------------------------------------
    def _remote(self, position: int, nblk: int, query_page: int) -> list[bool]:
        """Candidate remote blocks of the query at ``position``."""
        qblk = position // BLOCK
        own = len(self.block_pages)
        remote = [b <= qblk - LOCAL_BLOCKS and b < own for b in range(nblk)]
        same = [remote[b] and query_page >= 0 and self.block_pages[b][0] <= query_page <= self.block_pages[b][1]
                for b in range(nblk)]
        return same if any(same) else remote

    def prefill_masks(self, start: int, end: int, capacity: int, region: int):
        import numpy as np

        nblk = region // BLOCK
        local = np.zeros((end - start, capacity), dtype=bool)
        remote = np.zeros((end - start, nblk), dtype=bool)
        for r, q in enumerate(range(start, end)):
            local[r, max(0, q - LOCAL_WINDOW + 1): q + 1] = True
            qp = self.query_page[q]
            # Upstream: a page-k query that sees no own-page block falls back to all blocks.
            if qp >= 0 and not any(lo <= qp <= hi for lo, hi in self.block_pages):
                qp = -1
            remote[r] = self._remote(q, nblk, qp)
        return local, remote

    def decode_inputs(self, capacity: int, region: int):
        """Feeds the last generated token: advances the RoPE state machine and
        returns (token, rope_tok, rope_page, slot, local, remote)."""
        import numpy as np

        token = self.generated[-1]
        position = self.position()
        if token == PAGE_TOKEN_ID:
            self.state_page = min(self.state_page + 1, self.n_pg - 1)
            self.state_tok = self.pf_cnt[self.state_page]
            self.marker_count += 1
        else:
            self.state_tok += 1
        query_page = self.marker_count - 1 - self.prompt_pages
        if query_page >= 0 and not any(lo <= query_page <= hi for lo, hi in self.block_pages):
            query_page = -1
        local = np.zeros(capacity, dtype=bool)
        local[self.local_slots(position, region)] = True
        remote = np.array(self._remote(position, region // BLOCK, query_page), dtype=bool)
        return token, self.state_tok, self.state_page, self.slot(position, region), local, remote

    # -- sampling ----------------------------------------------------------
    def banned(self) -> set[int]:
        """Upstream ``_uocr_no_repeat_ngram`` on the generated ids."""
        gen, n = self.generated, NO_REPEAT_NGRAM_SIZE
        if len(gen) < n:
            return set()
        prefix = tuple(gen[-(n - 1):])
        start = max(0, len(gen) - self.ngram_window)
        return {gen[i + n - 1] for i in range(start, len(gen) - n + 1) if tuple(gen[i:i + n - 1]) == prefix}

    def pick(self, values, ids) -> int:
        """Greedy choice from the row's top logits with upstream's n-gram ban and
        page-count guard (``_uocr_page_count_guard``)."""
        st = self.guard
        gen = self.generated
        if len(gen) > st["scanned"]:
            tail = gen[st["scanned"]:]
            m = tail.count(PAGE_TOKEN_ID)
            if m:
                st["marker_cum"] += m
                st["page_len"] = tail[::-1].index(PAGE_TOKEN_ID)
            else:
                st["page_len"] += len(tail)
            st["scanned"] = len(gen)
        banned = self.banned()
        mc = st["marker_cum"]
        if mc > self.pages:
            return EOS_TOKEN_ID
        if 0 < self.max_page_tokens <= st["page_len"]:
            return PAGE_TOKEN_ID if mc < self.pages else EOS_TOKEN_ID
        if mc < self.pages:
            banned = banned | {EOS_TOKEN_ID}
        for value, token in zip(values, ids):
            if int(token) not in banned:
                return int(token)
        raise RuntimeError("all top logits are banned")

    def push(self, token: int) -> None:
        if token == EOS_TOKEN_ID:
            self.done = True
            return
        self.generated.append(token)
        if len(self.generated) >= self.max_new_tokens:
            self.done = True


# ---------------------------------------------------------------------------
# Export modules
# ---------------------------------------------------------------------------


def keep_norms_fp32(module) -> None:
    """Runs every normalization layer of an FP16 module in FP32 (SAM's
    LayerNorm2d loses precision and can overflow in FP16)."""
    torch, nn, _ = _lazy_imports()
    for child in module.modules():
        if isinstance(child, nn.LayerNorm) or type(child).__name__ == "LayerNorm2d":
            child.float()
            inner_forward = child.forward

            def forward(x, _inner=inner_forward):
                return _inner(x.float()).half()

            child.forward = forward


EXPERT_PRECISIONS = {
    # name: (bits, block size along K or None for per output channel)
    "int8": (8, None),
    "int4": (4, None),
    "int4-b128": (4, 128),
    "int4-b64": (4, 64),
    "int4-b32": (4, 32),
    "fp16": (16, None),
}
LM_HEAD_PRECISIONS = {"fp16": None, "int8": (8, 128), "int4": (4, 32)}


def build_modules(model, vision_fp16: bool, expert_precision: str = "int8", build_llm: bool = True,
                  lm_head_precision: str = "fp16", host_embeddings: bool = False):
    expert_bits, expert_block = EXPERT_PRECISIONS[expert_precision]
    torch, nn, F = _lazy_imports()
    config = model.config
    inner = model.model
    settings = None
    if build_llm:
        check_routing(config)
        settings = sparse_settings(config)

    class Vision(nn.Module):
        def __init__(self):
            super().__init__()
            self.sam = inner.sam_model
            self.clip = inner.vision_model
            self.projector = inner.projector
            self.register_buffer("newline", inner.image_newline.detach().float().clone())
            self.register_buffer("separator", inner.view_seperator.detach().float().clone())

        def forward(self, pixel_values):
            if vision_fp16:
                pixel_values = pixel_values.half()
            sam = self.sam(pixel_values)
            clip = self.clip(pixel_values, sam)
            features = torch.cat((clip[:, 1:], sam.flatten(2).permute(0, 2, 1)), dim=-1)
            features = self.projector(features).float()
            pages = features.shape[0]
            dim = features.shape[-1]
            grid = features.view(pages, GRID, GRID, dim)
            newline = self.newline.view(1, 1, 1, dim).expand(pages, GRID, 1, dim)
            rows = torch.cat([grid, newline], dim=2).reshape(pages, GRID * (GRID + 1), dim)
            separator = self.separator.view(1, 1, dim).expand(pages, 1, dim)
            return torch.cat([rows, separator], dim=1)

    class VisionTile(nn.Module):
        """Gundam tiles: ``[N,3,640,640]`` to the projected ``[N,100,1280]``
        features (the runtime lays them out with the newlines)."""

        def __init__(self, vision):
            super().__init__()
            self.vision = vision

        def forward(self, pixel_values):
            if vision_fp16:
                pixel_values = pixel_values.half()
            sam = self.vision.sam(pixel_values)
            clip = self.vision.clip(pixel_values, sam)
            features = torch.cat((clip[:, 1:], sam.flatten(2).permute(0, 2, 1)), dim=-1)
            return self.vision.projector(features).float()

    class RoutedExperts(torch.autograd.Function):
        """``com.microsoft.MoE`` in the graph; an FP32 reference when traced."""

        @staticmethod
        def forward(ctx, hidden, router_logits, fc1, fc2, fc3, top_k):
            scores = router_logits.float().softmax(dim=-1)
            weights, experts = torch.topk(scores, k=top_k, dim=-1, sorted=False)
            x = hidden.float()
            out = torch.zeros_like(x)
            for slot in range(top_k):
                for row in range(x.shape[0]):
                    e = int(experts[row, slot])
                    gate = x[row] @ fc1[e].float().t()
                    up = x[row] @ fc3[e].float().t()
                    act = F.silu(gate) * up
                    out[row] += weights[row, slot] * (act @ fc2[e].float().t())
            return out.to(hidden.dtype)

        @staticmethod
        def symbolic(g, hidden, router_logits, fc1, fc2, fc3, top_k):
            return g.op(
                "com.microsoft::MoE",
                hidden,
                router_logits,
                fc1,
                g.op("Constant", value_t=torch.tensor([], dtype=torch.float16)),
                fc2,
                g.op("Constant", value_t=torch.tensor([], dtype=torch.float16)),
                fc3,
                k_i=top_k,
                activation_type_s="silu",
                normalize_routing_weights_i=0,
            )

    class QuantRoutedExperts(torch.autograd.Function):
        """``com.microsoft.QMoE`` (int8, gate and up fused in fc1). Tracing only
        needs the output shape: the graph is checked by ``parity``."""

        @staticmethod
        def forward(ctx, hidden, router_logits, fc1, scales1, fc2, scales2, top_k):
            return torch.zeros_like(hidden)

        @staticmethod
        def symbolic(g, hidden, router_logits, fc1, scales1, fc2, scales2, top_k):
            empty = lambda: g.op("Constant", value_t=torch.tensor([], dtype=torch.float16))
            extra = {"block_size_i": expert_block} if expert_block else {}
            return g.op(
                "com.microsoft::QMoE",
                hidden,
                router_logits,
                fc1,
                scales1,
                empty(),
                fc2,
                scales2,
                empty(),
                k_i=top_k,
                activation_type_s="swiglu",
                swiglu_fusion_i=2,
                normalize_routing_weights_i=0,
                expert_weight_bits_i=expert_bits,
                **extra,
            )

    class LinearNBits(torch.autograd.Function):
        """``com.microsoft::MatMulNBits`` (weight-only int8/int4, block-wise,
        symmetric); a plain FP16 MatMul of the dequantized weight when traced."""

        @staticmethod
        def forward(ctx, x16, packed, scales, reference, n, k, bits, block):
            return torch.matmul(x16, reference)

        @staticmethod
        def symbolic(g, x16, packed, scales, reference, n, k, bits, block):
            return g.op("com.microsoft::MatMulNBits", x16, packed, scales,
                        K_i=k, N_i=n, bits_i=bits, block_size_i=block, accuracy_level_i=0)

    class ScatterRows(torch.autograd.Function):
        """``ScatterND(data, indices, updates)``: written in place when the
        runtime binds the output to the input's memory."""

        @staticmethod
        def forward(ctx, data, indices, updates):
            out = data.clone()
            idx = indices.reshape(-1, indices.shape[-1])
            out[tuple(idx[:, i] for i in range(idx.shape[1]))] = updates.reshape(idx.shape[0], -1).to(out.dtype)
            return out

        @staticmethod
        def symbolic(g, data, indices, updates):
            return g.op("ScatterND", data, indices, updates)

    class RouterMask(torch.autograd.Function):
        """``local.uocr::RouterMask`` (libuocr_ops.so) in the graph; the reference
        router (scripts/local/uocr_ops_check.reference) when traced."""

        @staticmethod
        def forward(ctx, rq, keys, cls_q, remote_mask, local_mask, z_scale, floor, sigma):
            from .uocr_ops_check import reference

            batch, seq, dim = rq.shape
            nblk = (keys.shape[1] - RING) // BLOCK
            mask = reference(rq, keys, cls_q.view(-1), remote_mask, local_mask, z_scale, floor, sigma)
            return mask.half(), torch.zeros(batch, nblk, dim)

        @staticmethod
        def symbolic(g, rq, keys, cls_q, remote_mask, local_mask, z_scale, floor, sigma):
            return g.op("local.uocr::RouterMask", rq, keys, cls_q, remote_mask, local_mask, outputs=2,
                        ring_i=RING, block_i=BLOCK, top_m_i=TOP_M, top_k_i=TOP_K,
                        z_scale_f=z_scale, floor_f=floor, sigma_f=sigma)

    class QkvRope(torch.autograd.Function):
        """``local.uocr::QkvRope`` (libuocr_ops.so) in the graph; the reference
        (scripts/local/uocr_ops_check.qkv_rope_reference) when traced."""

        @staticmethod
        def forward(ctx, proj, cos, sin, norm_w, heads, eps, q_scale):
            from .uocr_ops_check import qkv_rope_reference

            return qkv_rope_reference(proj, cos, sin, norm_w, heads, eps, q_scale)

        @staticmethod
        def symbolic(g, proj, cos, sin, norm_w, heads, eps, q_scale):
            return g.op("local.uocr::QkvRope", proj, cos, sin, norm_w, outputs=5,
                        heads_i=heads, eps_f=eps, q_scale_f=q_scale)

    def half(weight):
        return nn.Parameter(weight.detach().to(torch.float16).clone(), requires_grad=False)

    def quantize_experts(weights):
        """``[E, N, K]`` to CUTLASS-prepacked int8/int4 ``[E, K, N*bits/8]`` and FP16
        scales ``[E, N]`` (per output channel) or ``[E, N, K/block]`` (block-wise),
        symmetric."""
        from onnxruntime.quantization.cuda_quantizer import CudaQuantizer

        packed, scales = [], []
        for expert in weights:
            w = expert.detach().float().contiguous()
            if expert_block:
                q, scale = CudaQuantizer.qmoe_prepacked_blockwise_quantize(
                    w, expert_bits, expert_block, symmetric=True, abs_scales=True)
            else:
                q, scale = CudaQuantizer.qmoe_per_channel_quantize(w, expert_bits, True)
            packed.append(q)
            scales.append(scale)
        return torch.stack(packed).contiguous(), torch.stack(scales).to(torch.float16).contiguous()

    def quantize_linear(weight, bits, block):
        """``[N, K]`` Linear weight to MatMulNBits ``[N, K/block, block*bits/8]``
        uint8 and FP16 scales ``[N * K/block]`` (symmetric: zero point 2^(bits-1)),
        plus the dequantized ``[K, N]`` FP16 weight for tracing."""
        from onnxruntime.quantization.cuda_quantizer import CudaQuantizer

        w = weight.detach().float().contiguous()
        n, k = w.shape
        q, scale = CudaQuantizer.matmulnbits_blockwise_quantize(
            w, bits, block, symmetric=True, abs_scales=True, flatten_qweight=False)
        scale = scale.reshape(n, k // block)
        if bits == 4:
            low, high = q & 0x0F, (q >> 4) & 0x0F
            qu = torch.stack((low, high), dim=-1).reshape(n, k // block, block).float() - 8.0
        else:
            qu = q.reshape(n, k // block, block).float() - 128.0
        deq = (qu * scale.float().unsqueeze(-1)).reshape(n, k).t().contiguous().half()
        return q.contiguous(), scale.reshape(-1).to(torch.float16).contiguous(), deq

    def half_t(weight):
        """``[out, in]`` Linear weight stored ``[in, out]`` (the MatMul reads the
        parameter itself, so its name is the same in every graph)."""
        return half(weight.t().contiguous())

    def full(weight):
        return nn.Parameter(weight.detach().float().clone(), requires_grad=False)

    def rms(x, weight, eps):
        variance = x.pow(2).mean(-1, keepdim=True)
        return weight * (x * torch.rsqrt(variance + eps))

    def linear16(x16, weight_t):
        return torch.matmul(x16, weight_t)

    def rotate_half(x):
        half_dim = x.shape[-1] // 2
        return torch.cat((-x[..., half_dim:], x[..., :half_dim]), dim=-1)

    class Mlp(nn.Module):
        """SwiGLU FFN with FP16 GEMMs; the gate product is formed in FP32."""

        def __init__(self, mlp):
            super().__init__()
            self.gate = half_t(mlp.gate_proj.weight)
            self.up = half_t(mlp.up_proj.weight)
            self.down = half_t(mlp.down_proj.weight)

        def forward(self, x16):
            gate = linear16(x16, self.gate).float()
            up = linear16(x16, self.up).float()
            return linear16((F.silu(gate) * up).half(), self.down).float()

    class Moe(nn.Module):
        def __init__(self, moe):
            super().__init__()
            self.top_k = moe.num_experts_per_tok
            self.router = full(moe.gate.weight.t().contiguous())
            self.quantized = expert_bits < 16
            gate = torch.stack([e.gate_proj.weight for e in moe.experts])
            up = torch.stack([e.up_proj.weight for e in moe.experts])
            down = torch.stack([e.down_proj.weight for e in moe.experts])
            if self.quantized:
                fc1, scales1 = quantize_experts(torch.cat([gate, up], dim=1))
                fc2, scales2 = quantize_experts(down)
                self.register_buffer("fc1", fc1)
                self.register_buffer("fc1_scales", scales1)
                self.register_buffer("fc2", fc2)
                self.register_buffer("fc2_scales", scales2)
            else:
                self.fc1 = half(gate)
                self.fc2 = half(down)
                self.fc3 = half(up)
            self.shared = Mlp(moe.shared_experts)

        def forward(self, x):
            flat = x.reshape(-1, x.shape[-1])
            logits = torch.matmul(flat, self.router)
            flat16 = flat.half()
            if self.quantized:
                routed = QuantRoutedExperts.apply(
                    flat16, logits.half(), self.fc1, self.fc1_scales, self.fc2, self.fc2_scales, self.top_k
                ).float()
            else:
                routed = RoutedExperts.apply(flat16, logits.half(), self.fc1, self.fc2, self.fc3, self.top_k).float()
            return (routed + self.shared(flat16)).view(x.shape)

    class DenseMlp(nn.Module):
        def __init__(self, mlp):
            super().__init__()
            self.mlp = Mlp(mlp)

        def forward(self, x):
            return self.mlp(x.half())

    class Layer(nn.Module):
        """One decoder layer. The step's heads come from one projection, in the
        order q (10), router q, k (10), router k, v (10); RoPE runs on the first
        22 at once."""

        def __init__(self, layer, index):
            super().__init__()
            attn = layer.self_attn
            router = attn.dash_router
            self.eps = layer.input_layernorm.variance_epsilon
            self.input_norm = full(layer.input_layernorm.weight)
            self.post_norm = full(layer.post_attention_layernorm.weight)
            self.heads = config.num_attention_heads
            self.head_dim = attn.head_dim
            self.index_dim = router.index_dim
            assert self.heads == config.num_key_value_heads, "the export assumes MHA (no KV-head grouping)"
            assert self.index_dim == self.head_dim, "router heads share the attention RoPE"
            h = self.heads
            self.qkv = half_t(torch.cat([attn.q_proj.weight, router.q_proj.weight, attn.k_proj.weight,
                                         router.k_proj.weight, attn.v_proj.weight], dim=0))
            self.o = half_t(attn.o_proj.weight)
            # Gemma RMSNorm scales (1 + weight) of the router q and k heads.
            self.norm_w = full(torch.stack([1.0 + router.q_norm.weight.detach().float(),
                                            1.0 + router.k_norm.weight.detach().float()]))
            self.r_eps = float(router.q_norm.eps)
            # Block summary query (head_cls / sqrt(d)) and the router's score scale.
            inv = 1.0 / math.sqrt(self.index_dim)
            self.cls_q = full((router.head_cls.detach().float() * inv).view(-1, 1))
            self.z_scale = inv * settings["idx_scale"][index]
            self.q_scale = 1.0 / math.sqrt(self.head_dim)
            self.floor = settings["floor"][index]
            self.sigma = settings["sigma"]
            self.mlp = Moe(layer.mlp) if hasattr(layer.mlp, "experts") else DenseMlp(layer.mlp)

        def forward(self, hidden, cos, sin, kv_index, router_index, rows, local_mask, remote_mask,
                    past_key, past_value, past_router):
            batch, seq = hidden.shape[0], hidden.shape[1]
            h = self.heads
            x16 = rms(hidden, self.input_norm, self.eps).half()
            p16 = linear16(x16, self.qkv).view(batch, seq, 3 * h + 2, self.head_dim)
            # q, k, v [B, H, L, D] FP16 (q pre-scaled), router q [B, L, d] and k [B, 1, L, d].
            q, k, v, rq, rk = QkvRope.apply(p16, cos, sin, self.norm_w, h, self.r_eps, self.q_scale)

            # Write the step into the cache (in place), then read the rows used.
            if rows is None:  # decode: every row writes its slot (ScatterElements on the slot axis)
                key = past_key.scatter(2, kv_index, k)
                value = past_value.scatter(2, kv_index, v)
                router_keys = past_router.scatter(2, router_index, rk)
            else:  # prefill: row `rows` (ScatterND at (row, head, slot))
                key = ScatterRows.apply(past_key, kv_index, k)
                value = ScatterRows.apply(past_value, kv_index, v)
                router_keys = ScatterRows.apply(past_router, router_index, rk)
            if rows is None:  # decode: every row
                key_rows, value_rows, router_rows = key, value, router_keys[:, 0]
            else:  # prefill: its row
                key_rows = key.index_select(0, rows)                # [1, H, C, D]
                value_rows = value.index_select(0, rows)
                router_rows = router_keys.index_select(0, rows)[:, 0]  # [1, C, d]

            # SR-SWA read set and bias of every query, as an additive mask [B, 1, L, C].
            mask, _ = RouterMask.apply(rq, router_rows, self.cls_q.view(-1), remote_mask, local_mask,
                                       self.z_scale, self.floor, self.sigma)

            # FP16 GEMMs (FP32 accumulation) and FP16 masked softmax (BiasSoftmax).
            probs = (torch.matmul(q, key_rows.transpose(2, 3)) + mask).softmax(dim=-1)
            out = torch.matmul(probs, value_rows).transpose(1, 2).reshape(batch, seq, h * self.head_dim)
            hidden = hidden + linear16(out, self.o).float()
            hidden = hidden + self.mlp(rms(hidden, self.post_norm, self.eps))
            return hidden, key, value, router_keys

    class Core(nn.Module):
        """Weights and layers shared by the prefill and decode graphs."""

        def __init__(self):
            super().__init__()
            # Host embeddings: the graphs take `input_embeds` and the table stays
            # out of device memory (the runtime looks the rows up).
            self.host_embeddings = host_embeddings
            if not host_embeddings:
                self.embed = half(inner.embed_tokens.weight)
            self.layers = nn.ModuleList([Layer(layer, i) for i, layer in enumerate(inner.layers)])
            self.norm = full(inner.norm.weight)
            self.eps = inner.norm.variance_epsilon
            self.lm_head_nbits = LM_HEAD_PRECISIONS[lm_head_precision]
            if self.lm_head_nbits:
                bits, block = self.lm_head_nbits
                packed, scales, deq = quantize_linear(model.lm_head.weight, bits, block)
                self.register_buffer("lm_head_q", packed)
                self.register_buffer("lm_head_scales", scales)
                self.register_buffer("lm_head_deq", deq, persistent=False)
                self.vocab, self.hidden = model.lm_head.weight.shape
            else:
                self.lm_head = half_t(model.lm_head.weight)
            self.heads = config.num_attention_heads

        def run(self, hidden, rope_cos, rope_sin, kv_index, router_index, rows, local_mask, remote_mask, past):
            cos, sin = rope_cos, rope_sin                            # [B, L, D]
            presents = []
            for i, layer in enumerate(self.layers):
                hidden, key, value, router = layer(hidden, cos, sin, kv_index, router_index, rows, local_mask,
                                                   remote_mask, past[3 * i], past[3 * i + 1], past[3 * i + 2])
                presents += [key, value, router]
            last = rms(hidden[:, -1, :], self.norm, self.eps)
            if self.lm_head_nbits:
                bits, block = self.lm_head_nbits
                logits = LinearNBits.apply(last.half(), self.lm_head_q, self.lm_head_scales, self.lm_head_deq,
                                           self.vocab, self.hidden, bits, block).float()
            else:
                logits = linear16(last.half(), self.lm_head).float()
            top_values, top_ids = torch.topk(logits, OUT_TOP, dim=-1)
            return (top_values, top_ids, *presents)

    class Prefill(nn.Module):
        """``L`` prompt tokens of cache row ``row``; image embeddings spliced in."""

        def __init__(self, core):
            super().__init__()
            self.core = core

        def forward(self, input_ids, images_seq_mask, image_features, rope_cos, rope_sin, write_index, row,
                    local_mask, remote_mask, *past):
            # input_ids: token ids [1, L], or FP16 embeddings [1, L, H] with host embeddings.
            text = input_ids.float() if self.core.host_embeddings else F.embedding(input_ids, self.core.embed).float()
            slot = (torch.cumsum(images_seq_mask.to(torch.int64), dim=-1) - 1).clamp(min=0)
            image = image_features.index_select(0, slot[0]).unsqueeze(0)
            hidden = torch.where(images_seq_mask.unsqueeze(-1), image, text)
            seq = input_ids.shape[1]
            heads = self.core.heads
            # (row, head, slot) for every head and token: [H, L, 3]; router [1, L, 3].
            r = row.view(1, 1).expand(heads, seq)
            h = torch.arange(heads, dtype=torch.int64).view(heads, 1).expand(heads, seq)
            s = write_index.view(1, seq).expand(heads, seq)
            kv_index = torch.stack([r, h, s], dim=-1)
            router_index = torch.stack([r[:1], torch.zeros_like(s[:1]), s[:1]], dim=-1)
            return self.core.run(hidden, rope_cos, rope_sin, kv_index.unsqueeze(0), router_index.unsqueeze(0),
                                 row.view(1), local_mask, remote_mask, past)

    class Decode(nn.Module):
        """One token of each of the ``B`` cache rows."""

        def __init__(self, core):
            super().__init__()
            self.core = core

        def forward(self, input_ids, rope_cos, rope_sin, write_index, local_mask, remote_mask, *past):
            hidden = input_ids.float() if self.core.host_embeddings else F.embedding(input_ids, self.core.embed).float()
            batch = input_ids.shape[0]
            heads = self.core.heads
            dim = self.core.layers[0].head_dim
            # Each row's slot, for ScatterElements along the cache's slot axis.
            slot = write_index.view(batch, 1, 1, 1)
            kv_index = slot.expand(batch, heads, 1, dim)
            router_index = slot.expand(batch, 1, 1, self.core.layers[0].index_dim)
            return self.core.run(hidden, rope_cos, rope_sin, kv_index, router_index, None, local_mask,
                                 remote_mask, past)

    vision = Vision().eval()
    if vision_fp16:
        vision.half()
        vision.newline.data = vision.newline.data.float()
        vision.separator.data = vision.separator.data.float()
        keep_norms_fp32(vision)
    vision.tile = VisionTile(vision).eval()
    if not build_llm:
        return vision, None, None
    core = Core().eval()
    prefill, decode = Prefill(core).eval(), Decode(core).eval()
    # The module classes above close over `model` / `inner`: drop them so the
    # caller's `del model` frees the FP32 checkpoint (~13 GB) before tracing.
    model = inner = None  # noqa: F841
    return vision, prefill, decode


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def export_graph(module, args, path: Path, input_names, output_names, dynamic_axes):
    """Exports ``module`` to ``path`` with its weights in ``<path>.data``."""
    import onnx

    model = trace_graph(module, args, path, input_names, output_names, dynamic_axes)
    data = path.name + ".data"
    for stale in (path, path.with_name(data)):
        stale.unlink(missing_ok=True)
    onnx.save_model(model, str(path), save_as_external_data=True, all_tensors_to_one_file=True,
                    location=data, size_threshold=1024)
    return path


def trace_graph_fixed_pos(module, args, path: Path, input_names, output_names, dynamic_axes):
    """``trace_graph`` for an input size the vision encoder was not trained at
    (gundam tiles): SAM's and CLIP's position embeddings are resized with an
    antialiased bicubic interpolation ONNX has no operator for, so they are
    computed once eagerly at this size and traced as constants."""
    torch, _, _ = _lazy_imports()
    import sys as _sys

    encoder = None
    for child in module.modules():
        name = type(child).__module__
        if name.endswith("deepencoder"):
            encoder = _sys.modules[name]
            break
    if encoder is None:
        raise RuntimeError("the vision encoder module (deepencoder) was not found")
    originals = {name: getattr(encoder, name) for name in ("get_abs_pos", "get_abs_pos_sam")}
    cache: dict[tuple, Any] = {}

    def recording(name):
        def wrapper(abs_pos, tgt_size):
            out = originals[name](abs_pos, tgt_size)
            cache[(name, tuple(int(d) for d in abs_pos.shape), int(tgt_size))] = out.detach().clone()
            return out
        return wrapper

    def replaying(name):
        def wrapper(abs_pos, tgt_size):
            return cache[(name, tuple(int(d) for d in abs_pos.shape), int(tgt_size))]
        return wrapper

    try:
        for name in originals:
            setattr(encoder, name, recording(name))
        with torch.no_grad():
            module(*args)
        for name in originals:
            setattr(encoder, name, replaying(name))
        return trace_graph(module, args, path, input_names, output_names, dynamic_axes)
    finally:
        for name, fn in originals.items():
            setattr(encoder, name, fn)


def trace_graph(module, args, path: Path, input_names, output_names, dynamic_axes):
    """TorchScript export of ``module``; returns the model with its weights loaded."""
    torch, _, _ = _lazy_imports()
    import onnx

    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        raw = Path(scratch) / path.name
        with torch.no_grad():
            torch.onnx.export(
                module,
                args,
                str(raw),
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                opset_version=OPSET,
                do_constant_folding=True,
                custom_opsets={"com.microsoft": 1, "local.uocr": 1},
                dynamo=False,
            )
        model = onnx.load(str(raw), load_external_data=True)
    drop_moe_bias_placeholders(model)
    # Initializers no node reads (e.g. LinearNBits' tracing-only weight) would
    # otherwise land in the shared weight file and be uploaded.
    used = {name for node in model.graph.node for name in node.input}
    keep = [init for init in model.graph.initializer if init.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(keep)
    return model


ELEMENTS = {1: "f32", 10: "f16", 7: "i64", 9: "bool", 6: "i32", 2: "u8", 3: "i8"}


def save_with_shared_weights(models: dict[str, Any], out: Path, data_name: str, inline_below: int = 1024):
    """Saves graphs whose weights live in one file, each tensor stored once.

    Initializers of the same name must hold the same bytes in every graph.
    Returns the ranges of the tensors used by all graphs, for the runtime to
    upload once and share between the sessions.
    """
    from onnx import TensorProto, numpy_helper
    import onnx

    # Each tensor is written once as it is met and dropped from the graph's
    # memory; later graphs only compare a digest (the FP16-expert graphs are
    # several GB each).
    data_path = out / data_name
    offsets: dict[str, tuple[int, int]] = {}
    meta: dict[str, tuple[int, list[int]]] = {}
    users: dict[str, set[str]] = {}
    # Tensors are matched by content: the exporter names folded constants
    # (transposed weights) per graph, so one weight can carry different names
    # in two graphs, and one name different tensors. Equal content takes the
    # name it was first written under.
    by_digest: dict[str, str] = {}
    digest_of: dict[str, str] = {}
    with data_path.open("wb") as handle:
        for graph_name, model in models.items():
            renames: dict[str, str] = {}
            used: set[str] = set()
            for init in model.graph.initializer:
                raw = numpy_helper.to_array(init).tobytes()
                if len(raw) < inline_below:
                    used.add(init.name)
                    continue
                # The bytes with their type and shape: equal bytes of another
                # shape are another tensor.
                digest = hashlib.sha256(f"{init.data_type}:{list(init.dims)}:".encode() + raw).hexdigest()
                owner = by_digest.get(digest)
                if owner is not None and owner not in used:
                    name = owner
                elif digest_of.get(init.name) == digest and init.name not in used:
                    # The same tensor under its own name, also written before.
                    name = init.name
                elif init.name in digest_of or init.name in used:
                    # Taken: by a different tensor (an error unless the name is
                    # the exporter's own), or by this content met again in
                    # this graph under another order (a copy of its own).
                    if digest_of.get(init.name) != digest and not init.name.startswith("onnx::"):
                        raise RuntimeError(f"initializer `{init.name}` differs between graphs")
                    name = f"{init.name}@{Path(graph_name).stem}"
                else:
                    name = init.name
                if name != init.name:
                    renames[init.name] = name
                    init.name = name
                used.add(name)
                if name not in offsets and by_digest.get(digest) in offsets:
                    # The same bytes under another name: point at them.
                    offsets[name] = offsets[by_digest[digest]]
                    digest_of[name] = digest
                    meta[name] = (init.data_type, [int(d) for d in init.dims])
                if name not in offsets:
                    pad = (-handle.tell()) % 64
                    handle.write(b"\0" * pad)
                    offsets[name] = (handle.tell(), len(raw))
                    handle.write(raw)
                    digest_of[name] = digest
                    by_digest.setdefault(digest, name)
                    meta[name] = (init.data_type, [int(d) for d in init.dims])
                users.setdefault(name, set()).add(graph_name)
                del raw
                offset, length = offsets[name]
                init.ClearField("raw_data")
                for field in ("float_data", "int32_data", "int64_data", "double_data", "uint64_data", "string_data"):
                    init.ClearField(field)
                del init.external_data[:]
                init.data_location = TensorProto.EXTERNAL
                for key, value in (("location", data_name), ("offset", str(offset)), ("length", str(length))):
                    entry = init.external_data.add()
                    entry.key = key
                    entry.value = value
            if renames:
                for node in model.graph.node:
                    for i, name in enumerate(node.input):
                        if name in renames:
                            node.input[i] = renames[name]
    for graph_name, model in models.items():
        target = out / graph_name
        target.unlink(missing_ok=True)
        onnx.save_model(model, str(target))

    shared = []
    for name in sorted(offsets):
        if users[name] != set(models):
            continue
        data_type, dims = meta[name]
        offset, length = offsets[name]
        shared.append({
            "name": name,
            "element": ELEMENTS[data_type],
            "shape": dims,
            "offset": offset,
            "length": length,
        })
    return shared


def drop_moe_bias_placeholders(model) -> None:
    """MoE bias slots are optional: replace the export placeholders by ""."""
    graph = model.graph
    empties = set()
    for node in graph.node:
        if node.op_type == "Constant" and node.attribute and node.attribute[0].t.dims == [0]:
            empties.add(node.output[0])
    empty_inits = {init.name for init in graph.initializer if list(init.dims) == [0]}
    empties |= empty_inits
    for node in graph.node:
        slots = {"MoE": (3, 5), "QMoE": (4, 7)}.get(node.op_type) if node.domain == "com.microsoft" else None
        if slots:
            for slot in slots:
                if slot < len(node.input) and node.input[slot] in empties:
                    node.input[slot] = ""
    used = {name for node in graph.node for name in node.input}
    keep = [node for node in graph.node
            if not (node.op_type == "Constant" and node.output[0] in empties and node.output[0] not in used)]
    del graph.node[:]
    graph.node.extend(keep)
    keep_inits = [init for init in graph.initializer if not (init.name in empty_inits and init.name not in used)]
    del graph.initializer[:]
    graph.initializer.extend(keep_inits)


def cache_names(layers: int):
    past, present = [], []
    for layer in range(layers):
        for kind in ("key", "value", "router"):
            past.append(f"past.{layer}.{kind}")
            present.append(f"present.{layer}.{kind}")
    return past, present


def cmd_export(args: argparse.Namespace) -> int:
    torch, _, _ = _lazy_imports()
    source = Path(args.source).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if "llm" in args.graphs:
        # Fail before hours of tracing: nvcc and the ONNX Runtime headers of
        # the custom op library.
        from .uocr_ops_build import preflight

        preflight()
    # The manifest steps aside first and comes back last: a package whose
    # export failed half way has none, and the runtime refuses it rather than
    # loading new weights with old offsets. The old one is kept as
    # manifest.json.previous until the export is done, so a re-run after a
    # failure still knows what the graphs it does not rewrite contain.
    manifest_path = out / "manifest.json"
    previous = out / "manifest.json.previous"
    # Graphs a failed run had started to rewrite: the old manifest no longer
    # describes them, so a partial run must rewrite them too. (With a
    # manifest in place, the last run finished.)
    pending_path = out / "export.pending.json"
    if manifest_path.is_file():
        pending_path.unlink(missing_ok=True)
    pending = set(json.loads(pending_path.read_text())) if pending_path.is_file() else set()
    stale = pending - set(args.graphs)
    if stale:
        raise SystemExit(f"a failed export left {sorted(stale)} half written: export them too (--graphs ...)")
    if not manifest_path.is_file() and not previous.is_file() and set(args.graphs) != {"vision", "llm"}:
        raise SystemExit(f"{out} has no manifest: export every graph (no --graphs)")
    if manifest_path.is_file():
        manifest_path.replace(previous)
    old = json.loads(previous.read_text(encoding="utf-8")) if previous.is_file() else None
    pending_path.write_text(json.dumps(sorted(pending | set(args.graphs))))
    started = time.time()
    model, _ = load_upstream(source)
    config = model.config
    head_dim = model.model.layers[0].self_attn.head_dim
    rope = model.model.layers[0].self_attn.rotary_emb_2d_main
    args.rope = {
        "rope_inv_freq": [float(f) for f in torch.cat([rope.inv_tok, rope.inv_page]).float().tolist()],
        "rope_tok_pairs": int(rope.n_tok),
        "rope_page_mod": int(rope.page_mod),
    }
    vision, prefill, decode = build_modules(
        model,
        args.vision_precision == "fp16",
        args.expert_precision,
        build_llm="llm" in args.graphs,
        lm_head_precision=args.lm_head_precision,
        host_embeddings=args.embeddings == "host",
    )
    if "llm" in args.graphs and args.embeddings == "host":
        table = model.model.embed_tokens.weight.detach().to(torch.float16).contiguous()
        table.numpy().tofile(out / EMBEDDINGS)
        args.embeddings_table = {"file": EMBEDDINGS, "rows": int(table.shape[0]), "dim": int(table.shape[1]),
                                 "element": "f16"}
    elif "llm" in args.graphs:
        (out / EMBEDDINGS).unlink(missing_ok=True)
    del model

    layers = config.num_hidden_layers
    heads = config.num_key_value_heads
    shared = None
    vision_shared = None
    if "vision" in args.graphs:
        print("exporting vision graphs", flush=True)
        tile = vision.tile
        del vision.tile  # not a submodule of the global-view graph
        global_model = trace_graph(
            vision,
            (torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE),),
            out / VISION_GRAPH,
            ["pixel_values"],
            ["image_features"],
            {"pixel_values": {0: "pages"}, "image_features": {0: "pages"}},
        )
        tile_model = trace_graph_fixed_pos(
            tile,
            (torch.zeros(1, 3, TILE_SIZE, TILE_SIZE),),
            out / VISION_TILE_GRAPH,
            ["pixel_values"],
            ["tile_features"],
            {"pixel_values": {0: "tiles"}, "tile_features": {0: "tiles"}},
        )
        vision_shared = save_with_shared_weights({VISION_GRAPH: global_model, VISION_TILE_GRAPH: tile_model},
                                                 out, VISION_DATA)
        (out / (VISION_GRAPH + ".data")).unlink(missing_ok=True)
        vision.newline.detach().float().numpy().tofile(out / NEWLINE)

    if "llm" in args.graphs:
        batch, capacity = 2, MIN_BLOCKS * BLOCK + RING
        nblk = (capacity - RING) // BLOCK
        past_names, present_names = cache_names(layers)
        past = []
        for _ in range(layers):
            past += [torch.zeros(batch, heads, capacity, head_dim, dtype=torch.float16),
                     torch.zeros(batch, heads, capacity, head_dim, dtype=torch.float16),
                     torch.zeros(batch, 1, capacity, 128, dtype=torch.float32)]
        cache_axes = {name: {0: "batch", 2: "capacity"} for name in past_names + present_names}
        out_axes = {"top_values": {0: "rows"}, "top_ids": {0: "rows"}}

        print("exporting prefill graph", flush=True)
        seq = 4
        prefill_model = trace_graph(
            prefill,
            (
                torch.zeros(1, seq, config.hidden_size, dtype=torch.float16) if args.embeddings == "host" else
                torch.tensor([[BOS_TOKEN_ID, PAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID]], dtype=torch.int64),
                torch.tensor([[False, False, True, True]]),
                torch.zeros(2, config.hidden_size),
                torch.ones(1, seq, head_dim),
                torch.zeros(1, seq, head_dim),
                torch.arange(seq, dtype=torch.int64),
                torch.tensor(1, dtype=torch.int64),
                torch.ones(1, seq, capacity, dtype=torch.bool),
                torch.zeros(1, seq, nblk, dtype=torch.bool),
                *past,
            ),
            out / PREFILL_GRAPH,
            ["input_ids", "images_seq_mask", "image_features", "rope_cos", "rope_sin", "write_index", "row",
             "local_mask", "remote_mask", *past_names],
            ["top_values", "top_ids", *present_names],
            {
                "input_ids": {1: "sequence"},
                "images_seq_mask": {1: "sequence"},
                "image_features": {0: "image_tokens"},
                "rope_cos": {1: "sequence"},
                "rope_sin": {1: "sequence"},
                "write_index": {0: "sequence"},
                "local_mask": {1: "sequence", 2: "capacity"},
                "remote_mask": {1: "sequence", 2: "blocks"},
                **cache_axes,
                **out_axes,
            },
        )
        print("exporting decode graph", flush=True)
        decode_model = trace_graph(
            decode,
            (
                torch.zeros(batch, 1, config.hidden_size, dtype=torch.float16) if args.embeddings == "host" else
                torch.tensor([[16], [17]], dtype=torch.int64),
                torch.ones(batch, 1, head_dim),
                torch.zeros(batch, 1, head_dim),
                torch.tensor([seq, seq], dtype=torch.int64),
                torch.ones(batch, 1, capacity, dtype=torch.bool),
                torch.zeros(batch, 1, nblk, dtype=torch.bool),
                *past,
            ),
            out / DECODE_GRAPH,
            ["input_ids", "rope_cos", "rope_sin", "write_index", "local_mask", "remote_mask", *past_names],
            ["top_values", "top_ids", *present_names],
            {
                "input_ids": {0: "batch"},
                "rope_cos": {0: "batch"},
                "rope_sin": {0: "batch"},
                "write_index": {0: "batch"},
                "local_mask": {0: "batch", 2: "capacity"},
                "remote_mask": {0: "batch", 2: "blocks"},
                **cache_axes,
                "top_values": {0: "batch"},
                "top_ids": {0: "batch"},
            },
        )
        print("writing shared weights", flush=True)
        shared = save_with_shared_weights({PREFILL_GRAPH: prefill_model, DECODE_GRAPH: decode_model}, out, LLM_DATA)
        print("building the custom op library", flush=True)
        from .uocr_ops_build import build as build_custom_ops

        build_custom_ops(out / CUSTOM_OPS)

    if old is not None:
        if old.get("schema") == MANIFEST_SCHEMA and vision_shared is None:
            vision_shared = old.get("vision_shared_initializers", {}).get("tensors")
        if old.get("schema") == MANIFEST_SCHEMA:
            if shared is None:
                shared = old.get("device_shared_initializers", {}).get("tensors")
            if "vision" not in args.graphs:
                args.vision_precision = old.get("precision", {}).get("vision", args.vision_precision)
            if "llm" not in args.graphs:
                args.expert_precision = old.get("precision", {}).get("routed_experts")
                args.lm_head_precision = old.get("precision", {}).get("lm_head", "fp16")
            for key in ("rope_inv_freq", "rope_tok_pairs", "rope_page_mod"):
                args.rope.setdefault(key, old["runtime"].get(key))
            if "llm" not in args.graphs and old.get("embeddings"):
                args.embeddings_table = old["embeddings"]
    elif "llm" not in args.graphs:
        args.expert_precision = None
    for name in TOKENIZER_FILES:
        shutil.copy2(source / name, out / name)
    args.vision_shared = vision_shared
    write_manifest(out, config, args, head_dim, shared, time.time() - started)
    print(f"package written to {out}", flush=True)
    return 0


def write_manifest(out: Path, config, args, head_dim: int, shared, seconds: float) -> None:
    torch, _, _ = _lazy_imports()
    transformers = importlib.import_module("transformers")
    files = sorted(p.name for p in out.iterdir()
                   if p.is_file() and not p.name.startswith(("manifest.json", "export.pending")))
    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "adapter": ADAPTER,
        "precision": {
            "llm": "fp16-weights-fp32-activations",
            "kv_cache": "fp16",
            "routed_experts": getattr(args, "expert_precision", "fp16"),
            "lm_head": getattr(args, "lm_head_precision", "fp16"),
            "vision": args.vision_precision,
        },
        "graphs": {"vision": VISION_GRAPH, "vision_tile": VISION_TILE_GRAPH, "prefill": PREFILL_GRAPH,
                   "decode": DECODE_GRAPH},
        # Weights both vision graphs reference (uploaded once).
        "vision_shared_initializers": {
            "graphs": [VISION_GRAPH, VISION_TILE_GRAPH],
            "data_file": VISION_DATA,
            "tensors": getattr(args, "vision_shared", None) or [],
        },
        # ONNX Runtime custom op library (Linux x86_64, CUDA) the LLM graphs need.
        "custom_ops_library": CUSTOM_OPS,
        # Host embeddings: `input_ids` of the LLM graphs are FP16 embeddings
        # [B, L, dim] looked up in this raw row-major table.
        **({"embeddings": args.embeddings_table} if getattr(args, "embeddings_table", None) else {}),
        "runtime": {
            "image_size": IMAGE_SIZE,
            "image_tokens_per_page": IMAGE_TOKENS,
            # Gundam mode: tile_size tiles of tile_grid x tile_grid features,
            # min_tiles..max_tiles per page; `newline` (f32 [hidden]) ends each
            # row of tile features.
            "tile_size": TILE_SIZE,
            "tile_grid": TILE_GRID,
            "min_tiles": MIN_TILES,
            "max_tiles": MAX_TILES,
            "newline": NEWLINE,
            "image_token_id": IMAGE_TOKEN_ID,
            "page_token_id": PAGE_TOKEN_ID,
            "bos_token_id": BOS_TOKEN_ID,
            "eos_token_id": EOS_TOKEN_ID,
            "instruction": INSTRUCTION,
            "num_hidden_layers": config.num_hidden_layers,
            "num_key_value_heads": config.num_key_value_heads,
            "head_dim": head_dim,
            "router_dim": 128,
            "hidden_size": config.hidden_size,
            "vocab_size": config.vocab_size,
            "block_size": BLOCK,
            "local_window": LOCAL_WINDOW,
            "ring": RING,
            "min_blocks": MIN_BLOCKS,
            "top_logits": OUT_TOP,
            "no_repeat_ngram_size": NO_REPEAT_NGRAM_SIZE,
            "ngram_window_page": NGRAM_WINDOW_PAGE,
            "ngram_window_document": NGRAM_WINDOW_DOCUMENT,
            "max_page_tokens": MAX_PAGE_TOKENS,
            # Page-2D RoPE: angle j = tok * f[j] for j < rope_tok_pairs, else
            # (page mod rope_page_mod) * f[j]; cos/sin of [angles, angles].
            **getattr(args, "rope", {}),
        },
        "device_shared_initializers": {
            "graphs": [PREFILL_GRAPH, DECODE_GRAPH],
            "data_file": LLM_DATA,
            "tensors": shared or [],
        },
        "files": {name: {"bytes": (out / name).stat().st_size, "sha256": sha256(out / name)} for name in files},
        "provenance": {
            "script": "scripts/local/unlimited_ocr_export.py",
            "source": SOURCE_REPO,
            "revision": SOURCE_REVISION,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "opset": OPSET,
            "export_seconds": round(seconds, 1),
        },
    }
    partial = out / "manifest.json.partial"
    partial.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    partial.replace(out / "manifest.json")
    (out / "manifest.json.previous").unlink(missing_ok=True)
    (out / "export.pending.json").unlink(missing_ok=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Python runtime (the Rust adapter's contract) and parity
# ---------------------------------------------------------------------------


def preprocess(image_path: Path):
    """Base mode: pad to 1024 with the mean colour, normalize to [-1, 1]."""
    import numpy as np
    from PIL import Image, ImageOps

    # Phone photos: rotate by their EXIF orientation, as the Rust runtime does.
    image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    padded = ImageOps.pad(image, (IMAGE_SIZE, IMAGE_SIZE), color=(127, 127, 127))
    array = np.asarray(padded, dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    return array.transpose(2, 0, 1).copy()[None]


def tile_grid(width: int, height: int) -> tuple[int, int] | None:
    """Upstream ``dynamic_preprocess`` grid (w, h) for a page, None when it fits
    one tile (gundam then reads only the global view)."""
    if width <= TILE_SIZE and height <= TILE_SIZE:
        return None
    aspect = width / height
    ratios = sorted({(i, j) for n in range(MIN_TILES, MAX_TILES + 1) for i in range(1, n + 1)
                     for j in range(1, n + 1) if MIN_TILES <= i * j <= MAX_TILES}, key=lambda r: r[0] * r[1])
    best, best_diff = (1, 1), float("inf")
    area = width * height
    for ratio in ratios:
        diff = abs(aspect - ratio[0] / ratio[1])
        if diff < best_diff:
            best, best_diff = ratio, diff
        elif diff == best_diff and area > 0.5 * TILE_SIZE * TILE_SIZE * ratio[0] * ratio[1]:
            best = ratio
    return best


def preprocess_tiles(image_path: Path):
    """Gundam tiles of a page: ``(tiles [N,3,640,640], (w, h))`` or ``(None, None)``."""
    import numpy as np
    from PIL import Image, ImageOps

    image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    grid = tile_grid(*image.size)
    if grid is None:
        return None, None
    w, h = grid
    resized = image.resize((TILE_SIZE * w, TILE_SIZE * h))
    tiles = []
    for i in range(w * h):
        x, y = (i % w) * TILE_SIZE, (i // w) * TILE_SIZE
        tile = np.asarray(resized.crop((x, y, x + TILE_SIZE, y + TILE_SIZE)), dtype=np.float32) / 255.0
        tiles.append(((tile - 0.5) / 0.5).transpose(2, 0, 1))
    return np.stack(tiles), grid


def rope_cos_sin(runtime: dict, tok, page):
    """``[..., 128]`` cos and sin of the page-2D RoPE angles (float32, as the
    upstream module computes them)."""
    import numpy as np

    freq = np.array(runtime["rope_inv_freq"], np.float32)
    n_tok = runtime["rope_tok_pairs"]
    tok = np.asarray(tok, np.float32)[..., None]
    page = (np.asarray(page, np.int64) % runtime["rope_page_mod"]).astype(np.float32)[..., None]
    ang = np.concatenate([tok * freq[:n_tok], page * freq[n_tok:]], axis=-1)
    ang = np.concatenate([ang, ang], axis=-1)
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


class OnnxPackage:
    """Runs a package the way the Rust runtime does (parity and debugging)."""

    def __init__(self, package: Path, provider: str = "cuda"):
        import onnxruntime as ort

        self.package = package
        manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("schema") != MANIFEST_SCHEMA:
            raise RuntimeError(f"{package} is not a {MANIFEST_SCHEMA} package")
        self.runtime = manifest["runtime"]
        self.graphs = manifest["graphs"]
        self.providers = (["CUDAExecutionProvider", "CPUExecutionProvider"] if provider == "cuda"
                          else ["CPUExecutionProvider"])
        self.device = "cuda" if provider == "cuda" else "cpu"
        options = ort.SessionOptions()
        options.log_severity_level = 3
        ort.set_default_logger_severity(3)
        self.embeddings = None
        if manifest.get("embeddings"):
            import numpy as np

            table = manifest["embeddings"]
            self.embeddings = np.fromfile(package / table["file"], dtype=np.float16).reshape(table["rows"], table["dim"])
        library = manifest.get("custom_ops_library")
        if library:
            options.register_custom_ops_library(str(package / library))
        self.options = options
        self.sessions: dict[str, Any] = {}

    def session(self, name: str):
        import onnxruntime as ort

        if name not in self.sessions:
            self.sessions[name] = ort.InferenceSession(str(self.package / self.graphs[name]), self.options,
                                                       providers=self.providers)
            print(f"{name} provider:", self.sessions[name].get_providers()[0], flush=True)
        return self.sessions[name]

    def tokens(self, ids):
        """Token ids as the LLM graphs take them (FP16 embeddings with a host table)."""
        return ids if self.embeddings is None else self.embeddings[ids]

    def image_features(self, pixel_values):
        import numpy as np

        vision = self.session("vision")
        rows = [vision.run(None, {"pixel_values": pixel_values[i:i + 1]})[0] for i in range(pixel_values.shape[0])]
        return np.concatenate(rows, axis=0)

    def page_features(self, path: Path, gundam: bool):
        """``(features [tokens, hidden], tokens)`` of one page: upstream's layout,
        the tile rows (each ended by the newline) before the global view."""
        import numpy as np

        global_view = self.image_features(preprocess(path))[0]
        tiles, grid = preprocess_tiles(path) if gundam else (None, None)
        if tiles is None:
            return global_view, IMAGE_TOKENS
        w, h = grid
        g = TILE_GRID
        tile = self.session("vision_tile")
        feats = np.concatenate([tile.run(None, {"pixel_values": tiles[i:i + 1]})[0] for i in range(len(tiles))])
        dim = feats.shape[-1]
        local = feats.reshape(h, w, g, g, dim).transpose(0, 2, 1, 3, 4).reshape(h * g, w * g, dim)
        newline = np.fromfile(self.package / self.runtime["newline"], dtype=np.float32).reshape(1, 1, dim)
        local = np.concatenate([local, np.broadcast_to(newline, (h * g, 1, dim))], axis=1).reshape(-1, dim)
        out = np.concatenate([local, global_view], axis=0)
        assert out.shape[0] == page_image_tokens(grid)
        return out, out.shape[0]

    def generate(self, docs: list[tuple[list[int], list[bool], Any, int]], max_batch: int = 8,
                 prefill_chunk: int = 1024, max_page_tokens: int = MAX_PAGE_TOKENS, max_new_tokens=None):
        """Decodes documents (ids, image mask, features [N*273, 1280], pages)
        with up to ``max_batch`` cache rows, refilled as sequences finish.
        Returns the generated ids of each document."""
        import numpy as np
        import onnxruntime as ort

        layers = self.runtime["num_hidden_layers"]
        heads = self.runtime["num_key_value_heads"]
        head_dim = self.runtime["head_dim"]
        seqs = [Sequence(ids, pages, max_page_tokens, max_new_tokens) for ids, _, _, pages in docs]
        region = max(MIN_BLOCKS * BLOCK, max(s.block_region for s in seqs))
        capacity = region + RING
        rows = min(max_batch, len(seqs))
        caches = []
        for _ in range(layers):
            for shape, dtype in (((rows, heads, capacity, head_dim), np.float16),
                                 ((rows, heads, capacity, head_dim), np.float16),
                                 ((rows, 1, capacity, 128), np.float32)):
                caches.append(ort.OrtValue.ortvalue_from_numpy(np.zeros(shape, dtype), self.device, 0))
        past_names, present_names = cache_names(layers)
        prefill = self.session("prefill")
        decode = self.session("decode")

        def run(session, feeds):
            binding = session.io_binding()
            for name, value in feeds.items():
                binding.bind_cpu_input(name, value)
            binding.bind_output("top_values", "cpu")
            binding.bind_output("top_ids", "cpu")
            for past, present, cache in zip(past_names, present_names, caches):
                binding.bind_ortvalue_input(past, cache)
                binding.bind_ortvalue_output(present, cache)
            session.run_with_iobinding(binding)
            out = binding.copy_outputs_to_cpu()
            return out[0], out[1]

        def start(row: int, index: int):
            seq = seqs[index]
            ids, mask, features, _ = docs[index]
            flat = features.reshape(-1, features.shape[-1]).astype(np.float32)
            image_cursor = 0
            for c0 in range(0, seq.prompt, prefill_chunk):
                c1 = min(seq.prompt, c0 + prefill_chunk)
                chunk_mask = np.array([mask[c0:c1]], bool)
                n_img = int(chunk_mask.sum())
                rows_img = flat[image_cursor:image_cursor + n_img] if n_img else np.zeros((1, flat.shape[1]), np.float32)
                image_cursor += n_img
                local, remote = seq.prefill_masks(c0, c1, capacity, region)
                cos, sin = rope_cos_sin(self.runtime, [seq.rope_tok[c0:c1]], [seq.rope_page[c0:c1]])
                values, top = run(prefill, {
                    "input_ids": self.tokens(np.array([ids[c0:c1]], np.int64)),
                    "images_seq_mask": chunk_mask,
                    "image_features": rows_img,
                    "rope_cos": cos,
                    "rope_sin": sin,
                    "write_index": np.arange(c0, c1, dtype=np.int64),
                    "row": np.array(row, np.int64),
                    "local_mask": local[None],
                    "remote_mask": remote[None],
                })
            seq.push(seq.pick(values[0], top[0]))

        active: list[int | None] = [None] * rows
        pending = list(range(len(seqs)))
        nblk = region // BLOCK
        while pending or any(a is not None for a in active):
            for r in range(rows):
                while active[r] is None and pending:
                    index = pending.pop(0)
                    start(r, index)
                    if not seqs[index].done:
                        active[r] = index
            if not any(a is not None for a in active):
                break
            tokens = np.zeros((rows, 1), np.int64)
            tok = np.zeros((rows, 1), np.int64)
            page = np.zeros((rows, 1), np.int64)
            slots = np.full(rows, capacity - 1, np.int64)
            local = np.zeros((rows, 1, capacity), bool)
            remote = np.zeros((rows, 1, nblk), bool)
            for r, index in enumerate(active):
                if index is None:
                    local[r, 0, capacity - 1] = True
                    continue
                t, rt, rp, slot, lm, rm = seqs[index].decode_inputs(capacity, region)
                tokens[r, 0], tok[r, 0], page[r, 0], slots[r] = t, rt, rp, slot
                local[r, 0], remote[r, 0] = lm, rm
            cos, sin = rope_cos_sin(self.runtime, tok, page)
            values, top = run(decode, {"input_ids": self.tokens(tokens), "rope_cos": cos, "rope_sin": sin,
                                       "write_index": slots, "local_mask": local, "remote_mask": remote})
            for r, index in enumerate(active):
                if index is None:
                    continue
                seq = seqs[index]
                seq.push(seq.pick(values[r], top[r]))
                if seq.done:
                    active[r] = None
        return [s.generated for s in seqs]


def cmd_run(args: argparse.Namespace) -> int:
    """Runs the package on documents (``--doc a.png,b.png`` per document)."""
    import numpy as np
    import transformers

    package = Path(args.package).resolve()
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(package))
    pkg = OnnxPackage(package, "cuda")
    docs = []
    for doc in args.doc:
        paths = [Path(p) for p in doc.split(",")]
        pages = [pkg.page_features(p, args.gundam) for p in paths]
        ids, mask = prompt_ids(tokenizer, [count for _, count in pages])
        docs.append((ids, mask, np.concatenate([f for f, _ in pages]), len(paths)))
    t0 = time.time()
    outs = pkg.generate(docs, max_batch=args.max_batch)
    dt = time.time() - t0
    total = sum(len(o) for o in outs)
    print(f"{len(docs)} documents, {total} tokens in {dt:.1f}s ({total / dt:.1f} tokens/s)", flush=True)
    result = {}
    for doc, out in zip(args.doc, outs):
        print(f"== {doc}: {len(out)} tokens\n{tokenizer.decode(out)[:600]}", flush=True)
        result[doc] = out
    if args.json:
        Path(args.json).write_text(json.dumps(result))
    return 0


def cmd_reference(args: argparse.Namespace) -> int:
    """Upstream ``infer`` (bf16 on CUDA, as upstream's README) on documents;
    writes the JSON ``parity`` reads: name -> token ids, prompt and pages."""
    torch, _, _ = _lazy_imports()
    model, tokenizer = load_upstream(Path(args.source).resolve(), dtype=args.dtype, device="cuda")
    results = {}
    for index, doc in enumerate(args.doc):
        pages = [str(Path(p).resolve()) for p in doc.split(",")]
        name = f"doc{index}"
        started = time.time()
        res = model.infer(tokenizer, image_file=pages, crop_mode=args.crop_mode, eval_mode=True,
                          no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
                          ngram_window=NGRAM_WINDOW_DOCUMENT if len(pages) > 1 else NGRAM_WINDOW_PAGE,
                          max_new_tokens=MAX_PAGE_TOKENS * len(pages), return_dict=True)
        torch.cuda.synchronize()
        print(f"{name}: {len(res['token_ids'])} tokens in {time.time() - started:.1f}s, "
              f"finish={res['finish_reason']}", flush=True)
        results[name] = {"token_ids": res["token_ids"], "prompt_token_ids": res["prompt_token_ids"],
                         "text": res["text"], "case": {"pages": pages, "crop_mode": args.crop_mode}}
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False))
    return 0


def cmd_parity(args: argparse.Namespace) -> int:
    """Compares the package's tokens with saved upstream ``infer`` tokens
    (``--reference`` JSON: name -> {"token_ids", "case": {"pages": [...]}}),
    in gundam mode for a reference made in crop mode. This Python runtime has
    no loop guard (the Rust one cuts loops), so pick pages that do not loop."""
    import numpy as np
    import transformers

    package = Path(args.package).resolve()
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(package))
    reference = json.loads(Path(args.reference).read_text())
    pkg = OnnxPackage(package, "cuda")
    names = args.cases or list(reference)
    docs = []
    for name in names:
        case = reference[name]["case"]
        paths = [Path(p) for p in case["pages"]]
        # Gundam when upstream ran in crop mode.
        pages = [pkg.page_features(p, bool(case.get("crop_mode"))) for p in paths]
        ids, mask = prompt_ids(tokenizer, [count for _, count in pages])
        if ids != reference[name]["prompt_token_ids"]:
            raise RuntimeError(f"{name}: prompt differs from upstream's")
        docs.append((ids, mask, np.concatenate([f for f, _ in pages]), len(paths)))
    t0 = time.time()
    outs = pkg.generate(docs, max_batch=args.max_batch)
    print(f"generated in {time.time() - t0:.1f}s", flush=True)
    import difflib
    import re

    boxes = re.compile(r"\[\d+, \d+, \d+, \d+\]")
    worst = 0
    results = {}
    for name, out in zip(names, outs):
        ref = reference[name]["token_ids"]
        results[name] = out
        same = next((i for i, (a, b) in enumerate(zip(out, ref)) if a != b), min(len(out), len(ref)))
        ratio = difflib.SequenceMatcher(None, out, ref, autojunk=False).ratio()
        text, ref_text = (boxes.sub("[]", tokenizer.decode(t)) for t in (out, ref))
        print(f"{name}: onnx {len(out)} tokens, upstream {len(ref)}, identical prefix {same}, "
              f"sequence similarity {ratio:.4f}, text without boxes identical: {text == ref_text}", flush=True)
        if text != ref_text:
            for line in list(difflib.unified_diff(ref_text.splitlines(), text.splitlines(), lineterm="", n=0))[:12]:
                print("   ", line[:160])
        if same < min(len(out), len(ref)):
            print("  onnx    :", repr(tokenizer.decode(out[max(0, same - 8):same + 12])))
            print("  upstream:", repr(tokenizer.decode(ref[max(0, same - 8):same + 12])))
        worst = max(worst, 0 if text == ref_text else 1)
    if args.json:
        Path(args.json).write_text(json.dumps(results))
    return worst


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    export = sub.add_parser("export", help="export the vision and LLM graphs from the PyTorch checkpoint")
    export.add_argument("--source", required=True, help="upstream baidu/Unlimited-OCR-2 checkpoint directory")
    export.add_argument("--out", required=True, help="package directory to write")
    export.add_argument("--vision-precision", choices=("fp32", "fp16"), default="fp16",
                        help="fp16 keeps normalization layers in fp32")
    export.add_argument("--graphs", nargs="+", choices=("vision", "llm"), default=["vision", "llm"])
    export.add_argument("--expert-precision", choices=tuple(EXPERT_PRECISIONS), default="int4-b64",
                        help="routed MoE experts (QMoE): int8 / int4 per output channel, int4-b<N> block-wise "
                             "along K (block N), or fp16")
    export.add_argument("--embeddings", choices=("host", "device"), default="host",
                        help="host: the token embedding table stays in host memory (the graphs take "
                             "embeddings); device: in the graphs")
    export.add_argument("--lm-head-precision", choices=tuple(LM_HEAD_PRECISIONS), default="int8",
                        help="LM head: fp16, or weight-only int8 (block 128) / int4 (block 32) MatMulNBits")
    export.set_defaults(func=cmd_export)

    run = sub.add_parser("run", help="run a package on documents")
    run.add_argument("--package", required=True)
    run.add_argument("--doc", action="append", required=True, help="comma-separated page images of one document")
    run.add_argument("--max-batch", type=int, default=8)
    run.add_argument("--gundam", action="store_true", help="read pages with gundam tiles (upstream crop mode)")
    run.add_argument("--json", help="write the generated ids here")
    run.set_defaults(func=cmd_run)

    reference = sub.add_parser("reference", help="run upstream infer on documents and save its tokens")
    reference.add_argument("--source", required=True, help="upstream baidu/Unlimited-OCR-2 checkpoint directory")
    reference.add_argument("--doc", action="append", required=True, help="comma-separated page images of one document")
    reference.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    reference.add_argument("--crop-mode", action="store_true", help="upstream crop mode (gundam tiles)")
    reference.add_argument("--out", required=True, help="JSON to write")
    reference.set_defaults(func=cmd_reference)

    parity = sub.add_parser("parity", help="compare a package with saved upstream tokens (from `reference`)")
    parity.add_argument("--package", required=True)
    parity.add_argument("--reference", required=True)
    parity.add_argument("--cases", nargs="*")
    parity.add_argument("--max-batch", type=int, default=1)
    parity.add_argument("--json", help="write the generated ids here")
    parity.set_defaults(func=cmd_parity)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
