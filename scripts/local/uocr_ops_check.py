"""Checks the RouterMask custom op (libuocr_ops.so, CUDA) against the reference
math of the export script, on random inputs (also under a CUDA graph).

    python -m scripts.local.uocr_ops_check --library <dir>/libuocr_ops.so
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .unlimited_ocr_export import BLOCK, ENTMAX_NEG, MASK_NEG, RING, TOP_K, TOP_M


def reference(rq, keys, cls_q, remote, local, z_scale, floor, sigma):
    """The router of ``Layer.forward`` (torch, FP32)."""
    import torch

    batch, seq, dim = rq.shape
    capacity = keys.shape[1]
    nblk = (capacity - RING) // BLOCK
    blocks = keys[:, : capacity - RING].reshape(batch, nblk, BLOCK, dim)
    w = torch.matmul(blocks, cls_q.view(dim, 1)).softmax(dim=2)
    k_bar = torch.matmul(w.transpose(2, 3), blocks).reshape(batch, nblk, dim)
    z = torch.matmul(rq, k_bar.transpose(1, 2))
    x = torch.where(remote, z * z_scale, torch.full_like(z, ENTMAX_NEG))
    xv, xi = torch.topk(x, TOP_M, dim=-1)
    v = (xv - xv[..., :1]) * 0.5
    inv_rho = 1.0 / torch.arange(1, TOP_M + 1, dtype=v.dtype)
    cs1 = v.cumsum(-1)
    mean = cs1 * inv_rho
    ss = (v * v).cumsum(-1) - cs1 * mean
    tau = mean - torch.sqrt(torch.relu((1 - ss) * inv_rho))
    support = (tau <= v).to(torch.int64).sum(-1, keepdim=True).clamp(min=1)
    prior = torch.relu(v - tau.gather(-1, support - 1)) ** 2
    xi = xi[..., :TOP_K]
    valid = remote.gather(-1, xi)
    logp = torch.log(prior[..., :TOP_K].clamp(min=floor))
    vf = valid.float()
    mu = (logp * vf).sum(-1, keepdim=True) / vf.sum(-1, keepdim=True).clamp(min=1.0)
    bias = torch.where(valid, (logp - mu) / sigma, torch.full_like(logp, MASK_NEG))
    block_bias = torch.full((batch, seq, nblk + RING // BLOCK), MASK_NEG).scatter(-1, xi, bias)
    slot = block_bias.unsqueeze(-1).expand(-1, -1, -1, BLOCK).reshape(batch, seq, capacity)
    return torch.where(local, torch.zeros_like(slot), slot).unsqueeze(1)


def qkv_rope_reference(proj, cos, sin, norm_w, heads, eps, q_scale):
    """The step's heads of ``Layer.forward`` (torch, FP32 math, FP16 outputs)."""
    import torch

    h = heads
    r = proj[:, :, : 2 * h + 2].float()
    rs = torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + eps)
    router = torch.zeros(2 * h + 2, 1, dtype=torch.bool)
    router[h] = router[2 * h + 1] = True
    scale = torch.ones(2 * h + 2, r.shape[-1])
    scale[h], scale[2 * h + 1] = norm_w[0], norm_w[1]
    r = r * torch.where(router, rs, torch.ones_like(rs)) * scale
    half_dim = r.shape[-1] // 2
    rot = torch.cat((-r[..., half_dim:], r[..., :half_dim]), dim=-1)
    r = r * cos.unsqueeze(2) + rot * sin.unsqueeze(2)
    q = (r[:, :, :h] * q_scale).transpose(1, 2).half()
    k = r[:, :, h + 1: 2 * h + 1].transpose(1, 2).half()
    v = proj[:, :, 2 * h + 2:].transpose(1, 2).contiguous()
    return q, k, v, r[:, :, h].contiguous(), r[:, :, 2 * h + 1:].transpose(1, 2).contiguous()


def check_qkv_rope(library: Path) -> float:
    import numpy as np
    import onnxruntime as ort
    import torch
    from onnx import TensorProto, helper

    heads, dim, eps, q_scale = 10, 128, 1e-6, 128 ** -0.5
    node = helper.make_node("QkvRope", ["proj", "cos", "sin", "norm_w"], ["q", "k", "v", "rq", "rk"],
                            domain="local.uocr", heads=heads, eps=eps, q_scale=q_scale)
    f, h16 = TensorProto.FLOAT, TensorProto.FLOAT16
    g = helper.make_graph(
        [node], "qkv_rope",
        [helper.make_tensor_value_info("proj", h16, ["B", "L", 3 * heads + 2, dim]),
         helper.make_tensor_value_info("cos", f, ["B", "L", dim]),
         helper.make_tensor_value_info("sin", f, ["B", "L", dim]),
         helper.make_tensor_value_info("norm_w", f, [2, dim])],
        [helper.make_tensor_value_info(n, t, None) for n, t in
         (("q", h16), ("k", h16), ("v", h16), ("rq", f), ("rk", f))])
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("local.uocr", 1)])
    model.ir_version = 10
    so = ort.SessionOptions()
    so.register_custom_ops_library(str(library))
    sess = ort.InferenceSession(model.SerializeToString(), so, providers=["CUDAExecutionProvider"])
    gen = torch.Generator().manual_seed(1)
    worst = 0.0
    for batch, seq in [(1, 1), (3, 1), (1, 300)]:
        proj = (torch.randn(batch, seq, 3 * heads + 2, dim, generator=gen) * 2).half()
        ang = torch.rand(batch, seq, dim, generator=gen) * 30
        cos, sin = ang.cos(), ang.sin()
        norm_w = 1 + torch.randn(2, dim, generator=gen) * 0.1
        want = qkv_rope_reference(proj, cos, sin, norm_w, heads, eps, q_scale)
        got = sess.run(None, {"proj": proj.numpy(), "cos": cos.numpy(), "sin": sin.numpy(), "norm_w": norm_w.numpy()})
        diffs = [float(np.abs(g_.astype(np.float32) - w.float().numpy()).max()) for g_, w in zip(got, want)]
        worst = max(worst, *diffs)
        print(f"QkvRope B={batch} L={seq}: max |diff| q {diffs[0]:.1e} k {diffs[1]:.1e} v {diffs[2]:.1e} "
              f"rq {diffs[3]:.1e} rk {diffs[4]:.1e}", flush=True)
    return worst


def graph(z_scale, floor, sigma):
    import onnx
    from onnx import TensorProto, helper

    node = helper.make_node(
        "RouterMask", ["rq", "keys", "cls_q", "remote_mask", "local_mask"], ["mask", "k_bar"],
        domain="local.uocr", ring=RING, block=BLOCK, top_m=TOP_M, top_k=TOP_K,
        z_scale=z_scale, floor=floor, sigma=sigma)
    f, b = TensorProto.FLOAT, TensorProto.BOOL
    g = helper.make_graph(
        [node], "router_mask",
        [helper.make_tensor_value_info("rq", f, ["B", "L", 128]),
         helper.make_tensor_value_info("keys", f, ["B", "C", 128]),
         helper.make_tensor_value_info("cls_q", f, [128]),
         helper.make_tensor_value_info("remote_mask", b, ["B", "L", "N"]),
         helper.make_tensor_value_info("local_mask", b, ["B", "L", "C"])],
        [helper.make_tensor_value_info("mask", TensorProto.FLOAT16, ["B", 1, "L", "C"]),
         helper.make_tensor_value_info("k_bar", f, ["B", "N", 128])])
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("local.uocr", 1)])
    model.ir_version = 10
    return model.SerializeToString()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--library", type=Path, required=True)
    args = parser.parse_args(argv)
    import numpy as np
    import onnxruntime as ort
    import torch

    ort.set_default_logger_severity(3)
    z_scale, floor, sigma = 128.0 / 128.0, 1e-4, 1.0
    gen = torch.Generator().manual_seed(0)
    worst = 0.0
    for batch, seq, capacity in [(1, 1, 640), (3, 1, 1152), (1, 300, 640), (2, 7, 2176)]:
        nblk = (capacity - RING) // BLOCK
        rq = torch.randn(batch, seq, 128, generator=gen) * 3
        keys = torch.randn(batch, capacity, 128, generator=gen) * 3
        cls_q = torch.randn(128, generator=gen) * 0.1
        remote = torch.rand(batch, seq, nblk, generator=gen) < 0.5
        remote[:, 0] = False  # a row without candidates
        if nblk > 20:
            remote[..., 3] = remote[..., 4] = True
            keys[:, 4 * BLOCK:5 * BLOCK] = keys[:, 3 * BLOCK:4 * BLOCK]  # tied blocks
        local = torch.zeros(batch, seq, capacity, dtype=torch.bool)
        for q in range(seq):
            local[:, q, max(0, 300 + q - 127): 301 + q] = True
        want = reference(rq, keys, cls_q, remote, local, z_scale, floor, sigma).numpy()
        so = ort.SessionOptions()
        so.register_custom_ops_library(str(args.library))
        for cuda_graph in (False, True):
            if cuda_graph:
                for name, value in (("B", batch), ("L", seq), ("C", capacity), ("N", nblk)):
                    so.add_free_dimension_override_by_name(name, value)
            opts = {"enable_cuda_graph": "1"} if cuda_graph else {}
            sess = ort.InferenceSession(graph(z_scale, floor, sigma), so, providers=[("CUDAExecutionProvider", opts)])
            feeds = {"rq": rq.numpy(), "keys": keys.numpy(), "cls_q": cls_q.numpy(),
                     "remote_mask": remote.numpy(), "local_mask": local.numpy()}
            binding = sess.io_binding()
            for name, value in feeds.items():
                binding.bind_ortvalue_input(name, ort.OrtValue.ortvalue_from_numpy(value, "cuda", 0))
            out = ort.OrtValue.ortvalue_from_shape_and_type([batch, 1, seq, capacity], np.float16, "cuda", 0)
            binding.bind_ortvalue_output("mask", out)
            binding.bind_output("k_bar", "cuda")
            for _ in range(3):
                sess.run_with_iobinding(binding)
            got = out.numpy().astype(np.float32)
            got[np.isneginf(got)] = MASK_NEG
            selected = want > MASK_NEG / 2
            same_set = bool(((got > MASK_NEG / 2) == selected).all())
            diff = float(np.abs(got - want)[selected].max()) if selected.any() else 0.0
            worst = max(worst, diff if same_set else float("inf"))
            print(f"B={batch} L={seq} C={capacity} cuda_graph={cuda_graph}: same read set {same_set}, "
                  f"max |bias diff| {diff:.2e}", flush=True)
    # The mask is FP16: biases of |x| < 16 keep ~1e-2 absolute precision.
    rope = check_qkv_rope(args.library)
    ok = worst < 1e-2 and rope < 2e-2
    print("ok" if ok else f"FAILED (router {worst}, qkv_rope {rope})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
