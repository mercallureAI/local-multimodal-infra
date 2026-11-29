// ONNX Runtime custom ops (CUDA) of the Unlimited-OCR-2 package.
//
// local.uocr::RouterMask: SR-SWA's router for one attention layer, fused.
//   inputs   rq           float [B, L, D]    router query of each step token (RoPE applied)
//            keys         float [B, C, D]    router keys of the cache rows (slots [0, C - ring) are blocks)
//            cls_q        float [D]          block-summary query (head_cls / sqrt(D))
//            remote_mask  bool  [B, L, nblk] candidate remote blocks of each query (Page Gate)
//            local_mask   bool  [B, L, C]    the query's local window
//   attrs    ring, block, top_m, top_k (int); z_scale, floor, sigma (float)
//   outputs  mask         half  [B, 1, L, C] additive attention mask: 0 in the local window, the
//                                            log-prior bias on the selected remote blocks, -inf else
//            k_bar        float [B, nblk, D] block summaries (scratch)
//
// It is upstream's inference router (modeling_deepseekv2._block_scores_infer with
// stage0 head_cls, _infer_route_select, _decode_attend's mask), as
// scripts/local/unlimited_ocr_export.py's reference module: softmax(keys . cls_q)
// pooling per block, z = rq . k_bar * z_scale on the candidates (-1e4 elsewhere),
// the top_m best, 1.5-entmax over them, the first top_k as the read set with bias
// (log(max(p, floor)) - mean over the valid ones) / sigma.
//
// Two kernels on ORT's compute stream, no allocation or synchronization: the op
// can be captured in a CUDA graph.
//
// local.uocr::QkvRope: the step's heads from the fused projection.
//   inputs   proj      half  [B, L, 3H + 2, D]  heads q (H), router q, k (H), router k, v (H)
//            cos, sin  float [B, L, D]          page-2D RoPE of each token
//            norm_w    float [2, D]             Gemma RMSNorm scales (1 + weight) of the router q, k
//   attrs    heads (int); eps, q_scale (float)
//   outputs  q   half  [B, H, L, D]  RoPE(q) * q_scale
//            k   half  [B, H, L, D]  RoPE(k)
//            v   half  [B, H, L, D]
//            rq  float [B, L, D]     RoPE(RMSNorm(router q))
//            rk  float [B, 1, L, D]  RoPE(RMSNorm(router k))
// RoPE is x * cos + rotate_half(x) * sin; the RMSNorm is x * rsqrt(mean(x^2) + eps) * w.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#undef ORT_API_MANUAL_INIT

namespace {

constexpr float kMaskNeg = -1.0e9f;
constexpr float kEntmaxNeg = -1.0e4f;
constexpr int kMaxTop = 32;
constexpr int kThreads = 128;

__device__ inline float warp_sum(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
  return v;
}

// One thread block per (block, row): k_bar = sum_j softmax_j(keys_j . cls_q) keys_j.
__global__ void summarize(const float* __restrict__ keys, const float* __restrict__ cls_q,
                          float* __restrict__ k_bar, int capacity, int nblk, int block, int dim) {
  extern __shared__ float s_w[];  // [block]
  const int blk = blockIdx.x;
  const int b = blockIdx.y;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int warps = blockDim.x / 32;
  const float* base = keys + (static_cast<int64_t>(b) * capacity + static_cast<int64_t>(blk) * block) * dim;
  for (int j = warp; j < block; j += warps) {
    float acc = 0.f;
    for (int d = lane; d < dim; d += 32) acc += base[static_cast<int64_t>(j) * dim + d] * cls_q[d];
    acc = warp_sum(acc);
    if (lane == 0) s_w[j] = acc;
  }
  __syncthreads();
  if (warp == 0) {
    float m = -FLT_MAX;
    for (int j = lane; j < block; j += 32) m = fmaxf(m, s_w[j]);
    for (int offset = 16; offset > 0; offset >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, offset));
    float sum = 0.f;
    for (int j = lane; j < block; j += 32) {
      s_w[j] = expf(s_w[j] - m);
      sum += s_w[j];
    }
    const float inv = 1.f / warp_sum(sum);
    __syncwarp();
    for (int j = lane; j < block; j += 32) s_w[j] *= inv;
  }
  __syncthreads();
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    float acc = 0.f;
    for (int j = 0; j < block; ++j) acc += s_w[j] * base[static_cast<int64_t>(j) * dim + d];
    k_bar[(static_cast<int64_t>(b) * nblk + blk) * dim + d] = acc;
  }
}

// One thread block per (query, row): scores, top-M, entmax, read set, mask row.
__global__ void route(const float* __restrict__ rq, const float* __restrict__ k_bar,
                      const bool* __restrict__ remote, const bool* __restrict__ local,
                      __half* __restrict__ mask, int seq, int capacity, int nblk, int block, int dim,
                      int top_m, int top_k, float z_scale, float floor_p, float inv_sigma) {
  extern __shared__ float shared[];
  float* s_q = shared;            // [dim]
  float* s_x = s_q + dim;         // [nblk]: scores, then the block bias
  __shared__ float sel_v[kMaxTop];
  __shared__ int sel_i[kMaxTop];
  const int l = blockIdx.x;
  const int b = blockIdx.y;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int warps = blockDim.x / 32;
  const int64_t row = static_cast<int64_t>(b) * seq + l;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) s_q[d] = rq[row * dim + d];
  __syncthreads();
  const bool* cand = remote + row * nblk;
  for (int blk = warp; blk < nblk; blk += warps) {
    const float* kb = k_bar + (static_cast<int64_t>(b) * nblk + blk) * dim;
    float acc = 0.f;
    for (int d = lane; d < dim; d += 32) acc += s_q[d] * kb[d];
    acc = warp_sum(acc);
    if (lane == 0) s_x[blk] = cand[blk] ? acc * z_scale : kEntmaxNeg;
  }
  __syncthreads();
  const int m = min(top_m, nblk);
  const int k = max(1, min(top_k, m));
  if (warp == 0 && nblk <= 32) {
    // Top-m when every block fits in the warp: each lane ranks its own block
    // (ties: the lower block first), ranks below m are the selection, in order.
    const float v = lane < nblk ? s_x[lane] : -INFINITY;
    int rank = 0;
    for (int j = 0; j < 32; ++j) {
      const float vj = __shfl_sync(0xffffffffu, v, j);
      rank += (vj > v || (vj == v && j < lane)) ? 1 : 0;
    }
    if (lane < nblk && rank < m) {
      sel_v[rank] = v;
      sel_i[rank] = lane;
    }
    __syncwarp();
  } else if (warp == 0) {
    // Top-m by repeated arg-max (ties: the lower block); taken scores become -inf.
    for (int r = 0; r < m; ++r) {
      float best = -FLT_MAX * 2.f;
      int best_i = nblk;
      for (int blk = lane; blk < nblk; blk += 32) {
        const float v = s_x[blk];
        if (v > best || (v == best && blk < best_i)) {
          best = v;
          best_i = blk;
        }
      }
      for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (ov > best || (ov == best && oi < best_i)) {
          best = ov;
          best_i = oi;
        }
      }
      if (lane == 0) {
        sel_v[r] = best;
        sel_i[r] = best_i;
        s_x[best_i] = -INFINITY;
      }
      __syncwarp();
    }
  }
  if (warp == 0) {
    // 1.5-entmax of the sorted scores, one lane per rank r < m (in registers):
    // x = (v - v0) / 2, prefix sums cs1/cs2, tau_r, support = #(tau_r <= x_r).
    const bool in_top = lane < m;
    const float v0 = sel_v[0];
    const float x = in_top ? (sel_v[lane] - v0) * 0.5f : 0.f;
    float cs1 = x, cs2 = x * x;
    for (int offset = 1; offset < 32; offset <<= 1) {
      const float a = __shfl_up_sync(0xffffffffu, cs1, offset);
      const float c = __shfl_up_sync(0xffffffffu, cs2, offset);
      if (lane >= offset) {
        cs1 += a;
        cs2 += c;
      }
    }
    const float inv_rho = 1.f / static_cast<float>(lane + 1);
    const float mean = cs1 * inv_rho;
    const float tau = mean - sqrtf(fmaxf((1.f - (cs2 - cs1 * mean)) * inv_rho, 0.f));
    const unsigned in_support = __ballot_sync(0xffffffffu, in_top && tau <= x);
    const int support = max(__popc(in_support), 1);
    const float tau_star = __shfl_sync(0xffffffffu, tau, support - 1);
    // Read set: the first k ranks; bias = (log(max(p, floor)) - mean over the valid) / sigma.
    const float p = fmaxf(x - tau_star, 0.f);
    const bool in_k = lane < k;
    const int blk = in_k ? sel_i[lane] : nblk;
    const bool valid = in_k && blk < nblk && cand[blk];
    const float logp = logf(fmaxf(p * p, floor_p));
    const float sum = warp_sum(valid ? logp : 0.f);
    const int count = __popc(__ballot_sync(0xffffffffu, valid));
    const float mu = sum / static_cast<float>(max(count, 1));
    if (in_k) sel_v[lane] = valid ? (logp - mu) * inv_sigma : kMaskNeg;
  }
  __syncthreads();
  for (int blk = threadIdx.x; blk < nblk; blk += blockDim.x) s_x[blk] = kMaskNeg;
  __syncthreads();
  if (threadIdx.x < k && sel_i[threadIdx.x] < nblk) s_x[sel_i[threadIdx.x]] = sel_v[threadIdx.x];
  __syncthreads();
  const bool* win = local + row * capacity;
  __half* out = mask + row * capacity;
  const int region = nblk * block;
  // kMaskNeg becomes -inf in FP16: masked out exactly.
  for (int s = threadIdx.x; s < capacity; s += blockDim.x) {
    out[s] = __float2half(win[s] ? 0.f : (s < region ? s_x[s / block] : kMaskNeg));
  }
}

struct RouterMaskKernel {
  RouterMaskKernel(const OrtApi& /*api*/, const OrtKernelInfo* info) {
    Ort::ConstKernelInfo kernel_info(info);
    ring = kernel_info.GetAttribute<int64_t>("ring");
    block = kernel_info.GetAttribute<int64_t>("block");
    top_m = kernel_info.GetAttribute<int64_t>("top_m");
    top_k = kernel_info.GetAttribute<int64_t>("top_k");
    z_scale = kernel_info.GetAttribute<float>("z_scale");
    floor_p = kernel_info.GetAttribute<float>("floor");
    sigma = kernel_info.GetAttribute<float>("sigma");
    if (top_m < 1 || top_m > kMaxTop || top_k < 1 || block < 1 || block > 1024 || ring < 0) {
      ORT_CXX_API_THROW("RouterMask: bad attributes", ORT_INVALID_ARGUMENT);
    }
  }

  void Compute(OrtKernelContext* context) {
    Ort::KernelContext ctx(context);
    auto rq = ctx.GetInput(0);
    auto keys = ctx.GetInput(1);
    auto cls_q = ctx.GetInput(2);
    auto remote = ctx.GetInput(3);
    auto local = ctx.GetInput(4);
    const auto q_shape = rq.GetTensorTypeAndShapeInfo().GetShape();
    const auto k_shape = keys.GetTensorTypeAndShapeInfo().GetShape();
    if (q_shape.size() != 3 || k_shape.size() != 3 || q_shape[0] != k_shape[0] || q_shape[2] != k_shape[2]) {
      ORT_CXX_API_THROW("RouterMask: rq must be [B, L, D] and keys [B, C, D]", ORT_INVALID_ARGUMENT);
    }
    const int64_t batch = q_shape[0], seq = q_shape[1], dim = q_shape[2], capacity = k_shape[1];
    const int64_t region = capacity - ring;
    if (region <= 0 || region % block != 0) {
      ORT_CXX_API_THROW("RouterMask: capacity - ring must be a positive multiple of block", ORT_INVALID_ARGUMENT);
    }
    const int64_t nblk = region / block;
    const auto r_shape = remote.GetTensorTypeAndShapeInfo().GetShape();
    const auto l_shape = local.GetTensorTypeAndShapeInfo().GetShape();
    if (r_shape != std::vector<int64_t>{batch, seq, nblk} || l_shape != std::vector<int64_t>{batch, seq, capacity}) {
      ORT_CXX_API_THROW("RouterMask: remote_mask must be [B, L, nblk] and local_mask [B, L, C]",
                        ORT_INVALID_ARGUMENT);
    }
    auto mask = ctx.GetOutput(0, std::vector<int64_t>{batch, 1, seq, capacity});
    auto k_bar = ctx.GetOutput(1, std::vector<int64_t>{batch, nblk, dim});
    if (batch == 0 || seq == 0) return;
    auto stream = static_cast<cudaStream_t>(ctx.GetGPUComputeStream());
    summarize<<<dim3(static_cast<unsigned>(nblk), static_cast<unsigned>(batch)), kThreads,
                block * sizeof(float), stream>>>(keys.GetTensorData<float>(), cls_q.GetTensorData<float>(),
                                                 k_bar.GetTensorMutableData<float>(), static_cast<int>(capacity),
                                                 static_cast<int>(nblk), static_cast<int>(block),
                                                 static_cast<int>(dim));
    const size_t shared = (dim + nblk) * sizeof(float);
    route<<<dim3(static_cast<unsigned>(seq), static_cast<unsigned>(batch)), kThreads, shared, stream>>>(
        rq.GetTensorData<float>(), k_bar.GetTensorData<float>(), remote.GetTensorData<bool>(),
        local.GetTensorData<bool>(), reinterpret_cast<__half*>(mask.GetTensorMutableData<Ort::Float16_t>()),
        static_cast<int>(seq),
        static_cast<int>(capacity), static_cast<int>(nblk), static_cast<int>(block), static_cast<int>(dim),
        static_cast<int>(top_m), static_cast<int>(top_k), z_scale, floor_p, 1.f / sigma);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
      ORT_CXX_API_THROW(std::string("RouterMask: kernel launch failed: ") + cudaGetErrorString(err), ORT_FAIL);
    }
  }

  int64_t ring = 0, block = 0, top_m = 0, top_k = 0;
  float z_scale = 1.f, floor_p = 0.f, sigma = 1.f;
};

struct RouterMaskOp : Ort::CustomOpBase<RouterMaskOp, RouterMaskKernel> {
  void* CreateKernel(const OrtApi& api, const OrtKernelInfo* info) const { return new RouterMaskKernel(api, info); }
  const char* GetName() const { return "RouterMask"; }
  const char* GetExecutionProviderType() const { return "CUDAExecutionProvider"; }
  size_t GetInputTypeCount() const { return 5; }
  ONNXTensorElementDataType GetInputType(size_t index) const {
    return index < 3 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT : ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
  }
  size_t GetOutputTypeCount() const { return 2; }
  ONNXTensorElementDataType GetOutputType(size_t index) const {
    return index == 0 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  }
};

// One thread block per (token, row), 128-thread groups over the heads.
__global__ void qkv_rope(const __half* __restrict__ proj, const float* __restrict__ cos_t,
                         const float* __restrict__ sin_t, const float* __restrict__ norm_w,
                         __half* __restrict__ q, __half* __restrict__ k, __half* __restrict__ v,
                         float* __restrict__ rq, float* __restrict__ rk, int seq, int heads, int dim,
                         float eps, float q_scale) {
  extern __shared__ float s_head[];  // [groups][dim + warps]
  const int l = blockIdx.x;
  const int b = blockIdx.y;
  const int groups = blockDim.x / dim;
  const int group = threadIdx.x / dim;
  const int d = threadIdx.x % dim;
  const int group_warps = dim / 32;
  float* s_x = s_head + group * (dim + group_warps);
  float* s_red = s_x + dim;
  const int total = 3 * heads + 2;
  const int64_t token = static_cast<int64_t>(b) * seq + l;
  const float c = cos_t[token * dim + d];
  const float sn = sin_t[token * dim + d];
  const int rounds = (total + groups - 1) / groups;
  for (int round = 0; round < rounds; ++round) {
    const int h = round * groups + group;
    const bool live = h < total;
    float x = live ? __half2float(proj[(token * total + h) * dim + d]) : 0.f;
    const bool router_q = h == heads, router_k = h == 2 * heads + 1;
    // RMSNorm of the two router heads (a reduction within the group).
    float sq = warp_sum(x * x);
    if (d % 32 == 0) s_red[d / 32] = sq;
    __syncthreads();
    if (router_q || router_k) {
      float sum = 0.f;
      for (int w = 0; w < group_warps; ++w) sum += s_red[w];
      x = x * rsqrtf(sum / static_cast<float>(dim) + eps) * norm_w[(router_k ? dim : 0) + d];
    }
    s_x[d] = x;
    __syncthreads();
    const int half_dim = dim / 2;
    const float rot = d < half_dim ? -s_x[d + half_dim] : s_x[d - half_dim];
    const float y = x * c + rot * sn;
    if (live) {
      if (h < heads) {
        q[((static_cast<int64_t>(b) * heads + h) * seq + l) * dim + d] = __float2half(y * q_scale);
      } else if (router_q) {
        rq[token * dim + d] = y;
      } else if (h < 2 * heads + 1) {
        k[((static_cast<int64_t>(b) * heads + (h - heads - 1)) * seq + l) * dim + d] = __float2half(y);
      } else if (router_k) {
        rk[token * dim + d] = y;
      } else {
        v[((static_cast<int64_t>(b) * heads + (h - 2 * heads - 2)) * seq + l) * dim + d] =
            proj[(token * total + h) * dim + d];
      }
    }
    __syncthreads();
  }
}

struct QkvRopeKernel {
  QkvRopeKernel(const OrtApi& /*api*/, const OrtKernelInfo* info) {
    Ort::ConstKernelInfo kernel_info(info);
    heads = kernel_info.GetAttribute<int64_t>("heads");
    eps = kernel_info.GetAttribute<float>("eps");
    q_scale = kernel_info.GetAttribute<float>("q_scale");
  }

  void Compute(OrtKernelContext* context) {
    Ort::KernelContext ctx(context);
    auto proj = ctx.GetInput(0);
    auto cos_t = ctx.GetInput(1);
    auto sin_t = ctx.GetInput(2);
    auto norm_w = ctx.GetInput(3);
    const auto shape = proj.GetTensorTypeAndShapeInfo().GetShape();
    if (shape.size() != 4 || shape[2] != 3 * heads + 2 || shape[3] % 64 != 0 || shape[3] > 1024) {
      ORT_CXX_API_THROW("QkvRope: proj must be [B, L, 3H + 2, D] with D a multiple of 64", ORT_INVALID_ARGUMENT);
    }
    const int64_t batch = shape[0], seq = shape[1], dim = shape[3];
    if (cos_t.GetTensorTypeAndShapeInfo().GetShape() != std::vector<int64_t>{batch, seq, dim} ||
        sin_t.GetTensorTypeAndShapeInfo().GetShape() != std::vector<int64_t>{batch, seq, dim}) {
      ORT_CXX_API_THROW("QkvRope: cos and sin must be [B, L, D]", ORT_INVALID_ARGUMENT);
    }
    auto q = ctx.GetOutput(0, std::vector<int64_t>{batch, heads, seq, dim});
    auto k = ctx.GetOutput(1, std::vector<int64_t>{batch, heads, seq, dim});
    auto v = ctx.GetOutput(2, std::vector<int64_t>{batch, heads, seq, dim});
    auto rq = ctx.GetOutput(3, std::vector<int64_t>{batch, seq, dim});
    auto rk = ctx.GetOutput(4, std::vector<int64_t>{batch, 1, seq, dim});
    if (batch == 0 || seq == 0) return;
    const int groups = static_cast<int>(std::min<int64_t>(8, 1024 / dim));
    const size_t shared = groups * (dim + dim / 32) * sizeof(float);
    auto stream = static_cast<cudaStream_t>(ctx.GetGPUComputeStream());
    auto h = [](auto& value) { return reinterpret_cast<__half*>(value.template GetTensorMutableData<Ort::Float16_t>()); };
    qkv_rope<<<dim3(static_cast<unsigned>(seq), static_cast<unsigned>(batch)), static_cast<unsigned>(groups * dim),
               shared, stream>>>(reinterpret_cast<const __half*>(proj.GetTensorData<Ort::Float16_t>()),
                                 cos_t.GetTensorData<float>(), sin_t.GetTensorData<float>(),
                                 norm_w.GetTensorData<float>(), h(q), h(k), h(v),
                                 rq.GetTensorMutableData<float>(), rk.GetTensorMutableData<float>(),
                                 static_cast<int>(seq), static_cast<int>(heads), static_cast<int>(dim), eps, q_scale);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
      ORT_CXX_API_THROW(std::string("QkvRope: kernel launch failed: ") + cudaGetErrorString(err), ORT_FAIL);
    }
  }

  int64_t heads = 0;
  float eps = 1e-6f, q_scale = 1.f;
};

struct QkvRopeOp : Ort::CustomOpBase<QkvRopeOp, QkvRopeKernel> {
  void* CreateKernel(const OrtApi& api, const OrtKernelInfo* info) const { return new QkvRopeKernel(api, info); }
  const char* GetName() const { return "QkvRope"; }
  const char* GetExecutionProviderType() const { return "CUDAExecutionProvider"; }
  size_t GetInputTypeCount() const { return 4; }
  ONNXTensorElementDataType GetInputType(size_t index) const {
    return index == 0 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  }
  size_t GetOutputTypeCount() const { return 5; }
  ONNXTensorElementDataType GetOutputType(size_t index) const {
    return index < 3 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  }
};

// Domains must outlive every session that registered them.
std::mutex g_mutex;
std::vector<std::unique_ptr<Ort::CustomOpDomain>> g_domains;

}  // namespace

extern "C" {

// Called by ONNX Runtime for each session that registers this library.
ORT_EXPORT OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* options, const OrtApiBase* api_base) {
  Ort::InitApi(api_base->GetApi(ORT_API_VERSION));
  static RouterMaskOp router_mask;
  static QkvRopeOp qkv_rope_op;
  try {
    auto domain = std::make_unique<Ort::CustomOpDomain>("local.uocr");
    domain->Add(&router_mask);
    domain->Add(&qkv_rope_op);
    Ort::UnownedSessionOptions session_options(options);
    session_options.Add(*domain);
    std::lock_guard<std::mutex> lock(g_mutex);
    g_domains.push_back(std::move(domain));
  } catch (const Ort::Exception& e) {
    return Ort::GetApi().CreateStatus(e.GetOrtErrorCode(), e.what());
  }
  return nullptr;
}

}  // extern "C"
