// Batched multi-adapter LoRA for V100: y[m] += B[slot_m] (A[slot_m] x[m]), fp32 accumulation, one rounding.
// Two launches per module whatever its slices (q|k|v, qkv|z, ...); the Triton shrink/expand pair took ~490 us there.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/library.h>

namespace {

constexpr int MAX_PARTS = 4, TILE = 256;

struct Parts {
  const __half* a[MAX_PARTS];     // [slot, rank, in]
  const __half* b[MAX_PARTS];     // [slot, slice out, rank]
  int at[MAX_PARTS + 1];          // start of the slice in y
  int n, rank, in, slots;
};

__device__ __forceinline__ void load8(const __half* p, float (&v)[8]) {
  const uint4 q = *reinterpret_cast<const uint4*>(p);
  const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w[i]));
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
}

// One warp: one row, one slice, eight ranks. Thread t reads elements 8t + 256k, so every load is coalesced.
__global__ void shrink(const __half* __restrict__ x, const int* __restrict__ slots, Parts p, float* __restrict__ z) {
  const int m = blockIdx.x, part = blockIdx.y / (p.rank / 8), first = blockIdx.y % (p.rank / 8) * 8, t = threadIdx.x;
  const int slot = slots[m];
  if (slot < 0 || slot >= p.slots) return;      // slots are unset before the first batch
  const __half* a = p.a[part] + (int64_t(slot) * p.rank + first) * p.in + 8 * t;
  x += int64_t(m) * p.in + 8 * t;
  float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
  for (int k = 0; k < p.in; k += 256) {
    float v[8];
    load8(x + k, v);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      float w[8];
      load8(a + int64_t(r) * p.in + k, w);
#pragma unroll
      for (int i = 0; i < 8; ++i) s[r] = fmaf(w[i], v[i], s[r]);
    }
  }
#pragma unroll
  for (int step = 4; step; step >>= 1)
#pragma unroll
    for (int i = 0; i < step; ++i) {
      const bool high = t & step;
      const float got = __shfl_xor_sync(0xffffffffu, high ? s[i] : s[i + step], step);
      s[i] = (high ? s[i + step] : s[i]) + got;
    }
  s[0] += __shfl_xor_sync(0xffffffffu, s[0], 8);
  s[0] += __shfl_xor_sync(0xffffffffu, s[0], 16);
  if (t < 8) z[(int64_t(m) * p.n + part) * p.rank + first + t] = s[0];
}

// One block: one row, up to 256 outputs of one slice. Four threads share a row of B, eight ranks each.
__global__ void expand(const float* __restrict__ z, const int* __restrict__ slots, Parts p, __half* __restrict__ y, int width) {
  const int m = blockIdx.x, t = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int slot = slots[m];
  if (slot < 0 || slot >= p.slots) return;      // slots are unset before the first batch
  int part = 0, tile = blockIdx.y;
  while (tile >= (p.at[part + 1] - p.at[part] + TILE - 1) / TILE) tile -= (p.at[part + 1] - p.at[part] + TILE - 1) / TILE, ++part;
  const int size = p.at[part + 1] - p.at[part], from = tile * TILE + warp * 64;
  const __half* b = p.b[part] + int64_t(slot) * size * p.rank;
  z += (int64_t(m) * p.n + part) * p.rank;
  float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int r = 8 * (t & 3); r < p.rank; r += 32) {
    const float4 lo = *reinterpret_cast<const float4*>(z + r), hi = *reinterpret_cast<const float4*>(z + r + 4);
    const float v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const int row = from + 8 * g + (t >> 2);
      if (row < size) {
        float w[8];
        load8(b + int64_t(row) * p.rank + r, w);
#pragma unroll
        for (int i = 0; i < 8; ++i) s[g] = fmaf(w[i], v[i], s[g]);
      }
    }
  }
  y += int64_t(m) * width + p.at[part];
#pragma unroll
  for (int g = 0; g < 8; ++g) {
    s[g] += __shfl_xor_sync(0xffffffffu, s[g], 1);
    s[g] += __shfl_xor_sync(0xffffffffu, s[g], 2);
    const int row = from + 8 * g + (t >> 2);
    if ((t & 3) == 0 && row < size) y[row] = __float2half(__half2float(y[row]) + s[g]);
  }
}

// off: vLLM's host flag "no adapter in this batch"; the slots are stale then.
void lora_add_(at::Tensor& y, const at::Tensor& x, at::TensorList a, at::TensorList b, at::IntArrayRef sizes,
               const at::Tensor& slots, const at::Tensor& off) {
  if (off.item<bool>()) return;
  const c10::cuda::CUDAGuard guard(x.device());
  const int64_t m = x.size(0);
  TORCH_CHECK(x.dim() == 2 && y.dim() == 2 && x.scalar_type() == at::kHalf && y.scalar_type() == at::kHalf && x.is_contiguous() &&
                  y.is_contiguous() && y.size(0) == m && x.size(1) % 256 == 0, "x: [M, 256 n], y: [M, out], fp16");
  TORCH_CHECK(!a.empty() && a.size() <= MAX_PARTS && a.size() == b.size() && a.size() == sizes.size(), "1..4 parts");
  TORCH_CHECK(slots.scalar_type() == at::kInt && slots.is_contiguous() && slots.numel() == m, "slots: [M] int32");
  Parts p{};
  p.n = int(a.size());
  p.rank = int(a[0].size(-2));       // [slot, rank, in] or vLLM's [slot, 1, rank, in]
  p.in = int(x.size(1));
  p.slots = int(a[0].size(0));
  TORCH_CHECK(p.rank % 8 == 0, "rank: a multiple of 8");
  int tiles = 0;
  for (int i = 0; i < p.n; ++i) {
    TORCH_CHECK(a[i].scalar_type() == at::kHalf && b[i].scalar_type() == at::kHalf && a[i].is_contiguous() && b[i].is_contiguous() &&
                    a[i].size(-2) == p.rank && a[i].size(-1) == p.in && b[i].size(-2) == sizes[i] && b[i].size(-1) == p.rank &&
                    a[i].numel() == a[i].size(0) * p.rank * p.in && b[i].numel() == b[i].size(0) * sizes[i] * p.rank,
                "a: [slots, rank, in], b: [slots, out, rank], got ", a[i].sizes(), " and ", b[i].sizes());
    p.a[i] = reinterpret_cast<const __half*>(a[i].data_ptr());
    p.b[i] = reinterpret_cast<const __half*>(b[i].data_ptr());
    p.at[i + 1] = p.at[i] + int(sizes[i]);
    tiles += int(sizes[i] + TILE - 1) / TILE;
  }
  TORCH_CHECK(p.at[p.n] <= y.size(1), "parts wider than y");
  if (m == 0) return;
  at::Tensor z = at::empty({m, p.n, p.rank}, x.options().dtype(at::kFloat));
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  shrink<<<dim3(m, p.n * p.rank / 8), 32, 0, stream>>>(reinterpret_cast<const __half*>(x.data_ptr()), slots.data_ptr<int>(), p, z.data_ptr<float>());
  expand<<<dim3(m, tiles), 128, 0, stream>>>(z.data_ptr<float>(), slots.data_ptr<int>(), p, reinterpret_cast<__half*>(y.data_ptr()), int(y.size(1)));
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(sm70_fused, m) {
  m.def("lora_add_(Tensor(a!) y, Tensor x, Tensor[] a, Tensor[] b, int[] sizes, Tensor slots, Tensor off) -> ()");
}
TORCH_LIBRARY_IMPL(sm70_fused, CUDA, m) { m.impl("lora_add_", lora_add_); }
