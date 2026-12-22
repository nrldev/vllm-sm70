// Gated DeltaNet recurrent state in int16 with a scale per warp-owned group of rows, for V100 (sm_70).
//
// The format, the row ownership and the recurrence step follow volta_gdn_rec.cuh of
// https://github.com/nrldev/vllm-sm70 (branch sm70): Copyright (c) 2026 xormal (Alexander Romanoff), MIT license.
//
// The state is rewritten at every token, so its rounding error accumulates: with an fp16 pool the routing inversions of a
// 16k-token answer grew from 0.18 to 0.30 %, with fp32 they stayed at 0.16-0.20 %. int16 on a uniform grid takes the same
// two bytes as fp16; its step is a/32766 of the group's largest value a, and the group (8 rows of one slice, 1024 values)
// belongs to one warp, so the scale needs a warp reduction only.
//
// Pool: [slots, Hv, V = 128, K = 128], an fp16 tensor reinterpreted. Scales: [slots, Hv, 4 slices, 4 warps] fp32, beside it.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/library.h>

namespace {

constexpr int DIM = 128, SLICE = 32, SLICES = DIM / SLICE, WARPS = 4, ROWS = SLICE / WARPS;
constexpr float QMAX = 32766.f;     // the scale is amax/32766, so nothing saturates

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffffu, x, d);
  return x;
}

__device__ __forceinline__ void load_i16(const short* p, float s, float (&h)[ROWS][4], int warp) {
#pragma unroll
  for (int j = 0; j < ROWS; ++j) {
    const short4 q = *reinterpret_cast<const short4*>(p + (warp + 4 * j) * DIM);
    h[j][0] = float(q.x) * s; h[j][1] = float(q.y) * s; h[j][2] = float(q.z) * s; h[j][3] = float(q.w) * s;
  }
}

__device__ __forceinline__ void store_i16(short* p, float* scale, const float (&h)[ROWS][4], int warp, int lane) {
  float a = 0.f;
#pragma unroll
  for (int j = 0; j < ROWS; ++j)
#pragma unroll
    for (int c = 0; c < 4; ++c) a = fmaxf(a, fabsf(h[j][c]));
#pragma unroll
  for (int d = 16; d; d >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, d));
  const float inv = a > 0.f ? QMAX / a : 0.f;
  if (lane == 0) *scale = a > 0.f ? a / QMAX : 1.f;
#pragma unroll
  for (int j = 0; j < ROWS; ++j) {
    short4 q;
    q.x = short(__float2int_rn(h[j][0] * inv)); q.y = short(__float2int_rn(h[j][1] * inv));
    q.z = short(__float2int_rn(h[j][2] * inv)); q.w = short(__float2int_rn(h[j][3] * inv));
    *reinterpret_cast<short4*>(p + (warp + 4 * j) * DIM) = q;
  }
}

__device__ __forceinline__ void load4(const __half* p, float (&v)[4]) {
  const uint2 r = *reinterpret_cast<const uint2*>(p);
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&r.x)), b = __half22float2(*reinterpret_cast<const __half2*>(&r.y));
  v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}

// Block: one token, one value head, one slice of 32 rows. h *= e^g; s = h k; h += beta (v - s) k^T; o = h q.
__global__ void decode(const __half* __restrict__ qkv, int64_t stride, const __half* __restrict__ a, const __half* __restrict__ b,
                       const float* __restrict__ a_log, const float* __restrict__ dt_bias, short* __restrict__ pool, int64_t slot_stride,
                       float* __restrict__ scales, const int* __restrict__ slots, __half* __restrict__ out, float scale, int hk, int hv) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, slice = blockIdx.x, head = blockIdx.y, token = blockIdx.z;
  const int64_t slot = slots[token];
  if (slot < 0) return;
  short* p = pool + slot * slot_stride + (int64_t(head) * DIM + slice * SLICE) * DIM + 4 * lane;
  float* sc = scales + ((slot * hv + head) * SLICES + slice) * WARPS + warp;
  float h[ROWS][4], q[4], k[4];
  load_i16(p, *sc, h, warp);
  const __half* row = qkv + token * stride;
  const int from = head / (hv / hk) * DIM + 4 * lane;
  load4(row + from, q);
  load4(row + hk * DIM + from, k);
  const float nq = scale * rsqrtf(warp_sum(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) + 1e-6f);
  const float nk = rsqrtf(warp_sum(k[0] * k[0] + k[1] * k[1] + k[2] * k[2] + k[3] * k[3]) + 1e-6f);
#pragma unroll
  for (int c = 0; c < 4; ++c) { q[c] *= nq; k[c] *= nk; }
  const float x = __half2float(a[token * hv + head]) + dt_bias[head];
  const float decay = expf(-expf(a_log[head]) * (x <= 20.f ? log1pf(expf(x)) : x));
  const float beta = 1.f / (1.f + expf(-__half2float(b[token * hv + head])));
  const __half* v = row + (2 * hk + head) * DIM + slice * SLICE;
  __half* o = out + (int64_t(token) * hv + head) * DIM + slice * SLICE;
#pragma unroll
  for (int j = 0; j < ROWS; ++j) {
    float s = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) { h[j][c] *= decay; s += h[j][c] * k[c]; }
    const float d = (__half2float(v[warp + 4 * j]) - warp_sum(s)) * beta;
    float y = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) { h[j][c] += d * k[c]; y += h[j][c] * q[c]; }
    y = warp_sum(y);
    if (lane == 0) o[warp + 4 * j] = __float2half(y);
  }
  store_i16(p, sc, h, warp, lane);
}

__global__ void state_load(const short* __restrict__ pool, int64_t slot_stride, const float* __restrict__ scales, const int64_t* __restrict__ slots,
                           float* __restrict__ out, int hv) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, slice = blockIdx.x, head = blockIdx.y;
  const int64_t slot = slots[blockIdx.z], at = (int64_t(head) * DIM + slice * SLICE) * DIM + 4 * lane;
  float h[ROWS][4];
  load_i16(pool + slot * slot_stride + at, scales[((slot * hv + head) * SLICES + slice) * WARPS + warp], h, warp);
  float* o = out + int64_t(blockIdx.z) * hv * DIM * DIM + at;
#pragma unroll
  for (int j = 0; j < ROWS; ++j) *reinterpret_cast<float4*>(o + (warp + 4 * j) * DIM) = make_float4(h[j][0], h[j][1], h[j][2], h[j][3]);
}

__global__ void state_store(short* __restrict__ pool, int64_t slot_stride, float* __restrict__ scales, const int64_t* __restrict__ slots,
                            const float* __restrict__ in, int hv) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, slice = blockIdx.x, head = blockIdx.y;
  const int64_t slot = slots[blockIdx.z], at = (int64_t(head) * DIM + slice * SLICE) * DIM + 4 * lane;
  const float* p = in + int64_t(blockIdx.z) * hv * DIM * DIM + at;
  float h[ROWS][4];
#pragma unroll
  for (int j = 0; j < ROWS; ++j) {
    const float4 f = *reinterpret_cast<const float4*>(p + (warp + 4 * j) * DIM);
    h[j][0] = f.x; h[j][1] = f.y; h[j][2] = f.z; h[j][3] = f.w;
  }
  store_i16(pool + slot * slot_stride + at, scales + ((slot * hv + head) * SLICES + slice) * WARPS + warp, h, warp, lane);
}

int check_pool(const at::Tensor& state, const at::Tensor& scales) {
  TORCH_CHECK(state.dim() == 4 && state.element_size() == 2 && state.size(2) == DIM && state.size(3) == DIM && state.stride(3) == 1 &&
                  state.stride(2) == DIM && state.stride(1) == DIM * DIM, "state: [slots, Hv, 128, 128], two bytes, dense pages");
  const int hv = int(state.size(1));
  TORCH_CHECK(scales.scalar_type() == at::kFloat && scales.is_contiguous() && scales.numel() == state.size(0) * hv * SLICES * WARPS,
              "scales: [slots, Hv, 4, 4] fp32");
  return hv;
}

short* pool_of(const at::Tensor& state) { return static_cast<short*>(state.data_ptr()); }

void gdn_decode_i16(const at::Tensor& qkv, const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_log, const at::Tensor& dt_bias,
                    at::Tensor& state, at::Tensor& scales, const at::Tensor& slots, at::Tensor& out, double scale) {
  const c10::cuda::CUDAGuard guard(qkv.device());
  const int hv = check_pool(state, scales);
  const int64_t n = qkv.size(0), hk = (qkv.size(1) / DIM - hv) / 2;
  TORCH_CHECK(qkv.dim() == 2 && qkv.scalar_type() == at::kHalf && qkv.stride(1) == 1 && hk > 0 && hv % hk == 0 && qkv.size(1) == (2 * hk + hv) * DIM,
              "mixed_qkv: [M, (2 Hk + Hv) 128] fp16");
  TORCH_CHECK(a.scalar_type() == at::kHalf && b.scalar_type() == at::kHalf && a.is_contiguous() && b.is_contiguous() && a.numel() == n * hv &&
                  b.numel() == n * hv, "a, b: [M, Hv] fp16");
  TORCH_CHECK(a_log.scalar_type() == at::kFloat && dt_bias.scalar_type() == at::kFloat && a_log.is_contiguous() && dt_bias.is_contiguous() &&
                  a_log.numel() == hv && dt_bias.numel() == hv, "A_log, dt_bias: [Hv] fp32");
  TORCH_CHECK(slots.scalar_type() == at::kInt && slots.is_contiguous() && slots.numel() == n && out.scalar_type() == at::kHalf &&
                  out.is_contiguous() && out.numel() == n * hv * DIM, "slots: [M] int32, out: [M, Hv, 128] fp16");
  if (n == 0) return;
  decode<<<dim3(SLICES, hv, n), 128, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
      reinterpret_cast<const __half*>(qkv.data_ptr()), qkv.stride(0), reinterpret_cast<const __half*>(a.data_ptr()),
      reinterpret_cast<const __half*>(b.data_ptr()), a_log.data_ptr<float>(), dt_bias.data_ptr<float>(), pool_of(state), state.stride(0),
      scales.data_ptr<float>(), slots.data_ptr<int>(), reinterpret_cast<__half*>(out.data_ptr()), float(scale), int(hk), hv);
}

at::Tensor gdn_state_load_i16(const at::Tensor& state, const at::Tensor& scales, const at::Tensor& slots) {
  const c10::cuda::CUDAGuard guard(state.device());
  const int hv = check_pool(state, scales);
  const at::Tensor index = slots.reshape({-1}).to(at::kLong).contiguous();
  at::Tensor out = at::empty({index.numel(), hv, DIM, DIM}, state.options().dtype(at::kFloat));
  if (index.numel())
    state_load<<<dim3(SLICES, hv, index.numel()), 128, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
        pool_of(state), state.stride(0), scales.data_ptr<float>(), index.data_ptr<int64_t>(), out.data_ptr<float>(), hv);
  return out;
}

void gdn_state_store_i16(at::Tensor& state, at::Tensor& scales, const at::Tensor& slots, const at::Tensor& value) {
  const c10::cuda::CUDAGuard guard(state.device());
  const int hv = check_pool(state, scales);
  const at::Tensor index = slots.reshape({-1}).to(at::kLong).contiguous(), in = value.to(at::kFloat).contiguous();
  TORCH_CHECK(in.numel() == index.numel() * hv * DIM * DIM, "value: [slots, Hv, 128, 128]");
  if (index.numel())
    state_store<<<dim3(SLICES, hv, index.numel()), 128, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
        pool_of(state), state.stride(0), scales.data_ptr<float>(), index.data_ptr<int64_t>(), in.data_ptr<float>(), hv);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(sm70_fused, m) {
  m.def("gdn_decode_i16(Tensor qkv, Tensor a, Tensor b, Tensor a_log, Tensor dt_bias, Tensor(a!) state, Tensor(b!) scales, Tensor slots, "
        "Tensor(c!) out, float scale) -> ()");
  m.def("gdn_state_load_i16(Tensor state, Tensor scales, Tensor slots) -> Tensor");
  m.def("gdn_state_store_i16(Tensor(a!) state, Tensor(b!) scales, Tensor slots, Tensor value) -> ()");
}
TORCH_LIBRARY_IMPL(sm70_fused, CUDA, m) {
  m.impl("gdn_decode_i16", gdn_decode_i16);
  m.impl("gdn_state_load_i16", gdn_state_load_i16);
  m.impl("gdn_state_store_i16", gdn_state_store_i16);
}
