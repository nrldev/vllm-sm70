// Fused Q6_K MoE experts for V100 (sm_70): repacked weights, fp32 accumulation.
//
//   hidden[p] = silu(gate_e x) * (up_e x)          one launch for all (token, expert) pairs
//   out[m]    = sum_k w[m,k] * down_e hidden[m,k]  one launch, the top-k sum inside
//
// A unit is 2048 weights = 8 Q6_K blocks = 1680 bytes: one gate/up row or four 512-wide down rows. Same size as ggml,
// another byte order: an expert holds 512 units of codes (3 planes of 512 bytes), then 512 x 128 int8 scales, then
// 512 x 8 fp16 d. Warp thread t owns weights 64t..64t+63: four groups of 16, each with its scale, and d of block t/4. A
// group is three words A, B, C: five 6-bit weights each at bits 17, 11, 5, 23 and 29 (the last wraps around the word)
// and two bits of the sixteenth weight at bit 3.
// No I2F: q lands in the mantissa of 1 + q/64 (bit 17) or 1 + q/4096 (bit 11); the excess is removed through sum(x).
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/library.h>

namespace {

constexpr int UNITS = 512, UNIT_CODES = 1536, SCALES_AT = UNITS * UNIT_CODES, D_AT = SCALES_AT + UNITS * 128;
constexpr int EXPERT_BYTES = D_AT + UNITS * 16;     // 860160 = 512 * 1680
constexpr uint32_t ONE = 0x3F800000u, F17 = 0x007E0000u, F11 = 0x0001F800u;

// (w & mask) | 1.0f in one instruction: nvcc emits two, both constants being immediates.
__device__ __forceinline__ float pick(uint32_t w, uint32_t mask) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(w), "r"(mask), "r"(ONE));
  return __uint_as_float(r);
}

struct Unit {
  uint4 code[3];
  int scales;
  __half d;
};

__device__ __forceinline__ Unit fetch(const uint8_t* expert, int unit, int t) {
  const uint4* codes = reinterpret_cast<const uint4*>(expert + unit * UNIT_CODES) + t;
  return {{codes[0], codes[32], codes[64]}, reinterpret_cast<const int*>(expert + SCALES_AT + unit * 128)[t],
          reinterpret_cast<const __half*>(expert + D_AT + unit * 16)[t >> 2]};
}

__device__ __forceinline__ uint32_t word(const uint4& q, int g) { return g == 0 ? q.x : g == 1 ? q.y : g == 2 ? q.z : q.w; }

// Weights at bit 17 read as 1 + q/64, at bit 11 as 1 + q/4096 (their own sum, no shift); base: the ones and the zero 32.
__device__ __forceinline__ float dot(const Unit& u, const float (&x)[64], const float (&base)[4]) {
  float s17[4] = {0.f, 0.f, 0.f, 0.f}, s11[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int p = 0; p < 3; ++p) {
#pragma unroll
    for (int g = 0; g < 4; ++g) s17[g] = fmaf(pick(word(u.code[p], g), F17), x[16 * g + 5 * p], s17[g]);
#pragma unroll
    for (int g = 0; g < 4; ++g) s11[g] = fmaf(pick(word(u.code[p], g), F11), x[16 * g + 5 * p + 1], s11[g]);
#pragma unroll
    for (int g = 0; g < 4; ++g) s17[g] = fmaf(pick(word(u.code[p], g) << 12, F17), x[16 * g + 5 * p + 2], s17[g]);
#pragma unroll
    for (int g = 0; g < 4; ++g) s17[g] = fmaf(pick(word(u.code[p], g) >> 6, F17), x[16 * g + 5 * p + 3], s17[g]);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint32_t w = word(u.code[p], g);
      s17[g] = fmaf(pick(__funnelshift_l(w, w, 20), F17), x[16 * g + 5 * p + 4], s17[g]);
    }
  }
  float total = 0.f;
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    uint32_t last = ((word(u.code[0], g) << 14) & 0x00060000u) | ((word(u.code[1], g) << 16) & ~0x00060000u);
    last = (last & 0x001E0000u) | ((word(u.code[2], g) << 18) & ~0x001E0000u);
    const float s = fmaf(pick(last, F17), x[16 * g + 15], s17[g]);
    total = fmaf(float(int8_t(u.scales >> (8 * g))), fmaf(4096.f, s11[g], fmaf(64.f, s, -base[g])), total);
  }
  return total * __half2float(u.d);
}

__device__ __forceinline__ void bases(const float (&x)[64], float (&base)[4]) {
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const float s11 = x[16 * g + 1] + x[16 * g + 6] + x[16 * g + 11];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i)
      if (i != 1 && i != 6 && i != 11) s += x[16 * g + i];
    base[g] = 96.f * s + 4128.f * s11;       // (64 + 32) and (4096 + 32)
  }
}

// N warp sums at once: thread t ends with sum number t % N (N a power of two).
template <int N>
__device__ __forceinline__ float reduce(float (&v)[N], int t) {
#pragma unroll
  for (int s = N / 2; s; s >>= 1)
#pragma unroll
    for (int i = 0; i < s; ++i) {
      const bool high = t & s;
      const float got = __shfl_xor_sync(0xffffffffu, high ? v[i] : v[i + s], s);
      v[i] = (high ? v[i + s] : v[i]) + got;
    }
#pragma unroll
  for (int s = N; s < 32; s <<= 1) v[0] += __shfl_xor_sync(0xffffffffu, v[0], s);
  return v[0];
}

template <int WARPS, int ROWS>
__global__ void gate_up(const __half* __restrict__ x, int64_t x_stride, const int* __restrict__ ids, int top_k,
                        const uint8_t* __restrict__ gate, const uint8_t* __restrict__ up, float* __restrict__ out) {
  const int pair = blockIdx.x, t = threadIdx.x & 31, first = (blockIdx.y * WARPS + (threadIdx.x >> 5)) * ROWS;
  const int64_t at = int64_t(ids[pair]) * EXPERT_BYTES;
  gate += at;
  up += at;
  Unit next_g = fetch(gate, first, t), next_u = fetch(up, first, t);
  float v[64], base[4];
  const uint4* px = reinterpret_cast<const uint4*>(x + int64_t(pair / top_k) * x_stride + 64 * t);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint4 q = px[i];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t w = word(q, j);
      const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w));
      v[8 * i + 2 * j] = f.x;
      v[8 * i + 2 * j + 1] = f.y;
    }
  }
  bases(v, base);
  float sum[2 * ROWS];
#pragma unroll
  for (int i = 0; i < ROWS; ++i) {
    const Unit g = next_g, u = next_u;
    if (i + 1 < ROWS) {
      next_g = fetch(gate, first + i + 1, t);
      next_u = fetch(up, first + i + 1, t);
    }
    sum[i] = dot(g, v, base);
    sum[ROWS + i] = dot(u, v, base);
  }
  const float g = reduce(sum, t), u = __shfl_xor_sync(0xffffffffu, g, ROWS);
  if (t < ROWS) out[int64_t(pair) * UNITS + first + t] = g / (1.f + expf(-g)) * u;
}

// A down unit is four rows: thread t works on row t/8, weights 64 (t%8) .. +63.
template <int WARPS, int QUADS>
__global__ void down(const float* __restrict__ h, const int* __restrict__ ids, const float* __restrict__ weight, int top_k,
                     const uint8_t* __restrict__ w, __half* __restrict__ out) {
  const int token = blockIdx.x, t = threadIdx.x & 31, first = (blockIdx.y * WARPS + (threadIdx.x >> 5)) * QUADS;
  float acc[QUADS];
#pragma unroll
  for (int q = 0; q < QUADS; ++q) acc[q] = 0.f;
  for (int k = 0; k < top_k; ++k) {
    const int pair = token * top_k + k;
    const uint8_t* expert = w + int64_t(ids[pair]) * EXPERT_BYTES;
    Unit unit[QUADS];
#pragma unroll
    for (int q = 0; q < QUADS; ++q) unit[q] = fetch(expert, first + q, t);
    float v[64], base[4];
    const float4* ph = reinterpret_cast<const float4*>(h + int64_t(pair) * 512 + 64 * (t & 7));
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float4 q = ph[i];
      v[4 * i] = q.x; v[4 * i + 1] = q.y; v[4 * i + 2] = q.z; v[4 * i + 3] = q.w;
    }
    bases(v, base);
    const float share = weight[pair];
#pragma unroll
    for (int q = 0; q < QUADS; ++q) acc[q] = fmaf(share, dot(unit[q], v, base), acc[q]);
  }
#pragma unroll
  for (int q = 0; q < QUADS; ++q) {
    float a = acc[q];
#pragma unroll
    for (int s = 4; s; s >>= 1) a += __shfl_xor_sync(0xffffffffu, a, s);
    if ((t & 7) == 0) out[int64_t(token) * 2048 + 4 * (first + q) + (t >> 3)] = __float2half(a);
  }
}

bool aligned(const at::Tensor& t, uintptr_t n) { return reinterpret_cast<uintptr_t>(t.data_ptr()) % n == 0; }

template <int W, int R>
void run_gate_up(cudaStream_t s, const at::Tensor& x, const at::Tensor& ids, const at::Tensor& g, const at::Tensor& u, at::Tensor& h) {
  gate_up<W, R><<<dim3(ids.numel(), UNITS / (W * R)), W * 32, 0, s>>>(
      reinterpret_cast<const __half*>(x.data_ptr()), x.stride(0), ids.data_ptr<int>(), int(ids.size(1)),
      g.data_ptr<uint8_t>(), u.data_ptr<uint8_t>(), h.data_ptr<float>());
}

template <int W, int Q>
void run_down(cudaStream_t s, const at::Tensor& h, const at::Tensor& ids, const at::Tensor& w, const at::Tensor& d, at::Tensor& out) {
  down<W, Q><<<dim3(ids.size(0), UNITS / (W * Q)), W * 32, 0, s>>>(
      h.data_ptr<float>(), ids.data_ptr<int>(), w.data_ptr<float>(), int(ids.size(1)), d.data_ptr<uint8_t>(),
      reinterpret_cast<__half*>(out.data_ptr()));
}

at::Tensor experts(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& weight, const at::Tensor& gate,
                   const at::Tensor& up, const at::Tensor& down_w) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int64_t m = x.size(0), top_k = ids.size(1);
  TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kHalf && x.size(1) == 2048 && x.is_contiguous() && aligned(x, 16), "x: [M, 2048] fp16");
  TORCH_CHECK(ids.scalar_type() == at::kInt && ids.is_contiguous() && ids.size(0) == m, "ids: [M, K] int32");
  TORCH_CHECK(weight.scalar_type() == at::kFloat && weight.is_contiguous() && weight.sizes() == ids.sizes(), "weights: [M, K] fp32");
  for (const at::Tensor& w : {gate, up, down_w})
    TORCH_CHECK(w.is_contiguous() && w.nbytes() >= size_t(w.size(0)) * EXPERT_BYTES && w[0].nbytes() == EXPERT_BYTES && aligned(w, 128),
                "experts: packed Q6_K banks of 860160 bytes, 128-byte aligned");
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  at::Tensor out = at::empty({m, 2048}, x.options());
  if (m == 0) return out;
  at::Tensor h = at::empty({m * top_k, UNITS}, x.options().dtype(at::kFloat));
  if (m < 16) run_gate_up<4, 4>(stream, x, ids, gate, up, h);
  else run_gate_up<1, 8>(stream, x, ids, gate, up, h);     // small blocks: more of them per SM once the card is full
  run_down<4, 4>(stream, h, ids, weight, down_w, out);
  return out;
}

}  // namespace

TORCH_LIBRARY(sm70_fused, m) {
  m.def("experts(Tensor x, Tensor ids, Tensor weights, Tensor gate, Tensor up, Tensor down) -> Tensor");
}
TORCH_LIBRARY_IMPL(sm70_fused, CUDA, m) { m.impl("experts", experts); }
