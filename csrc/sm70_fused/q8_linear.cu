// Q8_0 matrix times 8 G columns on the V100 tensor cores: the weights are read once per call, whatever M <= 64.
//
// A strip is 32 rows of K weights (K a multiple of 64) and takes 32 K / 32 * 34 bytes, as in ggml: codes
// [step K/64][plane 4][lane 32] x 16 bytes, then d [step][lane][2] fp16. Quad pair q takes rows 8q..8q+7, its lane i row
// 8q + i: 64 consecutive weights per step, each code byte + 128, the bytes of a word in the order k0 k2 k1 k3.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/library.h>

namespace {

__device__ __forceinline__ void mma(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ __half2 halves(uint32_t v) { return *reinterpret_cast<__half2*>(&v); }

// Two code bytes, in the mantissas of 1024 + u, become (u - 128) d.
__device__ __forceinline__ uint32_t weigh(uint32_t w, __half2 d) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(w), "r"(0x00FF00FFu), "r"(0x64006400u));
  const __half2 v = __hmul2(__hadd2(halves(r), halves(0xE480E480u)), d);
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t word(const uint4& q, int i) { return i == 0 ? q.x : i == 1 ? q.y : i == 2 ? q.z : q.w; }

__device__ __forceinline__ void put(float* p, float v) { *p = v; }
__device__ __forceinline__ void put(__half* p, float v) { *p = __float2half(v); }

template <int W, int G, class Out>
__global__ void q8_strips(const __half* __restrict__ x, int m, const uint8_t* __restrict__ bank, int k, Out* __restrict__ out, int64_t rows) {
  const int l = threadIdx.x & 31, q = (l >> 2) & 3, i = (l & 3) + ((l & 16) >> 2), r0 = (l & 1) + ((l & 16) >> 2), c0 = l & 2;
  const int64_t strip = int64_t(blockIdx.x) * W + (threadIdx.x >> 5);
  if (strip * 32 >= rows) return;
  const uint8_t* base = bank + strip * (k * 34);
  const uint4* codes = reinterpret_cast<const uint4*>(base) + l;
  const uint32_t* scales = reinterpret_cast<const uint32_t*>(base + 32 * int64_t(k)) + l;
  const uint4* b[G];
#pragma unroll
  for (int g = 0; g < G; ++g) b[g] = reinterpret_cast<const uint4*>(x + int64_t(min(8 * g + i, m - 1)) * k);   // extra columns repeat the last one
  float acc[G][8];
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[g][e] = 0.f;
  uint32_t s_next = scales[0];
  uint4 next[4] = {codes[0], codes[32], codes[64], codes[96]};
  for (int j = 0; j < k / 64; ++j) {
    const uint32_t s = s_next;
    const uint4 code[4] = {next[0], next[1], next[2], next[3]};
    if (j + 1 < k / 64) {                 // asked for before this step is multiplied
      s_next = scales[32 * j + 32];
#pragma unroll
      for (int p = 0; p < 4; ++p) next[p] = codes[128 * j + 128 + 32 * p];
    }
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const __half2 d = halves(__byte_perm(s, s, p < 2 ? 0x1010 : 0x3232));
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        uint32_t w[4];
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          const uint32_t c = word(code[p], 2 * half + n);
          w[2 * n] = weigh(c, d);
          w[2 * n + 1] = weigh(c >> 8, d);
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
          const uint4 v = b[g][8 * j + 2 * p + half];
          mma(acc[g], w[0], w[1], v.x, v.y);
          mma(acc[g], w[2], w[3], v.z, v.w);
        }
      }
    }
  }
  const int64_t row = strip * 32 + 8 * q + r0;
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int column = 8 * g + c0 + (e & 1) + (e & 4);
      if (column < m) put(out + column * rows + row + (e & 2), acc[g][e]);
    }
}

template <class Out>
void launch(cudaStream_t s, const __half* x, int64_t m, const uint8_t* bank, int64_t k, Out* out, int64_t rows) {
  constexpr int W = 4;
  const int blocks = int((rows / 32 + W - 1) / W);
  for (int64_t at = 0; at < m;) {
    const int64_t left = m - at, g = left > 32 ? 8 : left > 16 ? 4 : left > 8 ? 2 : 1, n = std::min<int64_t>(left, 8 * g);
    const auto kernel = g == 8 ? q8_strips<W, 8, Out> : g == 4 ? q8_strips<W, 4, Out> : g == 2 ? q8_strips<W, 2, Out> : q8_strips<W, 1, Out>;
    kernel<<<blocks, W * 32, 0, s>>>(x + at * k, int(n), bank, int(k), out + at * rows, rows);
    at += n;
  }
}

at::Tensor q8_linear(const at::Tensor& x, const at::Tensor& bank, bool fp32) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int64_t m = x.size(0), k = x.size(1), rows = bank.size(0);
  TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kHalf && x.is_contiguous() && k % 64 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "x: [M, 64 n] fp16");
  TORCH_CHECK(bank.is_contiguous() && bank.scalar_type() == at::kByte && bank.size(1) == k / 32 * 34 && rows % 32 == 0 &&
                  reinterpret_cast<uintptr_t>(bank.data_ptr()) % 128 == 0,
              "strip-packed Q8_0 rows, 128-byte aligned");
  at::Tensor out = at::empty({m, rows}, x.options().dtype(fp32 ? at::kFloat : at::kHalf));
  if (m == 0) return out;
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  const __half* in = reinterpret_cast<const __half*>(x.data_ptr());
  if (fp32) launch(stream, in, m, bank.data_ptr<uint8_t>(), k, out.data_ptr<float>(), rows);
  else launch(stream, in, m, bank.data_ptr<uint8_t>(), k, reinterpret_cast<__half*>(out.data_ptr()), rows);
  return out;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(sm70_fused, m) { m.def("q8_linear(Tensor x, Tensor bank, bool fp32=False) -> Tensor"); }
TORCH_LIBRARY_IMPL(sm70_fused, CUDA, m) { m.impl("q8_linear", q8_linear); }
