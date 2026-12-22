// Grouped MoE experts of 4 to 8 bits for V100 (sm_70) on the tensor cores: a chunk of 8 G tokens reads its expert once.
//
//   plan     (token, expert) pairs into chunks of 8 G slots of one expert
//   gate_up  h[p] = silu(gate_e x) * (up_e x) / 32       fp16, p = token * top_k + k
//   down     y[p] = weight[p] * 32 * down_e h[p]         fp32
//   reduce   out[token] = sum_k y[token, k]              fp16
//
// HMMA.884 runs per quad pair: q owns lanes 4q..4q+3 and 4q+16..4q+19; its lane i supplies row i of A (weights) and column
// i of B (tokens), four K values each. A strip is 32 rows of K weights (K = 2048 for gate and up, 512 for down): quad pair q
// takes rows 8q..8q+7, all four walk the same K, so a load of B touches 8 cache lines (32 lines per load cost 32 cycles of
// the L1 tag stage). Per step a lane decodes 64 consecutive weights of its own row.
//
// Weights are those of ggml's Q6_K with B bits instead of 6: w = d s (q - 2^(B-1)), d per 256 weights, int8 s per 16. An
// expert holds codes [strip][step K/64][plane][lane 32], 8 B bytes per lane and step in planes of 16 bytes (the last one of 8
// if B is odd), scales [strip][step][lane] x 4 bytes (s + 128), d [strip][phase K/256][lane] fp16, times 2^(B+4). `table`
// gives every expert its byte offset in the three banks, a multiple of 128, plus B in the low bits.
// Codes sit in pairs 16 bits apart: a pair drops into the mantissas of two fp16 numbers t = 1 + q / 2^B, and one FMA makes
// it s (t - 1.5).
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/library.h>

namespace {

constexpr int EXPERTS = 256, WEIGHTS = 512 * 2048;
constexpr int strips(int k) { return WEIGHTS / (32 * k); }
constexpr uint32_t PAD = 0x80000000u;
constexpr float H_SCALE = 32.f;                     // h / 32 keeps fp16 far from its range

__device__ __forceinline__ void mma(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t bits(__half2 v) { return *reinterpret_cast<uint32_t*>(&v); }
__device__ __forceinline__ __half2 halves(uint32_t v) { return *reinterpret_cast<__half2*>(&v); }

// (w & codes) | {1.0, 1.0} in one instruction
template <int B>
__device__ __forceinline__ __half2 pick(uint32_t w) {
  constexpr uint32_t mask = (0x400u - (0x400u >> B)) * 0x10001u;
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(w), "r"(mask), "r"(0x3C003C00u));
  return halves(r);
}

__device__ __forceinline__ uint32_t select(uint32_t a, uint32_t b, uint32_t mask) { return (a & mask) | (b & ~mask); }

template <int B>
struct Step {
  uint32_t w[2 * B];
  uint32_t scales;
};

template <int K, int B>
struct Strip {
  const uint8_t* codes;
  const uint32_t* scales;
  const __half* d;
  int lane;
  __device__ __forceinline__ Strip() {}
  __device__ __forceinline__ Strip(const uint8_t* expert, int strip, int l) : lane(l) {
    codes = expert + strip * (4 * K * B);
    scales = reinterpret_cast<const uint32_t*>(expert + WEIGHTS / 8 * B + strip * (K * 2)) + l;
    d = reinterpret_cast<const __half*>(expert + WEIGHTS / 8 * B + WEIGHTS / 16 + strip * (K / 4));
  }
  __device__ __forceinline__ void step(int j, Step<B>& st) const {
    const uint8_t* p = codes + j * (256 * B);
#pragma unroll
    for (int n = 0; n < B / 2; ++n) {
      const uint4 v = reinterpret_cast<const uint4*>(p + 512 * n)[lane];
      st.w[4 * n] = v.x; st.w[4 * n + 1] = v.y; st.w[4 * n + 2] = v.z; st.w[4 * n + 3] = v.w;
    }
    if constexpr (B & 1) {
      const uint2 v = reinterpret_cast<const uint2*>(p + 512 * (B / 2))[lane];
      st.w[2 * B - 2] = v.x; st.w[2 * B - 1] = v.y;
    }
    st.scales = scales[j * 32];
  }
  // d of the two rows of the product a lane holds
  __device__ __forceinline__ float2 scale(int phase, int l) const {
    return make_float2(__half2float(d[phase * 32 + (l & ~2)]), __half2float(d[phase * 32 + (l | 2)]));
  }
};

// Pair n (weights 2n, 2n + 1) of the 16 weights of group g, its codes moved to the top B bits of the mantissas.
template <int B, int g, int n>
__device__ __forceinline__ uint32_t pair(const uint32_t (&w)[2 * B]) {
  if constexpr (B == 8) {                              // a word: k0 k2 k1 k3
    return n & 1 ? w[4 * g + n / 2] >> 6 : w[4 * g + n / 2] << 2;
  } else if constexpr (B == 6) {                       // three words of three pairs; the last pair sits in their low nibbles
    const uint32_t a = w[g], b = w[4 + g], c = w[8 + g];
    if constexpr (n < 6) {
      const uint32_t v = n < 2 ? a : n < 4 ? b : c;
      return n & 1 ? v >> 6 : v;
    } else {
      return n == 6 ? select(a << 4, b << 8, 0x00F000F0u) : select(b << 2, c << 6, 0x00300030u);
    }
  } else if constexpr (B == 5) {                       // two groups in five words of three pairs; the last one in their top bits
    constexpr int half = g / 2, at = 8 * (g & 1) + n;
    const uint32_t v[5] = {w[4 * half], w[4 * half + 1], w[4 * half + 2], w[4 * half + 3], w[8 + half]};
    if constexpr (at < 15) {
      return at % 3 == 0 ? v[at / 3] : at % 3 == 1 ? v[at / 3] >> 5 : v[at / 3] << 5;
    } else {
      uint32_t r = select(v[0] >> 10, v[1] >> 9, 0x00200020u);
      r = select(v[2] >> 8, r, 0x00800080u);
      r = select(v[3] >> 7, r, 0x01000100u);
      return select(v[4] >> 6, r, 0x02000200u);
    }
  } else {                                             // B = 4: a word of four pairs
    const uint32_t v = w[2 * g + n / 4];
    return n % 4 == 0 ? v << 6 : n % 4 == 1 ? v << 2 : n % 4 == 2 ? v >> 2 : v >> 6;
  }
}

template <int B, int g, int n = 0>
__device__ __forceinline__ void weigh(const Step<B>& st, __half2 s, __half2 zero, uint32_t (&out)[8]) {
  out[n] = bits(__hfma2(pick<B>(pair<B, g, n>(st.w)), s, zero));
  if constexpr (n < 7) weigh<B, g, n + 1>(st, s, zero, out);
}

// Group g of a step: eight fp16 pairs s (q / 2^B - 1/2) in K order.
template <int B, int g>
__device__ __forceinline__ void decode(const Step<B>& st, uint32_t (&out)[8]) {
  const __half2 s = __hadd2(halves(__byte_perm(st.scales, 0x64646464u, 0x4040u | g | (g << 8))), halves(0xE480E480u));   // 1024 + u - 1152
  weigh<B, g>(st, s, __hmul2(s, halves(0xBE00BE00u)), out);                                                             // -1.5 s
}

struct Lane {
  int l, q, i, r0, c0;     // lane, quad pair, its row of A and column of B, first row and column of its part of the product
  __device__ __forceinline__ explicit Lane(int t) : l(t), q((t >> 2) & 3), i((t & 3) + ((t & 16) >> 2)), r0((t & 1) + ((t & 16) >> 2)), c0(t & 2) {}
};

template <int G>
__device__ __forceinline__ void rescale(float (&acc)[G][8], float a, float b) {
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[g][e] *= e & 2 ? b : a;
}

template <int G, int M>
__device__ __forceinline__ void feed(float (&acc)[M][G][8], const uint32_t (&w)[M][8], const uint4* const (&b)[G], int at) {
#pragma unroll
  for (int half = 0; half < 2; ++half)
#pragma unroll
    for (int g = 0; g < G; ++g) {
      const uint4 v = b[g][at + half];
#pragma unroll
      for (int m = 0; m < M; ++m) {
        mma(acc[m][g], w[m][4 * half], w[m][4 * half + 1], v.x, v.y);
        mma(acc[m][g], w[m][4 * half + 2], w[m][4 * half + 3], v.z, v.w);
      }
    }
}

template <int B, int g4, int G, int M>
__device__ __forceinline__ void groups(float (&acc)[M][G][8], const Step<B> (&st)[M], const uint4* const (&b)[G], int j) {
  uint32_t w[M][8];
#pragma unroll
  for (int m = 0; m < M; ++m) decode<B, g4>(st[m], w[m]);
  feed<G, M>(acc, w, b, 8 * j + 2 * g4);
  if constexpr (g4 < 3) groups<B, g4 + 1, G, M>(acc, st, b, j);
}

// M matrices of one expert against the same 8 G columns.
template <int K, int B, int G, int M>
__device__ __forceinline__ void strip_times(float (&acc)[M][G][8], const uint8_t* const (&expert)[M], int strip, const uint4* const (&b)[G], int l) {
  Strip<K, B> s[M];
  float2 d[M];
  Step<B> st[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    s[m] = Strip<K, B>(expert[m], strip, l);
    d[m] = s[m].scale(0, l);
    s[m].step(0, st[m]);
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[m][g][e] = 0.f;
  }
#pragma unroll 1
  for (int phase = 0; phase < K / 256; ++phase) {
#pragma unroll 1
    for (int j = 4 * phase; j < 4 * phase + 4; ++j) {
      Step<B> next[M];                    // asked for before this step is multiplied: a warp waits for memory once per step
      if (j + 1 < K / 64)
#pragma unroll
        for (int m = 0; m < M; ++m) s[m].step(j + 1, next[m]);
      groups<B, 0, G, M>(acc, st, b, j);
#pragma unroll
      for (int m = 0; m < M; ++m) st[m] = next[m];
    }
    // the sums pass to the units of the next 256 weights, the last ones to plain numbers (d is stored times 16 2^B)
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float2 next = phase + 1 < K / 256 ? s[m].scale(phase + 1, l) : make_float2(16.f, 16.f);
      rescale<G>(acc[m], d[m].x / next.x, d[m].y / next.y);
      d[m] = next;
    }
  }
}

template <int K, int G, int M>
__device__ __forceinline__ void expert_times(float (&acc)[M][G][8], const uint8_t* const (&bank)[M], int64_t entry, int strip,
                                             const uint4* const (&b)[G], int l) {
  const int width = int(entry & 127);
  const uint8_t* expert[M];
#pragma unroll
  for (int m = 0; m < M; ++m) expert[m] = bank[m] + (entry - width);
  if (width == 6) strip_times<K, 6, G, M>(acc, expert, strip, b, l);
  else if (width == 5) strip_times<K, 5, G, M>(acc, expert, strip, b, l);
  else if (width == 8) strip_times<K, 8, G, M>(acc, expert, strip, b, l);
  else strip_times<K, 4, G, M>(acc, expert, strip, b, l);
}

template <int W, int G>
__global__ void gate_up(const __half* __restrict__ x, const int* __restrict__ slots, const int* __restrict__ chunk_expert, int top_k,
                        const int64_t* __restrict__ table, const uint8_t* __restrict__ gate, const uint8_t* __restrict__ up, __half* __restrict__ h) {
  const int expert = chunk_expert[blockIdx.x];
  if (expert < 0) return;
  const Lane t(threadIdx.x & 31);
  const int strip = blockIdx.y * W + (threadIdx.x >> 5);
  slots += blockIdx.x * 8 * G;
  const uint4* b[G];
#pragma unroll
  for (int g = 0; g < G; ++g) b[g] = reinterpret_cast<const uint4*>(x + int64_t(uint32_t(slots[8 * g + t.i] & ~PAD) / top_k) * 2048);
  const uint8_t* const banks[2] = {gate, up};
  float acc[2][G][8];
  expert_times<2048, G, 2>(acc, banks, table[expert], strip, b, t.l);
  const int row = 32 * strip + 8 * t.q + t.r0;
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int e = (c & 1) + 4 * (c >> 1);
      const uint32_t slot = slots[8 * g + t.c0 + e];
      if (slot & PAD) continue;
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float v = acc[0][g][e + 2 * r];
        h[int64_t(slot) * 512 + row + 2 * r] = __float2half(v / (1.f + expf(-v)) * acc[1][g][e + 2 * r] * (1.f / H_SCALE));
      }
    }
}

template <int W, int G>
__global__ void down(const __half* __restrict__ h, const int* __restrict__ slots, const int* __restrict__ chunk_expert,
                     const float* __restrict__ weight, const int64_t* __restrict__ table, const uint8_t* __restrict__ bank, float* __restrict__ y) {
  const int expert = chunk_expert[blockIdx.x];
  if (expert < 0) return;
  const Lane t(threadIdx.x & 31);
  const int strip = blockIdx.y * W + (threadIdx.x >> 5);
  slots += blockIdx.x * 8 * G;
  const uint4* b[G];
#pragma unroll
  for (int g = 0; g < G; ++g) b[g] = reinterpret_cast<const uint4*>(h + int64_t(uint32_t(slots[8 * g + t.i] & ~PAD)) * 512);
  const uint8_t* const banks[1] = {bank};
  float acc[1][G][8];
  expert_times<512, G, 1>(acc, banks, table[expert], strip, b, t.l);
  const int row = 32 * strip + 8 * t.q + t.r0;
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int e = (c & 1) + 4 * (c >> 1);
      const uint32_t slot = slots[8 * g + t.c0 + e];
      if (slot & PAD) continue;
      const float share = weight[slot] * H_SCALE;
      y[int64_t(slot) * 2048 + row] = share * acc[0][g][e];
      y[int64_t(slot) * 2048 + row + 2] = share * acc[0][g][e + 2];
    }
}

__global__ void reduce(const float4* __restrict__ y, int top_k, uint2* __restrict__ out) {
  const float4* p = y + int64_t(blockIdx.x) * top_k * 512;
  for (int r = threadIdx.x; r < 512; r += blockDim.x) {
    float4 s = p[r];
    for (int k = 1; k < top_k; ++k) {
      const float4 v = p[k * 512 + r];
      s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    out[int64_t(blockIdx.x) * 512 + r] = make_uint2(bits(__floats2half2_rn(s.x, s.y)), bits(__floats2half2_rn(s.z, s.w)));
  }
}

// One block. The order of an expert's pairs inside its chunks is free: a product column does not depend on its place.
__global__ void plan(const int* __restrict__ ids, int pairs, int chunk, int chunks, int* __restrict__ slots, int* __restrict__ chunk_expert) {
  __shared__ int count[EXPERTS], first[EXPERTS], taken[EXPERTS];
  const int t = threadIdx.x, n = blockDim.x;
  for (int e = t; e < EXPERTS; e += n) count[e] = taken[e] = 0;
  for (int c = t; c < chunks; c += n) chunk_expert[c] = -1;
  for (int s = t; s < chunks * chunk; s += n) slots[s] = int(PAD);
  __syncthreads();
  for (int p = t; p < pairs; p += n) atomicAdd(&count[ids[p]], 1);
  __syncthreads();
  if (t == 0)
    for (int e = 0, at = 0; e < EXPERTS; ++e) {
      first[e] = at;
      at += (count[e] + chunk - 1) / chunk;
    }
  __syncthreads();
  for (int e = t; e < EXPERTS; e += n)
    for (int c = 0; c * chunk < count[e]; ++c) chunk_expert[first[e] + c] = e;
  for (int p = t; p < pairs; p += n) {
    const int e = ids[p];
    slots[first[e] * chunk + atomicAdd(&taken[e], 1)] = p;
  }
}

bool aligned(const at::Tensor& t, uintptr_t n) { return reinterpret_cast<uintptr_t>(t.data_ptr()) % n == 0; }

template <int W, int V, int G>
void run(cudaStream_t s, int chunks, const at::Tensor& x, const at::Tensor& slots, const at::Tensor& experts, const at::Tensor& weight, int top_k,
         const at::Tensor& table, const at::Tensor& gate, const at::Tensor& up, const at::Tensor& down_w, at::Tensor& h, at::Tensor& y) {
  gate_up<W, G><<<dim3(chunks, strips(2048) / W), W * 32, 0, s>>>(reinterpret_cast<const __half*>(x.data_ptr()), slots.data_ptr<int>(), experts.data_ptr<int>(), top_k, table.data_ptr<int64_t>(),
                                        gate.data_ptr<uint8_t>(), up.data_ptr<uint8_t>(), reinterpret_cast<__half*>(h.data_ptr()));
  down<V, G><<<dim3(chunks, strips(512) / V), V * 32, 0, s>>>(reinterpret_cast<const __half*>(h.data_ptr()), slots.data_ptr<int>(), experts.data_ptr<int>(),
                                     weight.data_ptr<float>(), table.data_ptr<int64_t>(), down_w.data_ptr<uint8_t>(), y.data_ptr<float>());
}

at::Tensor grouped(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& weight, const at::Tensor& table, const at::Tensor& gate,
                   const at::Tensor& up, const at::Tensor& down_w, int64_t width) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int64_t m = x.size(0), top_k = ids.size(1), pairs = m * top_k;
  TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kHalf && x.size(1) == 2048 && x.is_contiguous() && aligned(x, 16), "x: [M, 2048] fp16");
  TORCH_CHECK(ids.scalar_type() == at::kInt && ids.is_contiguous() && ids.size(0) == m, "ids: [M, K] int32");
  TORCH_CHECK(weight.scalar_type() == at::kFloat && weight.is_contiguous() && weight.sizes() == ids.sizes(), "weights: [M, K] fp32");
  TORCH_CHECK(table.scalar_type() == at::kLong && table.is_contiguous() && table.numel() <= EXPERTS, "table: [E] int64, byte offset + bits");
  for (const at::Tensor& w : {gate, up, down_w})
    TORCH_CHECK(w.is_contiguous() && w.scalar_type() == at::kByte && aligned(w, 128), "experts: strip-packed banks, 128-byte aligned");
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  at::Tensor out = at::empty({m, 2048}, x.options());
  if (m == 0) return out;
  const int64_t g = width ? width : m <= 128 ? 1 : 2, chunk = 8 * g;
  const int64_t distinct = std::min<int64_t>(pairs, table.numel()), chunks = distinct + (pairs - distinct) / chunk;
  at::Tensor slots = at::empty({chunks * chunk}, ids.options()), experts = at::empty({chunks}, ids.options());
  plan<<<1, 512, 0, stream>>>(ids.data_ptr<int>(), int(pairs), int(chunk), int(chunks), slots.data_ptr<int>(), experts.data_ptr<int>());
  at::Tensor h = at::empty({pairs, 512}, x.options()), y = at::empty({pairs, 2048}, weight.options());
  if (g == 1) run<4, 8, 1>(stream, int(chunks), x, slots, experts, weight, int(top_k), table, gate, up, down_w, h, y);
  else if (g == 2) run<4, 8, 2>(stream, int(chunks), x, slots, experts, weight, int(top_k), table, gate, up, down_w, h, y);
  else run<4, 8, 4>(stream, int(chunks), x, slots, experts, weight, int(top_k), table, gate, up, down_w, h, y);
  reduce<<<int(m), 128, 0, stream>>>(reinterpret_cast<const float4*>(y.data_ptr()), int(top_k), reinterpret_cast<uint2*>(out.data_ptr()));
  return out;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(sm70_fused, m) {
  m.def("grouped_experts(Tensor x, Tensor ids, Tensor weights, Tensor table, Tensor gate, Tensor up, Tensor down, int width=0) -> Tensor");
}
TORCH_LIBRARY_IMPL(sm70_fused, CUDA, m) { m.impl("grouped_experts", grouped); }
