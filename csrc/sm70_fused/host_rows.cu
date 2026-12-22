// Token embedding kept in pinned host memory: the step's rows (2 KB each) are read over PCIe and decoded from Q8_0.
// A 248320 x 2048 table frees 0.5 GiB of device memory for KV pages; a 24-row step moves 52 KB.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/library.h>

namespace {

struct BlockQ8 {
  __half d;
  int8_t q[32];
};
static_assert(sizeof(BlockQ8) == 34, "ggml Q8_0 block");

// One block per row; thread t decodes weights t, t + 256, ... Loads are 2 bytes: ggml blocks have no larger alignment.
// An id outside the table reads as row 0: warm-up batches carry uninitialised padding ids, and a stray host read is a fault.
__global__ void rows_q8(const BlockQ8* __restrict__ table, int64_t rows, const int64_t* __restrict__ ids, int blocks, __half* __restrict__ out) {
  const int row = blockIdx.x, t = threadIdx.x;
  const int64_t id = ids[row];
  const BlockQ8* r = table + (id >= 0 && id < rows ? id : 0) * blocks;
  for (int b = t / 32; b < blocks; b += 8) {
    const uint16_t pair = reinterpret_cast<const uint16_t*>(r[b].q)[(t % 32) / 2];
    const int8_t q = int8_t(t % 2 ? pair >> 8 : pair & 0xFF);
    out[int64_t(row) * blocks * 32 + b * 32 + t % 32] = __float2half(float(q) * __half2float(r[b].d));
  }
}

at::Tensor host_rows_q8(const at::Tensor& ids, int64_t pointer, int64_t rows, int64_t width) {
  const c10::cuda::CUDAGuard guard(ids.device());
  TORCH_CHECK(pointer != 0 && rows > 0 && width > 0 && width % 256 == 0, "a pinned Q8_0 table and a width of 256 n");
  const at::Tensor flat = ids.reshape({-1}).to(at::kLong).contiguous();
  auto shape = ids.sizes().vec();
  shape.push_back(width);
  at::Tensor out = at::empty({flat.numel(), width}, ids.options().dtype(at::kHalf));
  if (flat.numel())
    rows_q8<<<dim3(flat.numel()), 256, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
        reinterpret_cast<const BlockQ8*>(pointer), rows, flat.data_ptr<int64_t>(), int(width / 32), reinterpret_cast<__half*>(out.data_ptr()));
  return out.reshape(shape);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(sm70_fused, m) { m.def("host_rows_q8(Tensor ids, int pointer, int rows, int width) -> Tensor"); }
TORCH_LIBRARY_IMPL(sm70_fused, CUDA, m) { m.impl("host_rows_q8", host_rows_q8); }
