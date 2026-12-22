# SPDX-License-Identifier: Apache-2.0
"""Fused Q6_K experts for SM70: gate, up, SiLU, down and the top-k sum in two launches.

The banks are repacked in place at load (same size as ggml's Q6_K): a unit is 2048
weights, i.e. one gate/up row or four down rows. An expert holds 512 units of codes
(three 512-byte planes, 6-bit weights), then 512 x 128 int8 scales, then 512 x 8 fp16
``d``. ``csrc/sm70_fused/fused_experts.cu`` reads this layout only.
"""

import torch

from vllm import _sm70_fused

EXPERT_BYTES = 512 * 1680
Q6_K = 14


def fused_experts():
    """The operator, or None off SM70 or without the library."""
    return torch.ops.sm70_fused.experts if _sm70_fused.load() else None


def admitted(banks, weight_types) -> bool:
    return all(
        weight_types[shard] == Q6_K
        and bank.dtype == torch.uint8
        and bank.is_cuda
        and bank.is_contiguous()
        and bank[0].numel() == EXPERT_BYTES
        and bank.data_ptr() % 128 == 0
        for shard, bank in banks.items()
    )


def _pack_expert(raw):
    blocks = raw.reshape(512, 8, 210)
    ql, qh, scales, d = blocks.split((128, 64, 16, 2), dim=-1)
    # Weight 128 H + 64 (low/high nibble) + j, two high bits at 128 H + 32 f + jj.
    low = torch.stack((ql & 15, ql >> 4), 0).view(2, 512, 8, 2, 64)
    low = low.permute(1, 2, 3, 0, 4).reshape(512, 8, 256)
    high = torch.stack([(qh >> s) & 3 for s in (0, 2, 4, 6)], 0)
    high = high.view(4, 512, 8, 2, 32).permute(1, 2, 3, 0, 4).reshape(512, 8, 256)
    q = (low | (high << 4)).view(512, 32, 4, 16).long()  # unit, thread, group, weight
    planes = []
    for p in range(3):
        w = q[..., 5 * p : 5 * p + 5]
        planes.append(
            (w[..., 0] << 17)
            | (w[..., 1] << 11)
            | (w[..., 2] << 5)
            | (w[..., 3] << 23)
            | ((w[..., 4] & 7) << 29)
            | (w[..., 4] >> 3)
            | (((q[..., 15] >> (2 * p)) & 3) << 3)
        )
    codes = torch.stack(planes, 1)
    codes = torch.where(codes >= 1 << 31, codes - (1 << 32), codes).int()
    return torch.cat(
        (codes.reshape(-1).view(torch.uint8), scales.reshape(-1), d.reshape(-1))
    )


@torch.no_grad()
def pack_(bank):
    """Repack one [experts, rows, bytes] bank in place."""
    flat = bank.view(bank.shape[0], EXPERT_BYTES)
    for i in range(flat.shape[0]):
        flat[i].copy_(_pack_expert(flat[i]))
    return bank
