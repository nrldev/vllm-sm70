# SPDX-License-Identifier: Apache-2.0
"""Grouped Q6_K experts for SM70: a chunk of tokens reads its expert once, on the tensor cores.

The banks are repacked in place at load (same size as ggml's Q6_K) into strips of
32 rows, so that every lane of a warp reads 64 consecutive weights of its own row per
step. ``csrc/sm70_fused/grouped_experts.cu`` documents the layout and is
its only reader.
"""

import torch

from vllm import _sm70_fused

EXPERT_BYTES = 512 * 1680
Q6_K = 14


def fused_experts():
    """The operator, or None off SM70 or without the library."""
    return torch.ops.sm70_fused.grouped_experts if _sm70_fused.load() else None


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


def _lanes(k, device):
    """Row of its strip and step of every (step, lane): a lane reads 64 weights of one row per step."""
    step, lane = torch.meshgrid(
        torch.arange(k // 64, device=device), torch.arange(32, device=device), indexing="ij"
    )
    return 8 * ((lane >> 2) & 3) + (lane & 3) + ((lane & 16) >> 2), step


def _pack_expert(raw, wide):
    ql, qh, scales, d = raw.reshape(512, 8, 210).split((128, 64, 16, 2), dim=-1)
    # Weight 128 H + 64 (low/high nibble) + j, two high bits at 128 H + 32 f + jj.
    low = torch.stack((ql & 15, ql >> 4), 0).view(2, 512, 8, 2, 64)
    low = low.permute(1, 2, 3, 0, 4).reshape(512, 8, 256)
    high = torch.stack([(qh >> s) & 3 for s in (0, 2, 4, 6)], 0)
    high = high.view(4, 512, 8, 2, 32).permute(1, 2, 3, 0, 4).reshape(512, 8, 256)
    k = 2048 if wide else 512
    row, step = _lanes(k, raw.device)
    q = (low | (high << 4)).view(-1, 32, k // 64, 64)[:, row, step]
    n = q.view(-1, k // 64, 32, 4, 16).long().unbind(-1)
    a = (n[12] & 15) | n[0] << 4 | n[2] << 10
    a = a | (n[13] & 15) << 16 | n[1] << 20 | n[3] << 26
    b = n[12] >> 4 | (n[14] & 3) << 2 | n[4] << 4 | n[6] << 10
    b = b | (n[13] >> 4) << 16 | (n[15] & 3) << 18 | n[5] << 20 | n[7] << 26
    c = n[14] >> 2 | n[8] << 4 | n[10] << 10
    c = c | (n[15] >> 2) << 16 | n[9] << 20 | n[11] << 26
    codes = torch.stack((a, b, c), 2)  # strip, step, plane, lane, group
    codes = torch.where(codes >= 1 << 31, codes - (1 << 32), codes).int()
    d = d.reshape(-1).view(torch.half).view(512, 8)
    dead = d == 0  # the kernel divides by d
    scales = torch.where(dead[..., None], torch.zeros_like(scales), scales)
    scales = scales.reshape(-1, 32, k // 64, 4)[:, row, step] ^ 0x80
    d = torch.where(dead, torch.ones_like(d), d).view(-1, 32, k // 256)
    d = d[:, row[0]].transpose(1, 2).contiguous()  # strip, 256 weights, lane
    return torch.cat(
        (
            codes.reshape(-1).view(torch.uint8),
            scales.reshape(-1),
            d.reshape(-1).view(torch.uint8),
        )
    )


@torch.no_grad()
def pack_(bank, wide):
    """Repack one [experts, rows, bytes] bank in place."""
    flat = bank.view(bank.shape[0], EXPERT_BYTES)
    for i in range(flat.shape[0]):
        flat[i].copy_(_pack_expert(flat[i], wide))
    return bank


@torch.no_grad()
def pack_q8_(bank, rows_at_once=1 << 14):
    """Repack a Q8_0 matrix [rows (32 n), K / 32 * 34 bytes] in place for ``q8_linear``."""
    k = bank.shape[1] // 34 * 32
    row, step = _lanes(k, bank.device)
    for a in range(0, bank.shape[0], rows_at_once):
        raw = bank[a : a + rows_at_once]
        two = raw.view(-1, 32, k // 64, 2, 34)[:, row, step]
        n = two.shape[0]
        # Bytes k0 k2 k1 k3: the halves of a word are the pairs the tensor cores take.
        q = two[..., 2:].reshape(n, k // 64, 32, 4, 4, 4)[..., [0, 2, 1, 3]] ^ 0x80
        q = q.permute(0, 1, 3, 2, 4, 5).reshape(n, -1)
        raw.view(n, -1).copy_(torch.cat((q, two[..., :2].reshape(n, -1)), 1))
    return bank
