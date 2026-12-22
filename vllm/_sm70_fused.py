# SPDX-License-Identifier: Apache-2.0
"""Fused SM70 kernels (``csrc/sm70_fused``): Q6_K experts and batched LoRA."""

import functools
import os
from pathlib import Path

import torch


@functools.cache
def load() -> bool:
    """Register ``torch.ops.sm70_fused`` once; False off SM70, without the library or with ``VLLM_SM70_FUSED=0``."""
    if os.environ.get("VLLM_SM70_FUSED", "1") == "0":
        return False
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        return False
    found = sorted(Path(__file__).parent.glob("_sm70_fused_C*.so"))
    if not found:
        return False
    torch.ops.load_library(str(found[0]))

    @torch.library.register_fake("sm70_fused::experts")
    def _experts(x, ids, weights, gate, up, down):
        return x.new_empty((x.shape[0], 2048))

    @torch.library.register_fake("sm70_fused::lora_add_")
    def _lora_add(y, x, a, b, sizes, slots, off):
        return None

    return True
