# SPDX-License-Identifier: Apache-2.0
"""Worker side of ``vllm.v1.core.sched.parking``: whole pages between device and host.

The copies go to the current stream, in order with the zeroing of new blocks and with the
forward pass, so nothing waits for them here.
"""

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


class PageMover:
    def __init__(self, tensors, num_blocks: int, host_pages: int, pin_memory: bool = True):
        """``tensors``: every buffer indexed by block first (KV pool, state scales)."""
        self.parts = []
        for tensor in tensors:
            flat = tensor.contiguous().view(-1).view(torch.uint8)
            if flat.data_ptr() != tensor.data_ptr() or flat.numel() % num_blocks:
                raise ValueError("a page buffer must be contiguous and split into blocks")
            device = flat.view(num_blocks, -1)
            host = torch.empty(
                (host_pages, device.shape[1]), dtype=torch.uint8, pin_memory=pin_memory
            )
            self.parts.append((device, host))
        size = sum(host.numel() for _, host in self.parts)
        logger.info(
            "Parking: %.2f GiB of host memory, %d pages in %d buffers",
            size / 2**30, host_pages, len(self.parts),
        )

    def out(self, moves) -> None:
        for block, page in moves:
            for device, host in self.parts:
                host[page].copy_(device[block], non_blocking=True)

    def back(self, moves) -> None:
        for block, page in moves:
            for device, host in self.parts:
                device[block].copy_(host[page], non_blocking=True)
