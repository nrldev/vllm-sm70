# SPDX-License-Identifier: Apache-2.0
"""Parking: a preempted request keeps its pages in host memory instead of being recomputed.

``VLLM_SM70_PARK_GIB`` gives the pinned host pool (0, the default: preemption recomputes, as
before). Pages move whole, whatever group they belong to, so attention pages, recurrent
states and convolution states all come back bit for bit and the request goes on with its
next token. The scheduler decides here and sends the moves with its output;
``vllm.v1.worker.page_mover`` copies before new owners write to the pages.

Routed experts of a prompt are collected in a host buffer indexed by device page until its
last chunk has run, so a request parked before that takes its rows along. Later rows leave
with every step.
"""

import os
from dataclasses import dataclass, field

import numpy as np

from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import FullAttentionSpec

logger = init_logger(__name__)

NULL_PAGE = 0
# Free pages that must remain after a parked request comes back while others run: without
# them the next page boundary of any request would send one away again.
RETURN_MARGIN = 8


def host_page_count(kv_cache_config) -> int:
    """Pages of the host pool; scheduler and worker derive the same number."""
    gib = float(os.environ.get("VLLM_SM70_PARK_GIB", "0"))
    page = sum(t.size for t in kv_cache_config.kv_cache_tensors) // kv_cache_config.num_blocks
    return int(gib * 2**30 // page)


@dataclass
class PageMoves:
    """Page copies of one step: (device page, host page), out first, then in."""

    out: list[tuple[int, int]] = field(default_factory=list)
    back: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class _Parked:
    pages: tuple[list[int], ...]  # host pages per KV cache group, -1 for a null block
    num_computed_tokens: int
    routes: list[np.ndarray]


class ParkingLot:
    """Scheduler side: which host page holds which page of a parked request."""

    def __init__(self, kv_cache_config, host_pages: int, routes=None):
        self.groups = [g.kv_cache_spec for g in kv_cache_config.kv_cache_groups]
        self.host_pages = host_pages
        self.routes = routes  # RoutedExpertsManager or None
        self._free = list(range(host_pages))
        self._read: list[int] = []  # read in this step, reusable from the next one
        self._parked: dict[str, _Parked] = {}
        self._moves = PageMoves()
        self.count = {"parked": 0, "returned": 0, "pages": 0, "refused": 0}

    @classmethod
    def create(cls, vllm_config, kv_cache_config, routes=None) -> "ParkingLot | None":
        host_pages = host_page_count(kv_cache_config)
        if host_pages <= 0:
            return None
        blockers = {
            "prefix caching": vllm_config.cache_config.enable_prefix_caching,
            "async scheduling": vllm_config.scheduler_config.async_scheduling,
            "speculative decoding": vllm_config.speculative_config is not None,
            "more than one worker": vllm_config.parallel_config.world_size > 1,
            "Model Runner V2": vllm_config.use_v2_model_runner,
        }
        if any(blockers.values()):
            names = ", ".join(k for k, v in blockers.items() if v)
            raise ValueError(f"VLLM_SM70_PARK_GIB does not support: {names}")
        logger.info("Parking of preempted requests: %d host pages", host_pages)
        return cls(kv_cache_config, host_pages, routes)

    def __contains__(self, request_id: str) -> bool:
        return request_id in self._parked

    def __len__(self) -> int:
        return len(self._parked)

    def pages_for(self, num_tokens: int) -> int:
        """Device pages of a request of ``num_tokens``."""
        return sum(
            -(-num_tokens // spec.block_size) if isinstance(spec, FullAttentionSpec) else 1
            for spec in self.groups
        )

    def park(self, request, block_ids) -> bool:
        """Send a request's pages to the host. False: no room, the caller recomputes."""
        used = sum(b != NULL_PAGE for group in block_ids for b in group)
        if request.num_computed_tokens <= 0 or used == 0:
            return False
        if used > len(self._free):
            self.count["refused"] += 1
            return False
        pages = []
        for group in block_ids:
            row = []
            for block in group:
                if block == NULL_PAGE:
                    row.append(-1)
                    continue
                page = self._free.pop()
                self._moves.out.append((block, page))
                row.append(page)
            pages.append(row)
        routes = []
        if self.routes is not None and request.num_output_tokens == 0:
            size, table = self.routes.block_size, self.routes.routed_experts_by_slot
            routes = [
                table[b * size : (b + 1) * size].copy() for b in block_ids[self.routes.attn_gid]
            ]
        self._parked[request.request_id] = _Parked(
            tuple(pages), request.num_computed_tokens, routes
        )
        self.count["parked"] += 1
        self.count["pages"] += used
        return True

    def restore(self, request_id: str, block_ids) -> int:
        """Bring the pages back to the newly allocated ``block_ids``; computed tokens."""
        parked = self._parked.pop(request_id)
        for host, blocks in zip(parked.pages, block_ids, strict=True):
            # The pages of the next token may follow the ones that come back.
            if len(blocks) < len(host):
                raise RuntimeError(f"{request_id}: {len(blocks)} pages for {len(host)} parked")
            for page, block in zip(host, blocks):
                if (page < 0) != (block == NULL_PAGE):
                    raise RuntimeError(f"{request_id}: parked pages do not match the new ones")
                if page >= 0:
                    self._moves.back.append((block, page))
                    self._read.append(page)
        if parked.routes:
            size, table = self.routes.block_size, self.routes.routed_experts_by_slot
            for block, rows in zip(block_ids[self.routes.attn_gid], parked.routes):
                table[block * size : (block + 1) * size] = rows
        self.count["returned"] += 1
        return parked.num_computed_tokens

    def drop(self, request_id: str) -> None:
        """The request ended while it was parked."""
        parked = self._parked.pop(request_id, None)
        if parked is not None:
            self._free.extend(p for row in parked.pages for p in row if p >= 0)

    def take_moves(self) -> PageMoves | None:
        """The copies of the step being scheduled."""
        moves, self._moves = self._moves, PageMoves()
        self._free.extend(self._read)
        self._read = []
        if moves.out or moves.back:
            logger.info(
                "Parking: %d pages out, %d back; %d requests parked, %d host pages free",
                len(moves.out), len(moves.back), len(self._parked), len(self._free),
            )
            return moves
        return None
