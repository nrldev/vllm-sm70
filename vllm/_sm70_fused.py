# SPDX-License-Identifier: Apache-2.0
"""SM70 kernels of ``csrc/sm70_fused``: grouped experts, Q8_0 output head, batched LoRA, host-memory
embedding rows, int16 GDN states."""

import functools
import os
from pathlib import Path

import torch

from vllm.utils.torch_utils import direct_register_custom_op


# An fp16 GDN state pool reinterpreted as int16 with a scale table beside it. fp16 states
# drift over a long decode: they are rounded at every token.
GDN_I16 = os.environ.get("VLLM_SM70_GDN_I16") == "1"
_scale_tables: dict[int, torch.Tensor] = {}


def state_scales(state: torch.Tensor) -> torch.Tensor | None:
    """The scale table of an int16 GDN pool, or None when the pool holds plain floats."""
    if not GDN_I16 or state.dtype != torch.float16:
        return None
    if not load():
        raise RuntimeError("VLLM_SM70_GDN_I16 needs the SM70 fused kernels")
    shape = (state.shape[0], state.shape[1], 4, 4)
    table = _scale_tables.get(state.data_ptr())
    if table is None or table.shape != shape:
        if torch.cuda.is_current_stream_capturing():
            # Memory allocated during a capture belongs to the graph pool and is reused.
            raise RuntimeError("int16 GDN scale table first touched inside a graph capture")
        table = torch.ones(shape, dtype=torch.float32, device=state.device)
        _scale_tables[state.data_ptr()] = table
    return table


def scale_tables(pools, num_blocks: int) -> list[torch.Tensor]:
    """The scale tables of int16 states kept in ``pools``, each indexed by block.

    Tables of pools that are gone (memory profiling makes one) stay in the registry.
    """
    spans = [(p.data_ptr(), p.data_ptr() + p.numel() * p.element_size()) for p in pools]
    found = [
        table
        for at, table in _scale_tables.items()
        if table.shape[0] == num_blocks and any(a <= at < b for a, b in spans)
    ]
    if GDN_I16 and not found:
        raise RuntimeError("int16 GDN states without a scale table: they cannot be moved")
    return found


def refuse_int16_states(*args, **kwargs):
    """Stands in for recurrence kernels that read float states only."""
    raise RuntimeError("this GDN path cannot read int16 states (VLLM_SM70_GDN_I16)")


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

    @torch.library.register_fake("sm70_fused::grouped_experts")
    def _grouped_experts(x, ids, weights, gate, up, down, width=0):
        return x.new_empty((x.shape[0], 2048))

    @torch.library.register_fake("sm70_fused::q8_linear")
    def _q8_linear(x, bank, fp32=False):
        return x.new_empty((x.shape[0], bank.shape[0]), dtype=torch.float32 if fp32 else x.dtype)

    @torch.library.register_fake("sm70_fused::lora_add_")
    def _lora_add(y, x, a, b, sizes, slots, off):
        return None

    @torch.library.register_fake("sm70_fused::host_rows_q8")
    def _host_rows(ids, pointer, rows, width):
        return ids.new_empty((*ids.shape, width), dtype=torch.float16)

    @torch.library.register_fake("sm70_fused::gdn_decode_i16")
    def _gdn_decode(qkv, a, b, a_log, dt_bias, state, scales, slots, out, scale):
        return None

    @torch.library.register_fake("sm70_fused::gdn_state_load_i16")
    def _gdn_load(state, scales, slots):
        return state.new_empty((slots.numel(), *state.shape[1:]), dtype=torch.float32)

    @torch.library.register_fake("sm70_fused::gdn_state_store_i16")
    def _gdn_store(state, scales, slots, value):
        return None

    return True


_host_tables: list[torch.Tensor] = []


def register_host_table(rows: torch.Tensor) -> int:
    """Keep a pinned Q8_0 table and return its number for ``vllm.sm70_host_rows``.

    Compiled graphs are saved to disk with their integer arguments. An address in there
    outlives its process: the next start read the table of the previous one.
    """
    _host_tables.append(rows)
    return len(_host_tables) - 1


def _host_rows(ids: torch.Tensor, table: int, width: int) -> torch.Tensor:
    rows = _host_tables[table]
    return torch.ops.sm70_fused.host_rows_q8(ids, rows.data_ptr(), rows.shape[0], width)


def _host_rows_fake(ids: torch.Tensor, table: int, width: int) -> torch.Tensor:
    return ids.new_empty((*ids.shape, width), dtype=torch.float16)


direct_register_custom_op(
    op_name="sm70_host_rows", op_func=_host_rows, fake_impl=_host_rows_fake
)
