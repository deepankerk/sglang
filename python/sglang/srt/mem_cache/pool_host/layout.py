"""Pure KV host-pool geometry shared by host pools and HiCache JIT warmup."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.kernels.jit import warmup
from sglang.kernels.ops.kvcache.hicache import (
    HiCacheJitKernel,
    hicache_warmup_builder,
    select_hicache_jit_kernel,
)
from sglang.srt.mem_cache.device_pool_info import IndexKeyLayout
from sglang.srt.utils import is_cuda

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig


class KVPoolLayout(msgspec.Struct, frozen=True):
    """Row geometry a host KV pool hands to HiCache transfer kernels."""

    row_bytes: int
    page_size: Optional[int]
    write_back_row_bytes: tuple[int, ...] = ()
    page_unified_group_bytes: int = 0
    is_mla: bool = False

    @classmethod
    def for_mha(
        cls,
        *,
        head_num: int,
        head_dim: int,
        v_head_dim: int,
        itemsize: int,
        page_size: int,
        head_group_num: int = 1,
    ) -> KVPoolLayout:
        return cls(
            row_bytes=head_num * head_dim * itemsize,
            page_size=page_size,
            write_back_row_bytes=tuple(
                head_num * dim * itemsize for dim in (head_dim, v_head_dim)
            ),
            page_unified_group_bytes=head_num // head_group_num * head_dim * itemsize,
        )

    @classmethod
    def for_mla(
        cls, *, kv_cache_dim: int, itemsize: int, page_size: int
    ) -> KVPoolLayout:
        row = kv_cache_dim * itemsize
        return cls(
            row_bytes=row,
            page_size=page_size,
            write_back_row_bytes=(row,),
            page_unified_group_bytes=row,
            is_mla=True,
        )

    @classmethod
    def for_dsa_indexer(cls, *, page_stride_bytes: int) -> KVPoolLayout:
        # Each index page is one row, so the transfer kernels see no paging.
        return cls(
            row_bytes=page_stride_bytes,
            page_size=None,
            write_back_row_bytes=(page_stride_bytes,),
        )


def dsa_indexer_page_stride_bytes(
    key_layout: IndexKeyLayout, *, page_size: int, index_kpool: int = 1
) -> int:
    """`DSAIndexerPoolHost.indexer_page_stride_size` in bytes for a non-DCP index pool."""
    kernel_page_bytes = key_layout.page_bytes(page_size // index_kpool)
    return kernel_page_bytes // page_size * page_size


def select_host_pool_jit_kernels(
    layout_spec: KVPoolLayout,
    *,
    mem_layout: str,
    sm90: Optional[bool] = None,
    hip: Optional[bool] = None,
) -> tuple[HiCacheJitKernel, ...]:
    """Return the HiCache JIT kernel keys a host pool with `layout_spec` loads."""
    arch = dict(sm90=sm90, hip=hip)
    keys = [
        select_hicache_jit_kernel(
            kind="load",
            element_size=layout_spec.row_bytes,
            page_size=layout_spec.page_size,
            **arch,
        )
    ]
    if mem_layout == "page_first":
        keys += [
            select_hicache_jit_kernel(kind="write_back", element_size=row, **arch)
            for row in layout_spec.write_back_row_bytes
        ]
    elif mem_layout == "page_unified" and layout_spec.page_unified_group_bytes:
        group = layout_spec.page_unified_group_bytes
        keys += [
            select_hicache_jit_kernel(
                kind="page_unified_write_back",
                element_size=group,
                is_mla=layout_spec.is_mla,
                **arch,
            ),
            select_hicache_jit_kernel(
                kind="page_unified_load", element_size=group, **arch
            ),
        ]
    return tuple(dict.fromkeys(k for k in keys if k is not None))


def select_hicache_layouts_for_model(
    model_config: ModelConfig,
    *,
    kv_dtype: torch.dtype,
    page_size: int,
    mem_layout: str,
    kv_head_num: Optional[int],
    head_group_num: int = 1,
    use_fp4_indexer: bool = False,
) -> tuple[KVPoolLayout, ...]:
    """Derive the KVPoolLayout objects for a target model's host pools."""
    from sglang.srt.configs.model_config import (
        AttentionArch,
        get_dsa_index_head_dim,
        get_dsa_index_kpool,
        is_deepseek_dsa,
    )
    from sglang.srt.mem_cache.kv_cache_configurator import calculate_mla_kv_cache_dim

    if model_config.attention_arch != AttentionArch.MLA:
        if kv_head_num is None:
            raise ValueError("MHA host pool layout needs the KV head count")
        return (
            KVPoolLayout.for_mha(
                head_num=kv_head_num,
                head_dim=model_config.head_dim,
                v_head_dim=model_config.v_head_dim,
                itemsize=kv_dtype.itemsize,
                page_size=page_size,
                head_group_num=head_group_num,
            ),
        )

    kv_cache_dim = calculate_mla_kv_cache_dim(
        model_config=model_config, kv_cache_dtype=kv_dtype
    )
    layouts: list[KVPoolLayout] = [
        KVPoolLayout.for_mla(
            kv_cache_dim=kv_cache_dim,
            itemsize=kv_dtype.itemsize,
            page_size=page_size,
        )
    ]
    hf_config = model_config.hf_config
    if is_deepseek_dsa(hf_config) and get_dsa_index_head_dim(hf_config) == 128:
        index_kpool = get_dsa_index_kpool(hf_config)
        if page_size % index_kpool == 0 and not (use_fp4_indexer and index_kpool > 1):
            key_layout = (
                IndexKeyLayout.PAGED_FP4_KEYS_WITH_SCALES
                if use_fp4_indexer
                else IndexKeyLayout.PAGED_FP8_KEYS_WITH_SCALES
            )
            layouts.append(
                KVPoolLayout.for_dsa_indexer(
                    page_stride_bytes=dsa_indexer_page_stride_bytes(
                        key_layout, page_size=page_size, index_kpool=index_kpool
                    )
                )
            )
    return tuple(layouts)


def prewarm_hicache_transfer_kernels(model_runner) -> None:
    """Queue HiCache transfer JIT builders during weight load using KVPoolLayout."""
    from sglang.srt.configs.model_config import AttentionArch
    from sglang.srt.mem_cache.hicache_key_scheme import resolve_head_group_num
    from sglang.srt.runtime_context import (
        get_exec,
        get_memory,
        get_parallel,
        get_schedule,
    )

    if not is_cuda() or model_runner.device != "cuda" or model_runner.is_draft_worker:
        return
    memory = get_memory()
    if not memory.enable_hierarchical_cache or (
        memory.hicache_io_backend != "kernel" and not memory.enable_hisparse
    ):
        return

    model_config = model_runner.model_config
    mem_layout = memory.hicache_mem_layout
    kv_head_num: Optional[int] = None
    head_group_num = 1
    if model_config.attention_arch != AttentionArch.MLA:
        parallel = get_parallel()
        kv_head_num = model_config.get_num_kv_heads(
            parallel.attn_tp_size, parallel.attn_dcp_size
        )
        if mem_layout == "page_unified":
            head_group_num = resolve_head_group_num(kv_head_num)

    layouts = select_hicache_layouts_for_model(
        model_config,
        kv_dtype=model_runner.kv_cache_dtype,
        page_size=get_schedule().page_size,
        mem_layout=mem_layout,
        kv_head_num=kv_head_num,
        head_group_num=head_group_num,
        use_fp4_indexer=get_exec().kernel.enable_fp4_indexer,
    )
    keys = tuple(
        dict.fromkeys(
            key
            for layout_spec in layouts
            for key in select_host_pool_jit_kernels(layout_spec, mem_layout=mem_layout)
        )
    )
    for key in keys:
        warmup.submit(hicache_warmup_builder(key))
