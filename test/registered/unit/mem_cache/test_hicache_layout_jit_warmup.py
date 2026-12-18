"""CPU unit tests for KVPoolLayout and HiCache transfer JIT warmup."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import pytest
import torch

from sglang.kernels.ops.kvcache.hicache import (
    HiCacheJitKernel,
    hicache_warmup_builder,
    select_hicache_jit_kernel,
)
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.mem_cache.device_pool_info import IndexKeyLayout
from sglang.srt.mem_cache.kv_cache_dtype import configure_kv_cache_dtype
from sglang.srt.mem_cache.pool_host.layout import (
    KVPoolLayout,
    dsa_indexer_page_stride_bytes,
    prewarm_hicache_transfer_kernels,
    select_hicache_layouts_for_model,
    select_host_pool_jit_kernels,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def test_kv_pool_layout_is_frozen_msgspec_struct():
    layout = KVPoolLayout.for_mha(
        head_num=8,
        head_dim=128,
        v_head_dim=128,
        itemsize=2,
        page_size=64,
        head_group_num=2,
    )
    assert isinstance(layout, msgspec.Struct)
    assert layout.row_bytes == 8 * 128 * 2
    assert layout.page_size == 64
    assert layout.write_back_row_bytes == (2048, 2048)
    assert layout.page_unified_group_bytes == 1024
    assert layout.is_mla is False
    with pytest.raises(AttributeError):
        layout.row_bytes = 0  # type: ignore[misc]


def test_select_host_pool_jit_kernels_mha_mla_dsa():
    mha = KVPoolLayout.for_mha(
        head_num=8,
        head_dim=128,
        v_head_dim=128,
        itemsize=2,
        page_size=64,
    )
    keys_sm90 = select_host_pool_jit_kernels(
        mha, mem_layout="page_first", sm90=True, hip=False
    )
    assert keys_sm90 == (
        select_hicache_jit_kernel(
            kind="load", element_size=2048, page_size=64, sm90=True, hip=False
        ),
        select_hicache_jit_kernel(
            kind="write_back", element_size=2048, sm90=True, hip=False
        ),
    )

    mla = KVPoolLayout.for_mla(kv_cache_dim=576, itemsize=2, page_size=64)
    keys_unified = select_host_pool_jit_kernels(
        mla, mem_layout="page_unified", sm90=False, hip=False
    )
    assert [k.kind for k in keys_unified] == [
        "register",
        "page_unified_write_back",
        "page_unified",
    ]
    assert keys_unified[1].is_mla is True

    stride = dsa_indexer_page_stride_bytes(
        IndexKeyLayout.PAGED_FP8_KEYS_WITH_SCALES, page_size=64
    )
    dsa = KVPoolLayout.for_dsa_indexer(page_stride_bytes=stride)
    assert dsa.page_size is None
    assert dsa.row_bytes == stride
    dsa_keys = select_host_pool_jit_kernels(
        dsa, mem_layout="page_first", sm90=True, hip=False
    )
    assert dsa_keys[0].kind == "tma"
    assert dsa_keys[1].kind == "staged"
    assert dsa_keys[1].element_size == stride


def test_configure_kv_cache_dtype_resolves_fp8_auto_before_weight_load():
    model_config = SimpleNamespace(
        _parse_quant_hf_config=lambda: {"kv_cache_quant_algo": "FP8"}
    )
    dtype_str, kv_dtype = configure_kv_cache_dtype(
        server_args_kv_cache_dtype="auto",
        quant_config=None,
        model_dtype=torch.bfloat16,
        is_draft_worker=False,
        is_dflash=False,
        speculative_draft_attention_backend="flashinfer",
        model_config=model_config,
    )
    assert kv_dtype == torch.float8_e4m3fn
    assert dtype_str == "fp8_e4m3"


def test_select_hicache_layouts_for_mha_and_dsa_models():
    mha_cfg = SimpleNamespace(
        attention_arch=AttentionArch.MHA,
        head_dim=128,
        v_head_dim=128,
        hf_config=SimpleNamespace(),
    )
    mha_layouts = select_hicache_layouts_for_model(
        mha_cfg,
        kv_dtype=torch.bfloat16,
        page_size=64,
        mem_layout="page_first",
        kv_head_num=8,
    )
    assert mha_layouts == (
        KVPoolLayout.for_mha(
            head_num=8,
            head_dim=128,
            v_head_dim=128,
            itemsize=2,
            page_size=64,
        ),
    )

    dsa_hf = SimpleNamespace(
        architectures=["DeepseekV32ForCausalLM"],
        index_n_heads=64,
        index_head_dim=128,
        index_topk=2048,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    dsa_cfg = SimpleNamespace(
        attention_arch=AttentionArch.MLA,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        hf_config=dsa_hf,
    )
    with patch(
        "sglang.srt.mem_cache.kv_cache_configurator.calculate_mla_kv_cache_dim",
        return_value=576,
    ):
        dsa_layouts = select_hicache_layouts_for_model(
            dsa_cfg,
            kv_dtype=torch.bfloat16,
            page_size=64,
            mem_layout="page_first",
            kv_head_num=None,
        )
    assert len(dsa_layouts) == 2
    assert dsa_layouts[0] == KVPoolLayout.for_mla(
        kv_cache_dim=576, itemsize=2, page_size=64
    )
    assert dsa_layouts[1] == KVPoolLayout.for_dsa_indexer(
        page_stride_bytes=dsa_indexer_page_stride_bytes(
            IndexKeyLayout.PAGED_FP8_KEYS_WITH_SCALES, page_size=64
        )
    )


def test_prewarm_hicache_submits_cached_builders_and_gates():
    model_config = SimpleNamespace(
        attention_arch=AttentionArch.MHA,
        head_dim=128,
        v_head_dim=128,
        hf_config=SimpleNamespace(),
        get_num_kv_heads=lambda tp, dcp: 8,
    )
    runner = SimpleNamespace(
        device="cuda",
        is_draft_worker=False,
        model_config=model_config,
        kv_cache_dtype=torch.bfloat16,
    )
    memory = SimpleNamespace(
        enable_hierarchical_cache=True,
        hicache_io_backend="kernel",
        enable_hisparse=False,
        hicache_mem_layout="page_first",
    )
    parallel = SimpleNamespace(attn_tp_size=1, attn_dcp_size=1)
    schedule = SimpleNamespace(page_size=64)
    exec_cfg = SimpleNamespace(kernel=SimpleNamespace(enable_fp4_indexer=False))

    expected_keys = select_host_pool_jit_kernels(
        KVPoolLayout.for_mha(
            head_num=8, head_dim=128, v_head_dim=128, itemsize=2, page_size=64
        ),
        mem_layout="page_first",
        sm90=True,
        hip=False,
    )
    submitted = []
    with (
        patch("sglang.srt.mem_cache.pool_host.layout.is_cuda", return_value=True),
        patch(
            "sglang.srt.mem_cache.pool_host.layout.select_host_pool_jit_kernels",
            return_value=expected_keys,
        ),
        patch("sglang.srt.runtime_context.get_memory", return_value=memory),
        patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
        patch("sglang.srt.runtime_context.get_schedule", return_value=schedule),
        patch("sglang.srt.runtime_context.get_exec", return_value=exec_cfg),
        patch(
            "sglang.srt.mem_cache.pool_host.layout.warmup.submit",
            side_effect=submitted.append,
        ),
    ):
        prewarm_hicache_transfer_kernels(runner)

    assert submitted == [hicache_warmup_builder(k) for k in expected_keys]
    assert all(isinstance(k, HiCacheJitKernel) for k in expected_keys)

    # Short-circuit cases: non-CUDA, CPU device, draft worker, HiCache off, direct IO
    cases = [
        (False, runner, memory),
        (
            True,
            SimpleNamespace(
                device="cpu",
                is_draft_worker=False,
                model_config=model_config,
                kv_cache_dtype=torch.bfloat16,
            ),
            memory,
        ),
        (
            True,
            SimpleNamespace(
                device="cuda",
                is_draft_worker=True,
                model_config=model_config,
                kv_cache_dtype=torch.bfloat16,
            ),
            memory,
        ),
        (
            True,
            runner,
            SimpleNamespace(
                enable_hierarchical_cache=False,
                hicache_io_backend="kernel",
                enable_hisparse=False,
                hicache_mem_layout="page_first",
            ),
        ),
        (
            True,
            runner,
            SimpleNamespace(
                enable_hierarchical_cache=True,
                hicache_io_backend="direct",
                enable_hisparse=False,
                hicache_mem_layout="page_first",
            ),
        ),
    ]
    for cuda_flag, r, mem in cases:
        submitted_case = []
        with (
            patch(
                "sglang.srt.mem_cache.pool_host.layout.is_cuda", return_value=cuda_flag
            ),
            patch("sglang.srt.runtime_context.get_memory", return_value=mem),
            patch(
                "sglang.srt.mem_cache.pool_host.layout.warmup.submit",
                side_effect=submitted_case.append,
            ),
        ):
            prewarm_hicache_transfer_kernels(r)
        assert submitted_case == []


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
