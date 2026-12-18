import sys
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.jit import warmup
from sglang.kernels.ops.attention import rope as rope_kernel
from sglang.kernels.ops.layernorm import norm as norm_kernel
from sglang.srt.layers import layernorm
from sglang.srt.layers.rotary_embedding import base as rope_base
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def test_rmsnorm_submits_cached_plain_and_fused_add_builders():
    with (
        patch.object(layernorm, "_is_cuda", True),
        patch.object(layernorm, "_jit_rmsnorm_family_available", return_value=True),
        patch.object(layernorm, "is_batch_invariant_mode_enabled", return_value=False),
        patch.object(warmup, "submit") as submit,
    ):
        layernorm.RMSNorm(4096, weight_dtype=torch.bfloat16)
        layernorm.RMSNorm(4096, weight_dtype=torch.bfloat16)

    assert submit.call_count == 4
    plain_first, add_first, plain_second, add_second = [
        call.args[0] for call in submit.call_args_list
    ]
    assert plain_first is plain_second
    assert add_first is add_second
    assert plain_first.func is norm_kernel.precompile_rmsnorm
    assert plain_first.args == (
        4096,
        torch.bfloat16,
        norm_kernel.RMSNormMode.PLAIN,
        False,
    )
    assert add_first.args == (
        4096,
        torch.bfloat16,
        norm_kernel.RMSNormMode.FUSED_ADD,
        False,
    )


def test_rmsnorm_skips_non_cuda_native_fp32_and_batch_invariant():
    with (
        patch.object(layernorm, "_is_cuda", False),
        patch.object(layernorm, "_jit_rmsnorm_family_available", return_value=True),
        patch.object(warmup, "submit") as submit,
    ):
        layernorm.RMSNorm(4096, weight_dtype=torch.bfloat16)
        submit.assert_not_called()

    with (
        patch.object(layernorm, "_is_cuda", True),
        patch.object(layernorm, "_jit_rmsnorm_family_available", return_value=True),
        patch.object(layernorm, "is_batch_invariant_mode_enabled", return_value=False),
        patch.object(warmup, "submit") as submit,
    ):
        layernorm.RMSNorm(4096, weight_dtype=torch.bfloat16, force_native=True)
        layernorm.RMSNorm(4096, weight_dtype=torch.float32)
        layernorm.RMSNorm(4096, weight_dtype=torch.bfloat16, fp32_residual=True)
        layernorm.RMSNorm(4096, weight_dtype=torch.bfloat16, var_hidden_size=2048)
        submit.assert_not_called()

    with (
        patch.object(layernorm, "_is_cuda", True),
        patch.object(layernorm, "_jit_rmsnorm_family_available", return_value=True),
        patch.object(layernorm, "is_batch_invariant_mode_enabled", return_value=True),
        patch.object(warmup, "submit") as submit,
    ):
        layernorm.RMSNorm(4096, weight_dtype=torch.bfloat16)
        submit.assert_not_called()


def test_rotary_embedding_submits_fused_rope_and_fallback_builders():
    with (
        patch.object(rope_base, "_is_cuda", True),
        patch.object(rope_base, "_is_cpu", False),
        patch.object(rope_base, "publish_role", return_value=None),
        patch.object(warmup, "submit") as submit,
    ):
        rope_base.RotaryEmbedding(
            head_size=128,
            rotary_dim=128,
            max_position_embeddings=256,
            base=10000,
            is_neox_style=True,
            dtype=torch.bfloat16,
        )
        rope_base.RotaryEmbedding(
            head_size=128,
            rotary_dim=128,
            max_position_embeddings=256,
            base=10000,
            is_neox_style=True,
            dtype=torch.bfloat16,
        )
        rope_base.RotaryEmbedding(
            head_size=96,
            rotary_dim=96,
            max_position_embeddings=256,
            base=10000,
            is_neox_style=True,
            dtype=torch.bfloat16,
        )

    assert submit.call_count == 3
    first, second, fallback = [call.args[0] for call in submit.call_args_list]
    assert first is second
    assert first.func is rope_kernel._jit_fused_rope_module
    assert first.args == (True, 128, torch.bfloat16, torch.bfloat16)
    assert fallback is rope_kernel._jit_rotary_embedding_module


def test_rotary_embedding_skips_non_cuda_and_fp32():
    with (
        patch.object(rope_base, "_is_cuda", False),
        patch.object(rope_base, "_is_cpu", True),
        patch.object(rope_base, "publish_role", return_value=None),
        patch.object(warmup, "submit") as submit,
    ):
        rope_base.RotaryEmbedding(
            head_size=128,
            rotary_dim=128,
            max_position_embeddings=256,
            base=10000,
            is_neox_style=True,
            dtype=torch.bfloat16,
        )
        submit.assert_not_called()

    with (
        patch.object(rope_base, "_is_cuda", True),
        patch.object(rope_base, "_is_cpu", False),
        patch.object(rope_base, "publish_role", return_value=None),
        patch.object(warmup, "submit") as submit,
    ):
        rope_base.RotaryEmbedding(
            head_size=128,
            rotary_dim=128,
            max_position_embeddings=256,
            base=10000,
            is_neox_style=True,
            dtype=torch.float32,
        )
        submit.assert_not_called()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
