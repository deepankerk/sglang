import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention import rope
from sglang.srt.layers.rotary_embedding import base
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestFusedRopeJitPrewarm(unittest.TestCase):
    def test_provider_matches_runtime_rope_key(self):
        dtype = torch.bfloat16
        config = SimpleNamespace(partial_rotary_factor=0.5, rope_is_neox_style=False)
        inputs = SimpleNamespace(
            model_config=SimpleNamespace(
                model_impl="auto",
                hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
                hf_text_config=config,
                head_dim=128,
                dtype=dtype,
            )
        )
        with (
            patch.object(base, "_is_cuda", True),
            patch.object(
                base,
                "apply_rope_with_cos_sin_cache_inplace",
                rope.apply_rope_with_cos_sin_cache_inplace,
                create=True,
            ),
            patch.object(
                rope, "apply_rope_inplace", rope.apply_rope_inplace.__wrapped__
            ),
            patch.object(rope, "_jit_fused_rope_module") as module,
        ):
            (builder,) = base.fused_rope_jit_prewarm_builders(inputs)
            rotary = base.RotaryEmbedding.__new__(base.RotaryEmbedding)
            torch.nn.Module.__init__(rotary)
            rotary.use_fallback_kernel = False
            rotary.head_size = 128
            rotary.rotary_dim = 64
            rotary.is_neox_style = False
            rotary.cos_sin_cache = torch.empty(4, 64)
            base.RotaryEmbedding.forward_cuda(
                rotary,
                torch.zeros(1, dtype=torch.long),
                torch.empty(1, 128, dtype=dtype),
                torch.empty(1, 128, dtype=dtype),
            )
            module.assert_called_once_with(*builder.args)
            self.assertIs(builder.func, module)
            inputs.model_config.head_dim = 96
            self.assertEqual(base.fused_rope_jit_prewarm_builders(inputs), [])


if __name__ == "__main__":
    unittest.main()
