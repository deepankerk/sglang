import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.layernorm import norm
from sglang.srt.layers import layernorm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestRmsnormJitPrewarm(unittest.TestCase):
    def test_keys_match_runtime_dispatch(self):
        inputs = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(hidden_size=1024), dtype=torch.bfloat16
            )
        )
        execution = SimpleNamespace(
            deterministic=SimpleNamespace(rl_on_policy_target=None)
        )
        with (
            patch.object(layernorm, "_is_cuda", True),
            patch.object(
                layernorm, "_JIT_RMSNORM_DTYPES", (torch.bfloat16,), create=True
            ),
            patch.object(layernorm, "_jit_rmsnorm_family_available", return_value=True),
            patch.object(layernorm, "get_exec", return_value=execution),
            patch.object(
                layernorm, "is_batch_invariant_mode_enabled", return_value=False
            ),
            patch.object(norm, "is_hip_runtime", return_value=True),
            patch.object(
                norm, "parallel_compile", side_effect=lambda builders: list(builders)
            ) as compile_modules,
        ):
            builders = layernorm.rmsnorm_jit_prewarm_builders(inputs)
            self.assertTrue(builders)
            for mode in (norm.RMSNormMode.PLAIN, norm.RMSNormMode.FUSED_ADD):
                norm.precompile_rmsnorm(1024, torch.bfloat16, mode, False)
            expected = [
                b for call in compile_modules.call_args_list for b in call.args[0]
            ]
            self.assertEqual(
                [(b.func, b.args) for b in builders],
                [(b.func, b.args) for b in expected],
            )
            execution.deterministic.rl_on_policy_target = "fsdp"
            self.assertEqual(layernorm.rmsnorm_jit_prewarm_builders(inputs), [])


if __name__ == "__main__":
    unittest.main()
