import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops import sampling
from sglang.kernels.ops.sampling import softmax_jit
from sglang.srt.layers import sampler
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestSamplingSoftmaxJitPrewarm(unittest.TestCase):
    def test_provider_matches_runtime_module_builders(self):
        inputs = SimpleNamespace(
            model_config=SimpleNamespace(is_generation=True, vocab_size=4096)
        )
        execution = SimpleNamespace(
            kernel=SimpleNamespace(sampling_backend="pytorch"),
            deterministic=SimpleNamespace(enable_deterministic_inference=False),
        )
        with (
            patch.object(sampling, "_use_jit_softmax", return_value=True),
            patch.object(sampler, "get_exec", return_value=execution),
            patch.object(softmax_jit, "_vec_size", return_value=8),
            patch.object(
                softmax_jit,
                "current_arch",
                return_value=SimpleNamespace(
                    cuda=SimpleNamespace(supports_cluster=False), num_sms=132
                ),
            ),
            patch.object(softmax_jit, "_build_dispatch") as runtime,
        ):
            builders = sampler.sampling_softmax_jit_prewarm_builders(inputs)
            self.assertTrue(builders)
            softmax_jit._precompile(torch.float32, 4096)
            vocab, _, threads, key, build, dtype = runtime.call_args.args
            expected = softmax_jit._module_builders(
                softmax_jit._candidates(vocab, threads), key, build, dtype
            )
            self.assertEqual(
                [(b.func, b.args) for b in builders],
                [(b.func, b.args) for b in expected.values()],
            )
            execution.deterministic.enable_deterministic_inference = True
            self.assertEqual(sampler.sampling_softmax_jit_prewarm_builders(inputs), [])


if __name__ == "__main__":
    unittest.main()
