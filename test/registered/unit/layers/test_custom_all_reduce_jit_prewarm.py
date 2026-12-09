import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.communication import all_reduce
from sglang.srt.distributed.device_communicators import custom_all_reduce_v2 as v2
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestCustomAllReduceJitPrewarm(unittest.TestCase):
    def test_provider_matches_runtime_key_for_active_tp_v2(self):
        comm = v2.CustomAllReduceV2.__new__(v2.CustomAllReduceV2)
        comm.disabled = False
        comm.world_size = 4
        parallel = SimpleNamespace(tp_size=4, tp_group=SimpleNamespace(ca_comm=comm))
        inputs = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16))
        tensor = torch.empty(256, dtype=torch.bfloat16)
        module = Mock()
        module.all_reduce.return_value = tensor
        with (
            patch.object(v2, "get_parallel", return_value=parallel),
            patch.object(
                all_reduce, "get_all_reduce_module", return_value=module
            ) as factory,
            patch.object(v2, "get_all_reduce_module", factory),
        ):
            (builder,) = v2.custom_all_reduce_jit_prewarm_builders(inputs)
            all_reduce.custom_all_reduce(
                comm, tensor, all_reduce.AllReduceAlgo.ONE_SHOT_PUSH
            )
            factory.assert_called_once_with(*builder.args)
            self.assertIs(builder.func, factory)
            comm.disabled = True
            self.assertEqual(v2.custom_all_reduce_jit_prewarm_builders(inputs), [])
            comm.disabled = False
            parallel.tp_size = 1
            self.assertEqual(v2.custom_all_reduce_jit_prewarm_builders(inputs), [])
            comm.disabled = True


if __name__ == "__main__":
    unittest.main()
