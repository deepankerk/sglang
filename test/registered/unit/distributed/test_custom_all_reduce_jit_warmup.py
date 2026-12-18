import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.communication import all_reduce as ar_kernel
from sglang.srt.distributed.device_communicators import custom_all_reduce_v2 as ar_v2
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _FakeCustomAllReduceV2(ar_v2.CustomAllReduceV2):
    def __init__(self, *, disabled: bool = False):
        self.disabled = disabled

    def close(self):
        pass


def test_submits_cached_custom_all_reduce_builder_when_enabled():
    tp_group = SimpleNamespace(
        world_size=8,
        use_custom_allreduce=True,
        ca_comm=_FakeCustomAllReduceV2(disabled=False),
    )
    with patch.object(ar_v2.warmup, "submit") as submit:
        ar_v2.prewarm_custom_all_reduce(tp_group, torch.bfloat16, device="cuda")
        ar_v2.prewarm_custom_all_reduce(tp_group, torch.bfloat16, device="cuda")

    assert submit.call_count == 2
    first = submit.call_args_list[0].args[0]
    second = submit.call_args_list[1].args[0]
    assert first is second
    assert first.func is ar_kernel.get_all_reduce_module
    assert first.args == (torch.bfloat16, 8)


@pytest.mark.parametrize(
    "world_size,use_custom,ca_comm,dtype,device",
    [
        (1, True, _FakeCustomAllReduceV2(), torch.bfloat16, "cuda"),
        (8, False, _FakeCustomAllReduceV2(), torch.bfloat16, "cuda"),
        (8, True, _FakeCustomAllReduceV2(disabled=True), torch.bfloat16, "cuda"),
        (8, True, None, torch.bfloat16, "cuda"),
        (8, True, SimpleNamespace(disabled=False), torch.bfloat16, "cuda"),
        (8, True, _FakeCustomAllReduceV2(), torch.bfloat16, "cpu"),
        (8, True, _FakeCustomAllReduceV2(), torch.int32, "cuda"),
    ],
)
def test_skips_when_tp1_disabled_or_unsupported(
    world_size, use_custom, ca_comm, dtype, device
):
    tp_group = SimpleNamespace(
        world_size=world_size,
        use_custom_allreduce=use_custom,
        ca_comm=ca_comm,
    )
    with patch.object(ar_v2.warmup, "submit") as submit:
        ar_v2.prewarm_custom_all_reduce(tp_group, dtype, device=device)
        submit.assert_not_called()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
