from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import sys

sys.modules["libtpu"] = None
import ctypes
import ctypes.util
import mmap
import os
import unittest
import unittest.mock

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.storage.mmap import mmap_allocator
from sglang.srt.mem_cache.storage.mmap.mmap_allocator import (
    _mmap_prefaulted,
    alloc_shm,
    host_prefault_threads,
)

_ALLOC = "sglang.srt.mem_cache.storage.mmap.mmap_allocator"


class TestMmapAllocator(unittest.TestCase):
    def _assert_resident(self, mm, alloc_bytes):
        # mincore() reports per-page residency, so the invariant is checked
        # rather than inferred from the flags that were passed.
        addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        npages = alloc_bytes // mmap.PAGESIZE
        vec = (ctypes.c_ubyte * npages)()
        libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
        if libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(alloc_bytes), vec) != 0:
            self.skipTest("mincore unavailable")
        self.assertTrue(all(v & 1 for v in vec), "mapping was not fully pre-faulted")

    def test_mmap_prefaulted_leaves_no_lazy_page(self):
        """Both populate paths must return a mapping with every page resident.

        cudaHostRegister pins these buffers, so a page still unfaulted at
        registration lets the device read memory that is not backed yet.
        """
        alloc_bytes = 64 * mmap.PAGESIZE
        flags = mmap.MAP_SHARED | mmap.MAP_ANONYMOUS

        with self.subTest(path="madvise"):
            mm = _mmap_prefaulted(-1, alloc_bytes, flags)
            try:
                self._assert_resident(mm, alloc_bytes)
            finally:
                mm.close()

        # The no-MADV_POPULATE_WRITE branch is unreachable on a 5.14+ kernel, so
        # CI never runs it; force it. MAP_POPULATE is also zeroed, as on gVisor
        # where it returns without faulting: the touch alone must fault pages.
        for num_threads in (1, 4):
            with (
                self.subTest(path="no_populate_write", num_threads=num_threads),
                unittest.mock.patch(
                    f"{_ALLOC}._has_madv_populate_write", return_value=False
                ),
                unittest.mock.patch(f"{_ALLOC}._MAP_POPULATE", 0),
                envs.SGLANG_HICACHE_HOST_PREFAULT_THREADS.override(num_threads),
            ):
                mm = _mmap_prefaulted(-1, alloc_bytes, flags)
                try:
                    self._assert_resident(mm, alloc_bytes)
                    self.assertEqual(mm[:].count(0), alloc_bytes)
                finally:
                    mm.close()

    def test_mmap_prefaulted_threads_cover_ragged_mapping(self):
        # Not a multiple of the 2 MiB prefault chunk.
        alloc_bytes = 5 * 1024 * 1024 + 3 * mmap.PAGESIZE
        flags = mmap.MAP_SHARED | mmap.MAP_ANONYMOUS
        for populate_write in (True, False):
            with (
                self.subTest(populate_write=populate_write),
                unittest.mock.patch(
                    f"{_ALLOC}._has_madv_populate_write", return_value=populate_write
                ),
                unittest.mock.patch(f"{_ALLOC}._MAP_POPULATE", 0),
                envs.SGLANG_HICACHE_HOST_PREFAULT_THREADS.override(8),
                unittest.mock.patch(
                    f"{_ALLOC}._run_on_ranges", wraps=mmap_allocator._run_on_ranges
                ) as run,
            ):
                mm = _mmap_prefaulted(-1, alloc_bytes, flags)
                try:
                    self._assert_resident(mm, alloc_bytes)
                finally:
                    mm.close()
                ranges = run.call_args.args[1]
                self.assertEqual(len(ranges), 3)
                self.assertEqual(sum(size for _, size in ranges), alloc_bytes)

    def test_mmap_prefaulted_raises_populate_write_error(self):
        fake_libc = unittest.mock.MagicMock()
        fake_libc.madvise.return_value = -1
        with (
            unittest.mock.patch(
                f"{_ALLOC}._has_madv_populate_write", return_value=True
            ),
            unittest.mock.patch(f"{_ALLOC}._libc", fake_libc),
            unittest.mock.patch(f"{_ALLOC}.ctypes.get_errno", return_value=12),
            envs.SGLANG_HICACHE_HOST_PREFAULT_THREADS.override(2),
        ):
            with self.assertRaises(OSError) as ctx:
                _mmap_prefaulted(
                    -1, 4 * 1024 * 1024, mmap.MAP_SHARED | mmap.MAP_ANONYMOUS
                )
        self.assertEqual(ctx.exception.errno, 12)

    def test_alloc_shm_without_populate_write_is_resident(self):
        with (
            unittest.mock.patch(
                f"{_ALLOC}._has_madv_populate_write", return_value=False
            ),
            unittest.mock.patch(f"{_ALLOC}._MAP_POPULATE", 0),
        ):
            tensor, fd, mm = alloc_shm((3, mmap.PAGESIZE), torch.uint8)
        try:
            self._assert_resident(mm, 3 * mmap.PAGESIZE)
            self.assertTrue(bool((tensor == 0).all()))
        finally:
            del tensor
            mm.close()
            os.close(fd)


class TestHostPrefaultThreads(unittest.TestCase):
    def test_unset_uses_min_of_8_and_available_cpus(self):
        for cpus, expected in ((32, 8), (8, 8), (3, 3), (1, 1)):
            with (
                self.subTest(cpus=cpus),
                envs.SGLANG_HICACHE_HOST_PREFAULT_THREADS.override(None),
                unittest.mock.patch(f"{_ALLOC}._available_cpus", return_value=cpus),
            ):
                self.assertEqual(host_prefault_threads(), expected)

    def test_env_overrides_auto(self):
        for value, expected in ((1, 1), (0, 1), (-3, 1), (16, 16)):
            with (
                self.subTest(value=value),
                envs.SGLANG_HICACHE_HOST_PREFAULT_THREADS.override(value),
            ):
                self.assertEqual(host_prefault_threads(), expected)

    def test_available_cpus_honors_cgroup_quota(self):
        affinity = set(range(64))
        for cpu_max, expected in (("max 100000\n", 64), ("800000 100000\n", 8)):
            with (
                self.subTest(cpu_max=cpu_max),
                unittest.mock.patch(
                    f"{_ALLOC}.os.sched_getaffinity", return_value=affinity
                ),
                unittest.mock.patch(
                    "builtins.open", unittest.mock.mock_open(read_data=cpu_max)
                ),
            ):
                self.assertEqual(mmap_allocator._available_cpus(), expected)


if __name__ == "__main__":
    unittest.main()
