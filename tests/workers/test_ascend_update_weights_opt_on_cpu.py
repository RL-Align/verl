# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU unit tests for Ascend update_weights optimizations."""

from __future__ import annotations

import asyncio
import importlib
import logging
import sys
import types
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import torch


@contextmanager
def _import_megatron_utils():
    """Import megatron_utils on CPU hosts even when megatron-core is not installed."""
    try:
        import megatron.core  # noqa: F401
    except ImportError:
        pass
    else:
        import verl.workers.engine.megatron.utils.megatron_utils as mu

        yield mu
        return

    class _StubDDP:
        pass

    class _StubChainedOptimizer:
        pass

    stub_modules = {
        "megatron": types.ModuleType("megatron"),
        "megatron.core": types.ModuleType("megatron.core"),
        "megatron.core.parallel_state": types.ModuleType("megatron.core.parallel_state"),
        "megatron.core.distributed": types.ModuleType("megatron.core.distributed"),
        "megatron.core.optimizer": types.ModuleType("megatron.core.optimizer"),
        "megatron.core.transformer": types.ModuleType("megatron.core.transformer"),
        "megatron.core.transformer.module": types.ModuleType("megatron.core.transformer.module"),
        "megatron.core.transformer.multi_token_prediction": types.ModuleType(
            "megatron.core.transformer.multi_token_prediction"
        ),
        "megatron.core.utils": types.ModuleType("megatron.core.utils"),
    }
    stub_modules["megatron.core"].parallel_state = stub_modules["megatron.core.parallel_state"]
    stub_modules["megatron.core.parallel_state"].get_global_memory_buffer = lambda: SimpleNamespace(buffer={})
    stub_modules["megatron.core.distributed"].DistributedDataParallel = _StubDDP
    stub_modules["megatron.core.distributed"].DistributedDataParallelConfig = object
    stub_modules["megatron.core.optimizer"].ChainedOptimizer = _StubChainedOptimizer
    stub_modules["megatron.core.transformer"].MLATransformerConfig = object
    stub_modules["megatron.core.transformer"].TransformerConfig = object
    stub_modules["megatron.core.transformer.module"].Float16Module = object
    stub_modules["megatron.core.transformer.multi_token_prediction"].MTPLossLoggingHelper = object
    stub_modules["megatron.core.utils"].get_attr_wrapped_model = lambda model, attr, allow_none=False: getattr(
        model, attr
    )

    mod_name = "verl.workers.engine.megatron.utils.megatron_utils"
    saved = {k: sys.modules.get(k) for k in (*stub_modules, mod_name)}
    try:
        sys.modules.update(stub_modules)
        sys.modules.pop(mod_name, None)
        mu = importlib.import_module(mod_name)
        yield mu
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


class _FakeStorage:
    def __init__(self, size: int):
        self._size = size
        self.resize_calls: list[int] = []

    def size(self) -> int:
        return self._size

    def resize_(self, new_size: int) -> None:
        self.resize_calls.append(new_size)
        self._size = new_size


class _SpyTensor:
    """Minimal CPU tensor wrapper that tracks copy_ calls and storage size."""

    def __init__(self, tensor: torch.Tensor, storage_size: int | None = None):
        self._tensor = tensor
        self.data = tensor
        self.shape = tensor.shape
        self.dtype = tensor.dtype
        self._storage = _FakeStorage(tensor.numel() if storage_size is None else storage_size)
        self.copy_calls = 0

    def size(self):
        return self._tensor.size()

    def storage(self):
        return self._storage

    def copy_(self, src, non_blocking: bool = False):
        self.copy_calls += 1
        self._tensor.copy_(src, non_blocking=non_blocking)
        return self


class _FakeTorchDevice:
    def __init__(self):
        self.ipc_collect_calls = 0
        self.empty_cache_calls = 0
        self.synchronize_calls = 0

    def ipc_collect(self):
        self.ipc_collect_calls += 1

    def empty_cache(self):
        self.empty_cache_calls += 1

    def synchronize(self):
        self.synchronize_calls += 1


# ---------------------------------------------------------------------------
# 1. PlatformNPU.is_ipc_supported() caching
# ---------------------------------------------------------------------------


def test_platform_npu_is_ipc_supported_caches_result():
    from verl.plugin.platform.platform_npu import PlatformNPU
    from verl.utils.distributed.device import AscendHardwareVersion

    platform = PlatformNPU()
    with (
        patch(
            "verl.utils.distributed.device.get_npu_versions",
            return_value=(AscendHardwareVersion.A3, "24.0.0", "7.0.0"),
        ) as mock_versions,
        patch("verl.utils.distributed.device.check_ipc_version_support", return_value=False) as mock_check,
    ):
        assert platform.is_ipc_supported() is False
        assert platform.is_ipc_supported() is False
        assert platform.is_ipc_supported() is False
        mock_versions.assert_called_once()
        mock_check.assert_called_once_with("24.0.0", "7.0.0")

    # Separate instance caches independently and caches True for A5 as well.
    platform_a5 = PlatformNPU()
    with (
        patch(
            "verl.utils.distributed.device.get_npu_versions",
            return_value=(AscendHardwareVersion.A5, "24.0.0", "7.0.0"),
        ) as mock_versions,
        patch("verl.utils.distributed.device.check_ipc_version_support") as mock_check,
    ):
        assert platform_a5.is_ipc_supported() is True
        assert platform_a5.is_ipc_supported() is True
        mock_versions.assert_called_once()
        mock_check.assert_not_called()


def test_platform_npu_is_ipc_supported_does_not_cache_errors():
    from verl.plugin.platform.platform_npu import PlatformNPU
    from verl.utils.distributed.device import AscendHardwareVersion

    platform = PlatformNPU()
    with patch("verl.utils.distributed.device.get_npu_versions", side_effect=OSError("transient")):
        with pytest.raises(RuntimeError, match="Error checking IPC support"):
            platform.is_ipc_supported()

    with (
        patch(
            "verl.utils.distributed.device.get_npu_versions",
            return_value=(AscendHardwareVersion.A5, "25.0.0", "8.0.0"),
        ) as mock_versions,
    ):
        assert platform.is_ipc_supported() is True
        mock_versions.assert_called_once()


# ---------------------------------------------------------------------------
# 2. log_gpu_memory_usage() logger level short-circuit
# ---------------------------------------------------------------------------


def test_log_gpu_memory_usage_short_circuits_when_level_disabled(monkeypatch):
    from verl.utils.profiler import performance

    called = False

    def _fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        return "0.00", "0.00", "0.00", "0.00"

    monkeypatch.setattr(performance, "_get_current_mem_info", _fail_if_called)

    info_logger = logging.getLogger("test_log_gpu_memory_usage_disabled")
    info_logger.setLevel(logging.INFO)
    performance.log_gpu_memory_usage("skipped", logger=info_logger, level=logging.DEBUG)
    assert called is False

    # Enabled level still invokes _get_current_mem_info.
    performance.log_gpu_memory_usage("logged", logger=info_logger, level=logging.INFO)
    assert called is True


def test_log_gpu_memory_usage_with_none_logger_still_queries_mem_info(monkeypatch, capsys):
    from verl.utils.profiler import performance

    called = False

    def _fake_mem_info(*args, **kwargs):
        nonlocal called
        called = True
        return "1.00", "2.00", "3.00", "4.00"

    monkeypatch.setattr(performance, "_get_current_mem_info", _fake_mem_info)
    performance.log_gpu_memory_usage("stdout_head", logger=None, level=logging.DEBUG)
    assert called is True
    assert "stdout_head" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 3. BucketedWeightSender / BucketedWeightReceiver use_shm guard
# ---------------------------------------------------------------------------


def test_bucketed_weight_transfer_cleanup_skips_ipc_collect_when_use_shm(monkeypatch):
    from verl.workers.rollout.vllm.utils import bucketed_weight_transfer as bwt

    fake_dev = _FakeTorchDevice()
    ipc_probe_calls = 0

    def _probe_ipc():
        nonlocal ipc_probe_calls
        ipc_probe_calls += 1
        return True

    monkeypatch.setattr(bwt, "get_torch_device", lambda: fake_dev)
    monkeypatch.setattr(bwt, "is_support_ipc", _probe_ipc)

    sender_shm = bwt.BucketedWeightSender(zmq_handle="ipc:///tmp/unused-shm.sock", bucket_size_mb=1, use_shm=True)
    sender_shm._cleanup()
    receiver_shm = bwt.BucketedWeightReceiver(
        zmq_handle="ipc:///tmp/unused-shm.sock", device=torch.device("cpu"), use_shm=True
    )
    receiver_shm._cleanup()

    assert ipc_probe_calls == 0
    assert fake_dev.ipc_collect_calls == 0
    assert fake_dev.empty_cache_calls == 2

    sender_ipc = bwt.BucketedWeightSender(zmq_handle="ipc:///tmp/unused-ipc.sock", bucket_size_mb=1, use_shm=False)
    sender_ipc._cleanup()
    receiver_ipc = bwt.BucketedWeightReceiver(
        zmq_handle="ipc:///tmp/unused-ipc.sock", device=torch.device("cpu"), use_shm=False
    )
    receiver_ipc._cleanup()

    assert ipc_probe_calls == 2
    assert fake_dev.ipc_collect_calls == 2


# ---------------------------------------------------------------------------
# 4. is_megatron_model_cpu_backup_ready & offload_megatron_model_to_cpu(discard_only=True)
# ---------------------------------------------------------------------------


def test_is_megatron_model_cpu_backup_ready_and_discard_only_offload(monkeypatch):
    with _import_megatron_utils() as mu:
        fake_dev = _FakeTorchDevice()
        monkeypatch.setattr(mu, "get_torch_device", lambda: fake_dev)

        ddp_cls = mu.DDP

        class _FakeDDPChunk(ddp_cls):
            def __init__(self, buf, frozen_params=()):
                self.buffers = [buf]
                self.expert_parallel_buffers = []
                self.module = SimpleNamespace(parameters=lambda: list(frozen_params))

            def modules(self):
                return []

        param_data = _SpyTensor(torch.tensor([1.0, 2.0, 3.0, 4.0]))
        cpu_backup = _SpyTensor(torch.tensor([1.0, 2.0, 3.0, 4.0]))
        param_data.cpu_data = cpu_backup
        grad_data = _SpyTensor(torch.zeros(4), storage_size=0)
        buf = SimpleNamespace(param_data=param_data, param_data_size=4, grad_data=grad_data)

        chunk = _FakeDDPChunk(buf)

        # Resident on device -> not ready when offloaded state is required.
        assert mu.is_megatron_model_cpu_backup_ready([chunk]) is False

        # discard_only=True with existing cpu_data skips D2H copy and frees storage.
        mu.offload_megatron_model_to_cpu([chunk], discard_only=True)
        assert cpu_backup.copy_calls == 0
        assert param_data.storage().size() == 0
        assert mu.is_megatron_model_cpu_backup_ready([chunk]) is True

        # Non-DDP chunk fails readiness check.
        assert mu.is_megatron_model_cpu_backup_ready([object()]) is False

        # Frozen param on non-CPU device fails readiness check.
        fake_frozen = SimpleNamespace(requires_grad=False, device=SimpleNamespace(type="npu"))
        assert mu.is_megatron_model_cpu_backup_ready([_FakeDDPChunk(buf, frozen_params=[fake_frozen])]) is False

        # discard_only=False performs D2H copy when storage is resident.
        param_data.storage().resize_(4)
        param_data.data.fill_(9.0)
        mu.offload_megatron_model_to_cpu([chunk], discard_only=False)
        assert cpu_backup.copy_calls == 1
        assert torch.equal(cpu_backup._tensor, torch.full((4,), 9.0))
        assert param_data.storage().size() == 0


def test_offload_megatron_model_discard_only_copies_when_cpu_data_missing(monkeypatch):
    with _import_megatron_utils() as mu:
        fake_dev = _FakeTorchDevice()
        monkeypatch.setattr(mu, "get_torch_device", lambda: fake_dev)
        # Avoid pin_memory=True failure on CPU-only hosts while preserving torch.empty semantics.
        real_empty = torch.empty
        monkeypatch.setattr(
            mu.torch,
            "empty",
            lambda *args, **kwargs: real_empty(*args, **{k: v for k, v in kwargs.items() if k != "pin_memory"}),
        )

        ddp_cls = mu.DDP

        class _FakeDDPChunk(ddp_cls):
            def __init__(self, buf):
                self.buffers = [buf]
                self.expert_parallel_buffers = []
                self.module = SimpleNamespace(parameters=lambda: [])

            def modules(self):
                return []

        param_data = _SpyTensor(torch.tensor([5.0, 6.0, 7.0, 8.0]))
        grad_data = _SpyTensor(torch.zeros(4), storage_size=0)
        buf = SimpleNamespace(param_data=param_data, grad_data=grad_data)
        chunk = _FakeDDPChunk(buf)

        # Even if discard_only=True, initial offload with no cpu_data must allocate & copy.
        mu.offload_megatron_model_to_cpu([chunk], discard_only=True)
        assert hasattr(param_data, "cpu_data")
        assert torch.equal(param_data.cpu_data, torch.tensor([5.0, 6.0, 7.0, 8.0]))
        assert param_data.storage().size() == 0


# ---------------------------------------------------------------------------
# 5. MindspeedEngineWithLMHead.to(**kwargs) forwarding
# ---------------------------------------------------------------------------


def test_mindspeed_engine_to_forwards_kwargs():
    from verl.workers.engine.base import BaseEngine, EngineRegistry

    captured = {}

    class _Base(BaseEngine):
        def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True, **kwargs):
            captured.update(device=device, model=model, optimizer=optimizer, grad=grad, kwargs=kwargs)

    mindspeed_pkg_name = "verl.workers.engine.mindspeed"
    mindspeed_mod_name = "verl.workers.engine.mindspeed.transformer_impl"
    megatron_pkg_name = "verl.workers.engine.megatron"
    saved = {k: sys.modules.get(k) for k in (mindspeed_pkg_name, mindspeed_mod_name, megatron_pkg_name)}
    saved_registry = {k: dict(v) if isinstance(v, dict) else v for k, v in EngineRegistry._engines.items()}
    try:
        fake_megatron_pkg = types.ModuleType(megatron_pkg_name)
        fake_megatron_pkg.MegatronEngineWithLMHead = _Base
        fake_megatron_pkg.MegatronEngineWithValueHead = _Base
        sys.modules[megatron_pkg_name] = fake_megatron_pkg
        sys.modules.pop(mindspeed_mod_name, None)
        sys.modules.pop(mindspeed_pkg_name, None)

        mindspeed_mod = importlib.import_module(mindspeed_mod_name)
        with patch.object(mindspeed_mod, "reset_fp8_reuse_quantized_weight") as mock_reset:
            inst = mindspeed_mod.MindspeedEngineWithLMHead.__new__(mindspeed_mod.MindspeedEngineWithLMHead)
            inst.to("cpu", model=True, optimizer=False, grad=False, discard_only=True)
            mock_reset.assert_called_once_with(inst, "cpu", True, False, False)
            assert captured == {
                "device": "cpu",
                "model": True,
                "optimizer": False,
                "grad": False,
                "kwargs": {"discard_only": True},
            }
    finally:
        EngineRegistry._engines.clear()
        EngineRegistry._engines.update(saved_registry)
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


# ---------------------------------------------------------------------------
# 6. ActorRolloutRefWorker.update_weights overlap, discard_only, and cancellation
# ---------------------------------------------------------------------------


def _make_actor_rollout_worker(*, peft_merge: bool = False, can_discard: bool = True, free_cache_engine: bool = True):
    from verl.workers.engine_workers import ActorRolloutRefWorker

    worker = ActorRolloutRefWorker.__new__(ActorRolloutRefWorker)
    worker._rank = 0
    worker.peft_merge = peft_merge
    worker.layered_summon = False
    worker.lora_resync_base = False
    worker.base_sync_done = True
    worker.config = SimpleNamespace(
        rollout=SimpleNamespace(
            name="vllm",
            free_cache_engine=free_cache_engine,
            checkpoint_engine=SimpleNamespace(backend="naive"),
            get=lambda k, default=None: "vllm" if k == "name" else default,
        )
    )
    engine = MagicMock()
    engine.is_param_offload_enabled = True
    engine.is_param_offloaded = MagicMock(return_value=True)
    engine.can_discard_param_offload = MagicMock(return_value=can_discard)
    engine.get_per_tensor_param = MagicMock(return_value=([], None))
    worker.actor = SimpleNamespace(engine=engine)
    worker.rollout = SimpleNamespace(
        resume=AsyncMock(),
        update_weights=AsyncMock(),
    )
    return worker


def test_update_weights_uses_discard_only_and_overlaps_resume(monkeypatch):
    from verl.workers import engine_workers

    fake_dev = _FakeTorchDevice()
    monkeypatch.setattr(engine_workers, "get_torch_device", lambda: fake_dev)
    monkeypatch.setattr(engine_workers, "set_expandable_segments", lambda enable: None)
    monkeypatch.setattr(engine_workers, "log_gpu_memory_usage", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine_workers.torch.distributed, "barrier", lambda: None)

    events: list[str] = []
    worker = _make_actor_rollout_worker(peft_merge=False, can_discard=True, free_cache_engine=True)

    async def _resume(tags):
        events.append(f"resume_start:{tags[0]}")
        await asyncio.sleep(0)
        events.append(f"resume_end:{tags[0]}")

    def _get_params(**kwargs):
        events.append("get_per_tensor_param")
        return [], None

    worker.rollout.resume = AsyncMock(side_effect=_resume)
    worker.actor.engine.get_per_tensor_param = MagicMock(side_effect=_get_params)

    # Bypass decorator wrapper stack by calling the underlying unwrapped coroutine.
    fn = engine_workers.ActorRolloutRefWorker.update_weights
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    asyncio.run(fn(worker, global_steps=1, mode="naive"))

    # resume(weights) starts before get_per_tensor_param runs, and completes before update_weights.
    assert events.index("resume_start:weights") < events.index("get_per_tensor_param")
    assert events.index("get_per_tensor_param") < events.index("resume_end:weights")
    worker.actor.engine.to.assert_called_once_with("cpu", model=True, optimizer=False, grad=False, discard_only=True)


def test_update_weights_disables_discard_only_when_peft_merge(monkeypatch):
    from verl.workers import engine_workers

    fake_dev = _FakeTorchDevice()
    monkeypatch.setattr(engine_workers, "get_torch_device", lambda: fake_dev)
    monkeypatch.setattr(engine_workers, "set_expandable_segments", lambda enable: None)
    monkeypatch.setattr(engine_workers, "log_gpu_memory_usage", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine_workers.torch.distributed, "barrier", lambda: None)

    worker = _make_actor_rollout_worker(peft_merge=True, can_discard=True, free_cache_engine=False)
    fn = engine_workers.ActorRolloutRefWorker.update_weights
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    asyncio.run(fn(worker, global_steps=1, mode="naive"))

    worker.actor.engine.to.assert_called_once_with("cpu", model=True, optimizer=False, grad=False)


def test_update_weights_cancels_resume_task_on_get_per_tensor_param_error(monkeypatch):
    from verl.workers import engine_workers

    fake_dev = _FakeTorchDevice()
    monkeypatch.setattr(engine_workers, "get_torch_device", lambda: fake_dev)
    monkeypatch.setattr(engine_workers, "set_expandable_segments", lambda enable: None)
    monkeypatch.setattr(engine_workers, "log_gpu_memory_usage", lambda *args, **kwargs: None)

    worker = _make_actor_rollout_worker(peft_merge=False, can_discard=True, free_cache_engine=True)
    cancelled = False

    async def _slow_resume(tags):
        nonlocal cancelled
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled = True
            raise

    worker.rollout.resume = AsyncMock(side_effect=_slow_resume)
    worker.actor.engine.get_per_tensor_param = MagicMock(side_effect=RuntimeError("param export failed"))

    fn = engine_workers.ActorRolloutRefWorker.update_weights
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    with pytest.raises(RuntimeError, match="param export failed"):
        asyncio.run(fn(worker, global_steps=1, mode="naive"))

    assert cancelled is True


def test_update_weights_cancels_child_and_restores_allocator_on_first_yield_cancel(monkeypatch):
    """Canceling the parent task on the initial yield inside resume must leave 0 pending tasks
    and restore expandable_segments to True."""
    from verl.workers import engine_workers

    fake_dev = _FakeTorchDevice()
    allocator_states: list[bool] = []
    monkeypatch.setattr(engine_workers, "get_torch_device", lambda: fake_dev)
    monkeypatch.setattr(engine_workers, "set_expandable_segments", allocator_states.append)
    monkeypatch.setattr(engine_workers, "log_gpu_memory_usage", lambda *args, **kwargs: None)

    worker = _make_actor_rollout_worker(peft_merge=False, can_discard=True, free_cache_engine=True)
    fn = engine_workers.ActorRolloutRefWorker.update_weights
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__

    async def _run():
        child_cancelled = False

        async def _resume_and_cancel_parent(tags):
            nonlocal child_cancelled
            parent.cancel()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                child_cancelled = True
                raise

        worker.rollout.resume = AsyncMock(side_effect=_resume_and_cancel_parent)
        parent = asyncio.create_task(fn(worker, global_steps=1, mode="naive"))
        with pytest.raises(asyncio.CancelledError):
            await parent
        pending = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
        assert pending == []
        assert child_cancelled is True
        assert allocator_states == [False, True]

    asyncio.run(_run())


def test_is_megatron_model_offloaded():
    with _import_megatron_utils() as mu:
        ddp_cls = mu.DDP

        class _FakeDDPChunk(ddp_cls):
            def __init__(self, buf, frozen_params=()):
                self.buffers = [buf]
                self.expert_parallel_buffers = []
                self.module = SimpleNamespace(parameters=lambda: list(frozen_params))

        assert mu.is_megatron_model_offloaded([]) is False

        param_data = _SpyTensor(torch.tensor([1.0, 2.0]), storage_size=2)
        buf = SimpleNamespace(param_data=param_data, grad_data=_SpyTensor(torch.zeros(2), storage_size=0))
        chunk = _FakeDDPChunk(buf)
        assert mu.is_megatron_model_offloaded([chunk]) is False

        param_data.storage().resize_(0)
        assert mu.is_megatron_model_offloaded([chunk]) is True

        frozen_gpu = SimpleNamespace(requires_grad=False, device=SimpleNamespace(type="npu"))
        assert mu.is_megatron_model_offloaded([_FakeDDPChunk(buf, frozen_params=[frozen_gpu])]) is False

        frozen_cpu = SimpleNamespace(requires_grad=False, device=SimpleNamespace(type="cpu"))
        assert mu.is_megatron_model_offloaded([_FakeDDPChunk(buf, frozen_params=[frozen_cpu])]) is True


def test_update_weights_resume_failure_restores_offloaded_residency(monkeypatch):
    """If rollout.resume fails after get_per_tensor_param reloaded weights, rollback offload must
    restore pre-entry offloaded residency, leave 0 pending tasks, restore allocator, and preserve error."""
    from verl.workers import engine_workers

    fake_dev = _FakeTorchDevice()
    allocator_states: list[bool] = []
    monkeypatch.setattr(engine_workers, "get_torch_device", lambda: fake_dev)
    monkeypatch.setattr(engine_workers, "set_expandable_segments", allocator_states.append)
    monkeypatch.setattr(engine_workers, "log_gpu_memory_usage", lambda *args, **kwargs: None)

    worker = _make_actor_rollout_worker(peft_merge=False, can_discard=True, free_cache_engine=True)
    resident = False

    def _export(**kwargs):
        nonlocal resident
        resident = True
        return [], None

    def _offload(*args, **kwargs):
        nonlocal resident
        resident = False

    async def _failing_resume(tags):
        raise RuntimeError("wake_up failed")

    worker.actor.engine.is_param_offloaded = MagicMock(side_effect=lambda: not resident)
    worker.actor.engine.get_per_tensor_param = MagicMock(side_effect=_export)
    worker.actor.engine.to = MagicMock(side_effect=_offload)
    worker.rollout.resume = AsyncMock(side_effect=_failing_resume)

    fn = engine_workers.ActorRolloutRefWorker.update_weights
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__

    async def _run():
        with pytest.raises(RuntimeError, match="wake_up failed"):
            await fn(worker, global_steps=1, mode="naive")
        pending = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
        assert pending == []

    asyncio.run(_run())
    assert resident is False
    assert allocator_states == [False, True]
    worker.actor.engine.to.assert_called_once()


def test_update_weights_resume_failure_preserves_pre_entry_resident_params(monkeypatch):
    """If params were already resident before update_weights (is_param_offloaded() == False),
    a resume failure must NOT offload or discard them."""
    from verl.workers import engine_workers

    fake_dev = _FakeTorchDevice()
    allocator_states: list[bool] = []
    monkeypatch.setattr(engine_workers, "get_torch_device", lambda: fake_dev)
    monkeypatch.setattr(engine_workers, "set_expandable_segments", allocator_states.append)
    monkeypatch.setattr(engine_workers, "log_gpu_memory_usage", lambda *args, **kwargs: None)

    worker = _make_actor_rollout_worker(peft_merge=False, can_discard=True, free_cache_engine=True)
    resident = True

    def _export(**kwargs):
        return [], None

    def _offload(*args, **kwargs):
        nonlocal resident
        resident = False

    async def _failing_resume(tags):
        raise RuntimeError("wake_up failed")

    worker.actor.engine.is_param_offloaded = MagicMock(return_value=False)
    worker.actor.engine.get_per_tensor_param = MagicMock(side_effect=_export)
    worker.actor.engine.to = MagicMock(side_effect=_offload)
    worker.rollout.resume = AsyncMock(side_effect=_failing_resume)

    fn = engine_workers.ActorRolloutRefWorker.update_weights
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__

    with pytest.raises(RuntimeError, match="wake_up failed"):
        asyncio.run(fn(worker, global_steps=1, mode="naive"))

    assert resident is True
    assert allocator_states == [False, True]
    worker.actor.engine.to.assert_not_called()


def test_update_weights_residency_probe_failure_restores_allocator(monkeypatch):
    """An exception inside is_param_offloaded() must still restore expandable_segments to True."""
    from verl.workers import engine_workers

    fake_dev = _FakeTorchDevice()
    allocator_states: list[bool] = []
    monkeypatch.setattr(engine_workers, "get_torch_device", lambda: fake_dev)
    monkeypatch.setattr(engine_workers, "set_expandable_segments", allocator_states.append)
    monkeypatch.setattr(engine_workers, "log_gpu_memory_usage", lambda *args, **kwargs: None)

    worker = _make_actor_rollout_worker(peft_merge=False, can_discard=True, free_cache_engine=True)
    worker.actor.engine.is_param_offloaded = MagicMock(side_effect=RuntimeError("residency inspection failed"))

    fn = engine_workers.ActorRolloutRefWorker.update_weights
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__

    with pytest.raises(RuntimeError, match="residency inspection failed"):
        asyncio.run(fn(worker, global_steps=1, mode="naive"))

    assert allocator_states == [False, True]


def test_update_weights_strict_engine_without_residency_probe_runs_sequential_resume(monkeypatch):
    """Engines without is_param_offloaded() run resume sequentially before export so a wake failure
    triggers neither export nor to('cpu'), preserving pre-entry residency."""
    from verl.workers import engine_workers

    fake_dev = _FakeTorchDevice()
    ops: list = []
    monkeypatch.setattr(engine_workers, "get_torch_device", lambda: fake_dev)
    monkeypatch.setattr(engine_workers, "set_expandable_segments", ops.append)
    monkeypatch.setattr(engine_workers, "log_gpu_memory_usage", lambda *args, **kwargs: None)

    worker = _make_actor_rollout_worker(peft_merge=False, can_discard=False, free_cache_engine=True)
    strict_engine = SimpleNamespace(
        is_param_offload_enabled=True,
        get_per_tensor_param=MagicMock(side_effect=lambda **kw: (ops.append("export") or [], None)),
        to=MagicMock(side_effect=lambda *a, **kw: ops.append("to_cpu")),
    )
    worker.actor = SimpleNamespace(engine=strict_engine)

    async def _bad_resume(tags):
        raise RuntimeError("wake failed")

    worker.rollout.resume = AsyncMock(side_effect=_bad_resume)

    fn = engine_workers.ActorRolloutRefWorker.update_weights
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__

    with pytest.raises(RuntimeError, match="wake failed"):
        asyncio.run(fn(worker, global_steps=1, mode="naive"))

    assert ops == [False, True]
    strict_engine.get_per_tensor_param.assert_not_called()
    strict_engine.to.assert_not_called()
