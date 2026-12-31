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
"""CPU unit tests for Ascend train/offload memory and async copy optimizations."""

from __future__ import annotations

import asyncio
import importlib
import sys
import types
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import torch


@contextmanager
def _import_megatron_utils():
    """Import megatron_utils on CPU hosts even when megatron-core is not installed."""
    if hasattr(torch, "npu"):
        # Import MindSpeed before Megatron, as in the Ascend worker entry point.
        import verl.workers.engine  # noqa: F401

    try:
        import megatron.core  # noqa: F401
    except ImportError:
        pass
    else:
        import verl.utils.megatron_utils as mu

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

    mod_name = "verl.utils.megatron_utils"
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
    def __init__(self, tensor: torch.Tensor, storage_size: int | None = None, device_type: str = "npu"):
        self._tensor = tensor
        self.data = tensor
        self.shape = tensor.shape
        self.dtype = tensor.dtype
        self.device = SimpleNamespace(type=device_type)
        self._storage = _FakeStorage(tensor.numel() if storage_size is None else storage_size)
        self.copy_calls: list[bool] = []
        self.recorded_streams: list[object] = []

    def size(self):
        return self._tensor.size()

    def storage(self):
        return self._storage

    def copy_(self, src, non_blocking: bool = False):
        self.copy_calls.append(non_blocking)
        src_t = src._tensor if isinstance(src, _SpyTensor) else src
        self._tensor.copy_(src_t, non_blocking=False)
        return self

    def record_stream(self, stream):
        self.recorded_streams.append(stream)


class _FakeEvent:
    def __init__(self, log: list[str], name: str):
        self._log = log
        self.name = name

    def record(self, stream):
        self._log.append(f"event_record:{self.name}@{stream.name}")

    def synchronize(self):
        self._log.append(f"event_sync:{self.name}")


class _FakeStream:
    def __init__(self, log: list[str], name: str):
        self._log = log
        self.name = name

    def wait_event(self, event: _FakeEvent):
        self._log.append(f"stream_wait:{self.name}<-{event.name}")

    def synchronize(self):
        self._log.append(f"stream_sync:{self.name}")


class _FakeStreamDevice:
    def __init__(self):
        self.log: list[str] = []
        self.cur_stream = _FakeStream(self.log, "default")
        self.active_stream = self.cur_stream
        self._event_idx = 0
        self._stream_idx = 0
        self.empty_cache_calls = 0
        self.synchronize_calls = 0

    def current_stream(self):
        return self.active_stream

    def Stream(self):
        self._stream_idx += 1
        return _FakeStream(self.log, f"copy{self._stream_idx}")

    def Event(self):
        self._event_idx += 1
        return _FakeEvent(self.log, f"ev{self._event_idx}")

    @contextmanager
    def stream(self, s):
        prev = self.active_stream
        self.active_stream = s
        self.log.append(f"enter_stream:{s.name}")
        try:
            yield
        finally:
            self.log.append(f"exit_stream:{s.name}")
            self.active_stream = prev

    def empty_cache(self):
        self.empty_cache_calls += 1

    def synchronize(self):
        self.synchronize_calls += 1


# ---------------------------------------------------------------------------
# 1. set_expandable_segments() whitespace-insensitive parsing & backend precedence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("device_name", "env_key", "env_val"),
    [
        ("npu", "PYTORCH_NPU_ALLOC_CONF", "expandable_segments:False"),
        ("npu", "PYTORCH_NPU_ALLOC_CONF", "max_split_size_mb:512, expandable_segments: False"),
        ("npu", "PYTORCH_NPU_ALLOC_CONF", " expandable_segments : false "),
        ("npu", "PYTORCH_ALLOC_CONF", "expandable_segments: False"),
        ("cuda", "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments: False"),
        ("cuda", "PYTORCH_ALLOC_CONF", "expandable_segments:False,garbage_collection_threshold:0.8"),
        (None, "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments: False"),
    ],
)
def test_set_expandable_segments_respects_explicit_false_and_whitespace(monkeypatch, device_name, env_key, env_val):
    from verl.utils import device as device_mod

    fake_platform = MagicMock()
    if device_name is not None:
        fake_platform.device_name = device_name
    else:
        fake_platform = SimpleNamespace(set_allocator_settings=MagicMock())
    monkeypatch.setattr(device_mod, "get_platform", lambda: fake_platform)
    for key in (
        "PYTORCH_NPU_ALLOC_CONF",
        "PYTORCH_CUDA_ALLOC_CONF",
        "PYTORCH_HIP_ALLOC_CONF",
        "PYTORCH_ALLOC_CONF",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(env_key, env_val)

    # True must be ignored when active backend explicitly configured expandable_segments:False.
    device_mod.set_expandable_segments(True)
    fake_platform.set_allocator_settings.assert_not_called()

    # False is still forwarded explicitly.
    device_mod.set_expandable_segments(False)
    fake_platform.set_allocator_settings.assert_called_once_with("expandable_segments:False")


def test_set_expandable_segments_respects_backend_precedence_and_conflicts(monkeypatch):
    from verl.utils import device as device_mod

    for key in (
        "PYTORCH_NPU_ALLOC_CONF",
        "PYTORCH_CUDA_ALLOC_CONF",
        "PYTORCH_HIP_ALLOC_CONF",
        "PYTORCH_ALLOC_CONF",
    ):
        monkeypatch.delenv(key, raising=False)

    # Unrelated backend False must NOT veto active backend True.
    cuda_platform = SimpleNamespace(device_name="cuda", set_allocator_settings=MagicMock())
    monkeypatch.setattr(device_mod, "get_platform", lambda: cuda_platform)
    monkeypatch.setenv("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:False")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments: True")
    device_mod.set_expandable_segments(True)
    cuda_platform.set_allocator_settings.assert_called_once_with("expandable_segments:True")

    # Active backend-specific env var beats generic PYTORCH_ALLOC_CONF.
    npu_platform = SimpleNamespace(device_name="npu", set_allocator_settings=MagicMock())
    monkeypatch.setattr(device_mod, "get_platform", lambda: npu_platform)
    monkeypatch.setenv("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:False")
    device_mod.set_expandable_segments(True)
    npu_platform.set_allocator_settings.assert_called_once_with("expandable_segments:True")

    # Last entry wins within a single config string.
    npu_platform2 = SimpleNamespace(device_name="npu", set_allocator_settings=MagicMock())
    monkeypatch.setattr(device_mod, "get_platform", lambda: npu_platform2)
    monkeypatch.setenv("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:False, expandable_segments: True")
    device_mod.set_expandable_segments(True)
    npu_platform2.set_allocator_settings.assert_called_once_with("expandable_segments:True")


def test_set_expandable_segments_hip_alias_and_empty_presence_precedence(monkeypatch):
    """Match PyTorch C++ AcceleratorAllocatorConfig alias and presence precedence."""
    from verl.utils import device as device_mod

    all_keys = (
        "PYTORCH_NPU_ALLOC_CONF",
        "PYTORCH_CUDA_ALLOC_CONF",
        "PYTORCH_HIP_ALLOC_CONF",
        "PYTORCH_ALLOC_CONF",
    )

    def _clear():
        for k in all_keys:
            monkeypatch.delenv(k, raising=False)

    # Under device_name=="cuda" (shared by CUDA & ROCm), PYTORCH_HIP_ALLOC_CONF beats PYTORCH_ALLOC_CONF.
    _clear()
    rocm_platform = SimpleNamespace(device_name="cuda", set_allocator_settings=MagicMock())
    monkeypatch.setattr(device_mod, "get_platform", lambda: rocm_platform)
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments: True")
    monkeypatch.setenv("PYTORCH_HIP_ALLOC_CONF", "expandable_segments: False")
    device_mod.set_expandable_segments(True)
    rocm_platform.set_allocator_settings.assert_not_called()

    # PYTORCH_CUDA_ALLOC_CONF beats PYTORCH_HIP_ALLOC_CONF.
    _clear()
    cuda_platform = SimpleNamespace(device_name="cuda", set_allocator_settings=MagicMock())
    monkeypatch.setattr(device_mod, "get_platform", lambda: cuda_platform)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments: True")
    monkeypatch.setenv("PYTORCH_HIP_ALLOC_CONF", "expandable_segments: False")
    device_mod.set_expandable_segments(True)
    cuda_platform.set_allocator_settings.assert_called_once_with("expandable_segments:True")

    # Present-but-empty aliases ("") take precedence over PYTORCH_ALLOC_CONF.
    for dev_name, empty_var in (
        ("cuda", "PYTORCH_CUDA_ALLOC_CONF"),
        ("cuda", "PYTORCH_HIP_ALLOC_CONF"),
        ("npu", "PYTORCH_NPU_ALLOC_CONF"),
    ):
        _clear()
        plat = SimpleNamespace(device_name=dev_name, set_allocator_settings=MagicMock())
        monkeypatch.setattr(device_mod, "get_platform", lambda p=plat: p)
        monkeypatch.setenv(empty_var, "")
        monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments: False")
        device_mod.set_expandable_segments(True)
        plat.set_allocator_settings.assert_called_once_with("expandable_segments:True")


def test_set_expandable_segments_allows_true_when_not_disabled(monkeypatch):
    from verl.utils import device as device_mod

    fake_platform = SimpleNamespace(device_name="npu", set_allocator_settings=MagicMock())
    monkeypatch.setattr(device_mod, "get_platform", lambda: fake_platform)
    for key in (
        "PYTORCH_NPU_ALLOC_CONF",
        "PYTORCH_CUDA_ALLOC_CONF",
        "PYTORCH_HIP_ALLOC_CONF",
        "PYTORCH_ALLOC_CONF",
    ):
        monkeypatch.delenv(key, raising=False)

    device_mod.set_expandable_segments(True)
    fake_platform.set_allocator_settings.assert_called_once_with("expandable_segments:True")


# ---------------------------------------------------------------------------
# 2. BaseEngineCtx residency transitions (Megatron vs non-Megatron engines)
# ---------------------------------------------------------------------------


def test_base_engine_ctx_keep_param_on_device_for_megatron_and_non_megatron(monkeypatch):
    from verl.workers.engine import base as base_mod

    monkeypatch.setattr(base_mod, "get_device_name", lambda: "npu")

    class _MegatronLikeEngine(base_mod.BaseEngine):
        def __init__(self, *, can_discard: bool = False):
            self.mode = None
            self._is_offload_param = True
            self._is_offload_optimizer = True
            self._can_discard = can_discard
            self.to_calls: list[tuple] = []

        @property
        def is_param_offload_enabled(self):
            return self._is_offload_param

        @property
        def is_optimizer_offload_enabled(self):
            return self._is_offload_optimizer

        def supports_keep_param_on_device(self) -> bool:
            return True

        def can_discard_param_offload(self) -> bool:
            return self._can_discard

        def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True, **kwargs):
            self.to_calls.append((device, model, optimizer, grad, kwargs))

    eng = _MegatronLikeEngine(can_discard=True)
    with base_mod.BaseEngineCtx(eng, "eval", keep_param_on_device=True):
        pass
    assert eng.to_calls == [("npu", True, False, False, {})]

    eng = _MegatronLikeEngine(can_discard=True)
    with base_mod.BaseEngineCtx(eng, "eval", keep_param_on_device=False):
        pass
    assert eng.to_calls == [
        ("npu", True, False, False, {}),
        ("cpu", True, False, False, {"discard_only": True}),
    ]

    eng = _MegatronLikeEngine(can_discard=False)
    with base_mod.BaseEngineCtx(eng, "train", keep_param_on_device=True):
        pass
    assert eng.to_calls == [
        ("npu", True, True, True, {}),
        ("cpu", True, True, True, {"offload_param": False}),
    ]

    class _StrictFSDPEngine(base_mod.BaseEngine):
        def __init__(self):
            self.mode = None
            self.to_calls: list[tuple] = []

        @property
        def is_param_offload_enabled(self):
            return True

        @property
        def is_optimizer_offload_enabled(self):
            return True

        def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
            self.to_calls.append((device, model, optimizer, grad))

    fsdp_eng = _StrictFSDPEngine()
    with base_mod.BaseEngineCtx(fsdp_eng, "eval", keep_param_on_device=True):
        pass
    with base_mod.BaseEngineCtx(fsdp_eng, "train", keep_param_on_device=True):
        pass
    assert fsdp_eng.to_calls == [
        ("npu", True, False, False),
        ("cpu", True, False, False),
        ("npu", True, True, True),
        ("cpu", True, True, True),
    ]


@pytest.mark.parametrize("can_discard", [False, True])
def test_base_engine_ctx_exception_exit_forces_offload_and_resets_mode(monkeypatch, can_discard):
    """BaseEngineCtx must retain params only on normal exit; exception exit must offload and reset mode."""
    from verl.workers.engine import base as base_mod

    monkeypatch.setattr(base_mod, "get_device_name", lambda: "npu")

    class _MegatronLikeEngine(base_mod.BaseEngine):
        def __init__(self, *, fail_on_cpu_to: bool = False):
            self.mode = None
            self._fail_on_cpu_to = fail_on_cpu_to
            self.to_calls: list[tuple] = []

        @property
        def is_param_offload_enabled(self):
            return True

        @property
        def is_optimizer_offload_enabled(self):
            return True

        def supports_keep_param_on_device(self) -> bool:
            return True

        def can_discard_param_offload(self) -> bool:
            return can_discard

        def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True, **kwargs):
            self.to_calls.append((device, model, optimizer, grad, kwargs))
            if self._fail_on_cpu_to and device == "cpu":
                raise RuntimeError("cpu offload failed")

    # mode="eval": normal exit retains params on device and resets mode.
    eng_eval_ok = _MegatronLikeEngine()
    with base_mod.BaseEngineCtx(eng_eval_ok, "eval", keep_param_on_device=True):
        assert eng_eval_ok.mode == "eval"
    assert eng_eval_ok.mode is None
    assert eng_eval_ok.to_calls == [("npu", True, False, False, {})]

    # mode="eval": exception exit forces offload back to CPU and resets mode.
    eng_eval_err = _MegatronLikeEngine()
    with pytest.raises(RuntimeError, match="eval failed"):
        with base_mod.BaseEngineCtx(eng_eval_err, "eval", keep_param_on_device=True):
            assert eng_eval_err.mode == "eval"
            raise RuntimeError("eval failed")
    assert eng_eval_err.mode is None
    expected_eval_kwargs = {"discard_only": True} if can_discard else {}
    assert eng_eval_err.to_calls == [
        ("npu", True, False, False, {}),
        ("cpu", True, False, False, expected_eval_kwargs),
    ]

    # mode="train": normal exit retains params via offload_param=False and resets mode.
    eng_train_ok = _MegatronLikeEngine()
    with base_mod.BaseEngineCtx(eng_train_ok, "train", keep_param_on_device=True):
        assert eng_train_ok.mode == "train"
    assert eng_train_ok.mode is None
    assert eng_train_ok.to_calls == [
        ("npu", True, True, True, {}),
        ("cpu", True, True, True, {"offload_param": False}),
    ]

    # mode="train": exception exit forces full param+grad+optimizer offload (no offload_param=False) and resets mode.
    eng_train_err = _MegatronLikeEngine()
    with pytest.raises(RuntimeError, match="train failed"):
        with base_mod.BaseEngineCtx(eng_train_err, "train", keep_param_on_device=True):
            assert eng_train_err.mode == "train"
            raise RuntimeError("train failed")
    assert eng_train_err.mode is None
    assert eng_train_err.to_calls == [
        ("npu", True, True, True, {}),
        ("cpu", True, True, True, {}),
    ]

    # Even if engine.to("cpu", ...) raises during __exit__, engine.mode is still reset to None.
    eng_to_fail = _MegatronLikeEngine(fail_on_cpu_to=True)
    with pytest.raises(RuntimeError, match="cpu offload failed"):
        with base_mod.BaseEngineCtx(eng_to_fail, "train", keep_param_on_device=True):
            raise RuntimeError("train failed")
    assert eng_to_fail.mode is None


def test_load_megatron_model_to_gpu_copy_failure_resizes_storage_and_preserves_cpu_data(monkeypatch):
    """H2D copy_ failure after resize_ in #12's load_megatron_model_to_gpu must resize storage back to 0
    so subsequent rollback offload leaves cpu_data bit-for-bit intact."""
    with _import_megatron_utils() as mu:
        fake_dev = _FakeStreamDevice()
        monkeypatch.setattr(mu, "get_torch_device", lambda: fake_dev)

        ddp_cls = mu.DDP

        class _FakeDDPChunk(ddp_cls):
            def __init__(self, buffers):
                self.buffers = buffers
                self.expert_parallel_buffers = []
                self.module = SimpleNamespace(parameters=lambda: [])

            def modules(self):
                return []

        class _FailingH2DTensor(_SpyTensor):
            def copy_(self, src, non_blocking: bool = False):
                self.copy_calls.append(non_blocking)
                # Simulate uninitialized device memory inside resized storage.
                self._tensor.fill_(-999.0)
                raise RuntimeError("H2D async copy failed")

        expected_buf0 = torch.tensor([1.0, 2.0, 3.0, 4.0])
        expected_buf1 = torch.tensor([5.0, 6.0, 7.0, 8.0])

        param0 = _SpyTensor(torch.full((4,), -111.0), storage_size=0)
        param0.cpu_data = _SpyTensor(expected_buf0.clone(), device_type="cpu")
        buf0 = SimpleNamespace(
            param_data=param0, param_data_size=4, grad_data=_SpyTensor(torch.zeros(4), storage_size=0)
        )

        param1 = _FailingH2DTensor(torch.full((4,), -222.0), storage_size=0)
        param1.cpu_data = _SpyTensor(expected_buf1.clone(), device_type="cpu")
        buf1 = SimpleNamespace(
            param_data=param1, param_data_size=4, grad_data=_SpyTensor(torch.zeros(4), storage_size=0)
        )

        chunk = _FakeDDPChunk([buf0, buf1])

        with pytest.raises(RuntimeError, match="H2D async copy failed"):
            mu.load_megatron_model_to_gpu([chunk], load_grad=False, load_frozen_params=False)

        assert param0.copy_calls == [True]
        assert param0.storage().size() == 4
        assert param1.copy_calls == [True]
        assert param1.storage().size() == 0
        assert param1.storage().resize_calls == [4, 0]

        # Non-discard rollback offload must skip the resized-back-to-0 buffer and keep cpu_data intact.
        mu.offload_megatron_model_to_cpu([chunk], discard_only=False)
        assert param0.storage().size() == 0
        assert param1.storage().size() == 0
        assert param1.cpu_data.copy_calls == []
        assert torch.equal(param0.cpu_data._tensor, expected_buf0)
        assert torch.equal(param1.cpu_data._tensor, expected_buf1)


@pytest.mark.parametrize("primary_exc_cls", [KeyboardInterrupt, RuntimeError])
def test_load_megatron_model_to_gpu_compound_copy_and_resize_failure_preserves_cpu_data(monkeypatch, primary_exc_cls):
    """Compound failure (H2D copy_ raises AND immediate resize_(0) raises without clearing storage)
    must preserve the primary exception, block D2H overwrite during rollback and sync backup,
    reset storage to 0 when rollback succeeds, and clear _h2d_copy_failed."""
    with _import_megatron_utils() as mu:
        fake_dev = _FakeStreamDevice()
        monkeypatch.setattr(mu, "get_torch_device", lambda: fake_dev)

        ddp_cls = mu.DDP

        class _FakeDDPChunk(ddp_cls):
            def __init__(self, buffers):
                self.buffers = buffers
                self.expert_parallel_buffers = []
                self.module = SimpleNamespace(parameters=lambda: [])

            def modules(self):
                return []

        class _FailFirstZeroResizeStorage(_FakeStorage):
            def __init__(self, size: int):
                super().__init__(size)
                self.zero_resize_attempts = 0

            def resize_(self, new_size: int) -> None:
                if new_size == 0:
                    self.zero_resize_attempts += 1
                    if self.zero_resize_attempts == 1:
                        raise RuntimeError("secondary reset failure")
                super().resize_(new_size)

        class _FailingH2DTensor(_SpyTensor):
            def __init__(self, tensor: torch.Tensor, storage_size: int = 0):
                super().__init__(tensor, storage_size=storage_size)
                self._storage = _FailFirstZeroResizeStorage(storage_size)

            def copy_(self, src, non_blocking: bool = False):
                self.copy_calls.append(non_blocking)
                self._tensor.fill_(-999.0)
                raise primary_exc_cls("primary H2D copy failure")

        expected_buf0 = torch.tensor([1.0, 2.0, 3.0, 4.0])
        expected_buf1 = torch.tensor([5.0, 6.0, 7.0, 8.0])

        param0 = _SpyTensor(torch.full((4,), -111.0), storage_size=0)
        param0.cpu_data = _SpyTensor(expected_buf0.clone(), device_type="cpu")
        buf0 = SimpleNamespace(
            param_data=param0, param_data_size=4, grad_data=_SpyTensor(torch.zeros(4), storage_size=0)
        )

        param1 = _FailingH2DTensor(torch.full((4,), -222.0), storage_size=0)
        param1.cpu_data = _SpyTensor(expected_buf1.clone(), device_type="cpu")
        buf1 = SimpleNamespace(
            param_data=param1, param_data_size=4, grad_data=_SpyTensor(torch.zeros(4), storage_size=0)
        )

        chunk = _FakeDDPChunk([buf0, buf1])

        with pytest.raises(primary_exc_cls, match="primary H2D copy failure"):
            mu.load_megatron_model_to_gpu([chunk], load_grad=False, load_frozen_params=False)

        assert param0.storage().size() == 4
        assert param1.storage().size() == 4
        assert param1.storage().zero_resize_attempts == 1
        assert param1._h2d_copy_failed is True
        assert mu.is_megatron_model_offloaded([chunk]) is False
        assert mu.is_megatron_model_cpu_backup_ready([chunk], require_offloaded=True) is False

        # sync_megatron_model_cpu_backup must fail closed rather than copying uninitialized -999 over cpu_data.
        with pytest.raises(RuntimeError, match="previous H2D copy failed"):
            mu.sync_megatron_model_cpu_backup([chunk], non_blocking=False)
        assert torch.equal(param1.cpu_data._tensor, expected_buf1)

        # Non-discard rollback skips D2H overwrite on buffer 1, succeeds resize_(0), and clears _h2d_copy_failed.
        mu.offload_megatron_model_to_cpu([chunk], discard_only=False)
        assert param1.storage().zero_resize_attempts == 2
        assert param0.storage().size() == 0
        assert param1.storage().size() == 0
        assert getattr(param1, "_h2d_copy_failed", False) is False
        assert param1.cpu_data.copy_calls == []
        assert torch.equal(param0.cpu_data._tensor, expected_buf0)
        assert torch.equal(param1.cpu_data._tensor, expected_buf1)
        assert mu.is_megatron_model_offloaded([chunk]) is True
        assert mu.is_megatron_model_cpu_backup_ready([chunk], require_offloaded=True) is True


def test_load_megatron_model_to_gpu_retries_after_reset_failure_and_fail_closed_without_backup(monkeypatch):
    """Retrying load_megatron_model_to_gpu when _h2d_copy_failed=True reloads valid weights from cpu_data,
    and offloading a failed buffer with no cpu_data fails closed."""
    with _import_megatron_utils() as mu:
        fake_dev = _FakeStreamDevice()
        monkeypatch.setattr(mu, "get_torch_device", lambda: fake_dev)

        ddp_cls = mu.DDP

        class _FakeDDPChunk(ddp_cls):
            def __init__(self, buffers):
                self.buffers = buffers
                self.expert_parallel_buffers = []
                self.module = SimpleNamespace(parameters=lambda: [])

            def modules(self):
                return []

        class _AlwaysFailZeroResizeStorage(_FakeStorage):
            def resize_(self, new_size: int) -> None:
                if new_size == 0:
                    raise RuntimeError("secondary reset failure")
                super().resize_(new_size)

        class _FlakyH2DTensor(_SpyTensor):
            def __init__(self, tensor: torch.Tensor, storage_size: int = 0):
                super().__init__(tensor, storage_size=storage_size)
                self._storage = _AlwaysFailZeroResizeStorage(storage_size)
                self.fail_next = True

            def copy_(self, src, non_blocking: bool = False):
                if self.fail_next:
                    self.copy_calls.append(non_blocking)
                    self._tensor.fill_(-999.0)
                    self.fail_next = False
                    raise KeyboardInterrupt("H2D interrupted")
                return super().copy_(src, non_blocking=non_blocking)

        expected = torch.tensor([1.0, 2.0, 3.0, 4.0])
        param = _FlakyH2DTensor(torch.full((4,), -111.0), storage_size=0)
        param.cpu_data = _SpyTensor(expected.clone(), device_type="cpu")
        buf = SimpleNamespace(param_data=param, param_data_size=4, grad_data=_SpyTensor(torch.zeros(4), storage_size=0))
        chunk = _FakeDDPChunk([buf])

        with pytest.raises(KeyboardInterrupt, match="H2D interrupted"):
            mu.load_megatron_model_to_gpu([chunk], load_grad=False, load_frozen_params=False)

        assert param.storage().size() == 4
        assert param._h2d_copy_failed is True

        mu.load_megatron_model_to_gpu([chunk], load_grad=False, load_frozen_params=False)
        assert param._h2d_copy_failed is False
        assert torch.equal(param._tensor, expected)

        orphan = _SpyTensor(torch.full((4,), -999.0), storage_size=4)
        orphan._h2d_copy_failed = True
        orphan_buf = SimpleNamespace(
            param_data=orphan, param_data_size=4, grad_data=_SpyTensor(torch.zeros(4), storage_size=0)
        )
        with pytest.raises(RuntimeError, match="without an existing cpu_data backup"):
            mu.offload_megatron_model_to_cpu([_FakeDDPChunk([orphan_buf])], discard_only=False)


def test_load_megatron_model_to_gpu_pre_mutation_resize_failure_clears_marker(monkeypatch):
    """If resize_(param_data_size) raises before mutating storage, storage stays 0,
    _h2d_copy_failed is cleared to False, copy_ never runs, and cpu_data stays intact."""
    with _import_megatron_utils() as mu:
        fake_dev = _FakeStreamDevice()
        monkeypatch.setattr(mu, "get_torch_device", lambda: fake_dev)

        ddp_cls = mu.DDP

        class _FakeDDPChunk(ddp_cls):
            def __init__(self, buffers):
                self.buffers = buffers
                self.expert_parallel_buffers = []
                self.module = SimpleNamespace(parameters=lambda: [])

        class _PreMutationFailResizeStorage(_FakeStorage):
            def resize_(self, new_size: int) -> None:
                if new_size > 0:
                    raise RuntimeError("OOM before resize mutation")
                super().resize_(new_size)

        expected = torch.tensor([1.0, 2.0, 3.0, 4.0])
        param_data = _SpyTensor(torch.full((4,), -999.0), storage_size=0)
        param_data._storage = _PreMutationFailResizeStorage(0)
        param_data.cpu_data = _SpyTensor(expected.clone(), device_type="cpu")
        buf = SimpleNamespace(
            param_data=param_data, param_data_size=4, grad_data=_SpyTensor(torch.zeros(4), storage_size=0)
        )
        chunk = _FakeDDPChunk([buf])

        with pytest.raises(RuntimeError, match="OOM before resize mutation"):
            mu.load_megatron_model_to_gpu([chunk], load_grad=False, load_frozen_params=False)

        assert param_data.storage().size() == 0
        assert param_data.storage().resize_calls == []
        assert param_data.copy_calls == []
        assert getattr(param_data, "_h2d_copy_failed", False) is False
        assert torch.equal(param_data.cpu_data._tensor, expected)


@pytest.mark.parametrize("cleanup_resize_fails", [False, True])
def test_load_megatron_model_to_gpu_post_allocation_interrupt_protects_cpu_data(monkeypatch, cleanup_resize_fails):
    """A KeyboardInterrupt after resize_(param_data_size) mutates storage and before copy_ runs
    must preserve the primary interrupt, block sync_megatron_model_cpu_backup and non-discard
    offload from overwriting cpu_data, and clear _h2d_copy_failed once resize_(0) succeeds."""
    with _import_megatron_utils() as mu:
        fake_dev = _FakeStreamDevice()
        monkeypatch.setattr(mu, "get_torch_device", lambda: fake_dev)

        ddp_cls = mu.DDP

        class _FakeDDPChunk(ddp_cls):
            def __init__(self, buffers):
                self.buffers = buffers
                self.expert_parallel_buffers = []
                self.module = SimpleNamespace(parameters=lambda: [])

            def modules(self):
                return []

        class _PostAllocInterruptStorage(_FakeStorage):
            def __init__(self, size: int, tensor: torch.Tensor):
                super().__init__(size)
                self._tensor = tensor
                self.zero_resize_attempts = 0

            def resize_(self, new_size: int) -> None:
                if new_size > 0:
                    super().resize_(new_size)
                    self._tensor.fill_(-999.0)
                    raise KeyboardInterrupt("interrupted immediately after resize")
                self.zero_resize_attempts += 1
                if cleanup_resize_fails and self.zero_resize_attempts == 1:
                    raise RuntimeError("secondary reset failure")
                super().resize_(new_size)

        expected = torch.tensor([1.0, 2.0, 3.0, 4.0])
        raw_tensor = torch.full((4,), -111.0)
        param_data = _SpyTensor(raw_tensor, storage_size=0)
        param_data._storage = _PostAllocInterruptStorage(0, raw_tensor)
        param_data.cpu_data = _SpyTensor(expected.clone(), device_type="cpu")
        buf = SimpleNamespace(
            param_data=param_data, param_data_size=4, grad_data=_SpyTensor(torch.zeros(4), storage_size=0)
        )
        chunk = _FakeDDPChunk([buf])

        with pytest.raises(KeyboardInterrupt, match="interrupted immediately after resize"):
            mu.load_megatron_model_to_gpu([chunk], load_grad=False, load_frozen_params=False)

        assert param_data.copy_calls == []
        if cleanup_resize_fails:
            assert param_data.storage().size() == 4
            assert param_data._h2d_copy_failed is True
            with pytest.raises(RuntimeError, match="previous H2D copy failed"):
                mu.sync_megatron_model_cpu_backup([chunk], non_blocking=False)
            assert torch.equal(param_data.cpu_data._tensor, expected)
            mu.offload_megatron_model_to_cpu([chunk], discard_only=False)
            assert param_data.storage().zero_resize_attempts == 2
        assert param_data.storage().size() == 0
        assert getattr(param_data, "_h2d_copy_failed", False) is False
        assert param_data.cpu_data.copy_calls == []
        assert torch.equal(param_data.cpu_data._tensor, expected)


@pytest.mark.parametrize("cleanup_resize_fails", [False, True])
def test_load_megatron_model_to_gpu_settrace_interrupt_after_resize_preserves_cpu_data(
    monkeypatch, cleanup_resize_fails
):
    """Exact sys.settrace line interrupt on the copy_ line immediately after a normal resize_
    must block backup sync and non-discard rollback from overwriting valid cpu_data."""
    import inspect

    with _import_megatron_utils() as mu:
        fake_dev = _FakeStreamDevice()
        monkeypatch.setattr(mu, "get_torch_device", lambda: fake_dev)

        ddp_cls = mu.DDP

        class _FakeDDPChunk(ddp_cls):
            def __init__(self, buffers):
                self.buffers = buffers
                self.expert_parallel_buffers = []
                self.module = SimpleNamespace(parameters=lambda: [])

            def modules(self):
                return []

        class _FailFirstZeroStorage(_FakeStorage):
            def __init__(self, size: int):
                super().__init__(size)
                self.zero_resize_attempts = 0

            def resize_(self, new_size: int) -> None:
                if new_size == 0:
                    self.zero_resize_attempts += 1
                    if cleanup_resize_fails and self.zero_resize_attempts == 1:
                        raise RuntimeError("secondary reset failure")
                super().resize_(new_size)

        expected = torch.tensor([1.0, 2.0, 3.0, 4.0])
        param_data = _SpyTensor(torch.full((4,), -999.0), storage_size=0)
        param_data._storage = _FailFirstZeroStorage(0)
        param_data.cpu_data = _SpyTensor(expected.clone(), device_type="cpu")
        buf = SimpleNamespace(
            param_data=param_data, param_data_size=4, grad_data=_SpyTensor(torch.zeros(4), storage_size=0)
        )
        chunk = _FakeDDPChunk([buf])

        raw_loader = inspect.unwrap(mu.load_megatron_model_to_gpu)
        loader_code = raw_loader.__code__
        lines, start_line = inspect.getsourcelines(raw_loader)
        copy_line = next(start_line + idx for idx, line in enumerate(lines) if "buffer.param_data.copy_(" in line)
        triggered = False

        def _trace(frame, event, arg):
            nonlocal triggered
            if not triggered and frame.f_code is loader_code and event == "line" and frame.f_lineno == copy_line:
                triggered = True
                raise KeyboardInterrupt("trace interrupt immediately after resize")
            return _trace

        old_trace = sys.gettrace()
        sys.settrace(_trace)
        try:
            with pytest.raises(KeyboardInterrupt, match="trace interrupt immediately after resize"):
                mu.load_megatron_model_to_gpu([chunk], load_grad=False, load_frozen_params=False)
        finally:
            sys.settrace(old_trace)

        assert triggered is True
        assert param_data.copy_calls == []
        if cleanup_resize_fails:
            assert param_data.storage().size() == 4
            assert param_data._h2d_copy_failed is True
            with pytest.raises(RuntimeError, match="previous H2D copy failed"):
                mu.sync_megatron_model_cpu_backup([chunk], non_blocking=False)
            assert torch.equal(param_data.cpu_data._tensor, expected)
            mu.offload_megatron_model_to_cpu([chunk], discard_only=False)
            assert param_data.storage().zero_resize_attempts == 2
        assert param_data.storage().size() == 0
        assert getattr(param_data, "_h2d_copy_failed", False) is False
        assert param_data.cpu_data.copy_calls == []
        assert torch.equal(param_data.cpu_data._tensor, expected)


# ---------------------------------------------------------------------------
# 3. require_offloaded=False, offload_param=False, and async sync_megatron_model_cpu_backup
# ---------------------------------------------------------------------------


def test_megatron_utils_require_offloaded_and_sync_cpu_backup(monkeypatch):
    with _import_megatron_utils() as mu:
        fake_dev = _FakeStreamDevice()
        monkeypatch.setattr(mu, "get_torch_device", lambda: fake_dev)

        ddp_cls = mu.DDP

        class _FakeDDPChunk(ddp_cls):
            def __init__(self, buf):
                self.buffers = [buf]
                self.expert_parallel_buffers = []
                self.module = SimpleNamespace(parameters=lambda: [])

            def modules(self):
                return []

        param_data = _SpyTensor(torch.tensor([10.0, 20.0, 30.0, 40.0]))
        cpu_backup = _SpyTensor(torch.tensor([1.0, 2.0, 3.0, 4.0]), device_type="cpu")
        param_data.cpu_data = cpu_backup
        grad_data = _SpyTensor(torch.zeros(4), storage_size=4)
        buf = SimpleNamespace(param_data=param_data, param_data_size=4, grad_data=grad_data)
        chunk = _FakeDDPChunk(buf)

        assert mu.is_megatron_model_cpu_backup_ready([chunk], require_offloaded=True) is False
        assert mu.is_megatron_model_cpu_backup_ready([chunk], require_offloaded=False) is True

        mu.offload_megatron_model_to_cpu([chunk], discard_only=True, offload_param=False, empty_cache=False)
        assert param_data.storage().size() == 4
        assert grad_data.storage().size() == 0
        assert fake_dev.empty_cache_calls == 0

        copy_stream = fake_dev.Stream()
        done_ev = mu.sync_megatron_model_cpu_backup([chunk], non_blocking=True, stream=copy_stream)
        assert done_ev is not None
        assert cpu_backup.copy_calls == [True]
        assert torch.equal(cpu_backup._tensor, torch.tensor([10.0, 20.0, 30.0, 40.0]))
        assert fake_dev.log == [
            "event_record:ev1@default",
            "stream_wait:copy1<-ev1",
            "enter_stream:copy1",
            "event_record:ev2@copy1",
            "exit_stream:copy1",
        ]
        done_ev.synchronize()
        assert fake_dev.log[-1] == "event_sync:ev2"


# ---------------------------------------------------------------------------
# 4. Persistent pinned CPU buffer reuse AND stale state cache eviction
# ---------------------------------------------------------------------------


def test_pinned_cpu_buffer_reuse_and_stale_eviction_in_optimizer_offload(monkeypatch):
    with _import_megatron_utils() as mu:
        fake_dev = _FakeStreamDevice()
        monkeypatch.setattr(mu, "get_torch_device", lambda: fake_dev)
        # The CPU test does not initialize a distributed Megatron process group.
        memory = SimpleNamespace(buffer={"scratch": object()})
        monkeypatch.setattr(mu, "get_global_memory_buffer", lambda: memory)
        real_empty = torch.empty
        alloc_calls = []

        def _fake_empty(*args, **kwargs):
            alloc_calls.append(kwargs.get("pin_memory", False))
            return real_empty(*args, **{k: v for k, v in kwargs.items() if k != "pin_memory"})

        monkeypatch.setattr(mu.torch, "empty", _fake_empty)

        class _FakeDeviceTensor:
            """Mimics an accelerator tensor whose device.type != 'cpu'."""

            def __init__(self, vals):
                self._t = torch.tensor(vals, dtype=torch.float32)
                self.shape = self._t.shape
                self.dtype = self._t.dtype
                self.device = SimpleNamespace(type="npu")

        orig_copy = torch.Tensor.copy_

        def _patched_copy(self, src, non_blocking=False):
            if isinstance(src, _FakeDeviceTensor):
                return orig_copy(self, src._t, non_blocking=False)
            return orig_copy(self, src, non_blocking=non_blocking)

        monkeypatch.setattr(torch.Tensor, "copy_", _patched_copy)

        fp32_param = SimpleNamespace(data=_FakeDeviceTensor([1.0, 2.0]))
        state_key_keep = object()
        state_key_drop = object()
        inner_opt = SimpleNamespace(
            state={
                state_key_keep: {
                    "exp_avg": _FakeDeviceTensor([3.0, 4.0]),
                    "exp_avg_sq": _FakeDeviceTensor([5.0, 6.0]),
                },
                state_key_drop: {
                    "exp_avg": _FakeDeviceTensor([13.0, 14.0]),
                },
            }
        )
        opt = SimpleNamespace(
            shard_fp32_from_float16_groups=[[fp32_param]],
            optimizer=inner_opt,
        )

        # First offload allocates persistent pinned CPU buffers (no stale keys -> no sync).
        mu.offload_megatron_optimizer(opt)
        assert memory.buffer == {}
        first_fp32_buf = fp32_param.data
        first_exp_avg_buf = inner_opt.state[state_key_keep]["exp_avg"]
        first_exp_avg_sq_buf = inner_opt.state[state_key_keep]["exp_avg_sq"]
        assert alloc_calls == [True, True, True, True]
        assert len(inner_opt._pinned_state_cache) == 3
        assert fake_dev.synchronize_calls == 0

        # Second offload with same live keys reuses exact same buffers without realloc or sync.
        fp32_param.data = _FakeDeviceTensor([7.0, 8.0])
        inner_opt.state[state_key_keep]["exp_avg"] = _FakeDeviceTensor([9.0, 10.0])
        inner_opt.state[state_key_keep]["exp_avg_sq"] = _FakeDeviceTensor([11.0, 12.0])
        inner_opt.state[state_key_drop]["exp_avg"] = _FakeDeviceTensor([15.0, 16.0])
        mu.offload_megatron_optimizer(opt)

        assert len(alloc_calls) == 4
        assert fp32_param.data is first_fp32_buf
        assert inner_opt.state[state_key_keep]["exp_avg"] is first_exp_avg_buf
        assert inner_opt.state[state_key_keep]["exp_avg_sq"] is first_exp_avg_sq_buf
        assert fake_dev.synchronize_calls == 0

        # Deleting a state key causes stale cache entry eviction after device synchronize.
        del inner_opt.state[state_key_drop]
        mu.offload_megatron_optimizer(opt)
        assert fake_dev.synchronize_calls == 1
        assert (id(state_key_drop), "exp_avg") not in inner_opt._pinned_state_cache
        assert (id(state_key_keep), "exp_avg") in inner_opt._pinned_state_cache
        assert (id(state_key_keep), "exp_avg_sq") in inner_opt._pinned_state_cache


# ---------------------------------------------------------------------------
# 5. MegatronEngine dirty-flag invalidation, fault-safe D2H/H2D events, and stream ordering
# ---------------------------------------------------------------------------


def _load_megatron_transformer_impl_or_stub():
    """Import MegatronEngine; parse its methods into an isolated class if megatron-core is absent."""
    try:
        import verl.workers.engine.megatron.transformer_impl as mti

        return mti, None
    except ImportError:
        pass

    import ast
    from pathlib import Path

    src_path = Path(__file__).resolve().parents[2] / "verl" / "workers" / "engine" / "megatron" / "transformer_impl.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MegatronEngine")
    method_names = {
        "is_param_offloaded",
        "_get_copy_stream",
        "has_pending_opt_load",
        "_wait_async_opt_load",
        "_iter_sub_optimizers",
        "_can_async_load_optimizer",
        "_record_optimizer_streams",
        "supports_keep_param_on_device",
        "has_pending_param_cpu_backup",
        "can_discard_param_offload",
        "is_param_cpu_backup_dirty",
        "sync_param_to_cpu_backup",
        "wait_param_cpu_backup_done",
        "to",
        "optimizer_step",
        "load_checkpoint",
        "save_checkpoint",
        "train_mode",
        "eval_mode",
        "optimizer_zero_grad",
    }
    selected = [n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name in method_names]
    mini_cls = ast.ClassDef(
        name="MegatronEngine",
        bases=[ast.Name(id="BaseEngine", ctx=ast.Load())],
        keywords=[],
        body=selected,
        decorator_list=[],
    )
    eval_ctx_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "EngineEvalModeCtx")
    train_ctx_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "EngineTrainModeCtx")
    future_ann = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations", asname=None)], level=0)
    mini_mod = ast.Module(body=[future_ann, mini_cls, eval_ctx_node, train_ctx_node], type_ignores=[])
    ast.fix_missing_locations(mini_mod)
    return mini_mod, str(src_path)


def _instantiate_megatron_engine_and_ctxs(monkeypatch, fake_dev, **overrides):
    from verl.workers.engine.base import BaseEngine, BaseEngineCtx

    mti_or_ast, filename = _load_megatron_transformer_impl_or_stub()
    logger_mock = overrides.get("logger", MagicMock())
    defaults = {
        "BaseEngine": BaseEngine,
        "BaseEngineCtx": BaseEngineCtx,
        "torch": torch,
        "logger": logger_mock,
        "get_device_name": lambda: "npu",
        "get_torch_device": lambda: fake_dev,
        "get_megatron_module_device": lambda module: "npu",
        "is_megatron_model_offloaded": lambda module: False,
        "is_megatron_model_cpu_backup_ready": lambda module, require_offloaded=True: True,
        "load_megatron_model_to_gpu": lambda module, load_grad=True: None,
        "load_megatron_optimizer": lambda opt: None,
        "offload_megatron_model_to_cpu": lambda module, discard_only=False, offload_param=True, empty_cache=True: None,
        "offload_megatron_optimizer": lambda opt: None,
        "sync_megatron_model_cpu_backup": lambda module, non_blocking=False, stream=None, on_event=None, **kwargs: None,
    }
    defaults.update(overrides)
    if filename is not None:
        exec(compile(mti_or_ast, filename, "exec"), defaults)
        engine_cls = defaults["MegatronEngine"]
        engine_cls.is_param_offload_enabled = property(lambda self: self._is_offload_param)
        engine_cls.is_optimizer_offload_enabled = property(lambda self: self._is_offload_optimizer)
        return engine_cls, defaults["EngineTrainModeCtx"], defaults["EngineEvalModeCtx"], defaults["logger"]
    for k, v in defaults.items():
        if k not in ("BaseEngine", "BaseEngineCtx", "torch") and hasattr(mti_or_ast, k):
            monkeypatch.setattr(mti_or_ast, k, v)
    return mti_or_ast.MegatronEngine, mti_or_ast.EngineTrainModeCtx, mti_or_ast.EngineEvalModeCtx, defaults["logger"]


def _instantiate_megatron_engine(monkeypatch, fake_dev, **overrides):
    engine_cls, _, _, _ = _instantiate_megatron_engine_and_ctxs(monkeypatch, fake_dev, **overrides)
    return engine_cls


def test_megatron_engine_train_mode_ctx_exit_cleanup_and_error_handling(monkeypatch):
    """Concrete EngineTrainModeCtx must always run BaseEngineCtx.__exit__ even when optimizer_zero_grad raises,
    force CPU offload without offload_param=False on failure, reset engine.mode=None, and preserve primary errors."""
    from verl.workers.engine import base as base_mod

    monkeypatch.setattr(base_mod, "get_device_name", lambda: "npu")
    fake_dev = _FakeStreamDevice()
    logger_mock = MagicMock()
    engine_cls, train_ctx_cls, _, _ = _instantiate_megatron_engine_and_ctxs(monkeypatch, fake_dev, logger=logger_mock)

    def _make_engine(*, zero_grad_exc: BaseException | None = None, cpu_to_exc: BaseException | None = None):
        eng = engine_cls.__new__(engine_cls)
        eng.mode = None
        eng._is_offload_param = True
        eng._is_offload_optimizer = True
        eng.module = [SimpleNamespace(train=MagicMock(), eval=MagicMock(), zero_grad_buffer=MagicMock())]
        eng.optimizer = SimpleNamespace(zero_grad=MagicMock())
        eng.to_calls = []

        def _spy_to(device, model=True, optimizer=True, grad=True, **kwargs):
            eng.to_calls.append((device, model, optimizer, grad, kwargs))
            if cpu_to_exc is not None and device == "cpu":
                raise cpu_to_exc

        def _spy_zero_grad():
            if zero_grad_exc is not None:
                raise zero_grad_exc

        eng.to = _spy_to
        eng.optimizer_zero_grad = _spy_zero_grad
        return eng

    # 1. Normal body exit + optimizer_zero_grad() succeeds -> retains params via offload_param=False, resets mode.
    eng_ok = _make_engine()
    with train_ctx_cls(eng_ok, keep_param_on_device=True):
        assert eng_ok.mode == "train"
    assert eng_ok.mode is None
    assert eng_ok.to_calls == [
        ("npu", True, True, True, {}),
        ("cpu", True, True, True, {"offload_param": False}),
    ]

    # 2. Normal body exit + optimizer_zero_grad() raises -> treats as exceptional exit (full offload,
    # no offload_param=False), resets engine.mode=None, and re-raises the error (RuntimeError & KeyboardInterrupt).
    for exc_cls in (RuntimeError, KeyboardInterrupt):
        logger_mock.reset_mock()
        eng_zg_fail = _make_engine(zero_grad_exc=exc_cls("zero grad failed"))
        with pytest.raises(exc_cls, match="zero grad failed"):
            with train_ctx_cls(eng_zg_fail, keep_param_on_device=True):
                assert eng_zg_fail.mode == "train"
        assert eng_zg_fail.mode is None
        assert eng_zg_fail.to_calls == [
            ("npu", True, True, True, {}),
            ("cpu", True, True, True, {}),
        ]

    # 3. Body raises E + optimizer_zero_grad() raises Z -> forces full CPU offload, resets mode, logs Z, preserves E.
    logger_mock.reset_mock()
    eng_body_and_zg = _make_engine(zero_grad_exc=RuntimeError("zero grad secondary"))
    with pytest.raises(ValueError, match="primary train error"):
        with train_ctx_cls(eng_body_and_zg, keep_param_on_device=True):
            raise ValueError("primary train error")
    assert eng_body_and_zg.mode is None
    assert eng_body_and_zg.to_calls == [
        ("npu", True, True, True, {}),
        ("cpu", True, True, True, {}),
    ]
    assert logger_mock.exception.call_count == 1

    # 4. Body raises E + optimizer_zero_grad() raises Z + super().__exit__ (to("cpu")) raises S ->
    # preserves primary E, logs Z and S, and still resets engine.mode=None via BaseEngineCtx's finally.
    logger_mock.reset_mock()
    eng_triple = _make_engine(
        zero_grad_exc=RuntimeError("zero grad secondary"),
        cpu_to_exc=RuntimeError("cpu offload tertiary"),
    )
    with pytest.raises(ValueError, match="primary train error"):
        with train_ctx_cls(eng_triple, keep_param_on_device=True):
            raise ValueError("primary train error")
    assert eng_triple.mode is None
    assert eng_triple.to_calls == [
        ("npu", True, True, True, {}),
        ("cpu", True, True, True, {}),
    ]
    assert logger_mock.exception.call_count == 2

    # 5. Normal body exit + optimizer_zero_grad() raises Z + super().__exit__ raises S ->
    # preserves Z (not masked by S), logs S, and resets engine.mode=None.
    logger_mock.reset_mock()
    eng_zg_and_to = _make_engine(
        zero_grad_exc=RuntimeError("zero grad primary"),
        cpu_to_exc=RuntimeError("cpu offload secondary"),
    )
    with pytest.raises(RuntimeError, match="zero grad primary"):
        with train_ctx_cls(eng_zg_and_to, keep_param_on_device=True):
            pass
    assert eng_zg_and_to.mode is None
    assert logger_mock.exception.call_count == 1


def test_megatron_engine_state_machine_and_async_opt_stream_ordering(monkeypatch):
    fake_dev = _FakeStreamDevice()
    offload_calls: list[dict] = []
    opt_offload_calls: list[int] = []
    opt_load_streams: list[str] = []

    fake_fp32_param = SimpleNamespace(data=_SpyTensor(torch.zeros(2), device_type="npu"))
    fake_state_tensor = MagicMock(spec=torch.Tensor)
    fake_state_tensor.device = SimpleNamespace(type="npu")
    fake_opt = SimpleNamespace(
        shard_fp32_from_float16_groups=[[fake_fp32_param]],
        optimizer=SimpleNamespace(state={object(): {"exp_avg": fake_state_tensor}}),
        step=MagicMock(return_value=(True, 1.0, 0)),
    )

    def _fake_sync_backup(module, non_blocking=False, stream=None, on_event=None, **kwargs):
        ev = fake_dev.Event()
        ev.record(stream)
        if on_event is not None:
            on_event(ev)
        return ev

    engine_cls = _instantiate_megatron_engine(
        monkeypatch,
        fake_dev,
        load_megatron_optimizer=lambda opt: opt_load_streams.append(fake_dev.current_stream().name),
        offload_megatron_model_to_cpu=lambda module, discard_only=False, offload_param=True, empty_cache=True: (
            offload_calls.append(
                {"discard_only": discard_only, "offload_param": offload_param, "empty_cache": empty_cache}
            )
        ),
        offload_megatron_optimizer=lambda opt: opt_offload_calls.append(1),
        sync_megatron_model_cpu_backup=_fake_sync_backup,
    )

    eng = engine_cls.__new__(engine_cls)
    eng._is_offload_param = True
    eng._is_offload_optimizer = True
    eng.module = []
    eng.optimizer = fake_opt

    # 1. Load to device triggers async optimizer load on copy_stream with record_stream.
    eng.to("npu", model=True, optimizer=True, grad=True)
    assert opt_load_streams == ["copy1"]
    assert len(fake_fp32_param.data.recorded_streams) == 1
    assert fake_fp32_param.data.recorded_streams[0] is fake_dev.cur_stream
    fake_state_tensor.record_stream.assert_called_once_with(fake_dev.cur_stream)
    assert eng._opt_load_event is not None

    # 2. optimizer_step waits for _opt_load_event AND marks _param_cpu_backup_dirty=True immediately.
    eng.optimizer_step()
    assert eng._opt_load_event is None
    assert eng.is_param_cpu_backup_dirty() is True
    assert "stream_wait:default<-ev2" in fake_dev.log
    fake_opt.step.assert_called_once()

    # 3. Offload with offload_param=False keeps backup dirty and skips empty_cache when opt also offloads.
    eng.to("cpu", model=True, optimizer=True, grad=True, offload_param=False)
    assert eng.is_param_cpu_backup_dirty() is True
    assert eng.can_discard_param_offload() is False
    assert offload_calls[-1] == {"discard_only": True, "offload_param": False, "empty_cache": False}
    assert len(opt_offload_calls) == 1

    # 4. Attempting discard_only=True while dirty forces effective_discard=False (safe full D2H).
    eng.to("cpu", model=True, optimizer=False, grad=False, discard_only=True)
    assert offload_calls[-1] == {"discard_only": False, "offload_param": True, "empty_cache": True}
    assert eng.is_param_cpu_backup_dirty() is False

    # 5. Mark dirty again, run async sync_param_to_cpu_backup -> dirty stays True until
    #    wait_param_cpu_backup_done confirms Event.synchronize() succeeded!
    eng._param_cpu_backup_dirty = True
    eng.sync_param_to_cpu_backup(non_blocking=True)
    assert eng.is_param_cpu_backup_dirty() is True
    assert eng.can_discard_param_offload() is False
    assert eng._param_d2h_event is not None
    eng.wait_param_cpu_backup_done()
    assert eng._param_d2h_event is None
    assert eng.is_param_cpu_backup_dirty() is False
    assert eng.can_discard_param_offload() is True
    assert any(entry.startswith("event_sync:") for entry in fake_dev.log)

    # 6. HybridDeviceOptimizer falls back to current-stream load on default stream.
    hdo_opt = SimpleNamespace(
        optimizer=SimpleNamespace(_move_new_state_to_right_device=lambda: None, state={}),
    )
    eng.optimizer = hdo_opt
    eng.to("npu", model=False, optimizer=True, grad=False)
    assert opt_load_streams[-1] == "default"
    assert getattr(eng, "_opt_load_event", None) is None


def test_optimizer_step_with_disable_auto_offload_marks_dirty_and_prevents_discard(monkeypatch):
    """Regression test for disable_auto_offload=True train -> eval exit losing updated weights."""
    from verl.workers.engine.base import BaseEngineCtx

    with _import_megatron_utils() as mu:
        fake_dev = _FakeStreamDevice()
        monkeypatch.setattr(mu, "get_torch_device", lambda: fake_dev)
        monkeypatch.setattr(mu, "_clear_te_fp8_weight_workspaces", lambda chunk: 0)

        ddp_cls = mu.DDP

        class _FakeDDPChunk(ddp_cls):
            def __init__(self, param):
                self.buffers = [
                    SimpleNamespace(
                        param_data=param,
                        param_data_size=param.storage().size(),
                        grad_data=_SpyTensor(torch.zeros_like(param.data)),
                    )
                ]
                self.expert_parallel_buffers = []
                self.module = SimpleNamespace(parameters=lambda: [])

        param = _SpyTensor(torch.tensor([1, 2]))
        param.cpu_data = _SpyTensor(torch.zeros_like(param.data), device_type="cpu")

        engine_cls = _instantiate_megatron_engine(
            monkeypatch,
            fake_dev,
            is_megatron_model_cpu_backup_ready=mu.is_megatron_model_cpu_backup_ready,
            offload_megatron_model_to_cpu=mu.offload_megatron_model_to_cpu,
        )
        eng = engine_cls.__new__(engine_cls)
        eng._is_offload_param = True
        eng._is_offload_optimizer = False
        eng.module = [_FakeDDPChunk(param)]
        eng._param_cpu_backup_dirty = False

        def _opt_step():
            param.data.add_(2)
            return True, 1.0, 0

        eng.optimizer = SimpleNamespace(step=_opt_step)

        with BaseEngineCtx(eng, "train", disable_auto_offload=True):
            eng.optimizer_step()
        assert eng.is_param_cpu_backup_dirty() is True
        assert eng.can_discard_param_offload() is False

        # Subsequent eval exit MUST perform a full D2H copy preserving [3, 4], not discard!
        BaseEngineCtx(eng, "eval").__exit__(None, None, None)
        assert param.storage().size() == 0
        assert param.cpu_data.data.tolist() == [3, 4]
        assert eng.is_param_cpu_backup_dirty() is False


def test_partial_load_checkpoint_failure_keeps_backup_dirty(monkeypatch):
    """If load_checkpoint partially mutates weights and raises, cpu backup must remain dirty."""
    fake_dev = _FakeStreamDevice()
    engine_cls = _instantiate_megatron_engine(monkeypatch, fake_dev)
    eng = engine_cls.__new__(engine_cls)
    eng._is_offload_param = True
    eng._is_offload_optimizer = False
    eng.module = []
    eng.optimizer = None
    eng._param_cpu_backup_dirty = False
    eng.checkpoint_mananager = SimpleNamespace(
        load_checkpoint=MagicMock(side_effect=RuntimeError("corrupted shard mid-load"))
    )

    with pytest.raises(RuntimeError, match="corrupted shard mid-load"):
        eng.load_checkpoint("/nonexistent")

    assert eng.is_param_cpu_backup_dirty() is True
    assert eng.can_discard_param_offload() is False


def test_partial_d2h_backup_failure_records_and_synchronizes_completion_event(monkeypatch):
    """If a later buffer fails during async D2H backup, completion event MUST still be recorded and synced."""
    with _import_megatron_utils() as mu:
        fake_dev = _FakeStreamDevice()
        monkeypatch.setattr(mu, "get_torch_device", lambda: fake_dev)

        ddp_cls = mu.DDP

        class _FakeDDPChunk(ddp_cls):
            def __init__(self, *params):
                self.buffers = [
                    SimpleNamespace(
                        param_data=p,
                        param_data_size=p.storage().size(),
                        grad_data=_SpyTensor(torch.zeros_like(p.data)),
                    )
                    for p in params
                ]
                self.expert_parallel_buffers = []
                self.module = SimpleNamespace(parameters=lambda: [])

        first = _SpyTensor(torch.tensor([1, 2]))
        first.cpu_data = _SpyTensor(torch.zeros(2, dtype=first.dtype), device_type="cpu")
        second = _SpyTensor(torch.tensor([3, 4]))
        second.cpu_data = _SpyTensor(torch.zeros(3, dtype=second.dtype), device_type="cpu")  # shape mismatch

        engine_cls = _instantiate_megatron_engine(
            monkeypatch,
            fake_dev,
            sync_megatron_model_cpu_backup=mu.sync_megatron_model_cpu_backup,
        )
        eng = engine_cls.__new__(engine_cls)
        eng._is_offload_param = True
        eng._is_offload_optimizer = False
        eng.module = [_FakeDDPChunk(first, second)]
        eng._param_cpu_backup_dirty = True

        with pytest.raises(AssertionError, match="cpu_data shape"):
            eng.sync_param_to_cpu_backup(non_blocking=True)

        # First buffer issued an async copy; completion event was STILL recorded on copy1 and synced!
        assert first.cpu_data.copy_calls == [True]
        assert "event_record:ev2@copy1" in fake_dev.log
        assert "event_sync:ev2" in fake_dev.log
        assert getattr(eng, "_param_d2h_event", None) is None
        assert eng.is_param_cpu_backup_dirty() is True


def test_partial_h2d_optimizer_load_failure_records_and_waits_completion_event(monkeypatch):
    """If load_megatron_optimizer fails mid-loop on copy_stream, cur_stream MUST still wait on done_ev."""
    fake_dev = _FakeStreamDevice()

    def _partial_h2d(opt):
        fake_dev.log.append("optimizer_copy_issued")
        raise RuntimeError("later tensor H2D failed")

    engine_cls = _instantiate_megatron_engine(
        monkeypatch,
        fake_dev,
        load_megatron_optimizer=_partial_h2d,
    )
    eng = engine_cls.__new__(engine_cls)
    eng._is_offload_param = False
    eng._is_offload_optimizer = True
    eng.module = []
    eng.optimizer = SimpleNamespace(optimizer=None)

    with pytest.raises(RuntimeError, match="later tensor H2D failed"):
        eng.to("npu", model=False, optimizer=True, grad=False)

    assert "optimizer_copy_issued" in fake_dev.log
    assert "event_record:ev2@copy1" in fake_dev.log
    assert "stream_wait:default<-ev2" in fake_dev.log
    assert eng._opt_load_event is None


def test_wait_param_cpu_backup_done_failure_keeps_backup_dirty(monkeypatch):
    """If Event.synchronize() raises during wait_param_cpu_backup_done, _param_cpu_backup_dirty
    must remain True, can_discard_param_offload() must stay False, and _param_d2h_event is
    retained unless fallback copy_stream.synchronize() confirms DMA drain."""
    # Case 1: Fallback copy_stream.synchronize() also fails (unconfirmed) -> _param_d2h_event retained.
    fake_dev = _FakeStreamDevice()
    bad_event = SimpleNamespace(synchronize=MagicMock(side_effect=RuntimeError("D2H completion error")))
    engine_cls = _instantiate_megatron_engine(
        monkeypatch,
        fake_dev,
        sync_megatron_model_cpu_backup=lambda *a, **kw: bad_event,
    )
    eng = engine_cls.__new__(engine_cls)
    eng._is_offload_param = True
    eng._is_offload_optimizer = False
    eng.module = []
    eng._param_cpu_backup_dirty = True

    eng.sync_param_to_cpu_backup(non_blocking=True)
    eng._param_d2h_stream.synchronize = MagicMock(side_effect=RuntimeError("fallback sync failed"))
    assert eng.is_param_cpu_backup_dirty() is True
    assert eng.has_pending_param_cpu_backup() is True
    assert eng.can_discard_param_offload() is False

    with pytest.raises(RuntimeError, match="D2H completion error"):
        eng.wait_param_cpu_backup_done()

    assert eng.is_param_cpu_backup_dirty() is True
    assert eng.has_pending_param_cpu_backup() is True
    assert eng.can_discard_param_offload() is False
    assert eng._param_d2h_event is bad_event

    # Case 2: Fallback copy_stream.synchronize() succeeds -> _param_d2h_event cleared, dirty stays True.
    fake_dev2 = _FakeStreamDevice()
    bad_event2 = SimpleNamespace(synchronize=MagicMock(side_effect=RuntimeError("D2H completion error")))
    engine_cls2 = _instantiate_megatron_engine(
        monkeypatch,
        fake_dev2,
        sync_megatron_model_cpu_backup=lambda *a, **kw: bad_event2,
    )
    eng2 = engine_cls2.__new__(engine_cls2)
    eng2._is_offload_param = True
    eng2._is_offload_optimizer = False
    eng2.module = []
    eng2._param_cpu_backup_dirty = True

    eng2.sync_param_to_cpu_backup(non_blocking=True)
    with pytest.raises(RuntimeError, match="D2H completion error"):
        eng2.wait_param_cpu_backup_done()

    assert "stream_sync:copy1" in fake_dev2.log
    assert eng2.is_param_cpu_backup_dirty() is True
    assert eng2.has_pending_param_cpu_backup() is False
    assert eng2.can_discard_param_offload() is False
    assert eng2._param_d2h_event is None


def test_h2d_record_optimizer_streams_failure_still_records_and_waits_done_event(monkeypatch):
    """If _record_optimizer_streams raises after H2D copy was issued, done_ev must STILL be
    recorded on copy_stream and awaited on current_stream before propagating the error."""
    fake_dev = _FakeStreamDevice()
    engine_cls = _instantiate_megatron_engine(
        monkeypatch,
        fake_dev,
        load_megatron_optimizer=lambda opt: fake_dev.log.append("optimizer_copy_issued"),
    )
    eng = engine_cls.__new__(engine_cls)
    eng._is_offload_param = False
    eng._is_offload_optimizer = True
    eng.module = []
    eng.optimizer = SimpleNamespace(optimizer=None)
    eng._record_optimizer_streams = MagicMock(side_effect=RuntimeError("record_stream failure"))

    with pytest.raises(RuntimeError, match="record_stream failure"):
        eng.to("npu", model=False, optimizer=True, grad=False)

    assert "optimizer_copy_issued" in fake_dev.log
    assert "event_record:ev2@copy1" in fake_dev.log
    assert "stream_wait:default<-ev2" in fake_dev.log
    assert eng._opt_load_event is None


def test_h2d_and_d2h_event_failure_falls_back_to_copy_stream_synchronize(monkeypatch):
    """If Event creation/record or wait_event fails, both H2D and D2H fall back to copy_stream.synchronize()."""
    # 1. H2D Event() failure during done_ev creation falls back to copy_stream.synchronize().
    fake_dev = _FakeStreamDevice()
    event_calls = {"n": 0}
    real_event_factory = fake_dev.Event

    def _flaky_event():
        event_calls["n"] += 1
        if event_calls["n"] == 2:
            raise RuntimeError("event allocation failed")
        return real_event_factory()

    fake_dev.Event = _flaky_event
    engine_cls = _instantiate_megatron_engine(
        monkeypatch,
        fake_dev,
        load_megatron_optimizer=lambda opt: fake_dev.log.append("optimizer_copy_issued"),
    )
    eng = engine_cls.__new__(engine_cls)
    eng._is_offload_param = False
    eng._is_offload_optimizer = True
    eng.module = []
    eng.optimizer = SimpleNamespace(optimizer=None)

    with pytest.raises(RuntimeError, match="event allocation failed"):
        eng.to("npu", model=False, optimizer=True, grad=False)
    assert "stream_sync:copy1" in fake_dev.log
    assert eng._opt_load_event is None
    assert eng.has_pending_opt_load() is False

    # 2. _wait_async_opt_load wait_event failure falls back to copy_stream.synchronize().
    fake_dev2 = _FakeStreamDevice()
    eng2_cls = _instantiate_megatron_engine(monkeypatch, fake_dev2)
    eng2 = eng2_cls.__new__(eng2_cls)
    eng2._async_copy_stream = fake_dev2.Stream()
    eng2._opt_load_event = fake_dev2.Event()
    fake_dev2.cur_stream.wait_event = MagicMock(side_effect=RuntimeError("wait_event failed"))

    with pytest.raises(RuntimeError, match="wait_event failed"):
        eng2._wait_async_opt_load()
    assert "stream_sync:copy1" in fake_dev2.log
    assert eng2._opt_load_event is None

    # 3. D2H sync_megatron_model_cpu_backup Event() failure falls back to copy_stream.synchronize().
    with _import_megatron_utils() as mu:
        fake_dev3 = _FakeStreamDevice()
        ev3_calls = {"n": 0}
        real_ev3 = fake_dev3.Event

        def _flaky_ev3():
            ev3_calls["n"] += 1
            if ev3_calls["n"] == 2:
                raise RuntimeError("d2h done event failed")
            return real_ev3()

        fake_dev3.Event = _flaky_ev3
        monkeypatch.setattr(mu, "get_torch_device", lambda: fake_dev3)
        copy_stream = fake_dev3.Stream()
        with pytest.raises(RuntimeError, match="d2h done event failed"):
            mu.sync_megatron_model_cpu_backup([], non_blocking=True, stream=copy_stream)
        assert "stream_sync:copy1" in fake_dev3.log


@pytest.mark.parametrize("fault_mode", ["create", "record"])
def test_d2h_sticky_pending_blocks_offload_until_stream_sync_recovers(monkeypatch, fault_mode):
    """When D2H DMA has started, completion Event create/record fails, AND fallback
    copy_stream.synchronize() fails, _param_d2h_pending MUST remain sticky and block
    subsequent to('cpu') storage eviction until copy_stream.synchronize() recovers."""
    from verl.workers import engine_workers

    with _import_megatron_utils() as mu:
        fake_dev = _FakeStreamDevice()
        real_event = fake_dev.Event
        real_stream_cls = fake_dev.Stream
        sync_state = {"fail": True}
        created_streams: list[_FakeStream] = []

        def _flaky_event():
            if not fake_dev._event_idx:
                return real_event()

            def _fail(*_args):
                fake_dev.log.append(f"completion_event_{fault_mode}_failed")
                raise RuntimeError(f"completion event {fault_mode} failed")

            if fault_mode == "create":
                _fail()
            ev = real_event()
            ev.record = _fail
            return ev

        def _flaky_stream():
            s = real_stream_cls()
            real_sync = s.synchronize

            def _maybe_fail_sync():
                if sync_state["fail"]:
                    fake_dev.log.append("copy_stream_sync_failed")
                    raise RuntimeError("copy-stream sync failed")
                return real_sync()

            s.synchronize = _maybe_fail_sync
            created_streams.append(s)
            return s

        fake_dev.Event = _flaky_event
        fake_dev.Stream = _flaky_stream

        monkeypatch.setattr(mu, "get_torch_device", lambda: fake_dev)
        monkeypatch.setattr(mu, "_clear_te_fp8_weight_workspaces", lambda _chunk: 0)

        engine_cls = _instantiate_megatron_engine(
            monkeypatch,
            fake_dev,
            sync_megatron_model_cpu_backup=mu.sync_megatron_model_cpu_backup,
            offload_megatron_model_to_cpu=mu.offload_megatron_model_to_cpu,
        )
        eng = engine_cls.__new__(engine_cls)
        eng._is_offload_param = True
        eng._is_offload_optimizer = False
        eng._param_cpu_backup_dirty = True

        first = _SpyTensor(torch.tensor([1.0, 2.0]))
        first.cpu_data = _SpyTensor(torch.zeros(2), device_type="cpu")
        second = _SpyTensor(torch.tensor([3.0, 4.0]))
        second.cpu_data = _SpyTensor(torch.zeros(3), device_type="cpu")  # triggers AssertionError
        chunk = MagicMock(spec=mu.DDP)
        chunk.buffers = [
            SimpleNamespace(param_data=p, param_data_size=2, grad_data=_SpyTensor(torch.zeros(2)))
            for p in (first, second)
        ]
        chunk.expert_parallel_buffers = []
        chunk.module = SimpleNamespace(parameters=lambda: [])
        eng.module = [chunk]

        allocator_states: list[bool] = []
        monkeypatch.setattr(engine_workers, "get_torch_device", lambda: fake_dev)
        monkeypatch.setattr(engine_workers, "set_expandable_segments", allocator_states.append)
        monkeypatch.setattr(engine_workers, "log_gpu_memory_usage", lambda *a, **kw: None)

        worker = engine_workers.ActorRolloutRefWorker.__new__(engine_workers.ActorRolloutRefWorker)
        worker._rank = 0
        worker.peft_merge = False
        worker.layered_summon = False
        worker.lora_resync_base = False
        worker.base_sync_done = True
        worker.config = SimpleNamespace(
            rollout=SimpleNamespace(
                name="vllm",
                free_cache_engine=False,
                checkpoint_engine=SimpleNamespace(backend="naive"),
                get=lambda k, default=None: "vllm" if k == "name" else default,
            )
        )
        worker.actor = SimpleNamespace(
            engine=SimpleNamespace(
                is_param_offload_enabled=True,
                is_param_offloaded=lambda: False,
                has_pending_param_cpu_backup=eng.has_pending_param_cpu_backup,
                is_param_cpu_backup_dirty=eng.is_param_cpu_backup_dirty,
                can_discard_param_offload=eng.can_discard_param_offload,
                sync_param_to_cpu_backup=eng.sync_param_to_cpu_backup,
                wait_param_cpu_backup_done=eng.wait_param_cpu_backup_done,
                get_per_tensor_param=lambda **kw: pytest.fail("export must not execute"),
                to=lambda *a, **kw: pytest.fail("rollback must not execute"),
            )
        )
        worker.rollout = SimpleNamespace(resume=AsyncMock(), update_weights=AsyncMock())

        fn = engine_workers.ActorRolloutRefWorker.update_weights
        while hasattr(fn, "__wrapped__"):
            fn = fn.__wrapped__

        with pytest.raises(AssertionError, match="cpu_data shape"):
            asyncio.run(fn(worker, global_steps=1, mode="naive"))

        assert allocator_states == [False, True]
        assert first.cpu_data.copy_calls == [True]
        assert getattr(eng, "_param_d2h_event", None) is None
        assert eng.has_pending_param_cpu_backup() is True
        assert eng.is_param_cpu_backup_dirty() is True
        assert eng.can_discard_param_offload() is False

        # Repair second buffer shape while copy_stream.synchronize() still fails -> to("cpu") MUST block!
        second.cpu_data = _SpyTensor(torch.zeros(2), device_type="cpu")
        with pytest.raises(RuntimeError, match="copy-stream sync failed"):
            eng.to("cpu", model=True, optimizer=False, grad=False)
        assert first.storage().size() == 2
        assert eng.has_pending_param_cpu_backup() is True
        assert eng.is_param_cpu_backup_dirty() is True

        # Once copy_stream.synchronize() recovers, to("cpu") drains and performs full safe offload.
        sync_state["fail"] = False
        eng.to("cpu", model=True, optimizer=False, grad=False)
        assert first.storage().size() == 0
        assert second.storage().size() == 0
        assert eng.has_pending_param_cpu_backup() is False
        assert eng.is_param_cpu_backup_dirty() is False


@pytest.mark.parametrize("fault_mode", ["create", "record"])
@pytest.mark.parametrize("load_fails", [True, False])
def test_h2d_sticky_pending_blocks_offload_until_stream_sync_recovers(monkeypatch, fault_mode, load_fails):
    """When H2D optimizer load has started (normal or partial failure), completion Event
    create/record fails, AND fallback copy_stream.synchronize() fails, _opt_load_pending MUST
    remain sticky and block subsequent to('cpu', optimizer=True) until stream sync recovers."""
    fake_dev = _FakeStreamDevice()
    real_event = fake_dev.Event
    real_stream_cls = fake_dev.Stream
    sync_state = {"fail": True}

    def _flaky_event():
        if not fake_dev._event_idx:
            return real_event()

        def _fail(*_args):
            fake_dev.log.append(f"completion_event_{fault_mode}_failed")
            raise RuntimeError(f"completion event {fault_mode} failed")

        if fault_mode == "create":
            _fail()
        ev = real_event()
        ev.record = _fail
        return ev

    def _flaky_stream():
        s = real_stream_cls()
        real_sync = s.synchronize

        def _maybe_fail_sync():
            if sync_state["fail"]:
                fake_dev.log.append("copy_stream_sync_failed")
                raise RuntimeError("copy-stream sync failed")
            return real_sync()

        s.synchronize = _maybe_fail_sync
        return s

    fake_dev.Event = _flaky_event
    fake_dev.Stream = _flaky_stream

    def _load(_opt):
        fake_dev.log.append("optimizer_dma_submitted")
        if load_fails:
            raise ValueError("primary optimizer load failed")

    offload_entries: list[str] = []
    engine_cls = _instantiate_megatron_engine(
        monkeypatch,
        fake_dev,
        load_megatron_optimizer=_load,
        offload_megatron_optimizer=lambda _opt: offload_entries.append("offload_entered"),
    )
    eng = engine_cls.__new__(engine_cls)
    eng._is_offload_param = False
    eng._is_offload_optimizer = True
    eng.module = []
    eng.optimizer = SimpleNamespace(optimizer=None)

    expected_err = ValueError if load_fails else RuntimeError
    expected_msg = "primary optimizer load failed" if load_fails else "copy-stream sync failed"
    with pytest.raises(expected_err, match=expected_msg):
        eng.to("npu", model=False, optimizer=True, grad=False)

    assert eng._opt_load_event is None
    assert eng.has_pending_opt_load() is True
    assert "copy_stream_sync_failed" in fake_dev.log

    # Subsequent to("cpu", optimizer=True) MUST fail on copy_stream.synchronize() without offloading!
    with pytest.raises(RuntimeError, match="copy-stream sync failed"):
        eng.to("cpu", model=False, optimizer=True, grad=False)
    assert offload_entries == []
    assert eng.has_pending_opt_load() is True

    # Once copy_stream.synchronize() recovers, to("cpu", optimizer=True) drains and offloads cleanly.
    sync_state["fail"] = False
    eng.to("cpu", model=False, optimizer=True, grad=False)
    assert offload_entries == ["offload_entered"]
    assert eng.has_pending_opt_load() is False


def test_sticky_pending_without_event_or_stream_raises_defensively(monkeypatch):
    """If pending flag is set with neither an event nor a copy stream, waits must raise and keep pending."""
    fake_dev = _FakeStreamDevice()
    engine_cls = _instantiate_megatron_engine(monkeypatch, fake_dev)
    eng = engine_cls.__new__(engine_cls)
    eng._param_d2h_pending = True
    eng._opt_load_pending = True

    with pytest.raises(RuntimeError, match="Pending async param D2H backup cannot be synchronized"):
        eng.wait_param_cpu_backup_done()
    assert eng.has_pending_param_cpu_backup() is True

    with pytest.raises(RuntimeError, match="Pending async optimizer H2D load cannot be synchronized"):
        eng._wait_async_opt_load()
    assert eng.has_pending_opt_load() is True


@pytest.mark.parametrize("fallback_sync_fails", [False, True])
def test_h2d_compound_load_and_wait_event_failure_preserves_primary_error(monkeypatch, fallback_sync_fails):
    """When H2D load raises ValueError and consumer wait_event subsequently raises RuntimeError,
    the primary ValueError must propagate (not the secondary drain error)."""
    fake_dev = _FakeStreamDevice()

    def _bad_load(_):
        fake_dev.log.append("load_issued_then_failed")
        raise ValueError("primary load error")

    def _bad_wait(ev):
        fake_dev.log.append("consumer_wait_failed")
        raise RuntimeError("secondary consumer wait error")

    fake_dev.cur_stream.wait_event = _bad_wait
    if fallback_sync_fails:
        orig_stream = fake_dev.Stream

        def _stream_with_bad_sync():
            s = orig_stream()

            def _bad_sync():
                fake_dev.log.append(f"stream_sync_failed:{s.name}")
                raise RuntimeError("tertiary copy stream sync error")

            s.synchronize = _bad_sync
            return s

        fake_dev.Stream = _stream_with_bad_sync

    engine_cls = _instantiate_megatron_engine(monkeypatch, fake_dev, load_megatron_optimizer=_bad_load)
    eng = engine_cls.__new__(engine_cls)
    eng._is_offload_param = False
    eng._is_offload_optimizer = True
    eng.module = []
    eng.optimizer = SimpleNamespace(optimizer=None)

    with pytest.raises(ValueError, match="primary load error"):
        eng.to("npu", model=False, optimizer=True, grad=False)

    assert "load_issued_then_failed" in fake_dev.log
    assert "consumer_wait_failed" in fake_dev.log
    if fallback_sync_fails:
        assert "stream_sync_failed:copy1" in fake_dev.log
        assert eng._opt_load_event is not None
    else:
        assert "stream_sync:copy1" in fake_dev.log
        assert eng._opt_load_event is None


def test_d2h_compound_copy_event_and_sync_failure_preserves_primary_error(monkeypatch):
    """When D2H buffer 2 raises AssertionError, done Event() raises RuntimeError, and fallback
    stream.synchronize() raises RuntimeError, the primary AssertionError must propagate."""
    with _import_megatron_utils() as mu:
        fake_dev = _FakeStreamDevice()
        copy_stream = fake_dev.Stream()
        real_event = fake_dev.Event

        def _flaky_event():
            if fake_dev._event_idx:
                raise RuntimeError("secondary done event creation failed")
            return real_event()

        def _failing_sync():
            fake_dev.log.append("fallback_sync_failed")
            raise RuntimeError("tertiary copy-stream synchronize failed")

        fake_dev.Event = _flaky_event
        copy_stream.synchronize = _failing_sync

        first = _SpyTensor(torch.zeros(2))
        first.cpu_data = _SpyTensor(torch.zeros(2), device_type="cpu")
        second = _SpyTensor(torch.zeros(2))
        second.cpu_data = _SpyTensor(torch.zeros(3), device_type="cpu")
        chunk = MagicMock(spec=mu.DDP)
        chunk.buffers = [
            SimpleNamespace(param_data=first, param_data_size=2),
            SimpleNamespace(param_data=second, param_data_size=2),
        ]
        chunk.expert_parallel_buffers = []

        monkeypatch.setattr(mu, "get_torch_device", lambda: fake_dev)
        with pytest.raises(AssertionError, match="cpu_data shape"):
            mu.sync_megatron_model_cpu_backup([chunk], non_blocking=True, stream=copy_stream)

        assert first.cpu_data.copy_calls == [True]
        assert "fallback_sync_failed" in fake_dev.log


# ---------------------------------------------------------------------------
# 6. ActorRolloutRefWorker.update_weights: dirty-backup overlap, mid-error drain,
#    non-Megatron synchronize+empty_cache preservation
# ---------------------------------------------------------------------------


def _build_update_weights_worker(*, dirty: bool, can_discard: bool, is_megatron: bool = True):
    from verl.workers import engine_workers

    worker = engine_workers.ActorRolloutRefWorker.__new__(engine_workers.ActorRolloutRefWorker)
    worker._rank = 0
    worker.peft_merge = False
    worker.layered_summon = False
    worker.lora_resync_base = False
    worker.base_sync_done = True
    worker.config = SimpleNamespace(
        rollout=SimpleNamespace(
            name="vllm",
            free_cache_engine=True,
            checkpoint_engine=SimpleNamespace(backend="naive"),
            get=lambda k, default=None: "vllm" if k == "name" else default,
        )
    )
    if is_megatron:
        state = {"dirty": dirty}
        engine = MagicMock()
        engine.is_param_offload_enabled = True
        engine.is_param_offloaded = MagicMock(return_value=True)
        engine.has_pending_param_cpu_backup = MagicMock(return_value=False)
        engine.is_param_cpu_backup_dirty = MagicMock(side_effect=lambda: state["dirty"])
        engine.sync_param_to_cpu_backup = MagicMock(side_effect=lambda non_blocking=False: state.update(dirty=False))
        engine.can_discard_param_offload = MagicMock(side_effect=lambda: can_discard and not state["dirty"])
        engine.wait_param_cpu_backup_done = MagicMock()
        engine.get_per_tensor_param = MagicMock(return_value=([], None))
    else:
        # Strict non-Megatron (e.g. FSDP1) engine without Megatron discard/backup hooks.
        engine = SimpleNamespace(
            is_param_offload_enabled=True,
            get_per_tensor_param=MagicMock(return_value=([], None)),
            to=MagicMock(),
        )
    worker.actor = SimpleNamespace(engine=engine)
    worker.rollout = SimpleNamespace(resume=AsyncMock(), update_weights=AsyncMock())
    return worker


def test_update_weights_overlaps_dirty_param_d2h_backup_with_resume(monkeypatch):
    from verl.workers import engine_workers

    fake_dev = _FakeStreamDevice()
    allocator_states: list[bool] = []
    monkeypatch.setattr(engine_workers, "get_torch_device", lambda: fake_dev)
    monkeypatch.setattr(engine_workers, "set_expandable_segments", allocator_states.append)
    monkeypatch.setattr(engine_workers, "log_gpu_memory_usage", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine_workers.torch.distributed, "barrier", lambda: None)

    events: list[str] = []
    worker = _build_update_weights_worker(dirty=True, can_discard=True, is_megatron=True)
    state = {"dirty": True}
    worker.actor.engine.is_param_offloaded = MagicMock(return_value=False)
    worker.actor.engine.is_param_cpu_backup_dirty = MagicMock(side_effect=lambda: state["dirty"])
    worker.actor.engine.sync_param_to_cpu_backup = MagicMock(
        side_effect=lambda non_blocking=False: events.append(f"sync_backup:{non_blocking}")
    )
    worker.actor.engine.can_discard_param_offload = MagicMock(side_effect=lambda: not state["dirty"])

    def _wait_backup_done():
        events.append("wait_backup_done")
        state["dirty"] = False

    worker.actor.engine.wait_param_cpu_backup_done = MagicMock(side_effect=_wait_backup_done)
    worker.actor.engine.get_per_tensor_param = MagicMock(
        side_effect=lambda **kw: (events.append("get_params") or [], None)
    )
    worker.actor.engine.to = MagicMock(
        side_effect=lambda *a, **kw: events.append(f"engine_to:{kw.get('discard_only')}")
    )

    async def _resume(tags):
        events.append(f"resume_start:{tags[0]}")
        await asyncio.sleep(0)
        events.append(f"resume_end:{tags[0]}")

    worker.rollout.resume = AsyncMock(side_effect=_resume)
    worker.rollout.update_weights = AsyncMock(side_effect=lambda *a, **kw: events.append("rollout_update_weights"))

    fn = engine_workers.ActorRolloutRefWorker.update_weights
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    asyncio.run(fn(worker, global_steps=1, mode="naive"))

    assert events.index("resume_start:weights") < events.index("sync_backup:True")
    assert events.index("sync_backup:True") < events.index("get_params")
    assert events.index("rollout_update_weights") < events.index("wait_backup_done")
    assert events.index("wait_backup_done") < events.index("engine_to:True")
    assert allocator_states == [False, True]
    # Megatron discard-only path skips the redundant second synchronize/empty_cache.
    assert fake_dev.empty_cache_calls == 1
    assert fake_dev.synchronize_calls == 0


@pytest.mark.parametrize("fail_stage", ["resume", "lora_base_export", "rollout_transfer"])
def test_update_weights_drains_d2h_backup_and_restores_allocator_on_mid_error(monkeypatch, fail_stage):
    """Any mid-update_weights failure after starting async D2H MUST drain wait_param_cpu_backup_done
    and restore expandable_segments."""
    from verl.workers import engine_workers

    fake_dev = _FakeStreamDevice()
    allocator_states: list[bool] = []
    monkeypatch.setattr(engine_workers, "get_torch_device", lambda: fake_dev)
    monkeypatch.setattr(engine_workers, "set_expandable_segments", allocator_states.append)
    monkeypatch.setattr(engine_workers, "log_gpu_memory_usage", lambda *args, **kwargs: None)

    worker = _build_update_weights_worker(dirty=True, can_discard=True, is_megatron=True)
    worker.base_sync_done = False

    if fail_stage == "resume":
        worker.rollout.resume = AsyncMock(side_effect=RuntimeError("resume boom"))
    elif fail_stage == "lora_base_export":
        calls = {"n": 0}

        def _export(**kw):
            calls["n"] += 1
            if calls["n"] == 1:
                return [], {"r": 4}
            raise RuntimeError("lora base export boom")

        worker.actor.engine.get_per_tensor_param = MagicMock(side_effect=_export)
    elif fail_stage == "rollout_transfer":
        worker.rollout.update_weights = AsyncMock(side_effect=RuntimeError("bucket transfer boom"))

    fn = engine_workers.ActorRolloutRefWorker.update_weights
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(fn(worker, global_steps=1, mode="naive"))

    worker.actor.engine.sync_param_to_cpu_backup.assert_called_once_with(non_blocking=True)
    assert worker.actor.engine.wait_param_cpu_backup_done.call_count >= 1
    assert allocator_states == [False, True]


def test_update_weights_preserves_synchronize_and_empty_cache_for_non_megatron_engines(monkeypatch):
    """Non-Megatron engines (e.g. FSDP1 with non-blocking D2H) MUST still synchronize and empty_cache."""
    from verl.workers import engine_workers

    fake_dev = _FakeStreamDevice()
    monkeypatch.setattr(engine_workers, "get_torch_device", lambda: fake_dev)
    monkeypatch.setattr(engine_workers, "set_expandable_segments", lambda enable: None)
    monkeypatch.setattr(engine_workers, "log_gpu_memory_usage", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine_workers.torch.distributed, "barrier", lambda: None)

    worker = _build_update_weights_worker(dirty=False, can_discard=False, is_megatron=False)
    fn = engine_workers.ActorRolloutRefWorker.update_weights
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    asyncio.run(fn(worker, global_steps=1, mode="naive"))

    worker.actor.engine.to.assert_called_once_with("cpu", model=True, optimizer=False, grad=False)
    assert fake_dev.synchronize_calls == 1
    assert fake_dev.empty_cache_calls == 2  # initial empty_cache + post-offload empty_cache


@pytest.mark.parametrize("d2h_confirmed_by_fallback", [False, True])
def test_update_weights_export_and_backup_wait_failure_cleans_up_safely(monkeypatch, d2h_confirmed_by_fallback):
    """When export fails AND wait_param_cpu_backup_done() raises during finally, cleanup must still
    cancel the pending resume task, block rollback offload if D2H remains pending (or run safe
    non-discard rollback offload if fallback sync confirmed D2H drained), restore
    expandable_segments, and propagate the primary ValueError."""
    from verl.workers import engine_workers

    fake_dev = _FakeStreamDevice()
    allocator_states: list[bool] = []
    monkeypatch.setattr(engine_workers, "get_torch_device", lambda: fake_dev)
    monkeypatch.setattr(engine_workers, "set_expandable_segments", allocator_states.append)
    monkeypatch.setattr(engine_workers, "log_gpu_memory_usage", lambda *args, **kwargs: None)

    worker = _build_update_weights_worker(dirty=False, can_discard=True, is_megatron=True)
    resident = False
    offload_kwargs: list[dict] = []

    def _export(**kw):
        nonlocal resident
        resident = True
        raise ValueError("export failure")

    def _offload(*a, **kw):
        nonlocal resident
        offload_kwargs.append(dict(kw))
        resident = False

    async def _pending_resume(tags):
        await asyncio.Future()

    worker.actor.engine.is_param_offloaded = MagicMock(side_effect=lambda: not resident)
    worker.actor.engine.has_pending_param_cpu_backup = MagicMock(return_value=not d2h_confirmed_by_fallback)
    worker.actor.engine.get_per_tensor_param = MagicMock(side_effect=_export)
    worker.actor.engine.to = MagicMock(side_effect=_offload)
    worker.actor.engine.wait_param_cpu_backup_done = MagicMock(
        side_effect=RuntimeError("backup event synchronize failure")
    )
    worker.rollout.resume = AsyncMock(side_effect=_pending_resume)

    fn = engine_workers.ActorRolloutRefWorker.update_weights
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__

    async def _run():
        with pytest.raises(ValueError, match="export failure"):
            await fn(worker, global_steps=1, mode="naive")
        pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        assert pending == []

    asyncio.run(_run())
    assert allocator_states == [False, True]
    assert worker.actor.engine.wait_param_cpu_backup_done.call_count == 1
    if d2h_confirmed_by_fallback:
        assert resident is False
        # Backup wait raised before fallback confirmed drain -> must use safe non-discard offload.
        assert offload_kwargs == [{"model": True, "optimizer": False, "grad": False}]
    else:
        # Unconfirmed in-flight D2H -> rollback offload MUST be blocked.
        assert resident is True
        assert offload_kwargs == []


@pytest.mark.parametrize("on_primary_wait", [True, False])
def test_update_weights_unconfirmed_d2h_wait_failure_blocks_rollback_on_both_paths(monkeypatch, on_primary_wait):
    """D2H Event.synchronize() failure with no fallback confirmation on BOTH normal wait path and
    export-failure cleanup path must invoke wait once, retain _param_d2h_event, keep backup dirty,
    block rollback offload, restore allocator, and preserve the primary exception."""
    from verl.workers import engine_workers

    fake_dev = _FakeStreamDevice()
    allocator_states: list[bool] = []
    monkeypatch.setattr(engine_workers, "get_torch_device", lambda: fake_dev)
    monkeypatch.setattr(engine_workers, "set_expandable_segments", allocator_states.append)
    monkeypatch.setattr(engine_workers, "log_gpu_memory_usage", lambda *args, **kwargs: None)

    engine_cls = _instantiate_megatron_engine(monkeypatch, fake_dev)
    megatron_eng = engine_cls.__new__(engine_cls)
    megatron_eng._is_offload_param = True
    megatron_eng._is_offload_optimizer = False
    megatron_eng.module = []
    wait_calls: list[str] = []

    def _bad_event_sync():
        wait_calls.append("D2H_event_wait_failed")
        raise RuntimeError("D2H wait error")

    bad_event = SimpleNamespace(synchronize=_bad_event_sync)
    megatron_eng._param_d2h_event = bad_event
    megatron_eng._param_d2h_stream = None
    megatron_eng._param_d2h_clears_dirty = True
    megatron_eng._param_cpu_backup_dirty = True

    offload_calls: list[dict] = []

    def _export(**kw):
        if not on_primary_wait:
            raise ValueError("primary export error")
        return [], None

    worker_engine = SimpleNamespace(
        is_param_offload_enabled=True,
        is_param_offloaded=lambda: True,
        has_pending_param_cpu_backup=megatron_eng.has_pending_param_cpu_backup,
        is_param_cpu_backup_dirty=megatron_eng.is_param_cpu_backup_dirty,
        can_discard_param_offload=megatron_eng.can_discard_param_offload,
        sync_param_to_cpu_backup=lambda **kw: None,
        wait_param_cpu_backup_done=megatron_eng.wait_param_cpu_backup_done,
        get_per_tensor_param=_export,
        to=lambda *a, **kw: offload_calls.append(dict(kw)),
    )
    worker = engine_workers.ActorRolloutRefWorker.__new__(engine_workers.ActorRolloutRefWorker)
    worker._rank = 0
    worker.peft_merge = False
    worker.layered_summon = False
    worker.lora_resync_base = False
    worker.base_sync_done = True
    worker.config = SimpleNamespace(
        rollout=SimpleNamespace(
            name="vllm",
            free_cache_engine=False,
            checkpoint_engine=SimpleNamespace(backend="naive"),
            get=lambda k, default=None: "vllm" if k == "name" else default,
        )
    )
    worker.actor = SimpleNamespace(engine=worker_engine)
    worker.rollout = SimpleNamespace(resume=AsyncMock(), update_weights=AsyncMock())

    fn = engine_workers.ActorRolloutRefWorker.update_weights
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__

    expected_err = RuntimeError if on_primary_wait else ValueError
    expected_msg = "D2H wait error" if on_primary_wait else "primary export error"
    with pytest.raises(expected_err, match=expected_msg):
        asyncio.run(fn(worker, global_steps=1, mode="naive"))

    assert wait_calls == ["D2H_event_wait_failed"]
    assert megatron_eng._param_d2h_event is bad_event
    assert megatron_eng.has_pending_param_cpu_backup() is True
    assert megatron_eng.is_param_cpu_backup_dirty() is True
    assert megatron_eng.can_discard_param_offload() is False
    assert offload_calls == []
    assert allocator_states == [False, True]


def test_update_weights_residency_probe_failure_restores_allocator_on_pr2(monkeypatch):
    """If is_param_offloaded() raises inside update_weights, finally must still restore
    set_expandable_segments(True)."""
    from verl.workers import engine_workers

    fake_dev = _FakeStreamDevice()
    allocator_states: list[bool] = []
    monkeypatch.setattr(engine_workers, "get_torch_device", lambda: fake_dev)
    monkeypatch.setattr(engine_workers, "set_expandable_segments", allocator_states.append)
    monkeypatch.setattr(engine_workers, "log_gpu_memory_usage", lambda *args, **kwargs: None)

    worker = _build_update_weights_worker(dirty=False, can_discard=True, is_megatron=True)
    worker.actor.engine.is_param_offloaded = MagicMock(side_effect=RuntimeError("residency inspection failed"))

    fn = engine_workers.ActorRolloutRefWorker.update_weights
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__

    with pytest.raises(RuntimeError, match="residency inspection failed"):
        asyncio.run(fn(worker, global_steps=1, mode="naive"))

    assert allocator_states == [False, True]


def test_update_weights_strict_engine_without_residency_probe_runs_sequential_resume_on_pr2(monkeypatch):
    """Engines without is_param_offloaded() run resume sequentially before export, so resume
    failure triggers neither get_per_tensor_param() nor to('cpu')."""
    from verl.workers import engine_workers

    fake_dev = _FakeStreamDevice()
    allocator_states: list[bool] = []
    monkeypatch.setattr(engine_workers, "get_torch_device", lambda: fake_dev)
    monkeypatch.setattr(engine_workers, "set_expandable_segments", allocator_states.append)
    monkeypatch.setattr(engine_workers, "log_gpu_memory_usage", lambda *args, **kwargs: None)

    worker = _build_update_weights_worker(dirty=False, can_discard=False, is_megatron=False)
    worker.rollout.resume = AsyncMock(side_effect=RuntimeError("wake failed"))

    fn = engine_workers.ActorRolloutRefWorker.update_weights
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__

    with pytest.raises(RuntimeError, match="wake failed"):
        asyncio.run(fn(worker, global_steps=1, mode="naive"))

    worker.actor.engine.get_per_tensor_param.assert_not_called()
    worker.actor.engine.to.assert_not_called()
    assert allocator_states == [False, True]


@pytest.mark.parametrize("pre_offloaded", [True, False])
def test_update_weights_resume_failure_restores_pre_entry_residency_on_pr2(monkeypatch, pre_offloaded):
    """On resume failure after export, restore offloaded residency iff params were offloaded on entry."""
    from verl.workers import engine_workers

    fake_dev = _FakeStreamDevice()
    allocator_states: list[bool] = []
    monkeypatch.setattr(engine_workers, "get_torch_device", lambda: fake_dev)
    monkeypatch.setattr(engine_workers, "set_expandable_segments", allocator_states.append)
    monkeypatch.setattr(engine_workers, "log_gpu_memory_usage", lambda *args, **kwargs: None)

    worker = _build_update_weights_worker(dirty=False, can_discard=True, is_megatron=True)
    resident = not pre_offloaded

    def _export(**kw):
        nonlocal resident
        resident = True
        return [], None

    def _offload(*a, **kw):
        nonlocal resident
        resident = False

    async def _failing_resume(tags):
        raise RuntimeError("wake_up failed")

    worker.actor.engine.is_param_offloaded = MagicMock(return_value=pre_offloaded)
    worker.actor.engine.get_per_tensor_param = MagicMock(side_effect=_export)
    worker.actor.engine.to = MagicMock(side_effect=_offload)
    worker.rollout.resume = AsyncMock(side_effect=_failing_resume)

    fn = engine_workers.ActorRolloutRefWorker.update_weights
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__

    async def _run():
        with pytest.raises(RuntimeError, match="wake_up failed"):
            await fn(worker, global_steps=1, mode="naive")
        pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        assert pending == []

    asyncio.run(_run())
    assert resident is (not pre_offloaded)
    assert allocator_states == [False, True]
    assert worker.actor.engine.to.call_count == (1 if pre_offloaded else 0)


# ---------------------------------------------------------------------------
# 7. PPOTrainer / PPOTrainerSync keep_param_on_device wiring
# ---------------------------------------------------------------------------


def test_trainer_sync_sets_keep_actor_param_flag():
    from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync

    assert PPOTrainerSync._keep_actor_param_for_weight_sync is True


def test_trainer_update_actor_sets_keep_param_on_device_only_when_sync_step_one():
    from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync

    captured = []

    def _make_trainer(*, sync_flag: bool, param_sync_step: int):
        trainer = PPOTrainerSync.__new__(PPOTrainerSync)
        trainer._keep_actor_param_for_weight_sync = sync_flag
        trainer.parameter_sync_step = param_sync_step
        trainer.config = SimpleNamespace(
            get=lambda k, d=None: None,
            actor_rollout_ref=SimpleNamespace(
                actor=SimpleNamespace(
                    calculate_entropy=False,
                    entropy_coeff=0.0,
                    policy_loss={"rollout_correction": {}},
                    ppo_mini_batch_size=8,
                    ppo_epochs=1,
                    data_loader_seed=42,
                    shuffle=False,
                ),
                rollout=SimpleNamespace(temperature=1.0, n=2),
            ),
        )

        def _fake_update_actor(batch):
            captured.append(batch.extra_info["keep_param_on_device"])
            return {"metrics": {"mfu": [0.5]}}

        trainer.actor_rollout_wg = SimpleNamespace(update_actor=_fake_update_actor)
        return trainer

    for sync_flag, sync_step in [(True, 1), (True, 2), (False, 1)]:
        trainer = _make_trainer(sync_flag=sync_flag, param_sync_step=sync_step)
        trainer._update_actor(SimpleNamespace(extra_info={}), metrics={})
    assert captured == [True, False, False]


@pytest.mark.parametrize(
    ("use_ref", "use_critic", "critic_warmup", "global_steps", "expected"),
    [
        (False, False, 0, 1, True),
        (True, False, 0, 1, False),
        (False, True, 0, 1, False),
        (False, False, 5, 1, False),
    ],
)
def test_trainer_compute_old_log_prob_keep_param_on_device_conditions(
    use_ref, use_critic, critic_warmup, global_steps, expected
):
    from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync

    captured = []
    trainer = PPOTrainerSync.__new__(PPOTrainerSync)
    trainer.use_reference_policy = use_ref
    trainer.use_critic = use_critic
    trainer.global_steps = global_steps
    trainer.config = SimpleNamespace(
        algorithm={},
        trainer=SimpleNamespace(critic_warmup=critic_warmup),
        actor_rollout_ref=SimpleNamespace(
            rollout=SimpleNamespace(temperature=1.0, calculate_log_probs=False),
            actor=SimpleNamespace(loss_agg_mode="token-mean", loss_scale_factor=None),
        ),
    )

    class _StopAfterDispatch(Exception):
        pass

    def _fake_compute_log_prob(batch):
        captured.append(batch.extra_info["keep_param_on_device"])
        raise _StopAfterDispatch()

    trainer.actor_rollout_wg = SimpleNamespace(compute_log_prob=_fake_compute_log_prob)

    with pytest.raises(_StopAfterDispatch):
        trainer._compute_old_log_prob(SimpleNamespace(keys=[], partition_id="train", extra_info={}), metrics={})

    assert captured == [expected]
