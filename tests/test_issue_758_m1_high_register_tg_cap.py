"""CPU tests for the issue #758 port (upstream MTPLX v3.0.1, 3657ab9c).

Apple7 and Apple8 GPUs (M1 and M2) can compile high-register Metal kernels
with maxTotalThreadsPerThreadgroup 448 or lower. A 512 thread launch then
fails at eval_gpu (upstream saw it at 67,114 prompt tokens on an M1 Max).
These tests mock the GPU architecture. No Metal kernel runs.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx import nax_detect
from mtplx.kernels import hc_prefill, qsa_indexer_select, r09_hc, r10_hc_rows
from mtplx.models import qwen4_exp


def _mock_arch(monkeypatch: pytest.MonkeyPatch, arch: str | None) -> None:
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
    monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: arch)
    hc_prefill.device_threadgroup_cap.cache_clear()


@pytest.fixture(autouse=True)
def _reset_caches():
    hc_prefill.device_threadgroup_cap.cache_clear()
    yield
    hc_prefill.device_threadgroup_cap.cache_clear()


# Same matrix as upstream test_m1_m2_high_register_tg_caps_cpu (hi_cap column).
ARCH_CAPS = [
    ("applegpu_g13g", 512, 256),
    ("applegpu_g13d", 512, 256),
    ("applegpu_g14g", 512, 256),
    ("applegpu_g14s", 512, 256),
    ("applegpu_g15g", 1024, 1024),
    ("applegpu_g16s", 1024, 1024),
    ("applegpu_g17s", 1024, 1024),
]
M1_M2 = [a for a, _, hi in ARCH_CAPS if hi == 256]
M3_UP = [a for a, _, hi in ARCH_CAPS if hi == 1024]


@pytest.mark.parametrize(("arch", "tg_cap", "hi_cap"), ARCH_CAPS)
def test_caps_by_arch(monkeypatch, arch, tg_cap, hi_cap):
    _mock_arch(monkeypatch, arch)
    assert hc_prefill.device_threadgroup_cap() == tg_cap
    assert hc_prefill.device_high_register_threadgroup_cap() == hi_cap


def test_unknown_arch_and_fallback_use_safe_256(monkeypatch):
    # Port of upstream test_p2a_fallback_and_unknown_arch_use_safe_256_ceiling.
    _mock_arch(monkeypatch, None)
    assert hc_prefill.device_high_register_threadgroup_cap() == 256
    _mock_arch(monkeypatch, "applegpu_g17s")
    monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
    assert hc_prefill.device_high_register_threadgroup_cap() == 256

    def boom():
        raise RuntimeError("no device")

    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
    monkeypatch.setattr(nax_detect, "gpu_architecture", boom)
    hc_prefill.device_threadgroup_cap.cache_clear()
    assert hc_prefill.device_high_register_threadgroup_cap() == 256


@pytest.mark.parametrize("arch", M1_M2)
@pytest.mark.parametrize(("req", "want"), [(512, 256), (1024, 256), (256, 256), (64, 64), (100, 96), (8, 32)])
def test_capped_tg_m1_m2(monkeypatch, arch, req, want):
    _mock_arch(monkeypatch, arch)
    assert hc_prefill.capped_high_register_tg(req) == want


@pytest.mark.parametrize("arch", M3_UP)
@pytest.mark.parametrize(("req", "want"), [(512, 512), (1024, 1024), (256, 256), (64, 64)])
def test_capped_tg_m3_up_unchanged(monkeypatch, arch, req, want):
    _mock_arch(monkeypatch, arch)
    assert hc_prefill.capped_high_register_tg(req) == want


def _spy(record, name, ret):
    def fn(*args, **kwargs):
        record.append((name, args))
        return ret

    return fn


def _tg_of(record, name, index):
    return [args[index] for n, args in record if n == name]


@pytest.mark.parametrize(("arch", "want"), [("applegpu_g13s", 256), ("applegpu_g17s", 512)])
def test_r09_launch_sites_use_cap(monkeypatch, arch, want):
    _mock_arch(monkeypatch, arch)
    rec: list = []
    monkeypatch.setattr(r09_hc, "r09_norm", _spy(rec, "norm", ("xw", "nx")))
    monkeypatch.setattr(r09_hc, "r09_part", _spy(rec, "part", ("xw", "ps")))
    monkeypatch.setattr(r09_hc, "r09_norm2", _spy(rec, "norm2", "nx"))
    monkeypatch.setattr(r09_hc, "r09_down", _spy(rec, "down", ("mix", "inj")))
    monkeypatch.setattr(r09_hc, "r09_up", _spy(rec, "up", "mixed"))
    x = SimpleNamespace(dtype=mx.float16)
    r09_hc.r09_read(x, None, None, 4, 2560, 320, tg=512)
    assert _tg_of(rec, "norm", 5) == [want]
    assert _tg_of(rec, "down", 6) == [want]
    assert _tg_of(rec, "up", 7) == [want]
    rec.clear()
    r09_hc.r09_read2(x, None, None, 4, 2560, 320, tg_down=512, tg_up=512)
    assert _tg_of(rec, "down", 6) == [want]
    assert _tg_of(rec, "up", 7) == [want]
    rec.clear()
    # Defaults (64, 256) are below every cap and stay the same.
    r09_hc.r09_read2(x, None, None, 4, 2560, 320)
    assert _tg_of(rec, "down", 6) == [64]
    assert _tg_of(rec, "up", 7) == [256]


@pytest.mark.parametrize(("arch", "want"), [("applegpu_g14g", 256), ("applegpu_g15s", 512)])
def test_r10_launch_sites_use_cap(monkeypatch, arch, want):
    _mock_arch(monkeypatch, arch)
    rec: list = []
    monkeypatch.setattr(r10_hc_rows, "r10_part", _spy(rec, "part", ("xw", "ps")))
    monkeypatch.setattr(r10_hc_rows, "r10_norm2", _spy(rec, "norm2", "nx"))
    monkeypatch.setattr(r10_hc_rows, "r10_norm2_vec", _spy(rec, "norm2v", "nx"))
    monkeypatch.setattr(r10_hc_rows, "r10_down", _spy(rec, "down", ("mix", "inj")))
    monkeypatch.setattr(r10_hc_rows, "r10_up", _spy(rec, "up", "mixed"))
    monkeypatch.setattr(r10_hc_rows, "r10_down_vec", _spy(rec, "downv", ("mix", "inj")))
    monkeypatch.setattr(r10_hc_rows, "r10_up_vec", _spy(rec, "upv", "mixed"))
    x = SimpleNamespace(dtype=mx.float16, shape=(3, 4 * 2560))
    r10_hc_rows.r10_read_rows(x, None, None, 4, 2560, 320, tg_down=512, tg_up=512)
    assert _tg_of(rec, "down", 7) == [want]
    assert _tg_of(rec, "up", 8) == [want]
    r10_hc_rows.r10_read_vec(x, None, None, 4, 2560, 320, tg_down=512, tg_up=512)
    assert _tg_of(rec, "downv", 7) == [want]
    assert _tg_of(rec, "upv", 8) == [want]
    rec.clear()
    r10_hc_rows.r10_read_rows(x, None, None, 4, 2560, 320)
    assert _tg_of(rec, "down", 7) == [64]
    assert _tg_of(rec, "up", 8) == [256]


@pytest.mark.parametrize(("arch", "topk", "fits"), [
    ("applegpu_g13d", 512, False),
    ("applegpu_g14s", 512, False),
    ("applegpu_g13d", 256, True),
    ("applegpu_g13d", 100, True),
    ("applegpu_g15g", 512, True),
    ("applegpu_g17s", 512, True),
])
def test_selector_width_fits_device(monkeypatch, arch, topk, fits):
    _mock_arch(monkeypatch, arch)
    assert qsa_indexer_select.selector_width_fits_device(topk) is fits


@pytest.mark.parametrize(("arch", "want"), [("applegpu_g13d", False), ("applegpu_g14g", False), ("applegpu_g16s", True)])
def test_qwen4_selector_gates_refuse_512_wide_on_m1_m2(monkeypatch, arch, want):
    # Qwen4 indexer budget 2048 at ratio 4 gives block_topk 512, so WIDTH 512.
    _mock_arch(monkeypatch, arch)
    monkeypatch.setattr(qwen4_exp.mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(qwen4_exp.mx, "default_device", lambda: mx.gpu)
    owner = SimpleNamespace(block_topk=512, ratio=4)
    q = mx.zeros((1, 4, 4, 128), dtype=mx.float16, stream=mx.cpu)
    pooled = mx.zeros((1, 16778, 128), dtype=mx.float16, stream=mx.cpu)
    indexer = qwen4_exp.Qwen4QSAIndexer if hasattr(qwen4_exp, "Qwen4QSAIndexer") else None
    fused = _find_method("_fused_selector_supported")
    prefill = _find_method("_prefill_selector_supported")
    assert indexer is None or fused is getattr(indexer, "_fused_selector_supported")
    assert fused(owner, q, pooled) is want
    assert prefill(owner, q, pooled) is want


def _find_method(name):
    for obj in vars(qwen4_exp).values():
        if isinstance(obj, type) and name in vars(obj):
            return vars(obj)[name]
    raise AssertionError(name)
