"""MLX's command-buffer size rule: kept in prefill, lifted in decode (Qwen4).

Most tests use a stand-in for the native call. The last group uses the compiled
module and is skipped where it is not built. No test loads a model.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mtplx import runtime as mtplx_runtime
from mtplx.attention_context import attention_phase
from mtplx.engine import buffer_limits
from mtplx.engine import runtime as engine_runtime

LIFTED = buffer_limits.LIFTED_MB
CONFIG = Path(__file__).parents[1] / "fixtures" / "qwen4_moe" / "config.json"


class FakeLimits:
    """MLX's two limits behind the native module's call."""

    def __init__(self, ops=50, mb=50, settable=True):
        self.ops, self.mb, self.settable = ops, mb, settable
        self.writes = []

    def __call__(self, ops=0, mb=0):
        before = (self.ops, self.mb, self.settable)
        if self.settable and (ops > 0 or mb > 0):
            self.writes.append((ops, mb))
            self.ops, self.mb = ops or self.ops, mb or self.mb
        return before


@pytest.fixture(autouse=True)
def _clean_rule(monkeypatch):
    for name in (
        "MLX_MAX_OPS_PER_BUFFER",
        "MLX_MAX_MB_PER_BUFFER",
        "MTPLX_MLX_COMMAND_BUFFER_MB",
        "MTPLX_NATIVE_ENGINE",
        buffer_limits.ROLLBACK_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    saved = dict(buffer_limits._STATE)
    fresh = {"on": False, "reason": "not_asked", "mlx_mb": None, "ops": None,
             "prefill_depth": 0, "lifted": False, "switches": 0, "set": None}
    buffer_limits._STATE.update(fresh)
    yield
    buffer_limits.disable()
    buffer_limits._STATE.update(saved)


@pytest.fixture
def limits(monkeypatch):
    fake = FakeLimits()
    monkeypatch.setattr(buffer_limits, "_native", lambda: fake)
    return fake


def _run_phases():
    for phase in ("prefill", "decode_verify", "prefill", "ar_decode"):
        with attention_phase(phase):
            pass


def test_nothing_changes_until_a_runtime_asks(limits):
    _run_phases()
    assert limits.writes == []
    assert buffer_limits.report()["reason"] == "not_asked"


def test_phases_move_the_size_limit_and_never_the_count_limit(limits):
    assert buffer_limits.enable("qwen4")["lifted_outside_prefill"]
    assert limits.writes == []  # the first work is a prefill
    with attention_phase("prefill"):
        assert limits.mb == 50
    assert limits.mb == 50  # the chunk is evaluated after its block
    with attention_phase("decode_verify"):
        assert limits.mb == LIFTED
    with attention_phase("postcommit"):
        assert limits.mb == LIFTED
    with attention_phase("prefill"):
        assert limits.mb == 50
        with attention_phase("decode_verify"):
            assert limits.mb == 50  # still inside a prefill
    with attention_phase("ar_decode"):
        assert limits.mb == LIFTED
    assert limits.writes == [(0, LIFTED), (0, 50), (0, LIFTED)]
    assert limits.ops == 50


def test_a_prefill_that_fails_does_not_block_the_next_decode(limits):
    buffer_limits.enable("qwen4")
    with pytest.raises(RuntimeError), attention_phase("prefill"):
        raise RuntimeError("stopped")
    assert limits.mb == 50
    with attention_phase("decode_verify"):
        assert limits.mb == LIFTED


@pytest.mark.parametrize(
    "env, reason",
    [
        ({"MLX_MAX_MB_PER_BUFFER": "400"}, "operator_set:"),
        ({"MLX_MAX_OPS_PER_BUFFER": "400", "MLX_MAX_MB_PER_BUFFER": "400"}, "operator_set:"),
        ({"MTPLX_MLX_COMMAND_BUFFER_MB": "1024"}, "operator_set:"),
        ({buffer_limits.ROLLBACK_ENV: "mlx"}, "rollback:"),
    ],
)
def test_the_operator_and_the_rollback_leave_mlx_alone(monkeypatch, env, reason):
    monkeypatch.setattr(buffer_limits, "_native", lambda: pytest.fail("module was loaded"))
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    report = buffer_limits.enable("qwen4")
    _run_phases()
    assert report["lifted_outside_prefill"] is False
    assert report["reason"].startswith(reason)
    assert buffer_limits.report()["switches"] == 0


def test_a_count_limit_set_by_hand_stays_and_the_size_limit_is_still_dynamic(limits, monkeypatch):
    monkeypatch.setenv("MLX_MAX_OPS_PER_BUFFER", "400")
    limits.ops = 400
    report = buffer_limits.enable("qwen4")
    assert report["lifted_outside_prefill"] and report["ops"] == 400
    with attention_phase("decode_verify"):
        assert (limits.ops, limits.mb) == (400, LIFTED)
    with attention_phase("prefill"):
        assert (limits.ops, limits.mb) == (400, 50)


@pytest.mark.parametrize(
    "native, reason",
    [(None, "native_module_unavailable"), (FakeLimits(settable=False), "place_not_proven")],
)
def test_no_usable_native_call_leaves_mlx_alone(monkeypatch, native, reason):
    monkeypatch.setattr(buffer_limits, "_native", lambda: native)
    report = buffer_limits.enable("qwen4")
    _run_phases()
    assert report["lifted_outside_prefill"] is False
    assert report["reason"] == reason
    assert buffer_limits.report()["switches"] == 0


def test_the_engine_switch_off_never_loads_the_native_module(monkeypatch):
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    monkeypatch.setattr(engine_runtime, "available", lambda: pytest.fail("module was loaded"))
    assert buffer_limits.enable("qwen4")["reason"] == "native_module_unavailable"


def test_a_second_load_keeps_mlx_s_own_value(limits):
    buffer_limits.enable("qwen4")
    with attention_phase("decode_verify"):
        pass
    # MLX now reports the lifted number. It must not become the prefill limit.
    assert buffer_limits.enable("qwen4")["mlx_mb"] == 50
    with attention_phase("prefill"):
        assert limits.mb == 50


# ------------------------------------------------- the load path and /health


def _load(monkeypatch, tmp_path, config):
    """The real ``runtime.load`` with a stand-in for the model."""

    (tmp_path / "config.json").write_text(json.dumps(config))
    monkeypatch.setattr(
        mtplx_runtime, "_load_base_model", lambda *_: (SimpleNamespace(), SimpleNamespace())
    )
    for name in ("MTPLX_QWEN4_FIXED_M4_VERIFY", "MTPLX_QWEN4_M4_STAGE3"):
        monkeypatch.setenv(name, "0")
    return mtplx_runtime.load(tmp_path, mtp=False)


def test_a_qwen4_load_enables_the_rule_and_health_shows_the_live_state(
    limits, monkeypatch, tmp_path
):
    from mtplx.server.openai import _qwen4_install_reports

    runtime = _load(monkeypatch, tmp_path, json.loads(CONFIG.read_text()))
    assert runtime.qwen4_buffer_rule_report["lifted_outside_prefill"]
    with attention_phase("decode_verify"):
        pass
    shown = _qwen4_install_reports(SimpleNamespace(runtime=runtime))["buffer_rule"]
    assert shown["lifted_now"] and shown["switches"] == 1


def test_another_family_does_not_enable_the_rule(limits, monkeypatch, tmp_path):
    runtime = _load(monkeypatch, tmp_path, {"model_type": "llama"})
    assert not hasattr(runtime, "qwen4_buffer_rule_report")
    assert buffer_limits.report()["reason"] == "not_asked"


# ------------------------------------------------------ the compiled module


@pytest.fixture
def native():
    if not engine_runtime.available():
        pytest.skip(f"native engine unavailable: {engine_runtime.unavailable()}")
    call = engine_runtime.native_module().command_buffer_limits
    before = call()
    yield call
    buffer_limits.disable()
    call(*before[:2])


def test_native_both_limits_can_be_set_while_the_process_runs(native):
    ops, mb, settable = native()
    assert settable
    native(ops + 3, 0)
    assert native()[:2] == (ops + 3, mb)
    native(0, mb + 7)
    assert native()[:2] == (ops + 3, mb + 7)


def test_native_rule_follows_the_phases_and_changes_no_value(native):
    import mlx.core as mx

    ops, mb, _ = native()
    big = mx.random.normal((1 << 20,), key=mx.random.key(3))

    def step():
        out = mx.zeros((64,))
        for i in range(40):
            out = out + mx.sum(big[i : i + 64]) * 0.001
        mx.eval(out)
        return out

    want = step()
    buffer_limits.enable("qwen4")
    with attention_phase("decode_verify"):
        assert native()[:2] == (ops, LIFTED)
        got = step()
    with attention_phase("prefill"):
        assert native()[:2] == (ops, mb)
    assert mx.array_equal(want, got).item()
