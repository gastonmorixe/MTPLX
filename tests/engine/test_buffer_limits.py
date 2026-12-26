"""The opt-in rule for MLX's command-buffer size: kept in prefill, lifted in decode.

Most tests use a stand-in for the native call. The last group uses the compiled
module and is skipped where it is not built. No test loads a model.
"""

from __future__ import annotations

import json
import threading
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
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(buffer_limits.RULE_ENV, "dynamic")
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
    assert buffer_limits.enable("qwen4_moe")["lifted_outside_prefill"]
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
    buffer_limits.enable("qwen4_moe")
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
        ({"MLX_MAX_MB_PER_BUFFER": "1GB"}, "operator_set:"),
        ({"MTPLX_MLX_COMMAND_BUFFER_MB": "1024"}, "operator_set:"),
        ({"MTPLX_MLX_COMMAND_BUFFER_MB": "1GB"}, "operator_set:"),
        ({"MTPLX_MLX_COMMAND_BUFFER_MB": "off"}, "operator_set:"),
        ({buffer_limits.RULE_ENV: ""}, "off"),
        ({buffer_limits.RULE_ENV: "mlx"}, "off"),
        ({buffer_limits.RULE_ENV: "1"}, "off"),
    ],
)
def test_an_operator_limit_or_no_opt_in_leaves_mlx_alone(monkeypatch, env, reason):
    monkeypatch.setattr(buffer_limits, "_native", lambda: pytest.fail("module was loaded"))
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    report = buffer_limits.enable("qwen4_moe")
    _run_phases()
    assert report["lifted_outside_prefill"] is False
    assert report["reason"].startswith(reason)
    assert buffer_limits.report()["switches"] == 0


def test_a_count_limit_set_by_hand_stays_and_the_size_limit_is_still_dynamic(limits, monkeypatch):
    monkeypatch.setenv("MLX_MAX_OPS_PER_BUFFER", "400")
    limits.ops = 400
    report = buffer_limits.enable("qwen4_moe")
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
    report = buffer_limits.enable("qwen4_moe")
    _run_phases()
    assert report["lifted_outside_prefill"] is False
    assert report["reason"] == reason
    assert buffer_limits.report()["switches"] == 0


def test_the_engine_switch_off_never_loads_the_native_module(monkeypatch):
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    monkeypatch.setattr(engine_runtime, "available", lambda: pytest.fail("module was loaded"))
    assert buffer_limits.enable("qwen4_moe")["reason"] == "native_module_unavailable"


def test_a_second_load_keeps_mlx_s_own_value(limits):
    buffer_limits.enable("qwen4_moe")
    with attention_phase("decode_verify"):
        pass
    # MLX now reports the lifted number. It must not become the prefill limit.
    assert buffer_limits.enable("qwen4_moe")["mlx_mb"] == 50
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


def _health(runtime):
    from mtplx.server.openai import _qwen4_install_reports

    return _qwen4_install_reports(SimpleNamespace(runtime=runtime))


def test_a_qwen4_moe_load_opts_in_and_health_shows_the_live_state(limits, monkeypatch, tmp_path):
    runtime = _load(monkeypatch, tmp_path, json.loads(CONFIG.read_text()))
    assert runtime.qwen4_buffer_rule_report["lifted_outside_prefill"]
    with attention_phase("decode_verify"):
        pass
    shown = _health(runtime)["buffer_rule"]
    assert shown["lifted_now"] and shown["switches"] == 1


def test_with_nothing_set_a_qwen4_moe_load_is_as_before(monkeypatch, tmp_path):
    monkeypatch.delenv(buffer_limits.RULE_ENV)
    monkeypatch.setattr(engine_runtime, "_load", lambda: pytest.fail("module was loaded"))
    runtime = _load(monkeypatch, tmp_path, json.loads(CONFIG.read_text()))
    _run_phases()
    assert not hasattr(runtime, "qwen4_buffer_rule_report")
    assert "buffer_rule" not in _health(runtime)
    assert buffer_limits.report()["switches"] == 0


@pytest.mark.parametrize("model_type", ["qwen4_exp", "qwen4_exp_text", "llama"])
def test_no_other_model_opts_in(limits, monkeypatch, tmp_path, model_type):
    runtime = _load(monkeypatch, tmp_path, {"model_type": model_type})
    assert not hasattr(runtime, "qwen4_buffer_rule_report")
    assert buffer_limits.report()["reason"] == "not_asked"


def test_another_model_in_the_same_process_gets_mlx_s_limit(limits, monkeypatch, tmp_path):
    _load(monkeypatch, tmp_path, json.loads(CONFIG.read_text()))
    with attention_phase("decode_verify"):
        assert limits.mb == LIFTED
    _load(monkeypatch, tmp_path, {"model_type": "llama"})
    assert limits.mb == 50
    with attention_phase("decode_verify"):
        assert limits.mb == 50


# --------------------------------------- the end of a generation, and images


class _Stop(Exception):
    pass


def _generate(kind, token_callback):
    """A real generation loop over a scripted model with no weights."""

    from mtplx import generation
    from mtplx.sampling import SamplerConfig
    from tests.test_loop_guard import _cyclic_runtime, _CyclicModel, _CyclicMTPModel

    args = {
        "max_tokens": 12,
        "sampler": SamplerConfig(temperature=0.6, top_p=0.95, top_k=4),
        "stop_token_ids": set(),
        "token_callback": token_callback,
    }
    if kind == "ar":
        return generation.generate_ar(_cyclic_runtime(_CyclicModel()), [0], **args)
    return generation.generate_mtpk(
        _cyclic_runtime(_CyclicMTPModel()), [0], speculative_depth=2,
        mtp_history_policy="committed", verify_strategy="batched", **args,
    )


@pytest.mark.parametrize("stop", [False, True])
@pytest.mark.parametrize("kind", ["ar", "mtpk"])
def test_mlx_s_limit_is_back_when_a_generation_ends_or_is_stopped(limits, kind, stop):
    buffer_limits.enable("qwen4_moe")
    seen = []

    def on_tokens(_tokens):
        seen.append(limits.mb)
        if stop and limits.mb == LIFTED:
            raise _Stop

    if stop:
        with pytest.raises(_Stop):
            _generate(kind, on_tokens)
    else:
        _generate(kind, on_tokens)
    assert LIFTED in seen  # the loop did run with the lifted limit
    assert limits.mb == 50
    assert not buffer_limits.report()["lifted_now"]


def test_every_generation_entry_point_gives_the_limit_back(limits):
    from mtplx import batched_decode, generation

    for fn in (
        generation.generate_ar,
        generation.generate_mtp1,
        generation.generate_mtpk,
        generation.generate_mtpa,
        batched_decode.generate_greedy_batched,
    ):
        buffer_limits.enable("qwen4_moe")
        with attention_phase("decode_verify"):
            pass
        assert limits.mb == LIFTED
        with pytest.raises(TypeError):
            fn()
        assert limits.mb == 50, fn.__name__


def test_the_vision_tower_runs_with_mlx_s_limit_beside_a_decode(limits, monkeypatch, tmp_path):
    import mlx.core as mx

    from mtplx.server import openai

    (tmp_path / "preprocessor_config.json").write_text("{}")
    spec = SimpleNamespace(model_type="qwen4_moe", image_token_id=9)
    monkeypatch.setattr(openai, "_server_vision_spec", lambda _state: spec)
    monkeypatch.setattr(openai, "_vision_positions", lambda *_: (None, 0, None))
    in_tower, go_on, seen = threading.Event(), threading.Event(), []

    def tower(*_args, **_kwargs):
        seen.append(limits.mb)
        in_tower.set()
        assert go_on.wait(10)
        seen.append(limits.mb)
        return mx.zeros((1, 4)), 1, (1, 2, 2)

    monkeypatch.setattr(openai, "_vision_rows_for_image", tower)
    state = SimpleNamespace(args=SimpleNamespace(model=str(tmp_path)))
    buffer_limits.enable("qwen4_moe")
    with attention_phase("decode_verify"):
        assert limits.mb == LIFTED
    worker = threading.Thread(
        target=openai._materialize_vision_splice, args=(state, [b"image"], [1, 9, 2])
    )
    worker.start()
    assert in_tower.wait(10)
    with attention_phase("decode_verify"):
        assert limits.mb == 50  # the next round must not lift it under the tower
    go_on.set()
    worker.join(10)
    assert seen == [50, 50]
    with attention_phase("decode_verify"):
        assert limits.mb == LIFTED


def test_a_released_runtime_gives_the_limit_back_and_a_new_load_can_opt_in(limits, monkeypatch):
    from fastapi.testclient import TestClient

    from mtplx.benchmarks.runners import aime
    from mtplx.server import openai
    from tests.test_server_openai import _fake_state

    async def no_run(**_kwargs):
        raise aime.ConcurrentRunError("other")

    monkeypatch.setattr(aime, "start_run", no_run)
    state = _fake_state()
    buffer_limits.enable("qwen4_moe")
    with attention_phase("decode_verify"):
        pass
    TestClient(openai.create_app(state)).post(
        "/v1/mtplx/benchmarks/aime/start", json={"question_process_isolation": "per_question"}
    )
    assert state.runtime is None
    assert limits.mb == 50
    assert buffer_limits.report()["reason"] == "disabled"
    with attention_phase("decode_verify"):
        assert limits.mb == 50
    assert buffer_limits.enable("qwen4_moe")["lifted_outside_prefill"]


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
    buffer_limits.enable("qwen4_moe")
    with attention_phase("decode_verify"):
        assert native()[:2] == (ops, LIFTED)
        got = step()
    with attention_phase("prefill"):
        assert native()[:2] == (ops, mb)
    assert mx.array_equal(want, got).item()
