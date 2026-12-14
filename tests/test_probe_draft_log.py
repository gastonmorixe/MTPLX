"""CPU-only tests for the opt-in M4 draft log probe (no MLX, no GPU)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

# Load the module by path, so the test does not import mtplx/__init__ (MLX).
_SPEC = importlib.util.spec_from_file_location(
    "probe_draft_log",
    Path(__file__).resolve().parents[1] / "mtplx" / "probe_draft_log.py",
)
pdl = importlib.util.module_from_spec(_SPEC)
sys.modules["probe_draft_log"] = pdl
_SPEC.loader.exec_module(pdl)


class FakeSparse:
    def __init__(self, ids, probs):
        self.token_ids = np.asarray(ids, dtype=np.int64)
        self.probs = np.asarray(probs, dtype=np.float64)

    def probability(self, token):
        hit = np.nonzero(self.token_ids == int(token))[0]
        return float(self.probs[hit[0]]) if hit.size else 0.0


class FakeBatch:
    def __init__(self, rows):
        self.rows = rows

    def probability(self, row, token):
        return self.rows[row].probability(token)


SPEC_KEYS = {
    "launch_id", "request_id", "round_idx", "mode", "temperature", "ctx_pos",
    "n_drafted", "n_accepted", "bonus", "draft_q", "draft_top1", "target_p",
    "target_argmax_eq", "accept_bits",
}


def _read(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x]


def test_unset_env_is_noop(monkeypatch, tmp_path):
    monkeypatch.delenv(pdl.ENV_PATH, raising=False)
    assert pdl.open_from_env() is None
    monkeypatch.setenv(pdl.ENV_PATH, "  ")
    assert pdl.open_from_env() is None
    assert list(tmp_path.iterdir()) == []


def test_sampled_round_fields_and_types(monkeypatch, tmp_path):
    out = tmp_path / "log.jsonl"
    monkeypatch.setenv(pdl.ENV_PATH, str(out))
    monkeypatch.setenv(pdl.ENV_LAUNCH_ID, "cellA")
    log = pdl.open_from_env(temperature=1.0, prompt_len=10)
    drafts = [5, 7, 9]
    q = [FakeSparse([5, 6], [0.8, 0.2]), FakeSparse([7, 8], [0.5, 0.5]),
         FakeSparse([9, 1], [0.3, 0.7])]
    p = FakeBatch([FakeSparse([5], [1.0]), FakeSparse([7, 8], [0.1, 0.9]),
                   FakeSparse([9], [1.0])])
    argmax = {0: 5, 1: 8, 2: 9}
    fields = pdl.collect_mtp_round(
        draft_tokens=drafts, draft_probs=q, draft_confidences=[],
        draft_events=None, temperature=1.0, target_distribution_batch=p,
        target_row_dist=lambda i: None, target_row_argmax=lambda i: argmax[i],
    )
    log.stage(mode="mtp", temperature=1.0, ctx_pos=12, draft_tokens=drafts,
              n_accepted=1, **fields)
    log.flush({"accepted_depths": 1})
    (rec,) = _read(out)
    assert SPEC_KEYS <= set(rec)
    assert rec["launch_id"] == "cellA" and isinstance(rec["request_id"], int)
    assert rec["round_idx"] == 0 and rec["mode"] == "mtp"
    assert rec["temperature"] == 1.0 and rec["ctx_pos"] == 12
    assert rec["n_drafted"] == 3 and rec["n_accepted"] == 1
    assert rec["bonus"] is False
    assert rec["draft_q"] == pytest.approx([0.8, 0.5, 0.3])
    assert rec["draft_top1"] == pytest.approx([0.8, 0.5, 0.7])
    assert rec["target_p"] == pytest.approx([1.0, 0.1, 1.0])
    assert rec["target_argmax_eq"] == [1, 0, 1]
    assert rec["accept_bits"] == [1, 0, None]
    assert all(isinstance(x, float) for x in rec["draft_q"])


def test_greedy_bonus_and_row_fallback(monkeypatch, tmp_path):
    out = tmp_path / "g.jsonl"
    monkeypatch.setenv(pdl.ENV_PATH, str(out))
    log = pdl.open_from_env(temperature=0.0, prompt_len=4)
    dense = np.array([0.1, 0.6, 0.3])
    fields = pdl.collect_mtp_round(
        draft_tokens=[1, 2], draft_probs=[None, None],
        draft_confidences=[None, None],
        draft_events=[{"top1_prob_topk": 0.9}, {"top1_prob_topk": 0.4}],
        temperature=0.0, target_distribution_batch=None,
        target_row_dist=lambda i: dense, target_row_argmax=lambda i: [1, 2][i],
    )
    log.stage(mode="mtp", temperature=0.0, ctx_pos=5, draft_tokens=[1, 2],
              n_accepted=2, **fields)
    log.flush({"bonus_token": 42})
    (rec,) = _read(out)
    assert rec["bonus"] is True and rec["accept_bits"] == [1, 1]
    assert rec["draft_q"] == pytest.approx([0.9, 0.4])  # greedy q == top1
    assert rec["draft_top1"] == rec["draft_q"]
    assert rec["target_p"] == pytest.approx([0.6, 0.3])
    assert rec["target_argmax_eq"] == [1, 1]


def test_zero_drafts_and_copy_round(monkeypatch, tmp_path):
    out = tmp_path / "z.jsonl"
    monkeypatch.setenv(pdl.ENV_PATH, str(out))
    log = pdl.open_from_env(temperature=1.0, prompt_len=100)
    fields = pdl.collect_mtp_round(
        draft_tokens=[], draft_probs=[], draft_confidences=[], draft_events=[],
        temperature=1.0, target_distribution_batch=None,
        target_row_dist=lambda i: None, target_row_argmax=lambda i: 0,
    )
    log.stage(mode="mtp", temperature=1.0, ctx_pos=100, draft_tokens=[],
              n_accepted=0, **fields)
    log.flush({"bonus_token": 3})
    # A context_copy round: no staged record, event carries context_copy.
    log.flush({"context_copy": {"block": 4, "accepted": 2, "at_tokens": 7}})
    # A round with nothing staged and no copy info writes nothing.
    log.flush({"accepted_depths": 0})
    zero, copy = _read(out)
    assert zero["n_drafted"] == 0 and zero["n_accepted"] == 0
    assert zero["bonus"] is True
    for key in ("draft_q", "draft_top1", "target_p", "target_argmax_eq",
                "accept_bits"):
        assert zero[key] == []
    assert copy["mode"] == "copy" and copy["round_idx"] == 1
    assert copy["ctx_pos"] == 107 and copy["n_drafted"] == 4
    assert copy["accept_bits"] == [1, 1, 0, None]
    assert copy["draft_q"] == [None] * 4 and copy["bonus"] is False
