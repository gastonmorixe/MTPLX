"""Opt-in per-round draft log for the M4 stop-rule replay (local probe only).

Set ``MTPLX_PROBE_DRAFT_LOG=/path/file.jsonl`` to write one JSONL line per
verify round. When the variable is unset, ``open_from_env`` returns None and
the decode loop does no extra work: every hook in ``generation.py`` is behind
an ``if _probe_log is not None`` check, and no array is pulled to the host.

Optional: ``MTPLX_PROBE_LAUNCH_ID`` names the cell (default: a random id per
process). ``request_id`` is a per-process counter.

Fields (spec: benchmarks/m4-draft-log-spec.md): launch_id, request_id,
round_idx, mode, temperature, ctx_pos, n_drafted, n_accepted, bonus,
draft_q, draft_top1, target_p, target_argmax_eq, accept_bits.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import threading
import uuid
from typing import Any, Sequence

ENV_PATH = "MTPLX_PROBE_DRAFT_LOG"
ENV_LAUNCH_ID = "MTPLX_PROBE_LAUNCH_ID"

_PROCESS_LAUNCH_ID = uuid.uuid4().hex[:12]
_REQUEST_COUNTER = itertools.count()
_WRITE_LOCK = threading.Lock()


def probe_log_path() -> str | None:
    raw = (os.environ.get(ENV_PATH) or "").strip()
    return raw or None


def _num(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def dist_probability(dist: Any, token: int) -> float | None:
    """p(token) from a SparseDistribution, a dense vector, or None."""
    if dist is None:
        return None
    probability = getattr(dist, "probability", None)
    if callable(probability):
        return _num(probability(int(token)))
    try:
        return _num(dist[int(token)])
    except (IndexError, TypeError, KeyError):
        return None


def dist_top1(dist: Any) -> float | None:
    """Max probability of a SparseDistribution or a dense vector."""
    if dist is None:
        return None
    probs = getattr(dist, "probs", dist)
    try:
        return _num(max(float(x) for x in probs))
    except (TypeError, ValueError):
        return None


def build_round_record(
    *,
    launch_id: str,
    request_id: int,
    round_idx: int,
    mode: str,
    temperature: float,
    ctx_pos: int,
    draft_tokens: Sequence[int],
    n_accepted: int,
    bonus: bool,
    draft_q: Sequence[float | None],
    draft_top1: Sequence[float | None],
    target_p: Sequence[float | None],
    target_argmax_eq: Sequence[int | None],
) -> dict[str, Any]:
    """Pure builder: plain Python values in, one spec record out."""
    n = len(draft_tokens)
    n_acc = max(0, min(int(n_accepted), n))

    def _pad(values: Sequence[Any], conv) -> list[Any]:
        out = [conv(values[i]) if i < len(values) else None for i in range(n)]
        return out

    # accept bits: 1 for the accepted prefix, 0 for the first rejected
    # position, null for positions the verifier never reached.
    accept_bits: list[int | None] = [None] * n
    for i in range(n_acc):
        accept_bits[i] = 1
    if n_acc < n:
        accept_bits[n_acc] = 0
    return {
        "launch_id": str(launch_id),
        "request_id": int(request_id),
        "round_idx": int(round_idx),
        "mode": str(mode),
        "temperature": float(temperature),
        "ctx_pos": int(ctx_pos),
        "n_drafted": n,
        "n_accepted": n_acc,
        "bonus": bool(bonus),
        "draft_tokens": [int(t) for t in draft_tokens],
        "draft_q": _pad(draft_q, _num),
        "draft_top1": _pad(draft_top1, _num),
        "target_p": _pad(target_p, _num),
        "target_argmax_eq": _pad(
            target_argmax_eq, lambda v: None if v is None else int(bool(v))
        ),
        "accept_bits": accept_bits,
    }


class DraftRoundLog:
    """One request. ``stage`` holds the record until the round is emitted, so
    the bonus flag (sampled after the accept walk) is known at write time."""

    def __init__(
        self,
        path: str,
        *,
        launch_id: str,
        request_id: int,
        temperature: float = 0.0,
        prompt_len: int = 0,
    ) -> None:
        self.path = path
        self.temperature = float(temperature)
        self.prompt_len = int(prompt_len)
        self.launch_id = launch_id
        self.request_id = request_id
        self.round_idx = 0
        self._pending: dict[str, Any] | None = None
        # Self-check: staged records lost before a flush, and logged tokens.
        self.dropped = 0
        self.logged_tokens = 0

    def stage(self, **fields: Any) -> None:
        fields.setdefault("bonus", False)
        if self._pending is not None:
            self.dropped += 1
        self._pending = build_round_record(
            launch_id=self.launch_id,
            request_id=self.request_id,
            round_idx=self.round_idx,
            **fields,
        )

    def stage_copy(
        self, *, temperature: float, ctx_pos: int, block: int, accepted: int
    ) -> None:
        """A context_copy round: no drafter q and no host p, so the
        distribution fields are null. Tagged mode "copy"."""
        self._pending = build_round_record(
            launch_id=self.launch_id,
            request_id=self.request_id,
            round_idx=self.round_idx,
            mode="copy",
            temperature=temperature,
            ctx_pos=ctx_pos,
            draft_tokens=[0] * int(block),
            n_accepted=int(accepted),
            bonus=False,
            draft_q=[],
            draft_top1=[],
            target_p=[],
            target_argmax_eq=[],
        )
        self._pending["draft_tokens"] = None

    def flush(self, event: dict | None = None) -> None:
        """Write the staged record (if any). Called from emit_round."""
        record = self._pending
        self._pending = None
        if record is None and isinstance(event, dict):
            cc = event.get("context_copy")
            if isinstance(cc, dict) and "block" in cc:
                at_tokens = cc.get("at_tokens")
                self.stage_copy(
                    temperature=self.temperature,
                    ctx_pos=(
                        self.prompt_len + int(at_tokens) if at_tokens is not None else -1
                    ),
                    block=int(cc.get("block", 0) or 0),
                    accepted=int(cc.get("accepted", 0) or 0),
                )
                record = self._pending
                self._pending = None
        if record is None:
            return
        if isinstance(event, dict) and record["mode"] != "copy":
            record["bonus"] = event.get("bonus_token") is not None
        self.round_idx += 1
        # Tokens that the round commits: accepted drafts + 1 (primary, or the
        # bonus/correction that becomes the next primary).
        self.logged_tokens += int(record["n_accepted"]) + 1
        self._write(record)

    def finish(self, *, committed_tokens: int, verify_calls: int | None = None) -> None:
        """Write the per-request self-check line (mode "summary"). A replay
        compares logged_tokens with committed_tokens. verify_calls is INFO
        only (counted in lane rounds, not per MTP verify round). logged_tokens
        can be up to depth above committed_tokens when a round is cut."""
        if self._pending is not None:
            self.dropped += 1
            self._pending = None
        self._write({
            "launch_id": str(self.launch_id),
            "request_id": int(self.request_id),
            "mode": "summary",
            "temperature": self.temperature,
            "prompt_len": self.prompt_len,
            "committed_tokens": int(committed_tokens),
            "verify_calls": None if verify_calls is None else int(verify_calls),
            "logged_rounds": int(self.round_idx),
            "logged_tokens": int(self.logged_tokens),
            "dropped_staged": int(self.dropped),
        })

    def _write(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, separators=(",", ":"))
        with _WRITE_LOCK, open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def open_from_env(*, temperature: float = 0.0, prompt_len: int = 0) -> DraftRoundLog | None:
    path = probe_log_path()
    if path is None:
        return None
    launch_id = (os.environ.get(ENV_LAUNCH_ID) or "").strip() or _PROCESS_LAUNCH_ID
    return DraftRoundLog(
        path,
        launch_id=launch_id,
        request_id=next(_REQUEST_COUNTER),
        temperature=temperature,
        prompt_len=prompt_len,
    )


def collect_mtp_round(
    *,
    draft_tokens: Sequence[int],
    draft_probs: Sequence[Any],
    draft_confidences: Sequence[float | None],
    draft_events: Sequence[dict] | None,
    temperature: float,
    target_distribution_batch: Any,
    target_row_dist: Any,
    target_row_argmax: Any,
) -> dict[str, list[Any]]:
    """Gather draft_q, draft_top1, target_p and target_argmax_eq.

    ``target_row_dist(i)`` returns the shaped target distribution of verify
    row i (host); ``target_row_argmax(i)`` returns the target argmax token.
    Both are callables so this module needs no MLX import.
    """
    q_out: list[float | None] = []
    top1_out: list[float | None] = []
    p_out: list[float | None] = []
    eq_out: list[int | None] = []
    greedy = temperature <= 0
    for i, tok in enumerate(draft_tokens):
        dq = draft_probs[i] if i < len(draft_probs) else None
        q = dist_probability(dq, tok)
        top1 = dist_top1(dq)
        if q is None and i < len(draft_confidences):
            q = _num(draft_confidences[i])
        if top1 is None and draft_events is not None and i < len(draft_events):
            top1 = _num(draft_events[i].get("top1_prob_topk"))
        if greedy:
            # Greedy: the proposal is the drafter argmax, so q equals top1.
            if q is None:
                q = top1
            if top1 is None:
                top1 = q
        q_out.append(q)
        top1_out.append(top1)
        p: float | None = None
        if target_distribution_batch is not None:
            try:
                p = _num(target_distribution_batch.probability(i, int(tok)))
            except Exception:  # noqa: BLE001 - probe never breaks decode
                p = None
        if p is None:
            try:
                p = dist_probability(target_row_dist(i), tok)
            except Exception:  # noqa: BLE001
                p = None
        p_out.append(p)
        try:
            eq_out.append(int(int(target_row_argmax(i)) == int(tok)))
        except Exception:  # noqa: BLE001
            eq_out.append(None)
    return {
        "draft_q": q_out,
        "draft_top1": top1_out,
        "target_p": p_out,
        "target_argmax_eq": eq_out,
    }
