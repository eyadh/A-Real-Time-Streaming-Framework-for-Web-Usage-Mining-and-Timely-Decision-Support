"""
Online inference + rule-based decision, shared by Variant A (embedded in Flink) and
Variant B (external service) so the two variants differ ONLY in deployment topology.
That is the whole point of the comparison; if the logic differed the comparison is void.

Learning protocol: delayed-label prequential (test-then-train with a lag).
  1. predict on the incoming feature vector  -> prob_high_intent
  2. push (x, y) onto a FIFO
  3. once the FIFO exceeds LABEL_DELAY entries, pop the oldest and learn from it

The lag models the fact that in production you do not know whether a session converted at
the moment you must decide whether to intervene. LABEL_DELAY=0 is measurable but dishonest;
do not report it.

ADWIN monitors the prequential 0/1 error stream, which is the standard construction. It is
NOT monitoring the raw feature distribution.
"""

from __future__ import annotations

from typing import Any

from common.schema import MODEL_FEATURES, select_action


def to_x(rec: dict[str, Any]) -> dict[str, float]:
    return {k: float(rec[k]) for k in MODEL_FEATURES}


class DriftCounter:
    """River's ADWIN.n_detections does NOT increment (verified empirically on 0.26.1 and on the
    pinned 0.21.2); relying on it yields a column of zeros. Count detections ourselves."""

    __slots__ = ("n",)

    def __init__(self):
        self.n = 0


class LabelBuffer:
    """Releases a record's label once it is observable, not after a fixed number of records:
    when the session's purchase is seen (a post-purchase record of the session arrives; only
    the unfiltered replay contains one) or when the session has been idle for timeout_ns of
    processing time. The replay compresses dataset time, so the 30-min session timeout is
    floored at two windows: a session that continues into the next window is never released
    while it is still open."""

    def __init__(self, timeout_s: float):
        from collections import OrderedDict
        self.timeout_ns = int(timeout_s * 1e9)
        self.open: "OrderedDict[str, list]" = OrderedDict()   # session -> [last_seen, [(x, y)]]

    def add(self, sid: str, x, y: int, now: int, purchase_seen: bool) -> list:
        if purchase_seen:                       # the outcome is observed now
            return [(xx, 1) for xx, _ in self.open.pop(sid, [0, []])[1]]
        entry = self.open.pop(sid, [now, []])
        entry[0] = now
        entry[1].append((x, y))
        self.open[sid] = entry                  # most recently seen at the end
        return self.expired(now)

    def expired(self, now: int) -> list:
        out = []
        while self.open:
            sid, (seen, items) = next(iter(self.open.items()))
            if now - seen < self.timeout_ns:
                break
            self.open.popitem(last=False)
            out += items
        return out


def infer_and_decide(model, adwin, pending, rec: dict[str, Any],
                     label_delay: int, counter: "DriftCounter | None" = None) -> dict[str, Any]:
    import time

    t_infer_start = time.monotonic_ns()
    x = to_x(rec)

    proba = model.predict_proba_one(x)
    prob = float(proba.get(1, 0.0)) if proba else 0.0

    y = int(rec.get("label_converts", 0))
    post = bool(rec.get("post_purchase", 0))   # an observed outcome is not a prediction target
    if isinstance(pending, LabelBuffer):
        ready = pending.add(rec["session_id"], None if post else x, y, t_infer_start, post)
        ready = [(xx, yy) for xx, yy in ready if xx is not None]
    else:   # fixed lag of label_delay records (the first submission's protocol)
        if not post:
            pending.append((x, y))
        ready = [pending.pop(0)] if len(pending) > label_delay else []

    drift_detected = False
    trained = 0
    for x_old, y_old in ready:
        p_old = model.predict_proba_one(x_old)
        yhat = 1 if (p_old and p_old.get(1, 0.0) >= 0.5) else 0
        adwin.update(int(yhat != y_old))
        if adwin.drift_detected:
            drift_detected = True
            if counter is not None:
                counter.n += 1
        model.learn_one(x_old, y_old)
        trained += 1

    t_infer_done = time.monotonic_ns()

    # Observed within-window friction. Named risk_friction for schema compatibility with the
    # paper's Table 7; it is an OBSERVED rate, not an estimated probability. Paper 3 replaces
    # this with a learned estimator. Do not describe it as a prediction.
    risk = float(rec.get("friction_rate", 0.0))
    action = select_action(prob, risk, float(rec.get("cm", 0.0)))

    out = dict(rec)
    out.update({
        "prob_high_intent": prob,
        "risk_friction": risk,
        "drift_detected": drift_detected,
        "adwin_width": int(adwin.width),
        "adwin_n_detections": int(counter.n) if counter is not None else -1,
        "action": action,
        "trained": trained,
        "label_delay": label_delay,
        "t_infer_start_ns": t_infer_start,
        "t_infer_done_ns": t_infer_done,
        "t_dec_emit_ns": time.monotonic_ns(),
    })
    return out


def new_pending(window_s: float):
    """LABEL_RELEASE=signal (default): LabelBuffer; positional: the fixed record lag."""
    import os
    if os.environ.get("LABEL_RELEASE", "signal") == "positional":
        return []
    return LabelBuffer(float(os.environ.get("LABEL_TIMEOUT_S", max(2 * window_s, 2.0))))


def build_model(seed: int = 42):
    from river import compose, drift, tree
    from river.preprocessing import StandardScaler

    model = compose.Pipeline(
        StandardScaler(),
        tree.HoeffdingAdaptiveTreeClassifier(grace_period=200, delta=1e-7, seed=seed),
    )
    return model, drift.ADWIN(delta=0.002), DriftCounter()
