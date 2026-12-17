"""
Window -> feature-vector computation.

This module is imported by BOTH the Flink job and the local reference processor so the two
cannot silently diverge. If you change anything here, both paths change together and the
equivalence test in tests/test_equivalence.py must still pass.
"""

from __future__ import annotations

from typing import Any

from common.schema import cm_index, friction_rate


def compute_window(session_id: str, events: list[dict[str, Any]],
                   window_ms: int, t_win_close_ns: int, t_feat_emit_ns: int,
                   history: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Pure function. `events` are the raw payloads assigned to one window of one session.

    `history` holds the session's earlier events (itemid, url_category, is_repeat_view,
    ts_event_ms). When given, the features describe the session so far (history + events);
    the timestamps and event ids still describe this window's events only.

    Timestamp fields carried through for the six-stage latency decomposition:
      min_t_gen_ns / max_t_gen_ns  - earliest / latest event generated in this window
      min_t_seen_ns / max_t_seen_ns- earliest / latest arrival at the stream processor
      t_win_close_ns               - wall clock when the window fired
      t_feat_emit_ns               - wall clock immediately before the feature record is sent
    """
    if not events:
        raise ValueError("empty window")
    feat = (history or []) + events
    n = len(feat)

    distinct_items = len({e["itemid"] for e in feat})
    product_cnt = sum(1 for e in feat if e["url_category"] == "product")
    basket_cnt = sum(1 for e in feat if e["url_category"] == "basket")
    checkout_cnt = sum(1 for e in feat if e["url_category"] == "checkout")
    repeat_view_cnt = sum(int(e.get("is_repeat_view", 0)) for e in feat)

    ts = [e["ts_event_ms"] for e in feat]
    dwell_s = (max(ts) - min(ts)) / 1000.0

    t_gen = [e["t_gen_ns"] for e in events]
    t_seen = [e["t_seen_ns"] for e in events]
    eids = [e["event_id"] for e in events]

    cm = cm_index(n, distinct_items, product_cnt, basket_cnt,
                  checkout_cnt, repeat_view_cnt, dwell_s)

    return {
        "session_id": session_id,
        "window_ms": window_ms,
        "events": n,
        "distinct_items": distinct_items,
        "product_cnt": product_cnt,
        "basket_cnt": basket_cnt,
        "checkout_cnt": checkout_cnt,
        "repeat_view_cnt": repeat_view_cnt,
        "dwell_s": dwell_s,
        "cm": cm,
        "friction_rate": friction_rate(repeat_view_cnt, n),
        "label_converts": int(events[0].get("label_converts", 0)),
        # Unfiltered replay only: the window holds the purchase or an event after it, so its
        # outcome is already observed. Scored for load, left out of training and accuracy.
        "post_purchase": max(int(e.get("post_purchase", 0)) for e in events),
        "first_event_id": min(eids),
        "last_event_id": max(eids),
        "min_t_gen_ns": min(t_gen),
        "max_t_gen_ns": max(t_gen),
        "min_t_seen_ns": min(t_seen),
        "max_t_seen_ns": max(t_seen),
        "t_win_close_ns": t_win_close_ns,
        "t_feat_emit_ns": t_feat_emit_ns,
    }
