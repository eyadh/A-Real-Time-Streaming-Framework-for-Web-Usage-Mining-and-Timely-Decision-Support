"""
Shared schema + Customer Merit (CM) Index definition for the RTBI testbed.

IMPORTANT PROVENANCE NOTE (keep this in the paper):
  RetailRocket events.csv provides only: timestamp, visitorid, event, itemid, transactionid.
  It does NOT provide sessions, URL categories, or error events. Everything below that is
  derived is marked DERIVED and must be disclosed in the paper's data section.
"""

from __future__ import annotations

# --- Kafka topics -----------------------------------------------------------
TOPIC_RAW = "clickstream_raw"
TOPIC_FEATURES = "clickstream_features"
TOPIC_DECISIONS = "decisions"

# --- Sessionization (DERIVED) ----------------------------------------------
SESSION_TIMEOUT_S = 30 * 60  # 30 min inactivity, the de-facto web-analytics standard

# --- Funnel mapping (DERIVED) ----------------------------------------------
# RetailRocket event -> url_category in the paper's Table 5 vocabulary.
EVENT_TO_CATEGORY = {
    "view": "product",
    "addtocart": "basket",
    "transaction": "checkout",
}

# --- Feature vector field order (stable; Paper 2 depends on this) -----------
FEATURE_FIELDS = [
    "events",
    "distinct_items",
    "product_cnt",
    "basket_cnt",
    "checkout_cnt",
    "repeat_view_cnt",
    "dwell_s",
    "cm",
]

# Features actually fed to the online learner.
# checkout_cnt is EXCLUDED: sessions are truncated at first transaction (see prep),
# so it is structurally zero and carries no signal. It is retained in the schema for
# production-deployment compatibility, where checkout != conversion.
MODEL_FEATURES = [
    "events",
    "distinct_items",
    "product_cnt",
    "basket_cnt",
    "repeat_view_cnt",
    "dwell_s",
    "cm",
]

# --- CM Index ---------------------------------------------------------------
# Customer Merit Index, v1 (heuristic).
#
# CM = 100 * B * (1 - PENALTY_W * friction_rate)
#   B = w_vol*sat(events/K_EVENTS)
#     + w_bre*sat(distinct_items/K_ITEMS)
#     + w_fun*funnel_progress
#     + w_dwe*sat(dwell_s/K_DWELL)
#
# funnel_progress: 0.0 product-only, 0.5 reached basket, 1.0 reached checkout
# friction_rate  : repeat_view_cnt / max(events, 1)
#
# These weights are a STATED DESIGN CHOICE for Paper 1, not an empirical result.
# Construct validity (predictive power, stability, sensitivity to weights) is the
# subject of Paper 3. Say exactly this in the paper; do not overclaim.
CM_W_VOLUME = 0.25
CM_W_BREADTH = 0.20
CM_W_FUNNEL = 0.35
CM_W_DWELL = 0.20
CM_PENALTY_W = 0.50

CM_K_EVENTS = 10.0
CM_K_ITEMS = 5.0
CM_K_DWELL = 120.0  # seconds

CM_VERSION = "cm-v1"


def _sat(x: float) -> float:
    """Saturating normalizer, clipped to [0, 1]."""
    if x <= 0.0:
        return 0.0
    return 1.0 if x >= 1.0 else x


def funnel_progress(product_cnt: int, basket_cnt: int, checkout_cnt: int) -> float:
    if checkout_cnt > 0:
        return 1.0
    if basket_cnt > 0:
        return 0.5
    return 0.0


def cm_index(
    events: int,
    distinct_items: int,
    product_cnt: int,
    basket_cnt: int,
    checkout_cnt: int,
    repeat_view_cnt: int,
    dwell_s: float,
) -> float:
    """Customer Merit Index in [0, 100]. Pure function; no I/O, no global state."""
    if events <= 0:
        return 0.0

    base = (
        CM_W_VOLUME * _sat(events / CM_K_EVENTS)
        + CM_W_BREADTH * _sat(distinct_items / CM_K_ITEMS)
        + CM_W_FUNNEL * funnel_progress(product_cnt, basket_cnt, checkout_cnt)
        + CM_W_DWELL * _sat(dwell_s / CM_K_DWELL)
    )
    friction_rate = repeat_view_cnt / events
    score = 100.0 * base * (1.0 - CM_PENALTY_W * _sat(friction_rate))
    return max(0.0, min(100.0, score))


def friction_rate(repeat_view_cnt: int, events: int) -> float:
    if events <= 0:
        return 0.0
    return _sat(repeat_view_cnt / events)


# --- Rule-based action mapping (paper Table 8) ------------------------------
# Thresholds are STATED DESIGN CHOICES for Paper 1. Cost-asymmetric derivation of
# optimal thresholds is Paper 3's contribution.
ACTION_TAU_HIGH = 0.70   # prob_high_intent
ACTION_TAU_MED = 0.40
ACTION_TAU_FRICTION = 0.50
ACTION_TAU_CM = 50.0


def select_action(prob_high_intent: float, risk_friction: float, cm: float) -> str:
    if prob_high_intent >= ACTION_TAU_HIGH and cm >= ACTION_TAU_CM:
        return "fast_checkout_offer"
    if risk_friction >= ACTION_TAU_FRICTION:
        return "help_popup"
    if prob_high_intent >= ACTION_TAU_MED:
        return "high_intent_nudge"
    return "no_action"
