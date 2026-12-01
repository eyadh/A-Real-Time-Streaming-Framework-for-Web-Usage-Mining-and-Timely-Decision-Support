#!/usr/bin/env python3
"""Session-so-far features: scoring a session event by event with its history must end at the
features of the whole session, and no history must leave compute_window unchanged.

  docker run --rm -v "$PWD":/app -v "$PWD/data":/data -w /app rtbi/app:local \
    python tests/test_history.py /data/prepped/replay.parquet
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.windowing import compute_window  # noqa: E402

HIST = ("itemid", "url_category", "is_repeat_view", "ts_event_ms")
FEATS = ("events", "distinct_items", "product_cnt", "basket_cnt", "repeat_view_cnt", "dwell_s", "cm")

df = pd.read_parquet(sys.argv[1]).head(20000)
n = 0
for sid, g in df.groupby("session_id"):
    evs = [dict(r, t_gen_ns=0, t_seen_ns=0)
           for r in g.sort_values("seq_in_session").to_dict("records")]
    whole = compute_window(sid, evs, 0, 0, 0)
    assert compute_window(sid, evs, 0, 0, 0, None) == whole
    hist: list = []
    for e in evs:
        rec = compute_window(sid, [e], 0, 0, 0, hist)
        hist = hist + [{k: e[k] for k in HIST}]
    for k in FEATS:
        assert abs(rec[k] - whole[k]) < 1e-9, (sid, k, rec[k], whole[k])
    assert rec["first_event_id"] == rec["last_event_id"] == evs[-1]["event_id"]
    n += 1
print(f"ok: {n} sessions")
