#!/usr/bin/env python3
"""Paired decision timeliness at real user pace (revision, reviewer 2, points 1-2).

Eq. (26) of the paper averages the gap survival function over measured latencies, assuming
latency and think time independent; Eq. (27) further assumes that the time from a user's last
click to the window close is uniform on (0, w). This script checks both on event time:

  * every event-time window record (session, k) is a decision issued at close + P, with P the
    measured processing time of the configuration (p50, and p95 as a pessimistic bound);
  * the decision is paired with the SAME session's next event: timely if it arrives first;
  * records whose session has no later event (terminal) cannot be paired: they are reported
    as a coverage share, and timeliness is given both over paired records (terminal excluded)
    and over all records with terminal ones counted as not timely (a lower bound);
  * the residual close - last click, divided by w, is compared with U(0,1) by the number of
    events in the window (mean and Kolmogorov-Smirnov distance).

Writes generated/r2_timeliness.{csv,tex} and r2_residual.csv. Run from rtbi/ with
.venv-paper1:  python paper1-streaming-framework/scripts/r2_timeliness.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "paper1-streaming-framework", "generated")
sys.path.insert(0, HERE)
from timeliness import gaps_ms  # noqa: E402

DATASETS = {"filtered": "prepped", "unfiltered": "prepped_min1"}
WINDOWS = [5, 15, 30, 60]


def processing_ms() -> pd.DataFrame:
    """Measured processing time p50/p95 of the embedded placement at 1,000 ev/s per window
    (r2 campaign when present, else the first submission's table)."""
    c = pd.read_csv(os.path.join(OUT, "latency_configs.csv"))
    c = c[(c["variant"] == "embedded") & (c["rate"] == 1000)]
    return c.set_index("window_s")[["proc_p50", "proc_p95"]]


def events(ev: pd.DataFrame, w_ms: int) -> pd.DataFrame:
    """One row per click: the close of its window and the session's next click (the quantity
    Eq. (26) estimates: does the decision that reflects this click precede the next one?)."""
    d = ev.sort_values(["session_id", "ts_event_ms", "seq_in_session"], kind="mergesort")
    return pd.DataFrame({"close": (d["ts_event_ms"] // w_ms + 1) * w_ms,
                         "next_ts": d.groupby("session_id", sort=False)["ts_event_ms"].shift(-1)})


def records(ev: pd.DataFrame, w_ms: int) -> pd.DataFrame:
    """One row per (session, event-time window): last click, close, next click of the session."""
    d = ev.sort_values(["session_id", "ts_event_ms", "seq_in_session"], kind="mergesort")
    d = d.assign(k=d["ts_event_ms"] // w_ms)
    nxt = d.groupby("session_id", sort=False)["ts_event_ms"].shift(-1)
    d = d.assign(next_ts=nxt)
    g = d.groupby(["session_id", "k"], sort=False)
    r = g.agg(n=("ts_event_ms", "size"), last=("ts_event_ms", "max"),
              next_ts=("next_ts", "last")).reset_index()
    r["close"] = (r["k"] + 1) * w_ms
    return r


def ks_uniform(u: np.ndarray) -> float:
    u = np.sort(u)
    n = len(u)
    if n == 0:
        return float("nan")
    i = np.arange(1, n + 1)
    return float(max((i / n - u).max(), (u - (i - 1) / n).max()))


def sizing_rule(gaps: np.ndarray, w_ms: int) -> float:
    """Eq. (27): (1/w) * integral_0^w S_G(u) du on the empirical gaps."""
    u = np.linspace(0, w_ms, 2001)
    s = 1 - np.searchsorted(gaps, u, side="right") / len(gaps)
    return float(np.trapz(s, u) / w_ms)


def main() -> int:
    proc = processing_ms()
    rows, resid = [], []
    for name, sub in DATASETS.items():
        ev = pd.read_parquet(os.path.join(ROOT, "data", sub, "replay.parquet"),
                             columns=["session_id", "seq_in_session", "ts_event_ms",
                                      "label_converts"])
        gaps = gaps_ms(ev, None)
        for w in WINDOWS:
            r = records(ev, w * 1000)
            e = events(ev, w * 1000)
            e_paired = e["next_ts"].notna().to_numpy()
            paired = r["next_ts"].notna().to_numpy()
            u = ((r["close"] - r["last"]) / (w * 1000)).to_numpy()
            for nb, m in (("1", r["n"] == 1), ("2", r["n"] == 2), ("3+", r["n"] >= 3),
                          ("all", r["n"] > 0)):
                m = m.to_numpy()
                resid.append({"dataset": name, "window_s": w, "events": nb,
                              "share": float(m.mean()), "mean_u": float(u[m].mean()),
                              "ks": ks_uniform(u[m])})
            row = {"dataset": name, "window_s": w, "records": len(r),
                   "terminal_share": float(1 - paired.mean()),
                   "sizing_rule": sizing_rule(gaps, w * 1000)}
            for q in ("p50", "p95"):
                p = float(proc.loc[w, f"proc_{q}"]) if w in proc.index else 0.0
                timely = (r["next_ts"] > r["close"] + p).to_numpy()
                row[f"paired_{q}"] = float(timely[paired].mean())
                row[f"all_{q}"] = float(timely.mean())
                row[f"event_{q}"] = float((e["next_ts"] > e["close"] + p).to_numpy()[e_paired].mean())
                # Eq. (26) on the same records: latency from the last click, gaps of the dataset
                lat = (r["close"] - r["last"] + p).to_numpy()[paired]
                row[f"indep_{q}"] = float(np.mean(
                    1 - np.searchsorted(gaps, lat, side="right") / len(gaps)))
            rows.append(row)
            print(row, flush=True)
    res, rs = pd.DataFrame(rows), pd.DataFrame(resid)
    res.to_csv(os.path.join(OUT, "r2_timeliness.csv"), index=False)
    rs.to_csv(os.path.join(OUT, "r2_residual.csv"), index=False)
    with open(os.path.join(OUT, "r2_timeliness.tex"), "w") as fh:
        for r in res.itertuples():
            ks1 = rs[(rs.dataset == r.dataset) & (rs.window_s == r.window_s) & (rs.events == "all")]
            fh.write(f"{r.dataset.capitalize()} & {r.window_s} & {100 * r.terminal_share:.1f} & "
                     f"{100 * r.sizing_rule:.1f} & {100 * r.event_p50:.1f} & "
                     f"{100 * r.paired_p50:.1f} & {100 * r.paired_p95:.1f} & "
                     f"{100 * r.all_p50:.1f} & {ks1['mean_u'].iloc[0]:.3f} \\\\\n")
    print(res.round(4).to_string(index=False))
    print(rs.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
