#!/usr/bin/env python3
"""Decision timeliness: does the decision arrive before the user's next click? (paper Sec. 4)

The latency campaign replays at a fixed rate, so it does not reproduce user think time. Real
think time comes from the dataset instead: G = gap between consecutive events of the same
session (RetailRocket timestamps). Measured latency comes from the runs: L = e2e_best, the time
from the user's most recent event in a window to the decision reaching the sink.

  timeliness = P(G > L) = mean over measured L of the empirical survival S_G(L)

Assumes G and L are independent: the pipeline's latency does not depend on a user's pace.
Session-final events have no next click and are excluded (their share is reported).

Run in the app image, from rtbi/:
  docker run --rm -v "$PWD":/app -w /app rtbi/app:local python paper1-streaming-framework/scripts/timeliness.py
"""

from __future__ import annotations

import glob
import json
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUNS = os.path.join(ROOT, "results", "ec2-latency")
OUT = os.path.join(ROOT, "paper1-streaming-framework", "generated")
RERUNS = os.path.join(ROOT, "results", "ec2-rev-a")   # lat2_*: see latency_tables.py
RUN_RE = re.compile(r"lat(2?)_(embedded|external)_w(\d+)_r(\d+)_rep(\d+)$")


def gaps_ms(replay: pd.DataFrame, converting: bool | None) -> np.ndarray:
    d = replay.sort_values(["session_id", "seq_in_session"], kind="mergesort")
    g = d.groupby("session_id")["ts_event_ms"].diff().shift(-1)  # gap to the NEXT event
    keep = g.notna()
    if converting is not None:
        keep &= d["label_converts"].astype(bool) == converting
    return np.sort(g[keep].to_numpy(dtype="float64"))


def survival_mean(sorted_gaps: np.ndarray, lat_ms: np.ndarray) -> float:
    # S_G(L) = share of gaps strictly greater than L; averaged over the measured latencies.
    above = len(sorted_gaps) - np.searchsorted(sorted_gaps, lat_ms, side="right")
    return float(np.mean(above / len(sorted_gaps)))


def main() -> int:
    replay = pd.read_parquet(os.path.join(ROOT, "data", "prepped", "replay.parquet"),
                             columns=["session_id", "seq_in_session", "ts_event_ms",
                                      "label_converts"])
    g_all = gaps_ms(replay, None)
    g_conv = gaps_ms(replay, True)
    n_sessions = replay["session_id"].nunique()
    final_share = n_sessions / len(replay)

    lat: dict[tuple, list[np.ndarray]] = {}
    for run_dir in sorted(glob.glob(os.path.join(RERUNS, "lat2_*"))):
        # a rerun keeps the e2e_best distribution as 401 quantiles in its digest
        m = RUN_RE.search(run_dir)
        dig = os.path.join(run_dir, "results", "digest.json")
        if m and os.path.exists(dig):
            _, variant, w, r, _ = m.groups()
            lat.setdefault((variant, int(w), int(r)), []).append(
                np.array(json.load(open(dig))["e2e_best_q"]))
    rerun_cells = set(lat)
    for run_dir in sorted(glob.glob(os.path.join(RUNS, "lat_*"))):
        m = RUN_RE.search(run_dir)
        files = glob.glob(os.path.join(run_dir, "results", "latency_*.parquet"))
        if not m or not files:
            continue
        _, variant, w, r, _ = m.groups()
        if (variant, int(w), int(r)) in rerun_cells:
            continue
        df = pd.read_parquet(files[0], columns=["e2e_best", "is_warmup", "join_ok", "stage_sane"])
        ok = df["join_ok"] & df["stage_sane"] & ~df["is_warmup"]
        lat.setdefault((variant, int(w), int(r)), []).append(df.loc[ok, "e2e_best"].to_numpy())

    rows = []
    for (variant, w, r), parts in sorted(lat.items()):
        L = np.concatenate(parts)
        rows.append({
            "variant": variant, "window_s": w, "rate": r, "series": f"{variant}-{r}",
            "n": len(L), "repeats": len(parts),
            "latency_p50_ms": float(np.median(L)), "latency_p95_ms": float(np.percentile(L, 95)),
            "timely_all": survival_mean(g_all, L), "timely_converting": survival_mean(g_conv, L),
        })
    res = pd.DataFrame(rows)

    os.makedirs(OUT, exist_ok=True)
    res.to_csv(os.path.join(OUT, "timeliness.csv"), index=False)
    pd.DataFrame([{
        "gaps_n": len(g_all), "gap_p10_s": np.percentile(g_all, 10) / 1e3,
        "gap_p50_s": np.median(g_all) / 1e3, "gap_p90_s": np.percentile(g_all, 90) / 1e3,
        "conv_gap_p50_s": np.median(g_conv) / 1e3, "session_final_event_share": final_share,
    }]).to_csv(os.path.join(OUT, "timeliness_gaps.csv"), index=False)

    # LaTeX rows: one per (variant, window); columns = rates, cell = timely share in percent.
    rates = sorted(res["rate"].unique())
    with open(os.path.join(OUT, "timeliness.tex"), "w") as fh:
        for (variant, w), grp in res.groupby(["variant", "window_s"], sort=True):
            cells = []
            for r in rates:
                row = grp[grp["rate"] == r]
                cells.append("--" if row.empty else
                             f"{100 * row['timely_all'].iloc[0]:.1f} "
                             f"({100 * row['timely_converting'].iloc[0]:.1f})")
            fh.write(f"{variant.capitalize()} & {w} & " + " & ".join(cells) + " \\\\\n")

    print(f"gaps: n={len(g_all)} p10={np.percentile(g_all, 10) / 1e3:.1f}s "
          f"p50={np.median(g_all) / 1e3:.1f}s p90={np.percentile(g_all, 90) / 1e3:.1f}s; "
          f"converting p50={np.median(g_conv) / 1e3:.1f}s; session-final share={final_share:.3f}")
    print(res.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
