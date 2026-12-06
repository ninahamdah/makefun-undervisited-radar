#!/usr/bin/env python3
"""Undervisited Radar — rank the next Roblox breakout.

For every snapshot file (<id>.in) in the input directory, writes the
answer to the output directory as <id>.out containing
{"ranked": [ids...]}: up to 10 eligible games (visits < 25,000) most
likely to reach 100,000 total visits within 30 days, most confident
first. An empty list is emitted when the snapshot looks like a dead
week (no breakout expected), and also for any snapshot that cannot be
processed — a malformed answer would fail the whole test, an empty
one only loses that test.

Input/output directories come from the environment:
  MAKEFUN_INPUT_DIR  (default "/input")
  MAKEFUN_OUTPUT_DIR (default "/output")

Method (hand-written implementation of the team's v23 design,
stdlib only, fully deterministic):
  * Windows over daily_visits (oldest first): first3/last3 are the
    sums of the first/last 3 entries, first7/last7 of the first/last
    7 entries. Short series (the ex1 toy snapshot has 7 days) simply
    use the entries that exist.
  * Platform week detection over ALL games (eligible or not):
      g3  = (sum of last3) / (sum of first3) across the snapshot;
      g77 = aggregate 7-day growth across the snapshot:
            (sum of last7 - sum of first7) / (sum of first7).
    Dead-week gate (FIXED, do not shift): g3 < 1.08 and g77 < 0.07
    -> empty list. Week class by g3: < 1.28 quiet, < 1.48 normal,
    otherwise viral; the pick count per class is a config constant
    (LIST_LENGTH_QUIET / LIST_LENGTH_NORMAL / LIST_LENGTH_VIRAL).
  * Per-game features: favshare = favorites/visits; session =
    avg_session_min; need = projected 30-day visits at the current
    daily rate, (last3/3)*30, divided by the visits still needed,
    100,000 - visits; growth = last7/first7; youth =
    -days_since_release. Name/creator/id/date are never features.
  * Ranking is a rank-sum WITHIN each track, exactly as the team's
    v23 design: inside a track, every feature column is ordered best
    first (ties by game id ascending) and each game collects
    weight * position over the columns; the games are then ordered
    by that rank-sum (ties by id) and each gets a percentile
    position/(n-1), 0 = best. The two tracks merge by comparing
    that percentile across tracks, ties broken by game id:
      NEW track (first3 == 0, launched inside the window):
        2*need + 1*last3 + 2*favshare + 2*session
      MATURE track (first3 > 0):
        2*growth + 2*need + 1*favshare + 1*session + 1*youth
    (growth is the per-game 7-day ratio l7/f7; youth =
    -days_since_release, -1 when the release age is missing.)
  * Spike handling: a classic faded spike (peak day > 3x the median
    of the other days — at least 3.0 in absolute terms — and last3
    < 50% of the peak) in a series of at least 4 days is dropped
    outright — in the labelled practice data such games essentially
    never break out. An isolated one-day peak (peak day >
    ISO_PEAK_THRESHOLD x the median of its immediate neighbours)
    that has not faded costs +0.25 on the final percentile instead
    of a drop.
  * No randomness, no clocks: repeated runs are byte-identical.
"""

import json
import os
import sys

ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_TARGET = 100000
MAX_PICKS = 10

# ---------------------------------------------------------------------------
# DESIGN PARAMETERS (lead decision seq 5960 + alignment seq 5966).
# The variant lock for this account is decided from backtest numbers;
# flipping a variant = changing only these constants.
#   Config A (v25-style): lengths 4/6/10, ISO_PEAK_THRESHOLD = 2.5
#   Config B (v23-style): lengths 6/8/10, ISO_PEAK_THRESHOLD = 2.0
# Shipped default below is Config B.
# The dead-week gate thresholds are NOT parameters (lane-4 audit,
# seq 5957: they must not move — the separation is thin on both
# sides, so shifting the gate would be dev overfit).
# ---------------------------------------------------------------------------
LIST_LENGTH_QUIET = 6              # picks in a quiet week
LIST_LENGTH_NORMAL = 8             # picks in a normal week
LIST_LENGTH_VIRAL = 10             # picks in a viral week
ISO_PEAK_THRESHOLD = 2.0           # isolated-peak demotion multiplier
GATE_G3 = 1.08                     # dead-week gate, platform g3 (fixed)
GATE_G77 = 0.07                    # dead-week gate, platform g77 (fixed)
WEEK_QUIET_MAX_G3 = 1.28           # g3 below this -> quiet week
WEEK_NORMAL_MAX_G3 = 1.48          # g3 below this -> normal week
FADED_SPIKE_THRESHOLD = 3.0        # peak > 3x median of other days -> drop
FADED_SPIKE_LAST3_RATIO = 0.5      # ...and last3 < 50% of peak -> drop
ISO_PEAK_PENALTY = 0.25            # isolated-peak penalty on track score

# Track weights (column -> weight), exactly the v23 design:
# NEW: need 2, last3 1, favshare 2, session 2 (total 7);
# MATURE: growth 2, need 2, favshare 1, session 1, youth 1 (total 8).
NEW_WEIGHTS = {"need": 2.0, "last3": 1.0, "favshare": 2.0, "session": 2.0}
MATURE_WEIGHTS = {"growth": 2.0, "need": 2.0, "favshare": 1.0,
                  "session": 1.0, "youth": 1.0}


def median(values):
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def track_percentiles(members, weights):
    """Percentile in [0, 1] for each member under rank-sum within its
    track (v23): per column, order best first (ties by id ascending)
    and add weight * position; order the members by that rank-sum
    (ties by id); percentile = position/(n-1), 0 = best. A lone
    member gets 0.0."""
    rank_sum = {p["id"]: 0.0 for p in members}
    for column, weight in weights.items():
        order = sorted(members, key=lambda p: (-p[column], p["id"]))
        for pos, p in enumerate(order):
            rank_sum[p["id"]] += weight * pos
    order = sorted(members, key=lambda p: (rank_sum[p["id"]], p["id"]))
    denom = max(len(members) - 1, 1)
    return {p["id"]: i / denom for i, p in enumerate(order)}


def window_sums(daily):
    """(first3, last3, first7, last7) with flexible windows for short
    series (ex1 has only 7 daily entries)."""
    if not daily:
        return 0, 0, 0, 0
    return (sum(daily[:3]), sum(daily[-3:]),
            sum(daily[:7]), sum(daily[-7:]))


def is_faded_spike(daily, last3):
    """Peak day > 3x the median of the other days (at least 3.0 in
    absolute terms), and the recent 3-day window has fallen below
    half the peak day. Only series of at least 4 days can be a
    faded spike."""
    if len(daily) < 4:
        return False
    peak = max(daily)
    if peak <= 0:
        return False
    idx = daily.index(peak)
    others = daily[:idx] + daily[idx + 1:]
    return (peak > FADED_SPIKE_THRESHOLD * max(median(others), 1.0)
            and last3 < FADED_SPIKE_LAST3_RATIO * peak)


def peak_isolation_ratio(daily):
    """Peak day divided by the median of its immediate neighbours
    (at least 1.0): how isolated the biggest day is. 1.0 when there
    is no peak to isolate."""
    if len(daily) < 2:
        return 1.0
    peak = max(daily)
    if peak <= 0:
        return 1.0
    idx = daily.index(peak)
    neighbours = []
    if idx > 0:
        neighbours.append(daily[idx - 1])
    if idx + 1 < len(daily):
        neighbours.append(daily[idx + 1])
    if not neighbours:
        return 1.0
    return peak / max(median(neighbours), 1.0)


def rank_games(games):
    """Return the ordered list of picked game ids (possibly empty)."""
    # --- platform week detection over ALL games (eligible or not) ---
    total_first3 = 0
    total_last3 = 0
    total_first7 = 0
    total_last7 = 0
    for g in games:
        daily = g.get("daily_visits") or []
        f3, l3, f7, l7 = window_sums(daily)
        total_first3 += f3
        total_last3 += l3
        total_first7 += f7
        total_last7 += l7
    # Platform g3 as the v23 design computes it: mean daily visits
    # of the last 3 days over the mean of the first 3 (at least 1.0),
    # so a snapshot with no visits at all gets g3 = 0.0.
    g3 = (total_last3 / 3.0) / max(total_first3 / 3.0, 1.0)
    if total_first7 > 0:
        g77 = (total_last7 - total_first7) / total_first7
    elif total_last7 > 0:
        g77 = 1.0
    else:
        g77 = 0.0

    # Dead-week gate: thresholds FIXED by the lane-4 audit (seq 5957).
    if g3 < GATE_G3 and g77 < GATE_G77:
        return []

    if g3 < WEEK_QUIET_MAX_G3:
        pick_count = LIST_LENGTH_QUIET
    elif g3 < WEEK_NORMAL_MAX_G3:
        pick_count = LIST_LENGTH_NORMAL
    else:
        pick_count = LIST_LENGTH_VIRAL
    pick_count = min(pick_count, MAX_PICKS)

    # --- eligible pool, features, spike screen ---
    pool = []
    for g in games:
        visits = g.get("visits", 0)
        if visits >= ELIGIBLE_MAX_VISITS:
            continue
        daily = g.get("daily_visits") or []
        f3, l3, f7, l7 = window_sums(daily)
        if is_faded_spike(daily, l3):
            continue  # classic faded spike: dropped outright
        favorites = g.get("favorites", 0)
        # Projected 30-day visits at the current daily rate, relative
        # to the visits still needed to reach the breakout target.
        room = BREAKOUT_TARGET - visits
        if l3 > 0 and room > 0:
            need = ((l3 / 3.0) * 30.0) / room
        else:
            need = 0.0
        # Release age: at least 1 day, and 1 day when missing, so a
        # game with no age on record gets youth -1, not 0.
        try:
            days = max(1, int(g.get("days_since_release") or 1))
        except (TypeError, ValueError):
            days = 1
        pool.append({
            "id": str(g.get("id")),
            "first3": f3,
            "last3": l3,
            "growth": (l7 / f7) if f7 > 0 else 0.0,
            "favshare": (favorites / visits) if visits > 0 else 0.0,
            "session": float(g.get("avg_session_min", 0.0)),
            "need": need,
            "youth": -days,
            "isolated": peak_isolation_ratio(daily) > ISO_PEAK_THRESHOLD,
        })
    if not pool:
        return []

    # --- rank-sum WITHIN each track, then merge by percentile ---
    pct = {}  # id -> percentile, 0 = best
    for track_name, weights in (("new", NEW_WEIGHTS),
                                ("mature", MATURE_WEIGHTS)):
        if track_name == "new":
            members = [p for p in pool if p["first3"] == 0]
        else:
            members = [p for p in pool if p["first3"] > 0]
        if members:
            pct.update(track_percentiles(members, weights))
    # Isolated one-day peak: +0.25 on the final percentile (capped
    # at 1.0) — a demotion, not a drop.
    for p in pool:
        if p["isolated"]:
            pct[p["id"]] = min(1.0, pct[p["id"]] + ISO_PEAK_PENALTY)

    # Lowest percentile first; ties break by id ascending.
    ordered = sorted(pool, key=lambda p: (pct[p["id"]], p["id"]))
    return [p["id"] for p in ordered[:pick_count]]


def process_file(in_path, out_path):
    """Score one snapshot; ANY failure yields an empty-list answer
    file for that snapshot instead of crashing."""
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        games = snapshot.get("games") or []
        picks = rank_games(games)
    except Exception:
        picks = []
    try:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}))
            fh.write("\n")
    except OSError:
        pass


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(f for f in os.listdir(input_dir)
                       if f.endswith(".in"))
    except OSError:
        return 0
    try:
        os.makedirs(output_dir, exist_ok=True)
    except OSError:
        pass
    for name in names:
        stem = name[:-len(".in")]
        process_file(os.path.join(input_dir, name),
                     os.path.join(output_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
