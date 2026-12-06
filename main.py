#!/usr/bin/env python3
"""Undervisited Radar — entry "H85" (3-way percentile blend).

Per eligible game the final score is

    0.4 * pct(P_cross) + 0.5 * pct(logistic z) + 0.1 * pct(v23 score)

with each component turned into within-snapshot percentiles
(strict positions, ties keep snapshot order).  The hazard component
uses fixed parameters (rho=0.99, s0=0.25, tau=0.10, H=8).  The
logistic uses the Final-B weights — fitted on the 9 breakout snapshots
only (dead weeks excluded from training), L2=1.0, class weight 5,
6000 iterations — over 43 features (see FEATURES below).  The v23
component is the team's locked rank-sum design.  Dead-week gate:
platform g3 < 1.08 and g77 < 0.07 -> empty list.  List lengths by
platform g3: quiet (<1.28) 2 / normal (<1.48) 5 / viral 10.

Stdlib only; deterministic; no network.  Reads every .in file in
MAKEFUN_INPUT_DIR (default /input) and writes the matching .out file
to MAKEFUN_OUTPUT_DIR (default /output).
"""

import json
import math
import os
from collections import defaultdict

# --- fitted logistic parameters (Final-B), embedded as data ---
FEATURES = ["pf1", "pf3", "pf7", "pfa3", "pfa7", "pflife", "proj_g", "log_last1", "log_mean3", "last1_ratio", "lg3", "lg7", "logslope", "accel", "favshare", "session", "log_days", "young", "new_track", "fade", "peak_ratio", "hz_s", "hz_s_res", "hz_se", "hz_s_nz", "m3", "log_m3", "n_nz", "first_nz", "age_vs_nz", "d2", "d3", "last1_prev", "peak_pos", "peak_age", "streak", "log_gap", "visits_frac", "cr_n", "cr_g3", "cr_max_l3", "s_x_days", "s_x_new"]
WEIGHTS = [0.3616640603574711, 0.05834098689713864, 0.0834547633531307, 0.26242122072132446, 0.2833860134292803, 0.43730648012549167, 0.6527238831183726, 0.41330603057209064, 0.09265224213809942, 0.4434134568890539, 0.11084848006174268, 0.36101488294183676, 0.16298103310937376, 0.1750259160023308, 0.5901504495090313, 0.3098800190732244, 0.14168355723144796, 0.19810936712073984, 0.3635449594517023, 0.30128869728021745, -1.3207167142807579, 0.26099812986936666, -0.47115757283605825, -0.47115756964934064, 0.7408817709072347, -0.6701447977142724, 0.09265224213809942, 0.3136309842196899, -0.3136309842196899, -0.2627923805357169, -0.5234720574445484, -0.5199785964633509, 0.6728316455702621, -0.023290337843998643, 0.023290337904497586, 0.3136309842196899, 0.027611066209576943, -0.10296853660375033, -0.009524734945155999, 0.12176239309109008, 0.60633135773126, -0.4378120348234249, 0.5699814101148549]
INTERCEPT = -4.549325522654849
MEANS = [-3.350027631997867, -3.374436319382302, -3.4806975461479515, -3.334926397644586, -3.33655180042502, -3.5957121561483123, -1.9282426178086072, 4.72895718411747, 4.704185912890796, 1.7164469189276481, 0.3121675174959262, 0.32889829644960883, 0.11577507918054192, 0.18594606945394207, 0.5212584891830381, 1.3809739130434773, 3.6633573502194996, 0.12579710144927536, 0.22202898550724637, 0.6583698169099774, 0.6748627972290038, 0.1830283099568133, 0.49610252744068284, 0.09375456517133161, 0.027106233076985144, 296.78067632850235, 4.704185912890796, 11.952463768115942, 2.0475362318840578, 87.68173913043478, 1.1005266191852938, 1.061010116541129, 1.1896149782315775, 0.6194871794871776, 4.946666666666666, 11.952463768115942, 11.44834370086353, 0.06031171014492756, 1.0359420289855072, 0.32364651194938415, 5.822652881184205, 0.3209352332550756, 0.15778981232221734]
SDS = [1.66504663912397, 1.634157365542942, 1.592713952713712, 1.6490304099357738, 1.636546570366368, 1.6944526014670098, 2.0682013901929004, 1.5911477070182334, 1.5584126818543442, 1.344545771158298, 0.8331435412881842, 0.7213950250967208, 0.24311770709589992, 0.6266857105457591, 0.29676886263403385, 0.7650484370250634, 1.4886546257270044, 0.3316205533127883, 0.41561053395347536, 0.21494030333910366, 0.7780720498786476, 0.4037370659313964, 0.6345001147681346, 0.11990925156233395, 0.0994317335214405, 471.3303313365733, 1.5584126818543442, 4.008838209872861, 4.008838209872861, 131.10676758803294, 0.5124982894893948, 0.4744812372873998, 0.8471655072236565, 0.3552301639715456, 4.617992119630071, 4.008838209872861, 0.07008490519763103, 0.06265010833259403, 0.20111514460482097, 0.8418355154135123, 1.593445657985473, 0.7678665439897225, 0.3922668900461367]

HAZARD_RHO = 0.99
HAZARD_S0 = 0.25
HAZARD_TAU = 0.10
HAZARD_H = 8

BLEND = (0.4, 0.5, 0.1)


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    if n % 2:
        return float(ordered[n // 2])
    return (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0


def clip(value, low, high):
    return max(low, min(high, value))


def normal_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def linfit_slope(values):
    """Least-squares slope/intercept stats of values against 0..m-1.

    Returns (slope, residual_sd, slope_se).  Values are log1p daily
    visits over a trailing window.
    """
    m = len(values)
    if m < 3:
        return 0.0, 0.5, 1.0
    xm = (m - 1) / 2.0
    ym = sum(values) / m
    sxx = sum((i - xm) ** 2 for i in range(m))
    sxy = sum((i - xm) * (v - ym) for i, v in enumerate(values))
    slope = sxy / sxx if sxx > 0 else 0.0
    resid = [v - (ym + slope * (i - xm)) for i, v in enumerate(values)]
    s_res = math.sqrt(sum(r * r for r in resid) / max(1, m - 2))
    se = s_res / math.sqrt(sxx) if sxx > 0 else 1.0
    return slope, s_res, se


# ----------------------------------------------------------------------
# First 21 features (base set)
# ----------------------------------------------------------------------
def base_features(game):
    dv = game["daily_visits"]
    n = len(dv)
    visits = game["visits"]
    gap = 100000 - visits

    first3 = sum(dv[:3])
    last3 = sum(dv[-3:])
    first7 = sum(dv[:7])
    last7 = sum(dv[-7:])
    mean3 = last3 / 3.0
    mean7 = last7 / 7.0
    last1 = dv[-1]

    nz3 = sum(1 for x in dv[-3:] if x > 0)
    nz7 = sum(1 for x in dv[-7:] if x > 0)
    active3 = last3 / nz3 if nz3 else 0.0
    active7 = last7 / nz7 if nz7 else 0.0

    days = game.get("days_since_release") or 0
    life_rate = visits / days if days > 0 else 0.0

    def proj_frac(rate):
        if gap <= 0:
            return 0.0
        return math.log(max(rate * 30.0, 1e-9) / gap)

    if first3 > 0 and last3 > 0:
        growth = (mean3 / (first3 / 3.0)) ** (1.0 / 11.0)
    else:
        growth = 1.0
    growth = clip(growth, 0.90, 1.30)
    if growth == 1.0:
        proj30 = mean3 * 30.0
    else:
        proj30 = mean3 * growth * (growth ** 30 - 1.0) / (growth - 1.0)
    proj_g = math.log(max(visits + proj30, 1.0) / 100000.0)

    slope, _s_res, _se = linfit_slope([math.log1p(x) for x in dv[-7:]])

    if n >= 7:
        prev4 = sum(dv[-7:-3]) / 4.0
    elif n > 3:
        prev4 = sum(dv[:-3]) / max(1, n - 3)
    else:
        prev4 = 0.0
    if prev4 > 0:
        accel = mean3 / prev4
    else:
        accel = 2.0 if mean3 > 0 else 0.0

    peak = max(dv) if dv else 0
    med = median(dv)
    favshare = (game["favorites"] / visits) if visits > 0 else 0.0

    return {
        "pf1": proj_frac(last1),
        "pf3": proj_frac(mean3),
        "pf7": proj_frac(mean7),
        "pfa3": proj_frac(active3),
        "pfa7": proj_frac(active7),
        "pflife": proj_frac(life_rate),
        "proj_g": proj_g,
        "log_last1": math.log1p(last1),
        "log_mean3": math.log1p(mean3),
        "last1_ratio": clip(last1 / (sum(dv) / n), 0, 5) if sum(dv) > 0 else 0.0,
        "lg3": math.log(clip(last3 / first3, 0.05, 20.0)) if first3 > 0 else 0.0,
        "lg7": math.log(clip(last7 / first7, 0.05, 20.0)) if first7 > 0 else 0.0,
        "logslope": clip(slope, -0.6, 0.6),
        "accel": clip(math.log(max(accel, 1e-9)), -2, 2),
        "favshare": favshare * 10,
        "session": (game.get("avg_session_min") or 0.0) / 10.0,
        "log_days": math.log1p(days),
        "young": 1.0 if 1 <= days <= 4 else 0.0,
        "new_track": 1.0 if first3 == 0 else 0.0,
        "fade": (mean3 / peak) if peak > 0 else 0.0,
        "peak_ratio": clip(math.log(max(peak / med, 1e-9)), -3, 3) if med > 0 else 0.0,
    }


# ----------------------------------------------------------------------
# Full 43-feature vector (base 21 + hazard/launch/creator features)
# ----------------------------------------------------------------------
def rich_features(games, g3):
    g_plat = math.log(max(g3, 1e-9)) / 11.0 if g3 > 0 else 0.0

    by_creator = defaultdict(list)
    for game in games:
        by_creator[game.get("creator")].append(game)

    out = {}
    for game in games:
        if game["visits"] >= 25000:
            continue
        dv = game["daily_visits"]
        n = len(dv)
        feats = base_features(game)

        slope, s_res, se = linfit_slope([math.log1p(x) for x in dv[-7:]])
        m3 = sum(dv[-3:]) / min(3, n) if n else 0.0

        nz_idx = [i for i, x in enumerate(dv) if x > 0]
        n_nz = len(nz_idx)
        first_nz = nz_idx[0] if nz_idx else n
        if n_nz >= 2:
            nz_slope, _r, _e = linfit_slope([math.log1p(dv[i]) for i in nz_idx])
        else:
            nz_slope = 0.0

        last1 = dv[-1] if n else 0
        prev1 = dv[-2] if n >= 2 else 0
        if n >= 2 and dv[-2] > 0:
            d2 = dv[-1] / dv[-2]
        else:
            d2 = 2.0 if last1 > 0 else 0.0
        if n >= 3 and dv[-3] > 0:
            d3 = dv[-2] / dv[-3]
        else:
            d3 = 2.0 if n >= 3 and dv[-2] > 0 else 0.0

        peak = max(dv) if dv else 0
        peak_idx = dv.index(peak) if peak > 0 else -1
        streak = 0
        for x in reversed(dv):
            if x > 0:
                streak += 1
            else:
                break

        days = game.get("days_since_release") or 0
        gap = 100000 - game["visits"]
        siblings = by_creator.get(game.get("creator"), [])
        sib_l3 = sum(sum(x["daily_visits"][-3:]) for x in siblings)
        sib_f3 = sum(sum(x["daily_visits"][:3]) for x in siblings)
        sib_ratio = (sib_l3 / sib_f3) if sib_f3 > 0 else 0.0

        feats.update({
            "hz_s": slope,
            "hz_s_res": s_res,
            "hz_se": se,
            "hz_s_nz": nz_slope,
            "m3": m3,
            "log_m3": math.log1p(m3),
            "n_nz": float(n_nz),
            "first_nz": float(first_nz),
            "age_vs_nz": float(days - n_nz),
            "d2": clip(d2, 0, 4),
            "d3": clip(d3, 0, 4),
            "last1_prev": clip(last1 / max(prev1, 1), 0, 5),
            "peak_pos": float(peak_idx) / max(n - 1, 1),
            "peak_age": float(n - 1 - peak_idx),
            "streak": float(streak),
            "log_gap": math.log(max(gap, 1)),
            "visits_frac": game["visits"] / 100000.0,
            "cr_n": float(len(siblings)),
            "cr_g3": clip(math.log(max(sib_ratio, 0.05)), -3, 3) if sib_f3 > 0 else 0.0,
            "cr_max_l3": math.log1p(max([sum(x["daily_visits"][-3:]) for x in siblings])) if siblings else 0.0,
            "s_x_days": slope * math.log1p(days),
            "s_x_new": slope * feats["new_track"],
        })
        out[game["id"]] = feats
    return out


# ----------------------------------------------------------------------
# Hazard component: P(cross 100k in 30 days)
# ----------------------------------------------------------------------
def hazard_pcross(dv, visits, g_plat):
    n = len(dv)
    m3 = sum(dv[-3:]) / min(3, n) if n else 0.0
    if m3 <= 0:
        return 0.0
    slope, s_res, se = linfit_slope([math.log1p(x) for x in dv[-7:]])

    w = 1.0 / (se ** 2 + 1e-12)
    wp = 1.0 / (HAZARD_TAU ** 2)
    s_star = (slope * w + g_plat * wp) / (w + wp)
    s_star = max(-0.6, min(0.6, s_star))

    total = 0.0
    acc = 0.0
    for t in range(1, 31):
        acc += HAZARD_RHO ** (t - 1)
        total += m3 * math.exp(s_star * acc)
    sd = math.sqrt(max(s_res, 0.05) ** 2 * HAZARD_H + HAZARD_S0 ** 2)
    gap = 100000 - visits
    return normal_cdf((math.log(total) - math.log(max(gap, 1.0))) / sd)


# ----------------------------------------------------------------------
# v23 component (locked rank-sum design, 0 = best percentile)
# ----------------------------------------------------------------------
def _track_percentiles(members, weights):
    rank_sum = {p["id"]: 0.0 for p in members}
    for column, weight in weights.items():
        order = sorted(members, key=lambda p: (-p[column], p["id"]))
        for pos, p in enumerate(order):
            rank_sum[p["id"]] += weight * pos
    order = sorted(members, key=lambda p: (rank_sum[p["id"]], p["id"]))
    denom = max(len(members) - 1, 1)
    return {p["id"]: i / denom for i, p in enumerate(order)}


def _is_faded_spike(daily, last3):
    if len(daily) < 4:
        return False
    peak = max(daily)
    if peak <= 0:
        return False
    idx = daily.index(peak)
    others = daily[:idx] + daily[idx + 1:]
    return peak > 3.0 * max(median(others), 1.0) and last3 < 0.5 * peak


def _peak_isolation_ratio(daily):
    if len(daily) < 2:
        return 1.0
    peak = max(daily)
    if peak <= 0:
        return 1.0
    idx = daily.index(peak)
    neigh = []
    if idx > 0:
        neigh.append(daily[idx - 1])
    if idx + 1 < len(daily):
        neigh.append(daily[idx + 1])
    if not neigh:
        return 1.0
    return peak / max(median(neigh), 1.0)


NEW_W = {"need": 2.0, "last3": 1.0, "favshare": 2.0, "session": 2.0}
MAT_W = {"growth": 2.0, "need": 2.0, "favshare": 1.0, "session": 1.0, "youth": 1.0}


def v23_scores(games):
    pool = []
    for game in games:
        visits = game.get("visits", 0)
        if visits >= 25000:
            continue
        daily = game.get("daily_visits") or []
        first3 = sum(daily[:3])
        last3 = sum(daily[-3:])
        first7 = sum(daily[:7])
        last7 = sum(daily[-7:])
        if _is_faded_spike(daily, last3):
            continue
        room = 100000 - visits
        need = ((last3 / 3.0) * 30.0) / room if (last3 > 0 and room > 0) else 0.0
        try:
            days = max(1, int(game.get("days_since_release") or 1))
        except (TypeError, ValueError):
            days = 1
        pool.append({
            "id": str(game.get("id")),
            "first3": first3,
            "last3": last3,
            "growth": (last7 / first7) if first7 > 0 else 0.0,
            "favshare": (game.get("favorites", 0) / visits) if visits > 0 else 0.0,
            "session": float(game.get("avg_session_min", 0.0)),
            "need": need,
            "youth": -days,
            "isolated": _peak_isolation_ratio(daily) > 2.0,
        })
    pct = {}
    for track, weights in (("new", NEW_W), ("mature", MAT_W)):
        members = [p for p in pool if (p["first3"] == 0) == (track == "new")]
        if members:
            pct.update(_track_percentiles(members, weights))
    for p in pool:
        if p["isolated"]:
            pct[p["id"]] = min(1.0, pct[p["id"]] + 0.25)
    return {p["id"]: 1.0 - pct[p["id"]] for p in pool}


# ----------------------------------------------------------------------
# Solve one snapshot
# ----------------------------------------------------------------------
def percentiles(values):
    """Within-snapshot percentiles, 0 = lowest: strict positions over the
    snapshot order (ties keep their original order)."""
    n = len(values)
    if n <= 1:
        return [0.5] * n
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    for pos, i in enumerate(order):
        ranks[i] = pos / (n - 1)
    return ranks


def solve(games):
    first3_all = sum(sum(g.get("daily_visits", [])[:3]) for g in games)
    last3_all = sum(sum(g.get("daily_visits", [])[-3:]) for g in games)
    first7_all = sum(sum(g.get("daily_visits", [])[:7]) for g in games)
    last7_all = sum(sum(g.get("daily_visits", [])[-7:]) for g in games)
    g3 = (last3_all / 3.0) / max(first3_all / 3.0, 1.0)
    if first7_all > 0:
        g77 = (last7_all - first7_all) / first7_all
    else:
        g77 = 1.0 if last7_all > 0 else 0.0
    if g3 < 1.08 and g77 < 0.07:
        return []
    g_plat = math.log(max(g3, 1e-9)) / 11.0 if g3 > 0 else 0.0

    elig = [g for g in games if g.get("visits", 0) < 25000]
    if not elig:
        return []

    feats = rich_features(games, g3)
    hz = {g["id"]: hazard_pcross(g["daily_visits"], g["visits"], g_plat) for g in elig}
    vs = v23_scores(games)
    zs = []
    for g in elig:
        f = feats[g["id"]]
        z = INTERCEPT
        for j in range(len(FEATURES)):
            z += WEIGHTS[j] * (f[FEATURES[j]] - MEANS[j]) / SDS[j]
        zs.append(z)

    ids = [g["id"] for g in elig]
    ph = percentiles([hz[i] for i in ids])
    pl = percentiles(zs)
    pv = percentiles([vs.get(i, -1.0) for i in ids])
    scored = [
        (ids[i], BLEND[0] * ph[i] + BLEND[1] * pl[i] + BLEND[2] * pv[i])
        for i in range(len(ids))
    ]
    scored.sort(key=lambda kv: (-kv[1], kv[0]))
    k = 2 if g3 < 1.28 else (5 if g3 < 1.48 else 10)
    return [gid for gid, _s in scored[:k]]


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outdir, exist_ok=True)
    for name in sorted(os.listdir(indir)):
        if not name.endswith(".in"):
            continue
        out_path = os.path.join(outdir, name[:-3] + ".out")
        try:
            with open(os.path.join(indir, name), encoding="utf-8") as fh:
                data = json.load(fh)
            picks = solve(data["games"])
        except Exception:
            picks = []
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"ranked": picks}, fh)


if __name__ == "__main__":
    main()
