"""China's AI compute by source (`china_compute_sources.csv`) and the lithography ceiling
(`cts_duv_production.csv`): history, projection and policy cuts (docs/china-pacing.md)."""

from datetime import datetime, timedelta
import csv
import os
import statistics

import numpy as np
import streamlit as st

from tracker.config import data_path


# The Data Centers tab charts shares of what Epoch *catalogues* — frontier
# training sites, overwhelmingly American. Epoch says as much itself: the
# data-center hub covers "a minority of the estimated global AI compute
# stock" (epoch.ai/data/ai-chip-owners, updated May 2026). This section is
# the judgment layer over that catalogue: published country-level estimates
# of the whole installed stock, with their disagreement as the spread.
#
# Anchors, all public and all by *location*, not owner:
#   • Epoch, AI chip imports explorer (end-Jun 2026): US 19.8M and China
#     2.637M (domestic production included) of 27.39M H100e arrived
#     worldwide, ~72% and 9.63%. Epoch's GPU-clusters / AI-supercomputers
#     data is a sample of clusters, not a count of chips: not used.
#   • Epoch, "Diversion and resale: estimating compute smuggling to China":
#     660k H100e smuggled through 2025 (290k–1.6M) — about a third of
#     China's total compute and about 3% of the global stockpile, i.e.
#     China ≈ 2M H100e of a ≈22M global stock at end-2025, nearer 9%.
#   • AI-2027 tracker: ~12% of AI-relevant compute in China, mid-2026.
#     RAND, as re-quoted: ~15%.
#   • IFP (Oct 2026): China ~4.6M H100e at end-2026 by every channel, ~3.6M
#     of it in China, against ~41.5M for the US at ~77% of the world: China
#     ~7% by location.
# China's share is not set from these: it is computed, the compute mix's
# in-China stock over the world total (`_wc_stocks`), and they are its
# check. SEA and UAE are the weakest numbers here: both regions are
# mostly *pipeline* (Johor ~3 GW approved; Stargate UAE 0 MW operational at
# Epoch's last image), so today's installed share is small and poorly
# measured.
_WC_SOURCE_SMUGGLING = "https://epoch.ai/publications/chip-smuggling"

# Every year's chips retire this many years later, on both sides: the world
# (`_wc_stocks`) and China's compute mix (`_cn_src_retired`), so the China
# tab, Pacing and China's takeoff read one retired stock. Epoch puts a
# typical AI chip's life at 3-6 years; AI-2027 assumes about 4
# (`test_each_cohort_retires_after_the_chip_life`). Whole years: cohorts are
# calendar years.
_CHIP_LIFE_YEARS = 5

# CTS lithography report (Brown & Khan, Sep 2026, revised Nov 2026): US AI chip output against
# China's *lithography-bounded ceiling*, with DUVi imports continuing or banned
# from 2027. The China rows assume every other bottleneck solved, so their
# levels are never China's path: China's realized output follows its own
# trend and the ceiling only caps it (`_duv_policy_cut`).
_DUV_FILE = 'cts_duv_production.csv'
_DUV_SOURCE_URL = "https://techstatecraft.org/duv"
_DUV_ALLOCS = (("trend", "today's allocation"),
               ("push", "AI push"),
               ("ceiling", "every DUVi on AI"))
_DUV_BAN_ALLOC = "push"   # the allocation the Pacing lever reads

# China's realized 2026 AI chip output, M H100e as a 10th–90th range: IFP's
# Oct 2026 domestic channel (~0.99M; Huawei, Cambricon and smaller designers),
# which Epoch's +0.43M in H1 alone supports and CTS's own "current trend"
# (~1M) matches. Same as the 2026 domestic flow in china_compute_sources.csv.
_DUV_CN_2026_H100E = (0.80, 1.26)
_DUV_POLICY_YEAR = 2027.0             # the ban and the servicing cut both bite

# Growth of that output in H100e, ×/yr: median, with the 10th–90th spread at
# ÷/× _DUV_CN_OUTPUT_SPREAD. Chip output, not installed compute:
# IFP has ×1.3 for 2026→27 (HBM binds); Epoch's domestic H100e went ×1.8 over
# 2025→26; SemiAnalysis's 2027 Ascend units run ×1.3 (median) to ×2.7 (high).
# The import-ban cut is most sensitive to this, so Pacing exposes it
# (`pc_duv_growth`).
_DUV_CN_OUTPUT_GROWTH = 1.6
_DUV_CN_OUTPUT_SPREAD = 1.6
_DUV_CN_OUTPUT_GROWTH_RANGE = (1.2, 5.0)

# Advanced-fab DUVi capacity lost per year once foreign servicing stops. The
# report gives no number ("some uncertainty as to the magnitude"), so this is
# a judgment, exposed as a slider: see CHINA_COMPUTE_JUDGMENTS.md §5.
_DUV_SERVICE_DECAY_PCT = 15
_DUV_SERVICE_DECAY_MAX = 50

# Share of China's AI chip output limited by advanced-node (7nm) wafer
# capacity rather than HBM, which the eroding fleet cuts at once: CTS names
# the non-HBM Ascend 950PR as wafer-bound. It runs in a straight line from
# _DUV_WAFER_SHARE_NOW at _DUV_WAFER_FROM to the slider's share
# (`pc_duv_wafer`, default _DUV_WAFER_SHARE_PCT) at _DUV_WAFER_BY, held after,
# as China's own HBM eases that limit. Both shares are judgments: see
# CHINA_COMPUTE_JUDGMENTS.md §5.
_DUV_WAFER_SHARE_NOW = 0.30
_DUV_WAFER_SHARE_PCT = 50
_DUV_WAFER_FROM, _DUV_WAFER_BY = 2026.5, 2028.5


def _duv_mtime():
    return os.path.getmtime(data_path(_DUV_FILE))


@st.cache_data
def load_duv_production(mtime=None):
    """{'us': rows, 'continue_push': rows, …}, rows = [(year, p10, p50, p90)]."""
    path = data_path(_DUV_FILE)
    with open(path) as f:
        lines = [ln for ln in f if not ln.lstrip().startswith('#')]
    out = {}
    for r in csv.DictReader(lines):
        key = r['scenario'].strip() or r['region'].strip()
        out.setdefault(key, []).append(
            (int(r['year']), float(r['p10']), float(r['p50']), float(r['p90'])))
    for rows in out.values():
        rows.sort()
    return out


# China's compute by source: Epoch chip data and smuggling model to 2025, IFP's
# channel estimates for 2026-27 (derivations in the file's `#` header), and
# `_cn_src_projection` past them.
_CN_SRC_FILE = 'china_compute_sources.csv'
_CN_SRC_SOURCE_SMUGGLING = _WC_SOURCE_SMUGGLING
_CN_SRC_SOURCE_OWNERS = "https://epoch.ai/data/ai-chip-owners"
_CN_SRC_SOURCE_IFP = "https://ifp.org/how-to-increase-americas-ai-lead-over-china/"

# (key, label, colour), bottom of the stack first. Validated as adjacent
# pairs for colour-vision deficiency; amber is under 3:1 on white, so the
# legend and hovers carry it.
_CN_SOURCES = (
    ("domestic", "Domestic chips (Huawei, Cambricon)", "#E34948"),
    ("legal", "Legal US sales", "#2A78D6"),
    ("smuggled", "Smuggled", "#EDA100"),
    ("remote", "Remote access abroad", "#6250D6"),
)
_CN_SRC_IN_CHINA = ("domestic", "legal", "smuggled")

# basis -> (hover wording, bar opacity, hatched): hatched is ours, faded is
# projected.
_CN_SRC_BASIS = {
    "measured": ("Epoch chip data", 1.0, False),
    "modelled": ("Epoch smuggling model", 1.0, False),
    "estimate": ("our estimate", 1.0, True),
    "ifp": ("IFP projection (Oct 2026)", 0.55, False),
    "projected": ("our projection", 0.55, True),
    "none": ("not estimated", 1.0, False),
}
_CN_SRC_PROJ_YEARS = (2028, 2029, 2030)
_CN_SRC_IFP_FROM = 2026


def _cn_src_range_z(year):
    """The standard-normal z a year's stored low and high sit at: Epoch's
    rows are 5th-95th, IFP's (and the projection built on them) 10th-90th
    (`test_the_band_draws_cts_scenarios_and_the_mix_s_ranges`)."""
    return 1.2816 if year >= _CN_SRC_IFP_FROM else 1.6449


# SemiAnalysis's leased power of Chinese hyperscalers in APAC ex-China, GW at
# year end; 2030 extends 2029's growth.
_CN_SRC_OFFSHORE_GW = {2026: 1.45, 2027: 2.45, 2028: 2.8, 2029: 2.9,
                       2030: 3.0}

# H100e per MW of newly leased capacity grows with compute per watt (~1.3-1.6
# x/yr on the catalogue's US sites).
_CN_SRC_DENSITY_GROWTH = 1.4

# Past 2027 each legal and smuggled chip improves at Epoch's 16-bit ML
# hardware trend (37%/yr, doubling every 2.2 years; epoch.ai/data-insights/
# peak-performance-hardware-on-different-precisions): legal chips stay a
# generation behind the frontier, modelled as that smooth trend.
_CN_SRC_CHIP_PERF_GROWTH = 1.37

# Past 2027 the count of chips sold legally and smuggled grows this much a
# year (Pacing's `pc_legal_growth` / `pc_smug_growth` sliders).
_CN_SRC_LEGAL_COUNT_GROWTH = 0.10
_CN_SRC_SMUGGLED_COUNT_GROWTH = 0.10

# `_cn_src_with_policy` keywords that set the projection rather than a policy
# lever: the no-lever comparison carries them too.
_CN_SRC_GROWTH_KEYS = ("legal_growth", "smug_growth")


def _cn_src_mtime():
    return os.path.getmtime(data_path(_CN_SRC_FILE))


@st.cache_data
def load_china_compute_sources(mtime=None):
    """{'flow'|'stock': {period: {source: (h100e, p5, p95, basis)}}}, periods
    in file order."""
    path = data_path(_CN_SRC_FILE)
    with open(path) as f:
        lines = [ln for ln in f if not ln.lstrip().startswith('#')]
    out = {"flow": {}, "stock": {}}
    for r in csv.DictReader(lines):
        out[r['kind']].setdefault(r['period'], {})[r['source']] = (
            float(r['h100e']), float(r['p5']), float(r['p95']), r['basis'])
    return out


def _cn_src_projection(data, growth=_DUV_CN_OUTPUT_GROWTH,
                       legal_growth=_CN_SRC_LEGAL_COUNT_GROWTH,
                       smug_growth=_CN_SRC_SMUGGLED_COUNT_GROWTH):
    """Flows for `_CN_SRC_PROJ_YEARS`, and stocks for every year, stored and
    projected, each year's cohort retired `_CHIP_LIFE_YEARS` later
    (`_cn_src_retired`), in `data`'s format; merged over `data`'s, the
    retired stocks replace the stored ones.

    From the last stored year: domestic output grows at `growth` (its range
    at ÷/× `_DUV_CN_OUTPUT_SPREAD`, each from the last stored year's own
    central, low or high), capped at the CTS lithography ceiling on
    today's allocation; legal sales and smuggling each grow their chip
    count by `legal_growth` / `smug_growth` a year (fractions) while each
    chip improves `_CN_SRC_CHIP_PERF_GROWTH` a year; remote access adds
    SemiAnalysis's new offshore power at a density rising
    `_CN_SRC_DENSITY_GROWTH` a year. Legal sales, smuggling and remote
    access each keep the last stored year's relative range.
    """
    duv = load_duv_production(_duv_mtime())
    cap = {y: p50 * 1e6 for y, _lo, p50, _hi in duv["continue_trend"]}
    base = int(list(data["flow"])[-1])
    legal, smug, remote = (data["flow"][str(base)][k][:3]
                           for k in ("legal", "smuggled", "remote"))
    s0 = {k: v[:3] for k, v in data["stock"][str(base)].items()}
    gw = _CN_SRC_OFFSHORE_GW
    # Each of central, low and high grows from 2027's own value, so a low year
    # never starts above the stored low.
    dom = list(data["flow"][str(base)]["domestic"][:3])
    rates = (growth, growth / _DUV_CN_OUTPUT_SPREAD,
             growth * _DUV_CN_OUTPUT_SPREAD)
    flow, stock = {}, {}
    run = {k: list(v) for k, v in s0.items()}
    hw = _CN_SRC_CHIP_PERF_GROWTH
    for y in _CN_SRC_PROJ_YEARS:
        dom = [min(d * g, cap[y]) for d, g in zip(dom, rates)]
        f = {"domestic": tuple(dom),
             "legal": tuple(x * ((1.0 + legal_growth) * hw) ** (y - base)
                            for x in legal),
             "smuggled": tuple(x * ((1.0 + smug_growth) * hw) ** (y - base)
                               for x in smug),
             "remote": tuple(x * (gw[y] - gw[y - 1])
                             / (gw[base] - gw[base - 1])
                             * _CN_SRC_DENSITY_GROWTH ** (y - base)
                             for x in remote)}
        flow[str(y)] = {k: (*v, "projected") for k, v in f.items()}
        for k, v in f.items():
            run[k] = [r + x for r, x in zip(run[k], v)]
        stock[str(y)] = {k: (*v, "projected") for k, v in run.items()}
    return {"flow": flow,
            "stock": _cn_src_retired({**data["flow"], **flow},
                                     {**data["stock"], **stock})}


def _cn_src_retired(flow, stock):
    """`stock` ({period: {source: (h100e, p5, p95, basis)}}, cumulative)
    less every flow at least `_CHIP_LIFE_YEARS` older than its period, each
    of central, low and high its own, floored at 0."""
    life = _CHIP_LIFE_YEARS
    out = {}
    for p, rows in stock.items():
        gone = [flow[q] for q in flow if int(q) <= int(p) - life]
        out[p] = {k: tuple(max(r[i] - sum(g[k][i] for g in gone), 0.0)
                           for i in range(3)) + (r[3],)
                  for k, r in rows.items()}
    return out


def _cn_src_channel_cut(start, end, cuts, data=None,
                        legal_growth=_CN_SRC_LEGAL_COUNT_GROWTH,
                        smug_growth=_CN_SRC_SMUGGLED_COUNT_GROWTH):
    """Share of China's in-China compute growth (log) that cutting channels
    from `start` to `end` removes.

    `cuts` maps a source to the fraction of its additions stopped. Each
    year's flow is spread evenly across it, from the stored data and
    `_cn_src_projection` at the given chip-count growth rates; past the
    last projected year nothing more is
    removed. 1 − ln(S_end'/S_start) / ln(S_end/S_start) over the in-China
    stock, so the Pacing tab can compound it with its other cuts to China's
    domestic compute growth. 0.0 for an empty window or no cuts.
    """
    data = data or load_china_compute_sources(_cn_src_mtime())
    proj = _cn_src_projection(data, legal_growth=legal_growth,
                              smug_growth=smug_growth)
    flow = {**data["flow"], **proj["flow"]}
    if end <= start or not any(cuts.values()):
        return 0.0

    def _in_china(rows):
        return sum(rows[k][0] for k in _CN_SRC_IN_CHINA)

    # Chips retire `_CHIP_LIFE_YEARS` after they arrive, removed ones too.
    life = timedelta(days=365.25 * _CHIP_LIFE_YEARS)

    def _made_by(t):
        run = 0.0
        for p, rows in flow.items():
            y0 = datetime(int(p), 1, 1)
            y1 = datetime(int(p) + 1, 1, 1)
            run += _in_china(rows) * min(max((t - y0) / (y1 - y0), 0.0), 1.0)
        return run

    def _removed_by(t):
        out = 0.0
        for p, rows in flow.items():
            y0, y1 = datetime(int(p), 1, 1), datetime(int(p) + 1, 1, 1)
            lap = (min(t, y1) - max(start, y0)) / (y1 - y0)
            if lap > 0:
                out += lap * sum(rows[k][0] * f for k, f in cuts.items())
        return out

    def _stock_at(t):
        return _made_by(t) - _made_by(t - life)

    removed = _removed_by(end) - _removed_by(end - life)
    s0, s1 = _stock_at(start), _stock_at(end)
    if s0 <= 0 or s1 <= s0:
        return 0.0
    return float(1.0 - np.log((s1 - removed) / s0) / np.log(s1 / s0))


def _cn_src_with_policy(today, *, smug_cut=0.0, smug_start=None,
                        legal_cut=0.0, legal_start=None, remote_cut=None,
                        remote_share=1.0,
                        dom_cut=0.0, dom_cut_path=None, hbm_cut=0.0,
                        hbm_start=None, data=None,
                        legal_growth=_CN_SRC_LEGAL_COUNT_GROWTH,
                        smug_growth=_CN_SRC_SMUGGLED_COUNT_GROWTH):
    """China's compute mix by year under the Pacing tab's chip levers, on
    `_cn_src_projection` at the chip-count growth rates given.

    Smuggling falls by `smug_cut` (0-1) from `smug_start` and legal sales
    by `legal_cut` (0-1) from `legal_start` (dates; None is today), each
    year prorated by the share of it after its date. `hbm_cut` removes that share of
    domestic output from `hbm_start` (None is today). From `remote_cut`
    (a date, or None): `remote_share` (0-1) of new remote access and of the
    remote stock is lost.
    Domestic output's growth since today's year is slowed by `dom_cut`
    (0-1, the further-slowdown slider) and, year by year, by `dom_cut_path`
    ({year: 0-1}, the DUVi cuts): each year's flow growth g becomes
    g^(1 - cut), compounding. Stocks are the baseline's
    less the flows removed, each retired with its cohort. Same format as `load_china_compute_sources`.
    """
    data = data or load_china_compute_sources(_cn_src_mtime())
    proj = _cn_src_projection(data, legal_growth=legal_growth,
                              smug_growth=smug_growth)
    flow = {**data["flow"], **proj["flow"]}
    stock = {**data["stock"], **proj["stock"]}
    def _after(d, p):
        if d is None:
            return 0.0
        y0, y1 = datetime(int(p), 1, 1), datetime(int(p) + 1, 1, 1)
        return min(max((y1 - d) / (y1 - y0), 0.0), 1.0)

    out_f, out_s, cut_by = {}, {}, {}
    dom_ratio, v_prev = 1.0, None
    for p, rows in flow.items():
        mult = {"legal": 1.0 - legal_cut * _after(legal_start or today, p),
                "smuggled": 1.0 - smug_cut * _after(smug_start or today, p),
                "remote": 1.0 - remote_share * _after(remote_cut, p),
                "domestic": 1.0}
        v = rows["domestic"][0]
        if int(p) > today.year and v_prev and v > 0:
            cut = 1.0 - (1.0 - dom_cut) * (1.0 - (dom_cut_path or {}).get(p, 0.0))
            dom_ratio *= (v / v_prev) ** -cut
        mult["domestic"] = dom_ratio
        v_prev = v if v > 0 else v_prev
        mult["domestic"] *= 1.0 - hbm_cut * _after(hbm_start or today, p)
        out_f[p] = {k: (r[0] * mult[k], r[1] * mult[k], r[2] * mult[k], r[3])
                    for k, r in rows.items()}
        # Chips a lever kept out would have retired with their cohort.
        cut_by[p] = {k: r[0] - out_f[p][k][0] for k, r in rows.items()}
        removed = {k: sum(c[k] for q, c in cut_by.items()
                          if int(q) > int(p) - _CHIP_LIFE_YEARS)
                   for k in rows}
        lost = (remote_cut is not None
                and remote_cut < datetime(int(p) + 1, 1, 1))
        left = 1.0 - remote_share
        out_s[p] = {k: ((r[0] * left, r[1] * left, r[2] * left, r[3])
                        if k == "remote" and lost
                        else (max(r[0] - removed[k], 0.0),
                              max(r[1] - removed[k], 0.0),
                              max(r[2] - removed[k], 0.0), r[3]))
                    for k, r in stock[p].items()}
    return {"flow": out_f, "stock": out_s}


def _duv_cut_path(years, ban_imports, decay, growth,
                  wafer=_DUV_WAFER_SHARE_PCT / 100.0,
                  wafer_now=_DUV_WAFER_SHARE_NOW):
    """{year: share of that year's chip-output growth the DUVi policies
    remove} (`_duv_policy_cut` over each calendar year), so a cut that only
    binds in the 2030s costs China nothing earlier."""
    if not ban_imports and decay <= 0:
        return {}
    return {str(y): _duv_policy_cut(datetime(y, 1, 1), datetime(y + 1, 1, 1),
                                    ban_imports=ban_imports, decay=decay,
                                    growth=growth, wafer=wafer,
                                    wafer_now=wafer_now) or 0.0
            for y in years}


def _cn_src_growth_kw(mix):
    """The chip-count growth rates in `mix` (`_CN_SRC_GROWTH_KEYS`), which a
    no-lever comparison keeps."""
    return {k: v for k, v in (mix or {}).items() if k in _CN_SRC_GROWTH_KEYS}


def _cn_src_supply_cut(today, origin, mix):
    """t (years from `origin`) -> share of China's in-China compute growth
    the chip-supply levers in `mix` remove in that calendar year: 1 -
    ln-growth of the in-China stock with them over without, both at `mix`'s
    chip-count growth rates. Remote access is
    left out (the Pacing sim handles it as a setback); held at the last
    year's value after it, 0 before the first."""
    keep = {k: v for k, v in mix.items()
            if k not in ("remote_cut", "remote_share")}
    base = _cn_src_with_policy(today, **_cn_src_growth_kw(mix))
    pol = _cn_src_with_policy(today, **keep)

    def _in(rows):
        return sum(rows[k][0] for k in _CN_SRC_IN_CHINA)

    years = list(base["stock"])
    cuts = {}
    for a, b in zip(years, years[1:]):
        g0 = np.log(_in(base["stock"][b]) / _in(base["stock"][a]))
        g1 = np.log(_in(pol["stock"][b]) / _in(pol["stock"][a]))
        cuts[int(b)] = (min(max(1.0 - g1 / g0, 0.0), 1.0) if g0 > 0 else 0.0)
    if not cuts:
        return lambda t: 0.0
    first, last = min(cuts), max(cuts)

    def _cut(t):
        y = (origin + timedelta(days=float(t) * 365.25)).year
        return 0.0 if y < first else cuts[min(y, last)]
    return _cut


def _cn_src_compute_ratio(today, origin, mix, power):
    """t (years from `origin`) -> (China's installed compute under `mix` /
    with no levers) ** `power`, log-interpolated between year ends, 1 before
    the first and held after the last. `mix` is `_cn_src_with_policy`'s
    keywords. The base is the default projection, the one China's takeoff
    calibrates on (`_cn_tk_calibration`), so `mix`'s chip-count growth rates
    move the ratio as well as its levers. The Pacing tab scales China's AI
    speed-up and experiment compute by it, with `power`
    the Takeoff model's parallelization exponent: AI research labour grows
    with compute to that power there."""
    base = _cn_src_with_policy(today)
    pol = _cn_src_with_policy(today, **mix)
    xs, ys = [0.0], [0.0]
    for p in base["stock"]:
        b = sum(r[0] for r in base["stock"][p].values())
        c = sum(r[0] for r in pol["stock"][p].values())
        t = (datetime(int(p) + 1, 1, 1) - origin).days / 365.25
        if t > xs[-1] and b > 0 and c > 0:
            xs.append(t)
            ys.append(power * float(np.log(c / b)))
    if len(xs) == 1:
        return lambda t: 1.0
    xs, ys = np.array(xs), np.array(ys)
    return lambda t: float(np.exp(np.interp(t, xs, ys)))


def _duv_log_p50(rows, t):
    """log10 P50 at fractional year `t`, each year's output dated mid-year.

    Log-linear between years, clamped to the table's span; a zero P50 (the
    2026 'trend' rows round to 0–1) is floored at 0.5M so the log stays finite.
    """
    xs = [y + 0.5 for y, *_ in rows]
    ys = [np.log10(max(p50, 0.5)) for _y, _lo, p50, _hi in rows]
    return float(np.interp(t, xs, ys))


def _duv_frac_year(d):
    return d.year + (d.timetuple().tm_yday - 1) / 365.25


def _duv_realized_grid(n=15, growth=_DUV_CN_OUTPUT_GROWTH):
    """Quantile grid of (log10 2026 output in M H100e, log10 growth ×/yr).

    China's output absent any lithography limit: the IFP 2026 range, growing
    at `growth` ×/yr (median, spread ÷/× `_DUV_CN_OUTPUT_SPREAD`), both
    lognormal from their 10th/90th. Deterministic, so reruns agree.
    """
    z = [statistics.NormalDist().inv_cdf((k + 0.5) / n) for k in range(n)]

    def _ln(lo, hi):
        mu, sd = (np.log10(lo) + np.log10(hi)) / 2, (np.log10(hi / lo)) / 2.5631
        return [mu + sd * q for q in z]

    lv = _ln(*_DUV_CN_2026_H100E)
    return [(a, b) for a in lv
            for b in _ln(growth / _DUV_CN_OUTPUT_SPREAD,
                         growth * _DUV_CN_OUTPUT_SPREAD)]


def _duv_wafer_share(t, wafer, wafer_now=_DUV_WAFER_SHARE_NOW):
    """Wafer-bound share of China's AI chip output at year `t`: `wafer_now`
    to `wafer` in a straight line over _DUV_WAFER_FROM.._DUV_WAFER_BY."""
    f = min(max((t - _DUV_WAFER_FROM) / (_DUV_WAFER_BY - _DUV_WAFER_FROM),
                0.0), 1.0)
    return wafer_now + (wafer - wafer_now) * f


def _duv_log_output(t, lv0, lg, rows, decay=0.0, wafer=0.0, wafer_now=0.0):
    """log10 China output at year `t`: its own trend, capped by what its
    lithography fleet can print, that fleet shrinking `decay`/yr without
    servicing. The wafer-bound share of the trend (`_duv_wafer_share`)
    shrinks with the fleet at once; the rest is HBM-limited, so lost
    scanners cost it output only once the shrunken fleet falls below it."""
    cap = _duv_log_p50(rows, t)
    trend = lv0 + lg * (t - 2026.5)
    if decay > 0:
        left = (1.0 - decay) ** max(t - _DUV_POLICY_YEAR, 0.0)
        cap += np.log10(left)
        w = _duv_wafer_share(t, wafer, wafer_now)
        trend += np.log10(1.0 - w + w * left)
    return min(trend, cap)


def _duv_policy_cut(start, end, ban_imports=True, decay=0.0,
                    alloc=_DUV_BAN_ALLOC, data=None,
                    growth=_DUV_CN_OUTPUT_GROWTH,
                    wafer=_DUV_WAFER_SHARE_PCT / 100.0,
                    wafer_now=_DUV_WAFER_SHARE_NOW):
    """Share of China's chip-output growth the DUVi policies remove, start→end.

    1 − (OOM/yr under the policy) / (OOM/yr with imports and servicing
    continuing), averaged over `_duv_realized_grid`. China's output is its own
    trend capped by the report's ceiling, so an import ban bites only once
    the banned ceiling binds, which today's low output puts years out.
    `decay` (fraction/yr) is the servicing ban: it erodes the fleet, so it
    lowers the ceiling from 2027, cuts the wafer-bound share of output
    (`wafer_now` rising to `wafer` by _DUV_WAFER_BY) at once, and the HBM-limited rest once that eroded
    ceiling falls to it. None when the window is empty.
    """
    data = data or load_duv_production(_duv_mtime())
    t0, t1 = _duv_frac_year(start), _duv_frac_year(end)
    if t1 - t0 < 0.25:
        return None
    if not ban_imports and decay <= 0:
        return 0.0
    cont = data[f"continue_{alloc}"]
    pol = data[f"banned_{alloc}"] if ban_imports else cont
    cuts = []
    for lv0, lg in _duv_realized_grid(growth=growth):
        g_c = (_duv_log_output(t1, lv0, lg, cont)
               - _duv_log_output(t0, lv0, lg, cont)) / (t1 - t0)
        g_p = (_duv_log_output(t1, lv0, lg, pol, decay, wafer, wafer_now)
               - _duv_log_output(t0, lv0, lg, pol, decay, wafer, wafer_now)
               ) / (t1 - t0)
        if g_c > 0:
            cuts.append(min(max(1.0 - g_p / g_c, 0.0), 1.0))
    return float(np.mean(cuts)) if cuts else None


def _cn_src_total_label(h100e):
    """A bar's total, as 40k or 1.2M or 45M."""
    if h100e < 1e6:
        return f"{h100e / 1e3:,.0f}k"
    return f"{h100e / 1e6:.1f}M" if h100e < 1e7 else f"{h100e / 1e6:.0f}M"


def _cn_src_proj_note():
    """The projection's rules, in words, for its hover."""
    g, sp = _DUV_CN_OUTPUT_GROWTH, _DUV_CN_OUTPUT_SPREAD
    return (f"Past 2027: Huawei and Cambricon output grows \u00d7{g:g}/yr "
            f"(\u00d7{g / sp:.1f}\u2013{g * sp:.1f}, the lithography "
            "section's rate), capped at CTS's lithography ceiling on today's "
            "allocation; legal and smuggled chips grow "
            f"{_CN_SRC_LEGAL_COUNT_GROWTH:.0%} and "
            f"{_CN_SRC_SMUGGLED_COUNT_GROWTH:.0%} a year in number from "
            "2027's, each chip "
            f"\u00d7{_CN_SRC_CHIP_PERF_GROWTH:g}/yr more powerful (Epoch's "
            "hardware trend; legal chips stay a generation behind it), the "
            "count rates being the Pacing tab's slider defaults; remote "
            "access adds SemiAnalysis's new "
            "offshore leasing (2.45 GW in 2027 to ~3 GW in 2030) at "
            f"\u00d7{_CN_SRC_DENSITY_GROWTH:g}/yr more H100e per MW.")
