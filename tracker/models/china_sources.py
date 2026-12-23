"""China's AI compute by source (`china_compute_sources.csv`) and the lithography ceiling
(`cts_duv_production.csv`): history, projection and policy cuts (docs/china-pacing.md)."""

from datetime import datetime, timedelta
import csv
import os
import statistics

import numpy as np
import streamlit as st

from tracker.config import data_path
from tracker.export_law import _export_law_on


# The Data Centers tab charts shares of what Epoch *catalogues* — frontier
# training sites, overwhelmingly American. Epoch says as much itself: the
# data-center hub covers "a minority of the estimated global AI compute
# stock" (epoch.ai/data/ai-chip-owners, updated May 2026). This section is
# the judgment layer over that catalogue: published country-level estimates
# of the whole installed stock, with their disagreement as the spread.
#
# Anchors, all public and all by *location*, not owner:
#   • Epoch, AI chip imports explorer (end-Jun 2026): US 19.35M and China
#     2.778M (domestic production included) of 27.55M H100e arrived
#     worldwide, ~70% and 10.08%. Epoch's GPU-clusters / AI-supercomputers
#     data is a sample of clusters, not a count of chips: not used.
#   • Epoch, "Diversion and resale: estimating compute smuggling to China":
#     660k H100e smuggled through 2025 (290k–1.6M) — about a third of
#     China's total compute and about 3% of the global stockpile, i.e.
#     China ≈ 2M H100e of a ≈22M global stock at end-2025, nearer 9%.
#   • AI-2027 tracker: ~12% of AI-relevant compute in China, mid-2026.
#     RAND, as re-quoted: ~15%.
#   • CTS (Dec 2026): China ~5.4M H100e at end-2026 by every channel, ~3.7M
#     of it in China, against ~40M for the US at ~75% of the world: China
#     ~7% by location. IFP (Oct 2026) had ~4.6M, ~3.6M and ~77%.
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

# China's realized 2026 AI chip output, M H100e as a 10th–90th range: the
# Chinese-designed chips CTS's compute paper installs in 2026, the stored
# 2026 domestic flow in china_compute_sources.csv (0.85M). IFP (Oct 2026)
# had 0.80–1.26M and Epoch measured +0.43M in H1 alone.
_DUV_CN_2026_H100E = (0.63, 1.09)
_DUV_POLICY_YEAR = 2027.0             # the ban and the servicing cut both bite

# Growth of that output in H100e, ×/yr: median, with the 10th–90th spread at
# ÷/× _DUV_CN_OUTPUT_SPREAD. Chip output, not installed compute. The median
# is the rate of CTS's no-new-controls path, the stored domestic flows
# (2.3M H100e installed in 2027 to 37.6M in 2030, ×2.53/yr; 0.85M in 2026 at
# that rate gives 2030's too): wafer starts ×1.26, the share on AI chips
# ×1.26, yields ×1.27 and compute per chip ×1.65 a year over 2028–30, with
# HBM never limiting chip count. IFP has ×1.3 for 2026→27 (HBM binds);
# Epoch's domestic H100e went ×1.8 over 2025→26. The import-ban cut is most
# sensitive to this, so Pacing exposes it (`pc_duv_growth`), which also
# tilts the stored path (`_cn_src_projection`).
_DUV_CN_OUTPUT_GROWTH = 2.5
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
# CHINA_COMPUTE_JUDGMENTS.md §5. The 2028 default is CTS's: with HBM never
# limiting chip count, all of China's output is wafer-bound.
_DUV_WAFER_SHARE_NOW = 0.30
_DUV_WAFER_SHARE_PCT = 100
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


# China's compute by source: Epoch chip data and smuggling model to 2025, then
# CTS's no-new-controls path for 2026-30 (derivations in the file's `#`
# header), which `_cn_src_projection` tilts under Pacing's growth sliders.
_CN_SRC_FILE = 'china_compute_sources.csv'
_CN_SRC_SOURCE_SMUGGLING = _WC_SOURCE_SMUGGLING
_CN_SRC_SOURCE_OWNERS = "https://epoch.ai/data/ai-chip-owners"
_CN_SRC_SOURCE_IFP = "https://ifp.org/how-to-increase-americas-ai-lead-over-china/"
_CN_SRC_SOURCE_CTS = "https://techstatecraft.org/compute"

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
    "cts": ("CTS, no new controls (Dec 2026)", 0.55, False),
    "law": ("CTS's path cut by the new export-control law, our reading", 0.55, True),
    "projected": ("CTS's path at these growth rates", 0.55, True),
    "none": ("not estimated", 1.0, False),
}
# The stored CTS years the growth sliders tilt, from the year before them.
_CN_SRC_PROJ_YEARS = (2028, 2029, 2030)
_CN_SRC_CTS_FROM = 2026


def _cn_src_range_z(year):
    """The standard-normal z a year's stored low and high sit at: Epoch's
    rows are 5th-95th, CTS's 10th-90th
    (`test_the_band_draws_cts_scenarios_and_the_mix_s_ranges`)."""
    return 1.2816 if year >= _CN_SRC_CTS_FROM else 1.6449


# Each legal and smuggled chip improves at Epoch's 16-bit ML hardware trend
# (37%/yr, doubling every 2.2 years; epoch.ai/data-insights/
# peak-performance-hardware-on-different-precisions), so a channel's compute
# growth splits into that and its chip count.
_CN_SRC_CHIP_PERF_GROWTH = 1.37

# Yearly growth in the count of chips sold legally and smuggled past 2027
# that CTS's stored path amounts to at that chip trend (Pacing's
# `pc_legal_growth` / `pc_smug_growth` slider defaults, to the slider's 5%
# step). Legal: compute added goes 1.01M H100e in 2027 to 5.05M in 2030,
# x1.71/yr, uncontrolled workstation cards doubling yearly after the last
# licensed H200s arrive in 2027. Smuggled: 1.64M to 12.4M, x1.96/yr (43%
# in count), 1.4% of US-designed chips sold in 2027 rising to 2.9% in 2030.
_CN_SRC_LEGAL_COUNT_GROWTH = 0.25
_CN_SRC_SMUGGLED_COUNT_GROWTH = 0.45

# `_cn_src_with_policy` keywords that set the projection rather than a policy
# lever: the no-lever comparison carries them too.
_CN_SRC_GROWTH_KEYS = ("legal_growth", "smug_growth")


# The Export Controls Modernization Act (S. 6088, `_export_law_on`), as what
# each channel keeps of CTS's no-new-controls path by year. The derivation,
# section by section of the act, is CHINA_COMPUTE_JUDGMENTS.md, 16; legal
# sales are untouched. Domestic and smuggled keep a share of the year's
# flow; remote access, a year-end stock, keeps a share of the stock.
_CN_LAW_DOMESTIC_KEEP = {2027: 0.965, 2028: 0.83, 2029: 0.61, 2030: 0.40}
_CN_LAW_SMUGGLED_KEEP = {2027: 1.0, 2028: 2 / 3, 2029: 2 / 3, 2030: 2 / 3}
_CN_LAW_REMOTE_KEEP = {2027: 0.60, 2028: 0.444, 2029: 0.347, 2030: 0.333}


def _cn_src_mtime(law=None):
    """The cache key of China's compute mix: the file's mtime, and whether the
    export-control law bends its path (the shared setting unless given)."""
    return (os.path.getmtime(data_path(_CN_SRC_FILE)),
            _export_law_on() if law is None else bool(law))


def _cn_src_under_law(out):
    """`out` (`load_china_compute_sources`' format) with `_CN_LAW_*` applied.
    Each row keeps its relative range; stocks move by the flows removed."""
    flow = {p: dict(rows) for p, rows in out["flow"].items()}
    stock = {p: dict(rows) for p, rows in out["stock"].items()}

    def scaled(row, central):
        k = central / row[0] if row[0] else 0.0
        return (central, row[1] * k, row[2] * k, "law")
    for key, keep in (("domestic", _CN_LAW_DOMESTIC_KEEP),
                      ("smuggled", _CN_LAW_SMUGGLED_KEEP)):
        gone = 0.0
        for y, k in keep.items():
            f, s = out["flow"][str(y)][key], out["stock"][str(y)][key]
            gone += f[0] * (1.0 - k)
            if gone > 0:
                flow[str(y)][key] = scaled(f, f[0] * k)
                stock[str(y)][key] = scaled(s, s[0] - gone)
    for y, k in _CN_LAW_REMOTE_KEEP.items():
        f, s = out["flow"][str(y)]["remote"], out["stock"][str(y)]["remote"]
        stock[str(y)]["remote"] = scaled(s, s[0] * k)
        flow[str(y)]["remote"] = scaled(
            f, max(s[0] * k - stock[str(y - 1)]["remote"][0], 0.0))
    return {"flow": flow, "stock": stock}


def _cn_src_ceiling(flow):
    """{year: P50 M H100e a year} China's lithography allows on the AI-push
    allocation: DUVi imports banned when the law bends `flow`."""
    duv = load_duv_production(_duv_mtime())
    law = flow["2027"]["domestic"][3] == "law"
    return {y: p50 for y, _lo, p50, _hi in
            duv[f"{'banned' if law else 'continue'}_{_DUV_BAN_ALLOC}"]}


@st.cache_data
def load_china_compute_sources(mtime=None):
    """{'flow'|'stock': {period: {source: (h100e, p5, p95, basis)}}}, periods
    in file order; `mtime` is `_cn_src_mtime`'s key, whose second part says
    whether the export-control law applies."""
    path = data_path(_CN_SRC_FILE)
    with open(path) as f:
        lines = [ln for ln in f if not ln.lstrip().startswith('#')]
    out = {"flow": {}, "stock": {}}
    for r in csv.DictReader(lines):
        out[r['kind']].setdefault(r['period'], {})[r['source']] = (
            float(r['h100e']), float(r['p5']), float(r['p95']), r['basis'])
    return _cn_src_under_law(out) if mtime and mtime[1] else out


def _cn_src_projection(data, growth=_DUV_CN_OUTPUT_GROWTH,
                       legal_growth=_CN_SRC_LEGAL_COUNT_GROWTH,
                       smug_growth=_CN_SRC_SMUGGLED_COUNT_GROWTH):
    """Flows for `_CN_SRC_PROJ_YEARS`, and stocks for every year, each
    year's cohort retired `_CHIP_LIFE_YEARS` later (`_cn_src_retired`), in
    `data`'s format; merged over `data`'s, the retired stocks replace the
    stored ones.

    The stored years are CTS's no-new-controls path, or that path under the
    export-control law, returned as loaded at the default rates. Another rate tilts a channel's flow k years past
    `_CN_SRC_PROJ_YEARS`' base by (rate / default) ** k: domestic output by
    `growth` (x/yr), capped at the CTS lithography ceiling on the AI-push
    allocation (the one the DUVi levers read) when faster; legal sales and
    smuggling by
    their chip-count growth (fractions). Central, low and high each move by
    their own flow's change, and a tilted row reads "projected". Remote
    access has no rate.
    """
    cap = {y: p50 * 1e6 for y, p50 in _cn_src_ceiling(data["flow"]).items()}
    base = _CN_SRC_PROJ_YEARS[0] - 1
    tilt = {"domestic": growth / _DUV_CN_OUTPUT_GROWTH,
            "legal": (1.0 + legal_growth) / (1.0 + _CN_SRC_LEGAL_COUNT_GROWTH),
            "smuggled": (1.0 + smug_growth) / (1.0 + _CN_SRC_SMUGGLED_COUNT_GROWTH)}
    flow, stock, moved = {}, {}, {}
    for y in _CN_SRC_PROJ_YEARS:
        flow[str(y)], stock[str(y)] = {}, {}
        for k, r in data["flow"][str(y)].items():
            t = tilt.get(k, 1.0)
            f = r[:3] if t == 1.0 else tuple(x * t ** (y - base) for x in r[:3])
            if k == "domestic" and t > 1.0:
                # The ceiling stops a faster rate, never the stored path.
                f = tuple(min(x, max(cap[y], x0)) for x, x0 in zip(f, r[:3]))
            moved[k] = tuple(m + a - b for m, a, b in zip(moved.get(k, (0.0,) * 3), f, r[:3]))
            basis = r[3] if t == 1.0 else "projected"
            flow[str(y)][k] = (*f, basis)
            s = data["stock"][str(y)][k]
            stock[str(y)][k] = (*(max(a + m, 0.0) for a, m in zip(s[:3], moved[k])), basis)
    return {"flow": flow,
            "stock": _cn_src_retired({**data["flow"], **flow},
                                     {**data["stock"], **stock})}


# Past the stored years the mix runs on to the lithography table's last
# year, Pacing's furthest horizon (`_cn_src_extended`).
_CN_SRC_EXT_LAST = 2035


def _cn_src_extended(flow, stock):
    """`flow` and retired `stock` run on from their last year to
    `_CN_SRC_EXT_LAST`, a judgment CTS's path stops short of: domestic
    output grows with the CTS lithography ceiling (AI-push allocation, the
    one the DUVi levers read), keeping the share of it the last stored year
    uses; legal sales, smuggling and remote access grow with US-and-allied
    chip output, their share of it held. Each cohort retires
    `_CHIP_LIFE_YEARS` later. Carrying each stock on at its last year's
    growth instead compounds 2030's x2.4 past the world's own chips
    (`test_the_mix_runs_on_past_2030_with_the_ceiling_and_us_output`)."""
    duv = load_duv_production(_duv_mtime())
    cap = _cn_src_ceiling(flow)
    us = {y: p50 for y, _lo, p50, _hi in duv["us"]}
    flow, stock = dict(flow), dict(stock)
    for y in range(max(int(p) for p in flow) + 1, _CN_SRC_EXT_LAST + 1):
        prev, old = flow[str(y - 1)], flow.get(str(y - _CHIP_LIFE_YEARS))
        f = {k: tuple(x * (cap if k == "domestic" else us)[y]
                      / (cap if k == "domestic" else us)[y - 1] for x in r[:3])
             for k, r in prev.items()}
        flow[str(y)] = {k: (*v, "projected") for k, v in f.items()}
        stock[str(y)] = {
            k: (*(max(s + a - (old[k][i] if old else 0.0), 0.0)
                  for i, (s, a) in enumerate(zip(stock[str(y - 1)][k][:3], v))),
                "projected")
            for k, v in f.items()}
    return flow, stock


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
    `_cn_src_projection` at the given chip-count growth rates, run on by
    `_cn_src_extended`. 1 − ln(S_end'/S_start) / ln(S_end/S_start) over the in-China
    stock, so the Pacing tab can compound it with its other cuts to China's
    domestic compute growth. 0.0 for an empty window or no cuts.
    """
    data = data or load_china_compute_sources(_cn_src_mtime())
    proj = _cn_src_projection(data, legal_growth=legal_growth,
                              smug_growth=smug_growth)
    flow, _stock = _cn_src_extended({**data["flow"], **proj["flow"]},
                                    {**data["stock"], **proj["stock"]})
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
    `_cn_src_projection` at the chip-count growth rates given, run on to
    `_CN_SRC_EXT_LAST` (`_cn_src_extended`).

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
    flow, stock = _cn_src_extended({**data["flow"], **proj["flow"]},
                                   {**data["stock"], **proj["stock"]})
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


def _cn_src_compute_ratio(today, origin, mix, power, base=None, data=None):
    """t (years from `origin`) -> (China's installed compute under `mix` /
    with no levers) ** `power`, log-interpolated between year ends, 1 before
    the first and held after the last. `mix` is `_cn_src_with_policy`'s
    keywords. The base is the default projection, the one China's takeoff
    calibrates on (`_cn_tk_calibration`), so `mix`'s chip-count growth rates
    move the ratio as well as its levers. The Pacing tab scales China's AI
    speed-up and experiment compute by it, with `power`
    the Takeoff model's parallelization exponent: AI research labour grows
    with compute to that power there."""
    base = _cn_src_with_policy(today, data=base)
    pol = _cn_src_with_policy(today, data=data, **mix)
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


def _cn_law_ratio(today, origin):
    """t (years from `origin`) -> China's installed compute under the
    export-control law over CTS's no-new-controls path."""
    return _cn_src_compute_ratio(today, origin, {}, 1.0,
                                 base=load_china_compute_sources(_cn_src_mtime(law=False)),
                                 data=load_china_compute_sources(_cn_src_mtime(law=True)))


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

    China's output absent any lithography limit: CTS's 2026 range, growing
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


def _cn_law_note():
    """What the export-control law takes off CTS's path, in words."""
    pct = lambda keep, y: f"{1 - keep[y]:.0%}"
    return ("The Export Controls Modernization Act, passed Dec 21, 2026 and not yet "
            "signed, as we read it against CTS's estimates. Chinese-made chips: no new "
            "DUV immersion tools or parts for advanced fabs from about mid-2027, so "
            f"output is {pct(_CN_LAW_DOMESTIC_KEEP, 2028)} lower in 2028 and "
            f"{pct(_CN_LAW_DOMESTIC_KEEP, 2030)} in 2030. Rented: a licence to use US "
            "chips anywhere, US data centers included, so "
            f"{pct(_CN_LAW_REMOTE_KEEP, 2027)} less at end-2027 and "
            f"{pct(_CN_LAW_REMOTE_KEEP, 2030)} at end-2030. Smuggled: location checks "
            f"on exported chips, {pct(_CN_LAW_SMUGGLED_KEEP, 2028)} less from 2028 "
            "(our judgment). Legal sales are unchanged: H200s stay licensable and "
            "workstation cards uncontrolled. The path it starts from: ")


def _cn_src_proj_note():
    """The projected path, in words, for its hover."""
    g = _DUV_CN_OUTPUT_GROWTH
    return ((_cn_law_note() if _export_law_on() else "") +
            "2026\u201330 is CTS's \u201cno new controls\u201d case: US "
            "export controls as of November 2026, the remote-access rule "
            "included. Chinese-designed chips follow China's 7nm wafer "
            f"capacity, about \u00d7{g:g}/yr in compute, with HBM never "
            "limiting chip count; the last licensed H200s arrive in 2027 "
            "and uncontrolled workstation cards then double yearly (about "
            f"{_CN_SRC_LEGAL_COUNT_GROWTH:.0%} a year in chip count at "
            f"\u00d7{_CN_SRC_CHIP_PERF_GROWTH:g}/yr per chip); smuggling is "
            "1.4% of US-designed chips sold in 2027, rising to 2.9% in 2030 "
            f"(about {_CN_SRC_SMUGGLED_COUNT_GROWTH:.0%} a year in count); "
            "Chinese firms want to rent 3% of the compute added outside "
            "China each year and get 80% of it, much of it in US data "
            "centers, which that rule does not cover. The three rates are "
            "the Pacing tab's slider defaults.")
