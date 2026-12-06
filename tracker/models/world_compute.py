"""Where the world's compute is: regional stock shares with their uncertainty."""

from datetime import datetime

import numpy as np

from tracker.config import _APP_SEED
from tracker.stats import _seeded_rng
from tracker.models.datacenters import (
    _dc_region_of, _DC_REGION_OTHER, _dc_series_for_metric, _dc_site_country, _dc_val_at,
)
from tracker.models.china_sources import (
    _CHIP_LIFE_YEARS, _cn_src_range_z, _cn_src_with_policy, _duv_mtime, load_duv_production,
)


_WC_SOURCE_COVERAGE = "https://epoch.ai/data/ai-chip-owners"
_WC_SOURCE_CHIP_IMPORTS = "https://epoch.ai/data/ai-chip-imports-documentation/methodology"
_WC_SOURCE_STARGATE_UAE = "https://epoch.ai/data/ai-data-centers/directory/openai-stargate-uae"
_WC_CN = "China domestic"

# The regions outside China as (label, central share %, 10th pct, 90th pct).
# They split whatever the world total leaves outside China, so only their
# ratios matter. The four besides the US are world shares as published; the
# US is sized from Epoch's chip imports explorer to hold
# `_WC_US_OF_NON_CHINA` of the world outside China, 19.8M of the
# 27.39M - 2.637M H100e arrived by end-Jun 2026, its 80% range the same
# ratio to central as before (68-82 around 76)
# (`test_the_us_holds_chip_imports_share_of_the_world_outside_china`).
_WC_US_OF_NON_CHINA = 19.8 / (27.39 - 2.637)
_WC_REGIONS_EX_US = (
    ("SEA", 3.0, 1.5, 6.0),
    ("UAE", 0.6, 0.3, 1.5),
    ("Europe/UK", 6.0, 3.5, 9.0),
    ("Other", 4.0, 2.0, 7.0),
)
_WC_US_MID = (sum(m for _, m, _, _ in _WC_REGIONS_EX_US)
              * _WC_US_OF_NON_CHINA / (1 - _WC_US_OF_NON_CHINA))
_WC_REGIONS = ((("US domestic", _WC_US_MID, _WC_US_MID * 68 / 76,
                 _WC_US_MID * 82 / 76),) + _WC_REGIONS_EX_US)

# Chart order: the US, then China, then the rest.
_WC_LABELS = (_WC_REGIONS[0][0], _WC_CN) + tuple(
    lab for lab, *_ in _WC_REGIONS[1:])
_WC_NOTES = {
    "US domestic":
        "Epoch's AI chip imports explorer puts the US at 19.8M of 27.39M "
        "H100e arrived worldwide by end-Jun 2026 (~72%), and IFP at ~77% of "
        "the world's AI compute at end-2026.",
    "China domestic":
        "Computed, not set: the China tab's compute mix inside China "
        "(domestic chips, legal sales, smuggling) over the world total. "
        "The published estimates disagree most here: Epoch's chip imports "
        "explorer says 9.6% (end-Jun 2026), the AI-2027 tracker 12%, Epoch's "
        "own smuggling "
        "estimate about 9% at end-2025, and IFP's chip count about 7% at "
        "end-2026.",
    "SEA":
        "Johor has roughly 3 GW approved or building, but most of that is "
        "still pipeline, and its tenants are a mix of US hyperscalers and "
        "Chinese labs. SemiAnalysis has Chinese firms leasing about 1.45 GW "
        "in Asia outside China in 2026, flattening near 2.9 GW by 2029.",
    "UAE":
        "Epoch's AI chip imports explorer does not list the UAE: it sits in "
        "\u201cAll others\u201d, 1.0M H100e cumulative to Jun 2026 across "
        "every unlisted country, with UAE accelerator trade about $1.2B over "
        "2023Q3\u20132026Q2. Epoch's Stargate UAE page has 0 MW operational "
        "at its last image, 200 MW projected for Dec 2026 and a 1 GW median "
        "for Jan 2028, nothing sourced beyond; after Iranian strikes on Gulf "
        "data centers (Mar 2026), Reuters reports the 5 GW campus being "
        "redesigned as dispersed sites. Grown at Other's rate.",
    "Europe/UK":
        "The largest piece of what is left after the US and China, and much "
        "of it is US firms building abroad \u2014 Microsoft and Nscale in "
        "Norway and Portugal, Google in the UK \u2014 since these shares go "
        "by location, not owner.",
    "Other":
        "Japan, Korea and India, plus the Gulf outside the UAE \u2014 Saudi "
        "Arabia's Humain brought twin 100 MW campuses online in 2026 and is "
        "aiming at 1.9 GW by 2030. Sized as the remainder.",
}

# Growth of each region outside China, ×/yr as (central, p10, p90). They
# split the non-China total (`_wc_split_paths`), so only their ratios matter;
# the total itself comes from the world identity below.
#   • US (2.1×, 1.65–2.75×): below the rest on purpose, so its share of the
#     compute outside China falls from ~80% today to ~77% at end-2030, as in
#     CTS's compute paper (Dec 2026: the US takes 84% of the compute added
#     outside China in 2026, 82% in 2027 and 76% from 2028, as building
#     outside the US gains share). The catalogue's US sites aggregate to
#     ~1.9×/yr to end-2028.
#   • Rates are power growth times compute per watt (derivations in
#     CHINA_COMPUTE_JUDGMENTS.md). SemiAnalysis's China Datacenter Model
#     (Sep 2026) is the power check for SEA; the catalogue's US sites put
#     compute per watt at ~1.3–1.6×/yr.
#   • SEA (2.0×, 1.5–3.2×): set below the US on purpose. SemiAnalysis has
#     Chinese firms' leased power in APAC ex-China, most of it the
#     Singapore–Johor–Batam hub, at ~0.85 → 1.45 → 2.45 → 2.8 → 2.9 GW over
#     2025–29: ~1.3×/yr from 2026 and flattening, i.e. 1.6–2.0× in compute.
#     So SEA's share drifts down after 2027 instead of compounding up. The
#     top end stays wide for the US hyperscalers' share of Johor, which that
#     series omits.
#   • UAE (2.2×, 1.5–3.5×): Other's central rate, so its share roughly holds.
#     Epoch's AI chip imports explorer leaves it inside "All others" (1.0M
#     H100e cumulative to Jun 2026 across every unlisted country; UAE
#     accelerator trade ~$1.2B over 2023Q3–2026Q2), and Epoch's Stargate UAE
#     page has 0 MW operational, 253k H100e / 200 MW projected Dec 2026 and
#     2.02M H100e / 1 GW median Jan 2028, nothing sourced beyond. Reuters has
#     the 5 GW campus redesigned as dispersed sites after Iranian strikes on
#     Gulf data centers (Mar 2026). Little more chip supply given Iran.
#   • Europe keeps pace with the US because most of its buildout *is* US firms
#     (Microsoft/Nscale, Google, CoreWeave); the catalogue's European sites
#     grow ~1.8×/yr to end-2028.
#   • Other is mature Japan/Korea/India plus a fast Gulf ramp outside the UAE
#     (Saudi Arabia's Humain), hence a middling rate with a wide top.
# How much of each region's growth rate rides on one global shock (chip
# supply, a capex cycle) rather than its own circumstances — the loading on
# that shock, so two regions' log-rates correlate at the product of theirs.
# Drawn independently, the split says a low-US world is one where somebody
# else ran away with the buildout, which has it backwards: most non-US
# capacity outside China is US firms building abroad on US-supplied chips,
# so a US slowdown is a slowdown in SEA, Europe and the Gulf too. Loadings
# leave every region's marginal rate spread exactly as stated; only the
# joint moves.
_WC_COMMON_LOAD = {
    "US domestic": 0.90,
    "Europe/UK": 0.85,
    "SEA": 0.80,
    "UAE": 0.80,
    "Other": 0.70,
}
_WC_GROWTH = (
    ("US domestic", 2.1, 1.65, 2.75),
    ("SEA", 2.0, 1.5, 3.2),
    ("UAE", 2.2, 1.5, 3.5),
    ("Europe/UK", 2.3, 1.7, 3.2),
    ("Other", 2.2, 1.6, 3.2),
)

# The world's installed AI compute is an accounting identity (`_wc_stocks`):
# Epoch's AI chip sales total at end-2025 (dense 8-bit, cumulative
# deliveries from every tracked designer: Nvidia, Google, AMD, Amazon,
# Huawei, Cambricon), plus each later year's US-and-allied chip output from
# the CTS report (`load_duv_production()["us"]`) and China's domestic output
# from its compute mix, each year's chips retired `_CHIP_LIFE_YEARS` later.
# Both count dense 8-bit H100e (CTS since its 2026-11-16
# revision). CTS gives only calendar-year output, so Epoch's mid-2026 sales
# reading is a knot that splits 2026 between H1 and H2; Epoch's arrived count
# below stays an independent check
# (`test_world_stock_is_epochs_anchor_plus_every_chip_made_since`).
_WC_SOURCE_CHIP_SALES = "https://epoch.ai/data/ai-chip-sales"

_WC_WORLD_END2025 = 20.4e6
_WC_WORLD_MID2026 = (datetime(2026, 6, 30), 31.7e6, 27.8e6, 36.0e6)

# Installed means arrived: Epoch's AI chip imports explorer assumes a chip
# arrives about two months after it is sold, an assumption, not a
# measurement, and reads 27.39M H100e arrived worldwide by end-Jun 2026 (90%
# 24.64-30.21M). `_wc_stocks` reads the US-and-allied part of the world that
# much earlier; China's in-China stock is not lagged (its legal and smuggled
# channels are customs- or arrival-based, and its domestic chips never ship).
# `_WC_WORLD_MID2026` is a knot in the unlagged series, this checks the
# lagged one (`test_world_stock_is_epochs_anchor_plus_every_chip_made_since`).
_WC_ARRIVAL_LAG_YEARS = 2 / 12

# CTS's low-to-high US-and-allied output for 2027 (107-131M H100e around
# 119M) tops both other forecasts: AI-2027's compute forecast has 60M
# made in 2027, and Epoch's measured 3.3×/yr carried from >10M sold in 2025
# gives ~109M. From `_WC_US_WIDE_FROM` on, the band's low and high are the
# wider of CTS's own ratio to central and these two levels over CTS's 2027
# central, so the low is AI-2027's and the high CTS's own
# (`test_the_band_draws_cts_scenarios_and_the_mix_s_ranges`); 2026 keeps
# CTS's range.
_WC_US_WIDE_FROM = 2027
_WC_US_LOW_RATIO = 60 / 119
_WC_US_HIGH_RATIO = 109 / 119
_WC_WORLD_ARRIVED_MID2026 = (datetime(2026, 6, 30), 27.39e6, 24.64e6, 30.21e6)

# Epoch's AI chip imports explorer (`_WC_SOURCE_CHIP_IMPORTS`): China,
# domestic production included, at 2.637M H100e of 27.39M arrived worldwide
# at end-Jun 2026 (China's conditional 90% 2.26-2.96M), as (date, share %,
# China H100e, world H100e). The share chart's caption prints ours beside it
# (`test_china_share_is_near_epochs_chip_imports_reading`).
_WC_CHIP_IMPORTS_CHINA = (datetime(2026, 6, 30), 9.63, 2.637e6, 27.39e6)


def _wc_region_of(country):
    """The world-share bucket a country falls in — the Data Centers tab's
    regions, which this section shares."""
    r = _dc_region_of(country)
    return r if r in _WC_LABELS else _DC_REGION_OTHER


def _wc_catalogued_shares(dcs, today):
    """Share of *catalogued* H100-equivalents by region, today — the thing the
    published estimates are being used to correct. H100e, not the tab's train
    FLOP: the anchors are stated in H100e."""
    series = _dc_series_for_metric(dcs, 'h100', cap_date=today)
    country_of = {dc['name']: _dc_site_country(dc) for dc in dcs}
    tot = {}
    for name, v in series.items():
        val = _dc_val_at(v['pts'], today)
        if val:
            lab = _wc_region_of(country_of.get(name, ''))
            tot[lab] = tot.get(lab, 0.0) + val
    whole = sum(tot.values())
    if not whole:
        return {}
    return {lab: 100.0 * tot.get(lab, 0.0) / whole for lab in _WC_LABELS}


def _wc_sample_split(n):
    """Today's split of the compute outside China, sampled: {region: array
    of fractions} summing to 1 per sample.

    Each region is lognormal around its central estimate, with the log-spread
    taken from its 80% CI. Samples are renormalized, which pulls the
    medians slightly off the inputs.
    """
    draws = []
    for lab, mid, lo, hi in _WC_REGIONS:
        sigma = np.log(hi / lo) / (2 * 1.2816)
        draws.append(mid * np.exp(np.random.normal(0.0, sigma, n)))
    arr = np.array(draws)
    arr = arr / arr.sum(axis=0)
    return {lab: arr[i] for i, (lab, *_) in enumerate(_WC_REGIONS)}


def _wc_central_split(years):
    """{region outside China: fraction of the non-China total at each of
    `years` (from today)}, every region at its central level and rate."""
    lev = np.array([[mid] for _, mid, _, _ in _WC_REGIONS], dtype=float)
    g = np.array([[mid] for _, mid, _, _ in _WC_GROWTH], dtype=float)
    cur = lev * g ** np.array(years, dtype=float)
    cur = cur / cur.sum(axis=0)
    return {lab: cur[i] for i, (lab, *_) in enumerate(_WC_REGIONS)}


def _wc_split_paths(years, n, common=None):
    """The non-China split over time: {region: (len(years), n) fractions}.

    Every sample grows each region's compute at its own rate from _WC_GROWTH
    and renormalizes, so only the ratios between the rates matter. Rates are
    drawn once per sample and held — this is a trend, not a random walk.

    `common` scales _WC_COMMON_LOAD, the regions' loadings on one global
    shock; 0 makes the rates independent again. Each region's marginal rate
    spread is unchanged either way — only the joint moves, which is what
    decides where a low-US world's compute goes instead.
    """
    w = 1.0 if common is None else common
    base = _wc_sample_split(n)
    labs = [lab for lab, *_ in _WC_REGIONS]
    lev = np.array([base[lab] for lab in labs])
    z0 = np.random.normal(0.0, 1.0, n)
    g = []
    for lab, mid, lo, hi in _WC_GROWTH:
        load = min(1.0, w * _WC_COMMON_LOAD[lab])
        g.append(mid * np.exp((np.log(hi / lo) / (2 * 1.2816)) * (
            load * z0
            + np.sqrt(1.0 - load ** 2) * np.random.normal(0.0, 1.0, n))))
    g = np.array(g)
    out = np.empty((len(labs), len(years), n))
    for i, t in enumerate(years):
        cur = lev * g ** t
        out[:, i, :] = cur / cur.sum(axis=0)
    return {lab: out[i] for i, lab in enumerate(labs)}


def _wc_skew(row, z, q):
    """`row`'s (central, low, high) at standard-normal `z`, lognormal on each
    side with low and high at -q and +q: a central with an uneven range."""
    mid, lo, hi = (max(float(x), 1.0) for x in row)
    z = np.asarray(z, dtype=float)
    return mid * np.where(z >= 0, hi / mid, mid / lo) ** (z / q)


def _wc_stocks(today, years, mix=None, z_us=0.0, z_dom=0.0, z_smug=0.0,
               lag=_WC_ARRIVAL_LAG_YEARS):
    """(world, China in-China) installed AI compute in H100e, `years` from
    today, each shaped (len(years), n) for n draws of the z's.

    Chips made: the world at each year-end is `_WC_WORLD_END2025` plus
    cumulative CTS US-and-allied output and China's domestic output since,
    each year's chips retired `_CHIP_LIFE_YEARS` later: the US-and-allied
    part is its cumulative less the same `_CHIP_LIFE_YEARS` earlier, back-run
    before end-2025, and China's domestic part the mix's retired stock.
    Chips arrived: everything but China's domestic stock is read `lag`
    years earlier (`_WC_ARRIVAL_LAG_YEARS`; 0 gives chips made). China is the
    compute mix's retired domestic + legal + smuggled stock under `mix`
    (`_cn_src_with_policy` keywords). CTS's low and high output (from
    `_WC_US_WIDE_FROM`, widened to `_WC_US_LOW_RATIO` / `_WC_US_HIGH_RATIO`
    of central where those are wider) sit at `z_us` = ∓1.28, the mix's low
    and high domestic and smuggled stocks at ∓`_cn_src_range_z` of their
    year; legal sales stay central, their range small beside smuggling's.
    Past the mix's last year China and its domestic stock continue at their
    own last-year growth, and the US-and-allied cumulative past CTS's last
    year at its last; before end-2025 the world runs back at its 2026
    growth. All are log-linear between year-ends (Dec 31), the US-and-allied
    part also through Epoch's mid-2026 sales count (`_WC_WORLD_MID2026`).
    """
    m = dict(mix or {})
    m.pop("remote_cut", None)
    m.pop("remote_share", None)
    stock = _cn_src_with_policy(today, **m)["stock"]
    us = {y: (p50, lo, hi) if y < _WC_US_WIDE_FROM
          else (p50, min(lo, p50 * _WC_US_LOW_RATIO),
                max(hi, p50 * _WC_US_HIGH_RATIO))
          for y, lo, p50, hi in load_duv_production(_duv_mtime())["us"]}
    z_us, z_dom, z_smug = np.broadcast_arrays(
        *(np.atleast_1d(np.asarray(z, dtype=float))
          for z in (z_us, z_dom, z_smug)))
    first, y0 = 2024, 2025
    mix_last = max(int(p) for p in stock)
    last = max(max(us), mix_last)
    ys = list(range(first, last + 1))
    dom, cn = {}, {}
    for y in range(first, mix_last + 1):
        r = stock[str(y)]
        q = _cn_src_range_z(y)
        dom[y] = _wc_skew(r["domestic"][:3], z_dom, q)
        cn[y] = (dom[y] + r["legal"][0]
                 + _wc_skew(r["smuggled"][:3], z_smug, q))
    for y in range(mix_last + 1, last + 1):
        for s in (dom, cn):
            s[y] = s[y - 1] * s[mix_last] / s[mix_last - 1]
    # US-and-allied chips made to date: the world at end-2025 less China's
    # domestic stock then (no cohort old enough to retire), plus CTS output.
    life = _CHIP_LIFE_YEARS
    made = {y0: _WC_WORLD_END2025 - dom[y0]}
    for y in range(y0 + 1, last + 1):
        made[y] = (made[y - 1] + _wc_skew(us[y], z_us, 1.2816) * 1e6
                   if y in us else made[y - 1] ** 2 / made[y - 2])
    # Before end-2025 the world runs back at its 2026 growth.
    w0 = _WC_WORLD_END2025
    g = (made[y0 + 1] + dom[y0 + 1]) / w0
    for y in range(first - life, y0):
        dom_y = (dom[y] if y in dom else
                 stock[str(y)]["domestic"][0] if str(y) in stock else 0.0)
        made[y] = np.maximum(w0 * g ** (y - y0) - dom_y, 1.0)
    allied = {y: made[y] - made[y - life] for y in ys}
    t_dom = np.array([(datetime(y, 12, 31) - today).days / 365.25 for y in ys])
    # Epoch's mid-2026 sales count (90% range at the z's ±1.645) is a knot in
    # the US-and-allied series: CTS gives only 2026's total, so the knot sets
    # its H1/H2 split, less China's domestic stock and the retired cohort then.
    d, mid, lo, hi = _WC_WORLD_MID2026
    h = (d - datetime(y0, 12, 31)).days / 365.0
    at = lambda s, y: np.exp((1 - h) * np.log(s[y]) + h * np.log(s[y + 1]))
    allied["mid"] = (_wc_skew((mid, lo, hi), z_us, 1.6449)
                     - at(dom, y0) - at(made, y0 - life))
    k = ys.index(y0) + 1
    keys = ys[:k] + ["mid"] + ys[k:]
    t = np.insert(t_dom, k, (d - today).days / 365.25)
    yrs = np.atleast_1d(np.asarray(years, dtype=float))

    def _interp(series, at, ks=None, tt=None):
        # Each point's segment, the first or last one outside the span, so
        # the same line extends it.
        ks, tt = (keys, t) if ks is None else (ks, tt)
        i = np.clip(np.searchsorted(tt, at) - 1, 0, len(tt) - 2)
        f = ((at - tt[i]) / (tt[i + 1] - tt[i]))[:, None]
        lv = np.log(np.array([np.broadcast_to(series[y], z_us.shape)
                              for y in ks]))     # (len(ks), n)
        return np.exp(lv[i] * (1.0 - f) + lv[i + 1] * f)
    # Everything but China's domestic chips arrives `lag` after it is made.
    # That part is interpolated on its own, so a domestic cut, which moves
    # `dom` alone, leaves it exactly where it was.
    return (_interp(allied, yrs - lag) + _interp(dom, yrs, ys, t_dom),
            _interp(cn, yrs, ys, t_dom))


def _wc_shares(world, china, split):
    """{region: percent of world}: China's stock, then `split` (fractions
    of the rest)."""
    rest = 100.0 * (world - china) / world
    return {lab: (100.0 * china / world if lab == _WC_CN
                  else rest * split[lab]) for lab in _WC_LABELS}


def _wc_central_shares(today, years):
    """{region: percent at each of `years` from today}, every input at its
    central: the line drawn, which sums to 100 by construction."""
    world, china = _wc_stocks(today, years)
    split = {k: v[:, None] for k, v in _wc_central_split(years).items()}
    return {lab: v[:, 0]
            for lab, v in _wc_shares(world, china, split).items()}


def _wc_stock_z(n):
    """Standard normals (3, n) for CTS output, China's domestic and smuggled
    stocks: seeded and the generator put back, so the Data Centers share
    whiskers and the China tab's headline draw the same samples
    (`test_headline_cards_are_the_other_tabs_numbers`)."""
    with _seeded_rng(_APP_SEED):
        return np.random.normal(0.0, 1.0, (3, n))


def _wc_share_paths(today, years, n, common=None):
    """Sampled shares: {region: (len(years), n) percent}, each sample summing
    to 100. The world total draws CTS's output, China its domestic and
    smuggled stocks, the rest its split (`_wc_split_paths`, `common` as
    there); the three are independent. The stock draws are `_wc_stock_z`'s,
    so the China tab's headline range matches this one."""
    z = _wc_stock_z(n)
    world, china = _wc_stocks(today, years, z_us=z[0], z_dom=z[1],
                              z_smug=z[2])
    return _wc_shares(world, china, _wc_split_paths(years, n, common))


def _wc_band(arr):
    """'13% (9–18)' — the median and 80% CI of one region's share."""
    lo, med, hi = (float(np.percentile(arr, q)) for q in (10, 50, 90))
    return f"{med:.0f}% ({lo:.0f}\u2013{hi:.0f})"


def _wc_range(arr):
    """'5.5–9%': the 10th to 90th percentile of a share, two significant
    figures, for the headline."""
    lo, hi = (float(f"{np.percentile(arr, q):.2g}") for q in (10, 90))
    return f"{lo:g}\u2013{hi:g}%"
