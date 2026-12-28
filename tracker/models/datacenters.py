"""Data-center aggregation: company and network series, country buildouts and their fitted
paces, axis ticks and value formatting (docs/data-centers.md)."""

from datetime import datetime, timedelta
import bisect
import os
import re

import numpy as np

from tracker import datasets
from tracker.export_law import _export_law_on
from tracker.config import data_path, N_SAMPLES
from tracker.fmt import _fmt_duration_days, _log_op
from tracker.stats import fit_line
from tracker.captions import _newest
from tracker.data.datacenters import _DAYS_2MO, _DAYS_6MO
from tracker.ship_lag import _ship_lag, _US_MODEL_LAG, _US_MODEL_LAG_KEY, _us_model_lag


def _dc_through():
    """Epoch's data-center timelines as a `_data_through` source: the newest
    dated capacity point on or before today, across every site."""
    return ("Epoch data centers", _newest(p['date'] for dc in datasets.dc_all() for p in dc['points']))


def _dc_milestone_dates(record_date, shift_days=0, run_days=None, release_lag=None):
    """Tooltip date lines for a buildout milestone. The plotted date is the site's
    DC-available date shifted forward by the chosen timing (`shift_days`), so
    reconstruct the base and expand into the milestones the timing dropdown
    offers: DC online, and — only when `run_days` names a training-run length,
    i.e. the capacity metric is a train-OP one — training done / model out
    for a run of that length, out `release_lag` days later (`_dc_release_lag`;
    a US model's own when None). Other metrics assume no run, so they get the
    DC-online line alone.
    """
    base = record_date - timedelta(days=shift_days)
    out = f"DC online ~{base:%b %d, %Y}"
    if run_days is not None:
        lag = _us_model_lag() if release_lag is None else release_lag
        done = base + timedelta(days=run_days)
        out += (f"<br>Training done ({run_days // 30}mo run) ~{done:%b %d, %Y}"
                f"<br>Model out ~{(done + timedelta(days=lag)):%b %d, %Y}")
    return out


# Metric options for the data-center tab: label → (point key, log-scale default, formatter kind)
_DC_METRICS = {
    # Every metric is stored, plotted, hovered and tabulated in raw units; the
    # axis ticks are labelled by `_dc_axis_ticks` the same way `_dc_fmt_value`
    # labels a value, so no chart can read in different units than its labels.
    "Compute (H100-equiv)": {"key": "h100", "log": True, "kind": "h100"},
    "Power (MW)": {"key": "power", "log": False, "kind": "mw"},
    "IT power (MW)": {"key": "it_power", "log": False, "kind": "mw"},
    "Capital cost ($B)": {"key": "cost", "log": False, "kind": "cost"},
    "Performance (8-bit OP/s)": {"key": "perf", "log": True, "kind": "sci"},
    # `run_days` is the training-run window a metric assumes; it sizes the
    # timing shifts below. Metrics that don't depend on run length default to
    # the 2-month convention used everywhere else in the tab.
    "2mo train log OP": {"key": "train_flop", "log": True, "kind": "flop",
                       "run_days": _DAYS_2MO},
    "6mo train log OP": {"key": "train_flop_6mo", "log": True, "kind": "flop",
                       "run_days": _DAYS_6MO},
    "Capacity (time to GPT-5)": {"key": "gpt5s", "log": True, "kind": "traintime"},
    "Capacity (time to Mythos)": {"key": "mythos", "log": True, "kind": "traintime"},
}

# Timing options: label → days the DC-available date is shifted forward to date
# the chosen milestone.
#   • DC construction   — no shift (the site's availability date)
#   • Training finished  — +one training run (the metric's `run_days`: a run
#                          started at availability finishes that much later)
#   • Model release      — + run + the release lag
_DC_TIMING_OPTIONS = (
    "Data center construction",
    "Training run finished",
    "Model release",
)


def _dc_timing_shift(label, run_days=_DAYS_2MO, release_lag=None):
    """Days to shift a site's availability date to reach the chosen milestone.

    `run_days` comes from the selected metric, so the 6-month FLOP metric dates
    its models six months out rather than two. A release adds `release_lag`: the
    Data Centers tab passes the one model's own (`_dc_release_lag`); None is the US
    frontier's trained-to-release lag, which Pacing's race runs on.
    """
    if label == "Training run finished":
        return run_days
    if label == "Model release":
        return run_days + (_ship_lag("us") if release_lag is None else release_lag)
    return 0


def _dc_release_lag(name=None, country=None):
    """Days from a run finishing to that same model's release: China's
    trained-to-release lag for a Chinese site or country line (mainland, or
    the sites abroad its labs use), `_us_model_lag` for everyone else (not
    `us_ship_lag`, the frontier's lead, which is longer)."""
    cn = (country in (_DC_CTY_CN, _DC_CTY_CN_ACCESS, _DC_CTY_CN_DOMESTIC)
          or name in _DC_CN_ACCESS_ABROAD)
    return _ship_lag("cn") if cn else _us_model_lag()


# Stable colors for the most common companies; others fall back to a palette.
_DC_COLORS = {
    "Google": "#4285F4", "Meta": "#0866FF", "Microsoft": "#7CBB00",
    "OpenAI": "#10A37F", "Oracle": "#C74634", "Amazon": "#FF9900",
    "CoreWeave": "#FF4D4D", "SpaceXAI": "#1DA1F2", "Anthropic": "#D97757",
    "Softbank": "#7A2E8E", "Alibaba": "#FF6A00", "Fluidstack": "#00B5AD",
    "Nscale": "#5C6BC0", "G42": "#16A085",
}
_DC_PALETTE = ["#888888", "#E377C2", "#8C564B", "#BCBD22", "#17BECF",
               "#9467BD", "#2CA02C", "#D62728", "#1F77B4", "#FF7F0E"]

# Sites that could plausibly run ONE training job together. The cross-site link
# carries the data-parallel gradient all-reduce, so pooling needs either metro
# fibre or a purpose-built long-haul fabric; merely sharing an owner does not
# qualify. Entries are (cluster label, basis, site names), basis being:
#   'proximity' — same campus or metro, read off the Address column
#   'fabric'    — far apart, but joined by an announced training fabric
#   'plausible' — one region, every pair of sites in it within about the span
#                 of that announced fabric, but no link announced: what a
#                 company could wire together if it chose to
# The bases are nested, weakest first, and the tab picks how far down the list
# to go — see _dc_network_site_clusters(). A 'plausible' region therefore has to
# *contain* any proximity or fabric cluster it touches, or turning it on would
# split an already-pooled group instead of widening it; TestDcNetworkClusters
# checks that. Anything absent is its own cluster and never pools. Addresses
# are too irregular to cluster automatically (27 of 78 don't parse, and the Cedar Rapids
# pair sits in two differently-named municipalities), so this is curated by
# hand; TestDcNetworkClusters checks every name against the live CSV so a data
# refresh that renames a site fails loudly instead of silently un-clustering it.
#
# A cluster label names the geography or the fabric, never the tenant — the
# Fairwater pair pools under OpenAI, Epoch's first-listed user for both sites,
# not under Microsoft who owns them.
#
# Clusters are geography, not ownership, and pooling happens strictly within one
# company — so a cluster whose sites belong to different companies, or whose
# sites are hidden by _dc_hidden_companies(), is inert until that changes. A
# cluster stays listed either way: the geography is real even where the
# attribution is not.
_DC_NETWORK_CLUSTERS = (
    ("Memphis, TN", 'proximity', ("Colossus 1", "Colossus 2")),
    ("Abilene, TX", 'proximity', ("OpenAI Stargate Abilene",
                                  "Crusoe Abilene Expansion",
                                  "OpenAI Stargate Shackelford")),
    ("Columbus, OH", 'proximity', ("Meta Prometheus", "Google New Albany",
                                   "Google Columbus")),
    ("Cedar Rapids, IA", 'proximity', ("Google Cedar Rapids",
                                       "QTS Cedar Rapids")),
    ("Richmond, VA", 'proximity', ("QTS Richmond 1", "QTS Richmond 2",
                                   "QTS Richmond 3")),
    ("San Antonio, TX", 'proximity', ("Microsoft SAT14", "Microsoft SAT40",
                                      "Vantage TX1")),
    ("Eagle Mountain, UT", 'proximity', ("Meta Eagle Mountain",
                                         "QTS Eagle Mountain")),
    ("Fairwater AI WAN", 'fabric', ("Microsoft Fairwater Wisconsin",
                                    "Microsoft Fairwater Atlanta")),
    # Regional groups: no link announced, but every pair inside a group sits
    # within roughly the ~1,200 km span of the AI WAN above — the one fabric
    # anyone has actually announced, and therefore the evidence that a link that
    # long is buildable. Refusing a shorter unannounced hop than one already
    # being built would be the inconsistent choice; crediting it as *usable*
    # today would be the wrong one, hence a separate, non-default level.
    #
    # Listed only where the group changes something: at least one company must
    # have two sites in it. An inert regional group pools nothing, unlike the
    # metro clusters above, which are kept for the geography even when inert.
    # Where a site is in range of two groups it goes to the one its own company
    # already occupies (Anthropic-Amazon New Carlisle joins the Mid-South rather
    # than the Great Lakes for that reason) — except when it sits in a
    # proximity or fabric cluster, which pins it and everything else in that
    # cluster to one group (Meta Prometheus stays in the Great Lakes with the
    # two Google sites it shares Columbus with). Left out for being at or past
    # the radius from every group that would use them: OpenAI Stargate New
    # Mexico, and the Phoenix sites.
    ("Great Lakes", 'plausible', ("Google Columbus", "Google New Albany",
                                  "Google Lancaster", "Google Fort Wayne",
                                  "Meta Prometheus", "OpenAI Stargate Michigan",
                                  "OpenAI Stargate Lordstown",
                                  "OpenAI Stargate Wisconsin")),
    ("Mid-South", 'plausible', ("Colossus 1", "Colossus 2", "Amazon Ridgeland",
                                "Amazon Madison Mega Site",
                                "Anthropic-Amazon New Carlisle",
                                "Meta Hyperion", "Meta Gallatin",
                                "Meta Huntsville", "Meta Montgomery",
                                "Meta Aiken", "Meta Jeffersonville")),
    ("Great Plains", 'plausible', ("Google Omaha", "Google Papillion",
                                   "Google Council Bluffs (East)",
                                   "Google Lincoln", "Google Kansas City East",
                                   "Google Cedar Rapids", "QTS Cedar Rapids",
                                   "Meta Sarpy", "Meta Rosemount",
                                   "Microsoft Project Osmium")),
    ("Mid-Atlantic", 'plausible', ("Google Bristow", "Google Arcola",
                                   "STACK Infrastructure NVA02",
                                   "QTS Richmond 1", "QTS Richmond 2",
                                   "QTS Richmond 3", "CoreWeave Chester VA",
                                   "AWS Berwick", "Anthropic Lake Mariner",
                                   "Microsoft-Nebius New Jersey")),
    ("Texas & Oklahoma", 'plausible', ("Google Midlothian", "Google Red Oak",
                                       "Google Pryor (North)", "Goodnight",
                                       "CoreWeave Denton TX",
                                       "CoreWeave Muskogee OK",
                                       "Coreweave Helios",
                                       "OpenAI Stargate Abilene",
                                       "OpenAI Stargate Shackelford",
                                       "Crusoe Abilene Expansion",
                                       "OpenAI Stargate Milam", "Meta Temple",
                                       "Microsoft SAT14", "Microsoft SAT40",
                                       "Vantage TX1")),
    ("Mountain West", 'plausible', ("Meta Eagle Mountain", "QTS Eagle Mountain",
                                    "Meta Kuna", "Meta Cheyenne")),
    ("Pacific Northwest", 'plausible', ("Google The Dalles",
                                        "Google Storey County",
                                        "Meta-QTS Hillsboro 2")),
    # Every pair within ~40 km. Two sites are China-accessible, which
    # _dc_country_steps pools as one party, so this binds there.
    ("Johor", 'plausible', ("DayOne Nusajaya", "DayOne Kempas",
                            "Bridge Data Centres MY06")),
)

# The cluster bases, weakest first; each level admits every basis before it.
_DC_NETWORK_LEVELS = ('proximity', 'fabric', 'plausible')

# Labels of groups with no announced link; a pooled detail naming one says so.
_DC_HYPOTHETICAL_CLUSTERS = frozenset(
    lab for lab, b, _ in _DC_NETWORK_CLUSTERS if b == 'plausible')


# Country is a property of the building, read off Epoch's `Country` column.
# A timeline-only name with no metadata row would vanish from a by-country
# view, so it gets a country here. Empty today — every timeline name resolves;
# test_country_fallback_only_names_sites_epoch_left_blank retires an entry as
# soon as Epoch catalogues the site.
_DC_COUNTRY_FALLBACK = {}
_DC_CTY_US = "United States"
_DC_CTY_CN = "China"

# Sites outside China that Chinese labs train on. Epoch's own source notes on
# DayOne Nusajaya cite the FT reporting Alibaba and ByteDance training models
# in Southeast Asia, and DayOne is the GDS Holdings spin-off. Counting the
# whole campus as Chinese-accessible is an upper-bound reading — DayOne has
# other tenants — so its label says what it assumes. Bridge Data Centres MY06
# (Sedenak, Johor) is the one Epoch itself attributes, to ByteDance (#likely).
_DC_CN_ACCESS_ABROAD = ("DayOne Nusajaya", "Bridge Data Centres MY06")

# Share of each site abroad Chinese labs could drive as one training run:
# DayOne Nusajaya is a multi-tenant campus with no documented Chinese lease
# of the whole, so a judgment (CHINA_COMPUTE_JUDGMENTS.md §7); MY06 is
# ByteDance's own. Every China-accessible series reads the median; the
# Pacing tab draws each run's share from the logit-normal range.
_DC_CN_USABLE = {"DayOne Nusajaya": 0.30}
_DC_CN_USABLE_LOGIT_SD = 1.2     # 80% range ~8-67% around the 30% median

# In mode 'company', the China-accessible group pools its sites abroad as one
# tenant: the premise of the group is that Chinese labs can use all of them.
_DC_CN_ABROAD_PARTY = "Chinese labs abroad"
_DC_CTY_CN_ACCESS = "China-accessible"

# Extrapolation: log-linear OLS on monthly samples of a country's step series
# since this year (the tab's earliest chart start), pace uncertainty as the
# larger of the fit's standard error, the spread of the slope across the
# lookback windows, and a floor — the floor is what carries the cone for a
# country with two years of data, where the windows all coincide.
_DC_CTY_FIT_SINCE = 2023
_DC_CTY_FIT_WINDOWS = (2023, 2024, 2025, 2026)
_DC_CTY_SIGMA_G_FLOOR = 0.10      # OOM/yr, 1σ
_DC_CTY_MIN_FIT_POINTS = 6        # monthly samples; fewer → borrow the US pace
_DC_CTY_SINCE_YEARS = [2023, 2024, 2025, 2026]

# Timing noise on planned steps: a future step's date moves by a Normal(0, σ)
# fraction of its lead time (how far past today it sits) — symmetric, so
# Epoch's dates centre the band (Epoch already pushes doubtful completions
# out; a one-sided lateness model puts the plan at the top edge of its
# interval). σ depends on how much of
# the country's planned buildout Epoch documents from a schedule, filing or
# statement (_DC_PLAN_SOURCED_RE on `Construction status`) rather than
# estimates by analogy; it interpolates between the two values by that share.
# A heuristic on prose — Epoch publishes no confidence column.
_DC_CTY_SLIP_SIGMA_Q = {'sourced': 0.15, 'estimate': 0.35}  # σ, fraction of lead

# How far past today the catalogue is treated as complete. Beyond it the trend
# takes over and known plans are only a floor: Epoch's list thins out with
# distance, so anchoring the trend on the last entry would hold a line flat
# off one far-dated site.
_DC_CTY_PLAN_HORIZON_DAYS = 548

# Level uncertainty on a plan, OOM per year of lead (1σ, symmetric): a site
# can come in under or over its stated size, and plans a year out are less
# exact than next quarter's. Small on purpose; slip carries the downside.
_DC_CTY_PLAN_LEVEL_SIGMA = 0.06
_DC_PLAN_SOURCED_RE = re.compile(
    r'\]\(http|\bschedul|\bfiling|\bstated\b|\bpermit|\bannounc|\bpress release',
    re.I)
_DC_CTY_CN_DOMESTIC = "China (domestic only)"

# Past the plan horizon, China's rows extrapolate on an evidence band rather
# than the borrowed US pace (see _dc_cty_pace, CHINA_COMPUTE_JUDGMENTS.md).
# Borrowed, the US pace (~3×/yr in H100e) carries China's largest site to
# ~3 GW by end-2029 and ~7 GW by 2030, past every campus SemiAnalysis's China
# Datacenter Model (Sep 2026) names — ByteDance's Ulanqab and Horinger at
# ~1 GW planned each through 2029, 2–3 GW upside.
#   • Mainland and domestic-only: _CC_CN_COMPUTE_LO/HI, the export-control
#     band the China tab uses (chip- and networking-gated).
#   • China-accessible: _DC_CTY_CN_ACCESS_PACE below. Its largest site is
#     offshore (DayOne Johor, Nvidia, not export-gated), so its pace is the
#     offshore buildout's: SemiAnalysis has Chinese firms' leased power in
#     APAC ex-China at ~1.45 GW (2026) → ~2.8 (2028) → ~2.9 GW (2029), i.e.
#     ×1.26–1.39/yr, times ×1.26–1.6/yr compute per watt (the catalogue's US
#     sites end-2026→2027, and the US 2.3× world-share rate over their power
#     growth) = ×1.6–2.2/yr. Faster than the domestic band, slower than the
#     US. It omits GPUs rented from Western clouds (dispersed, so not one
#     site) and assumes remote access stays legal; Pacing's remote-cut lever
#     is the downside case.
_DC_CTY_CN_LABELS = (_DC_CTY_CN, _DC_CTY_CN_ACCESS, _DC_CTY_CN_DOMESTIC)
_DC_CTY_CN_ACCESS_PACE = (0.20, 0.35)   # OOM/yr as an 80% interval: ×1.6–2.2
_DC_CTY_PACE_OPTIONS = {
    "China on its evidence band, others the US trend": 'band',
    "The US trend for every country (a follower tracks the leader)": 'us',
    "Each country's own fitted trend": 'own',
}
_DC_CTY_PACE_SOURCE = {'us': "US pace", 'band': "evidence band"}
_DC_CTY_COLORS = {_DC_CTY_US: "#1F77B4", _DC_CTY_CN: "#D62728",
                  _DC_CTY_CN_ACCESS: "#D62728", _DC_CTY_CN_DOMESTIC: "#E07B00"}

# Reference countries draw from a palette with no reds or blues, so nothing
# reads as the US or China.
_DC_CTY_OTHER_COLORS = ("#2CA02C", "#9467BD", "#8C564B", "#7F7F7F", "#17BECF",
                        "#BCBD22", "#E377C2", "#4B6B3A")


# Buckets for the world-share charts, in stack order, keyed
# on Epoch's `Country` column. Geography only: a site counts where it stands,
# whoever trains in it — so the Johor sites sit in SEA here while the country
# panel above also reads them as China-accessible. Anything unmatched, and any
# site Epoch leaves without a country, falls to the residual bucket.
_DC_REGION_OTHER = "Other"
_DC_REGION_SEA = "SEA"
_DC_REGION_EU = "Europe/UK"
_DC_REGIONS = (
    ("US domestic", frozenset({_DC_CTY_US})),
    ("China domestic", frozenset({_DC_CTY_CN})),
    (_DC_REGION_SEA, frozenset({
        "Malaysia", "Indonesia", "Singapore", "Thailand", "Vietnam",
        "Philippines", "Brunei", "Cambodia", "Laos", "Myanmar"})),
    # The EU, the UK and the rest of Europe — the non-EU hosts (Norway today)
    # belong with them, not in the residual bucket.
    (_DC_REGION_EU, frozenset({
        "Austria", "Belgium", "Bulgaria", "Croatia", "Cyprus", "Czechia",
        "Czech Republic", "Denmark", "Estonia", "Finland", "France", "Germany",
        "Greece", "Hungary", "Ireland", "Italy", "Latvia", "Lithuania",
        "Luxembourg", "Malta", "Netherlands", "Poland", "Portugal", "Romania",
        "Slovakia", "Slovenia", "Spain", "Sweden", "United Kingdom",
        "Iceland", "Liechtenstein", "Norway", "Switzerland"})),
    ("UAE", frozenset({"United Arab Emirates"})),
)
_DC_REGION_COLORS = {
    "US domestic": "#1F77B4", "China domestic": "#D62728",
    _DC_REGION_SEA: "#F06BA8", _DC_REGION_EU: "#9467BD", "UAE": "#16A085",
    _DC_REGION_OTHER: "#999999",
}

# Colocation / neutral-host providers (plus a few others) the Data Centers
# charts leave out, and every compute-vs-capability view drops outright.
_DC_EXCLUDE_COMPANIES = {
    "QTS", "DayOne", "CoreWeave", "STACK", "Stream", "Vantage", "EdgeCore",
    "Oracle", "Microsoft",
}

# …but only while they stay small. A listed company whose biggest site reaches
# this within _DC_EXCLUDE_HORIZON_DAYS is charted anyway. See
# _dc_hidden_companies() for why the test is framed this way.
_DC_EXCLUDE_MIN_H100 = 100_000
_DC_EXCLUDE_HORIZON_DAYS = 365


def _dc_company_peak_h100(dcs, cap_date=None):
    """company → its largest single site's peak H100-equivalents.

    Points dated after `cap_date` are ignored when one is given.
    """
    peak = {}
    for dc in dcs:
        vals = [p['h100'] for p in dc['points']
                if p.get('h100') is not None
                and (cap_date is None or p['date'] <= cap_date)]
        if vals:
            peak[dc['company']] = max(peak.get(dc['company'], 0.0), max(vals))
    return peak


def _dc_hidden_companies(dcs, now=None):
    """The subset of _DC_EXCLUDE_COMPANIES small enough to leave off the tab.

    The exclude list names companies that aren't AI labs — colocation and
    neutral-host operators whose recorded "company" is a landlord rather than
    whoever trains on the hardware. Some of them run sites large enough that
    hiding them would make "Largest single data center" understate the
    frontier, so size gates the exclusion: a listed company disappears only
    while its biggest site stays under _DC_EXCLUDE_MIN_H100.

    Three things about how the test is framed:

    1. **H100-equivalents, always** — never the metric currently selected. The
       same number in megawatts, dollars or training runs per window means
       something else entirely.
    2. **A rolling `_DC_EXCLUDE_HORIZON_DAYS` horizon, not the uncapped peak.**
       Uncapped, every listed company eventually clears 100k on buildout
       announced for 2028 and later, and the exclusion stops meaning anything.
       A year out is the span where the plans are firm enough to chart.
       The roster moves as that horizon rolls, on unchanged data, whenever a
       listed company's planned step comes inside the year, so
       `test_current_roster_is_what_the_tab_says_it_is` fails then and is
       retargeted deliberately.
    3. **Not the user's projection window.** dc_end_year caps the *charts*, but
       who appears on the tab is a property of the company, not of a slider —
       a roster that changed with the controls would read as sites blinking in
       and out of existence.

    Companies not on the exclude list are unaffected; this only ever un-hides.
    """
    cap = (now or datetime.now()) + timedelta(days=_DC_EXCLUDE_HORIZON_DAYS)
    peak = _dc_company_peak_h100(dcs, cap_date=cap)
    return {co for co in _DC_EXCLUDE_COMPANIES
            if peak.get(co, 0.0) < _DC_EXCLUDE_MIN_H100}


def _dc_unattributed_companies(dcs):
    """Companies whose every site's label is a guess from the building's name.

    Epoch records no user and no owner for these, so load_data_centers() falls
    back to the first token of the site name: the capacity is real but the
    tenant is unknown, and "QTS" on a chart means a landlord, not an AI lab
    running 3.7M H100-equivalents. Rendered with a † and a footnote wherever the
    company is named. A company with even one properly attributed site is left
    alone — Microsoft is listed as its own sites' user, so it is not marked.
    """
    seen, attributed = set(), set()
    for dc in dcs:
        seen.add(dc['company'])
        if dc.get('attributed'):
            attributed.add(dc['company'])
    return seen - attributed


_DC_UNATTRIBUTED_MARK = " †"


def _dc_co_label(co, unattributed):
    """Company name for display, marked when nobody is recorded as using it."""
    return co + _DC_UNATTRIBUTED_MARK if co in unattributed else co


def _dc_fmt_value(v, kind):
    if v is None:
        return "—"
    if kind == "h100":
        if v >= 1e6:
            return f"{v / 1e6:.2f}M"
        if v >= 1e3:
            return f"{v / 1e3:.0f}k"
        return f"{v:.0f}"
    if kind == "mw":
        return f"{v:,.0f} MW"
    if kind == "cost":
        return f"${v:.1f}B"
    if kind == "sci":
        return f"{v:.2e}"
    if kind == "flop":
        # Reported as log₁₀ of the operation count (1e28 → 28, 2e28 → 28.3);
        # the stored value stays raw so sums and maxima keep working.
        return f"{_log_op(v)} log OP" if v > 0 else "—"
    if kind == "traintime":
        # v is training runs per 2-month window; report the time for one run.
        return _fmt_duration_days(_DAYS_2MO / v) if v > 0 else "—"
    return f"{v:g}"


_DC_PARTY_OPTIONS = {"Tenant (who trains there)": 'tenant',
                     "Operator (who owns the building)": 'operator'}


def _dc_with_party(dcs, party):
    """The site list under one attribution, with a `companies` membership list
    the per-company aggregators group on.

    'tenant' keeps the single `company` label (first-listed user → owner →
    name token) but sets `companies` to **every** listed user, so a shared
    site counts under each of its tenants — Colossus 2 under Anthropic,
    Cursor and SpaceXAI alike, since all three train there. Per-company lines
    are capability views (max per company), so this never double-counts
    within a line, but lines aren't additive across companies. 'operator'
    credits each building to its owner alone — Colossus to SpaceXAI,
    Stargate Abilene to Oracle."""
    if party == 'operator':
        return [dict(dc, company=dc['operator'], companies=[dc['operator']])
                for dc in dcs]
    return [dict(dc, companies=dc['users'] or [dc['tenant']]) for dc in dcs]


def _dc_series_for_metric(dcs, key, cap_date=None):
    """Per-DC step points for one metric: name → {company, pts:[(date, val)…]}.

    Drops missing values and any points after cap_date (when given).
    """
    out = {}
    for dc in dcs:
        pts = []
        for p in dc['points']:
            v = p.get(key)
            if v is None:
                continue
            if cap_date is not None and p['date'] > cap_date:
                continue
            pts.append((p['date'], v))
        if pts:
            out[dc['name']] = {'company': dc['company'], 'pts': pts,
                               'companies': dc.get('companies',
                                                   [dc['company']])}
    return out


def _dc_val_at(pts, t):
    """Forward-filled value at time t: the latest point with date <= t (or None)."""
    dates = [d for d, _ in pts]
    i = bisect.bisect_right(dates, t) - 1
    return pts[i][1] if i >= 0 else None


def _dc_envelope(series):
    """Largest single data center at each event date.

    Returns [(date, value, leader_name, leader_company), …] over the union of all
    event dates, picking the max forward-filled value across every data center.
    """
    all_dates = sorted({d for v in series.values() for d, _ in v['pts']})
    steps = []
    for d in all_dates:
        best = None
        best_name = None
        best_co = None
        for name, v in series.items():
            val = _dc_val_at(v['pts'], d)
            if val is None:
                continue
            if best is None or val > best:
                best, best_name, best_co = val, name, v['company']
        if best is not None:
            steps.append((d, best, best_name, best_co))
    return steps


def _dc_company_series(series):
    """Per company, the largest of its data centers at each event date.

    Returns company → [(date, value, leader_dc_name), …].
    """
    companies = {}
    for name, v in series.items():
        for co in v.get('companies', [v['company']]):
            companies.setdefault(co, []).append((name, v['pts']))
    out = {}
    for co, members in companies.items():
        all_dates = sorted({d for _, pts in members for d, _ in pts})
        steps = []
        for d in all_dates:
            best = None
            best_name = None
            for name, pts in members:
                val = _dc_val_at(pts, d)
                if val is None:
                    continue
                if best is None or val > best:
                    best, best_name = val, name
            if best is not None:
                steps.append((d, best, best_name))
        out[co] = steps
    return out


def _dc_network_site_clusters(level='fabric'):
    """site name → cluster label, for sites that can share one training job.

    Sites absent from the map are their own cluster, so nothing pools with them.
    `level` is the weakest basis admitted, in increasing order of speculation
    (_DC_NETWORK_LEVELS): 'proximity' keeps only sites physically near one
    another, 'fabric' adds the purpose-built long-haul links someone has
    announced, 'plausible' adds regional groups nobody has announced.

    Bases are applied weakest-first and a later one overwrites the sites it
    names, so a regional group subsumes the metro clusters inside it. That is a
    merge rather than a re-cut only because every 'plausible' entry contains any
    lower cluster it touches whole; TestDcNetworkClusters holds that invariant,
    which is what makes each level a superset of the one before it.
    """
    keep = _DC_NETWORK_LEVELS[:_DC_NETWORK_LEVELS.index(level) + 1]
    out = {}
    for basis in keep:
        for label, b, names in _DC_NETWORK_CLUSTERS:
            if b != basis:
                continue
            for name in names:
                out[name] = label
    return out


def _dc_company_networked_series(series, cluster_of):
    """Per company, its largest *networkable group* of sites at each event date.

    The multi-site view of _dc_company_series(): instead of one site, sum the
    sites a company could plausibly drive as a single training job, then take
    its biggest such group. Grouping is (company, cluster), so a site with no
    cluster stands alone and `cluster_of={}` reduces exactly to
    _dc_company_series(). `cluster_of=None` pools every site a company has —
    the upper bound, kept only for comparison.

    Summing is valid for every metric the tab offers, the 'traintime' ones
    included: those are stored as training runs per 2-month window (see
    load_data_centers), so two equal sites are twice the runs, i.e. half the
    time to train one model. Storing the count is what keeps this a plain sum.

    Returns company → [(date, value, site_names, cluster_label), …] with
    site_names largest first and cluster_label None for a lone site.
    """
    companies = {}
    for name, v in series.items():
        key = None if cluster_of is None else cluster_of.get(name, name)
        for co in v.get('companies', [v['company']]):
            companies.setdefault(co, []).append((name, key, v['pts']))
    out = {}
    for co, members in companies.items():
        all_dates = sorted({d for _, _, pts in members for d, _ in pts})
        steps = []
        for d in all_dates:
            groups = {}
            for name, key, pts in members:
                val = _dc_val_at(pts, d)
                if val is not None:
                    groups.setdefault(key, []).append((val, name))
            if not groups:
                continue
            best_key, best_total, best_vals = None, None, None
            for gkey, vals in groups.items():
                total = sum(v for v, _ in vals)
                if best_total is None or total > best_total:
                    best_key, best_total, best_vals = gkey, total, vals
            best_vals = sorted(best_vals, reverse=True)
            if len(best_vals) == 1:
                label = None                      # a lone site, not a cluster
            elif best_key is None:
                label = "all sites"               # the unrestricted upper bound
            else:
                label = best_key
            steps.append((d, best_total,
                          tuple(n for _, n in best_vals), label))
        out[co] = steps
    return out


def _dc_color(company, idx):
    return _DC_COLORS.get(company, _DC_PALETTE[idx % len(_DC_PALETTE)])


def _dc_rgba(color, alpha):
    """A '#rrggbb' colour as a CSS rgba() string at opacity `alpha`."""
    return f"rgba({int(color[1:3], 16)},{int(color[3:5], 16)},{int(color[5:7], 16)},{alpha})"


def _dc_legend_topleft():
    """A boxed legend in a chart's top-left corner."""
    return dict(font=dict(size=11, color='#222'), x=0.01, y=0.99,
                bgcolor='rgba(255,255,255,0.75)', bordercolor='#DDD',
                borderwidth=1)


def _dc_site_country(dc):
    """A site's country: Epoch's column, else the curated fallback, else ''."""
    return dc.get('country') or _DC_COUNTRY_FALLBACK.get(dc['name'], '')


def _dc_country_groups(series, country_of, cn_scope='abroad'):
    """country label → [site names], for the by-country panel.

    `cn_scope='abroad'` moves the sites in _DC_CN_ACCESS_ABROAD out of their
    own country into a _DC_CTY_CN_ACCESS group alongside every site in China,
    so nothing is counted twice; 'domestic' leaves them where they stand and
    labels the Chinese group plainly. Sites with no country are dropped.
    """
    groups = {}
    for name in series:
        c = country_of.get(name, '')
        if cn_scope == 'abroad' and (c == _DC_CTY_CN or name in _DC_CN_ACCESS_ABROAD):
            c = _DC_CTY_CN_ACCESS
        if not c:
            continue
        groups.setdefault(c, []).append(name)
    return groups


def _dc_region_of(country):
    """Which _DC_REGIONS bucket a country falls in; the residual otherwise."""
    for label, members in _DC_REGIONS:
        if country in members:
            return label
    return _DC_REGION_OTHER


def _dc_cn_usable_series(series, names, share=None):
    """`series` restricted to `names`, each site abroad in _DC_CN_USABLE
    scaled to the share Chinese labs could use as one run (`share`
    overrides the median for every such site; 1.0 gives the raw site)."""
    out = {}
    for n in names:
        if n not in series:
            continue
        f = (share if share is not None else _DC_CN_USABLE.get(n, 1.0)
             ) if n in _DC_CN_USABLE else 1.0
        v = series[n]
        out[n] = v if f == 1.0 else dict(
            v, pts=[(d, x * f) for d, x in v['pts']])
    return out


def _dc_country_steps(series, names, mode, cluster_of, usable_share=None):
    """One country's capacity over time as [(date, value, detail), …].

    mode 'site'    — its largest single site (detail = site name)
    mode 'company' — the largest networkable group any one company there has,
                     pooled exactly as _dc_company_networked_series() does it
                     (detail = "company — cluster" or the site)
    mode 'country' — every site in the country summed (detail = site count):
                     the state-direction claim the Pacing tab makes for China,
                     an upper bound for anyone else
    """
    sub = _dc_cn_usable_series(series, names, usable_share)
    if not sub:
        return []
    if mode == 'site':
        return [(d, v, n) for d, v, n, _ in _dc_envelope(sub)]
    if mode == 'company':
        sub = {n: (dict(v, companies=[_DC_CN_ABROAD_PARTY])
                   if n in _DC_CN_ACCESS_ABROAD else v)
               for n, v in sub.items()}
        per_co = _dc_company_networked_series(sub, cluster_of)
        dates = sorted({d for steps in per_co.values() for d, *_ in steps})
        out = []
        for d in dates:
            best = None
            for co, steps in per_co.items():
                val = _dc_val_at([(s[0], s[1]) for s in steps], d)
                if val is None:
                    continue
                if best is None or val > best[0]:
                    last = next(s for s in reversed(steps) if s[0] <= d)
                    grp = last[3]
                    if grp in _DC_HYPOTHETICAL_CLUSTERS:
                        grp += " (hypothetical link)"
                    best = (val, f"{co} — {grp}" if grp else
                            f"{co} — {last[2][0]}")
            if best is not None:
                out.append((d, best[0], best[1]))
        return out
    dates = sorted({d for v in sub.values() for d, _ in v['pts']})
    out = []
    for d in dates:
        vals = [x for x in (_dc_val_at(v['pts'], d) for v in sub.values())
                if x is not None]
        out.append((d, sum(vals), f"{len(vals)} sites"))
    return out


def _dc_plan_quality(dcs, names, today):
    """Share of a site group's future capacity rows whose construction status
    cites a document (see _DC_PLAN_SOURCED_RE). None when nothing is planned."""
    fut = [p for dc in dcs if dc['name'] in names
           for p in dc['points'] if p['date'] > today]
    if not fut:
        return None
    return sum(bool(_DC_PLAN_SOURCED_RE.search(p.get('status') or ''))
               for p in fut) / len(fut)


def _dc_cty_slip_sigma(quality):
    """Timing-noise σ, as a fraction of lead time, for a plan of this quality
    (share of rows sourced); the estimate value when quality is unknown."""
    if quality is None:
        return _DC_CTY_SLIP_SIGMA_Q['estimate']
    return (_DC_CTY_SLIP_SIGMA_Q['estimate']
            + quality * (_DC_CTY_SLIP_SIGMA_Q['sourced'] - _DC_CTY_SLIP_SIGMA_Q['estimate']))


def _dc_cty_month_grid(start, end):
    """First-of-month datetimes from `start`'s month through `end`'s."""
    out = []
    y, m = start.year, start.month
    while datetime(y, m, 1) <= end:
        out.append(datetime(y, m, 1))
        m += 1
        if m > 12:
            y, m = y + 1, 1
    return out


def _dc_cty_fit(steps, since=None, t_end=None):
    """Log-linear OLS of a step series, sampled monthly up to its last change.

    Returns {t0, v0, g, se, sigma_g, sigma_res, n, windows} — t0/v0 the anchor
    (last recorded step), g the central pace in OOM/yr fitted on samples from
    `since` (default _DC_CTY_FIT_SINCE) on, windows the pace over every
    lookback in _DC_CTY_FIT_WINDOWS that has enough points whatever `since`
    is, sigma_g the 1σ pace uncertainty = max(se, window spread / 2·1.28,
    floor) — so the windows the user did not pick still widen the cone. None when fewer than
    _DC_CTY_MIN_FIT_POINTS positive monthly samples exist or the anchor is not
    positive.
    """
    if not steps:
        return None
    pts = [(s[0], s[1]) for s in steps]
    # Anchor: the last recorded step, or the value carried at `t_end` when the
    # catalogue runs past it (its tail is treated as a floor, not an anchor).
    if t_end is not None and t_end < steps[-1][0]:
        t0, v0 = t_end, _dc_val_at(pts, t_end)
    else:
        t0, v0 = steps[-1][0], steps[-1][1]
    if v0 is None or v0 <= 0:
        return None
    first_pos = next((d for d, v in pts if v is not None and v > 0), None)
    if first_pos is None:
        return None
    since = datetime(since or _DC_CTY_FIT_SINCE, 1, 1)
    grid = _dc_cty_month_grid(max(first_pos, datetime(_DC_CTY_FIT_WINDOWS[0], 1, 1)), t0)
    all_samples = [(d, _dc_val_at(pts, d)) for d in grid]
    all_samples = [(d, v) for d, v in all_samples if v is not None and v > 0]
    # The anchor itself, so the fit sees the latest step even mid-month.
    all_samples.append((t0, v0))
    samples = [x for x in all_samples if x[0] >= since]
    if len(samples) < _DC_CTY_MIN_FIT_POINTS:
        return None

    def _ols(sub):
        t = np.array([(d - t0).days / 365.25 for d, _ in sub])
        y = np.log10([v for _, v in sub])
        a, b = fit_line(t, y)
        resid = y - (a + b * t)
        dof = len(sub) - 2
        sxx = float(((t - t.mean()) ** 2).sum())
        se = (float(np.sqrt(resid @ resid / dof / sxx))
              if dof > 0 and sxx > 0 else 0.0)
        return float(b), se, float(resid.std())

    g, se, sigma_res = _ols(samples)
    windows = {}
    for yr in _DC_CTY_FIT_WINDOWS:
        sub = [s for s in all_samples if s[0] >= datetime(yr, 1, 1)]
        if len(sub) >= _DC_CTY_MIN_FIT_POINTS:
            windows[yr] = _ols(sub)[0]
    spread = ((max(windows.values()) - min(windows.values())) / (2 * 1.282)
              if windows else 0.0)
    sigma_g = max(se, spread, _DC_CTY_SIGMA_G_FLOOR)
    return {'t0': t0, 'v0': v0, 'g': g, 'se': se, 'sigma_g': sigma_g,
            'sigma_res': sigma_res, 'n': len(samples), 'windows': windows}


def _dc_cty_pace(label, own, us_fit, mode='band'):
    """(pace, source) a country extrapolates on past its catalogued plans.

    The US, and any country with a fit under mode 'own', use their own fit.
    Under mode 'band' China's rows (_DC_CTY_CN_LABELS) use an evidence band
    read as an 80% interval: China-accessible `_dc_cty_cn_access_pace`, the
    others the export-control band `_cc_cn_band`, so this tab, Pacing
    and the China tab share one domestic China pace; everyone else
    borrows the US pace. A borrowed pace is widened to keep the country's own fit inside
    the 80% cone. source is 'own', 'band' or 'us'; pace is None when there
    is nothing to extrapolate on. `test_china_extrapolates_on_the_export_
    control_band` and `test_china_largest_site_stays_inside_the_named_plans`
    guard it.
    """
    if label == _DC_CTY_US or (mode == 'own' and own is not None):
        return own, 'own'
    if mode == 'band' and label in _DC_CTY_CN_LABELS:
        lo, hi = (_dc_cty_cn_access_pace() if label == _DC_CTY_CN_ACCESS
                  else _cc_cn_band())
        ref, src = {'g': (lo + hi) / 2, 'sigma_g': (hi - lo) / (2 * 1.282)}, 'band'
    elif us_fit is None:
        return None, 'us'
    else:
        ref, src = us_fit, 'us'
    if own is None:
        return ref, src
    return dict(ref, sigma_g=max(ref['sigma_g'],
                                 abs(own['g'] - ref['g']) / 1.282)), src


def _dc_cty_trajectories(steps, fit, grid, n, pace=None, today=None,
                         slip_sigma=None):
    """(n, len(grid)) array of sampled capacity paths.

    Up to `today` every sample is the recorded step value. Past today, planned
    steps move in time: sample i reads the plan at d − (d − today)·f_i with
    f_i ~ Normal(0, `slip_sigma`) — symmetric, so the plan centres the band,
    which opens at today and widens with lead. With `today` or `slip_sigma`
    None nothing moves. Past t0 each sample extrapolates from
    its own realized value there: log10 v = log10 v(t0) + g·τ + ε·min(τ, 1yr),
    with g ~ N(pace.g, pace.sigma_g) and ε ~ N(0, fit.sigma_res), floored at
    the slipped plan where the catalogue runs past t0. Inside the plan window
    each sample also carries a level draw of _DC_CTY_PLAN_LEVEL_SIGMA OOM per
    year of lead, so a flat plan still has a (small) band. Every path is made
    non-decreasing at the end — a known site still
    comes online; the trend adds what isn't catalogued yet. `pace` defaults
    to `fit` and can be another country's, for a borrowed trend. NaN where
    nothing is recorded and no fit extends it.
    """
    pts = [(s[0], s[1]) for s in steps]
    out = np.full((n, len(grid)), np.nan)
    if not pts:
        return out
    last = pts[-1][0]
    days = np.array([(d - last).days for d, _ in pts], dtype=float)
    vals = np.array([np.nan if v is None else v for _, v in pts], dtype=float)
    slip = (np.random.normal(0.0, slip_sigma, n)
            if today is not None and slip_sigma else None)
    level = np.random.normal(0.0, _DC_CTY_PLAN_LEVEL_SIGMA, n)

    def _realized(d):
        """Per-sample value of the recorded step series at date d: past today
        each sample reads the plan at its slipped date and scales it by its
        level draw, so a step lands late by a sample-specific amount and a flat
        stretch still carries a (small) band."""
        q = np.full(n, float((d - last).days))
        scale = 1.0
        if slip is not None and d > today:
            lead = (d - today).days
            # A slipped plan cannot fall below what is already built today.
            q = np.maximum(q - lead * slip, float((today - last).days))
            scale = 10 ** (level * lead / 365.25)
        idx = np.searchsorted(days, q, side='right') - 1
        v = np.where(idx >= 0, vals[np.clip(idx, 0, len(vals) - 1)], np.nan)
        return v * scale

    for j, d in enumerate(grid):
        if d <= last:
            out[:, j] = _realized(d)
    def _monotone(a):
        """Built capacity does not go away: each path non-decreasing, with
        NaN kept where nothing was recorded or extrapolated."""
        return np.where(np.isnan(a), np.nan, np.fmax.accumulate(a, axis=1))

    if fit is None:
        return _monotone(out)
    pace = pace or fit
    g = np.random.normal(pace['g'], pace['sigma_g'], n)
    eps = np.random.normal(0.0, fit['sigma_res'], n)
    anchor = _realized(fit['t0'])
    anchor = np.where(np.isnan(anchor) | (anchor <= 0), fit['v0'], anchor)
    base = np.log10(anchor)
    for j, d in enumerate(grid):
        if d <= fit['t0']:
            continue
        tau = (d - fit['t0']).days / 365.25
        trend = 10 ** (base + g * tau + eps * min(tau, 1.0))
        # The slipped plan is a floor, carried forward past its last entry.
        floor = out[:, j] if d <= last else _realized(last)
        out[:, j] = np.fmax(trend, floor)
    return _monotone(out)


def _dc_cty_lag_months(follower, leader, grid):
    """Months by which `follower` trails `leader`, per sample and grid date:
    the gap between a date and the first date the leader's running max reached
    the follower's value then. Negative means the follower is ahead; where the
    leader never gets there within the grid the lag is floored at one month
    past the grid's end — a bound, so the percentiles stay honest rather than
    dropping exactly the samples where the follower leads. NaN where either
    side is unrecorded. Returns (lag, unresolved), the second a boolean mask
    of the floored cells.
    """
    n, m = follower.shape
    lead_max = np.fmax.accumulate(np.where(np.isnan(leader), -np.inf, leader),
                                  axis=1)
    months = np.array([(d.year - grid[0].year) * 12 + d.month - grid[0].month
                       for d in grid], dtype=float)
    out = np.full((n, m), np.nan)
    unresolved = np.zeros((n, m), dtype=bool)
    for j in range(m):
        target = follower[:, j][:, None]
        hit = lead_max >= target                       # (n, m)
        any_hit = hit.any(axis=1)
        first = np.argmax(hit, axis=1)
        known = ~np.isnan(follower[:, j])
        ok = any_hit & known
        out[ok, j] = months[j] - months[first[ok]]
        out[known & ~any_hit, j] = months[j] - (months[-1] + 1)
        unresolved[:, j] = known & ~any_hit
    return out, unresolved


def _dc_cty_projection(series, country_of, cluster_of, *, dcs, today, x_start,
                       cap_date, pace_mode, since, horizon):
    """The by-country panel's steps, fits, paces and sampled paths, or None
    without a US line.

    China is projected twice, the mainland alone (`_DC_CTY_CN_DOMESTIC`) and
    China-accessible with the sites abroad; the US and both Chinese lines get
    cones (`cone_for`), drawn per country in that order. Pooling follows the
    sidebar's networking selector: a lone site when nothing pools, else the
    largest networkable group per company.
    """
    mode = 'site' if cluster_of == {} else 'company'
    cn_key = _DC_CTY_CN_ACCESS
    groups = _dc_country_groups(series, country_of, 'abroad')
    steps_by = {c: _dc_country_steps(series, names, mode, cluster_of)
                for c, names in groups.items()}
    dom = [n for n in series if country_of.get(n) == _DC_CTY_CN]
    steps_by[_DC_CTY_CN_DOMESTIC] = _dc_country_steps(series, dom, mode,
                                                      cluster_of)
    steps_by = {c: s for c, s in steps_by.items()
                if s and any(v and v > 0 for _, v, _ in s)}
    if _DC_CTY_US not in steps_by:
        return None
    horizon_end = datetime(horizon, 12, 31)
    # From the first recorded step, not the chart's start, so the lag's
    # running max sees the whole record (`test_lag_ignores_the_chart_start`).
    first_step = min(x[0] for s in steps_by.values() for x in s)
    grid = _dc_cty_month_grid(min(x_start, first_step), max(cap_date, horizon_end))

    plan_end = today + timedelta(days=_DC_CTY_PLAN_HORIZON_DAYS)
    fits = {c: _dc_cty_fit(s, since=since, t_end=plan_end)
            for c, s in steps_by.items()}
    us_fit = fits[_DC_CTY_US]

    def _anchor(c):
        """The fit to anchor on: the country's own, or the US pace re-anchored
        at the country's last recorded step when its own history is too short."""
        if fits[c] is not None:
            return fits[c]
        s = steps_by[c]
        if us_fit is None or not s:
            return None
        t0 = min(s[-1][0], plan_end)
        v0 = _dc_val_at([(x[0], x[1]) for x in s], t0)
        if not v0 or v0 <= 0:
            return None
        return dict(us_fit, t0=t0, v0=v0)

    cone_for = [_DC_CTY_US] + [c for c in (cn_key, _DC_CTY_CN_DOMESTIC)
                               if c in steps_by]
    site_names = dict(groups)
    site_names[_DC_CTY_CN_DOMESTIC] = dom
    anchors, paces, borrowed, traj, quality = {}, {}, {}, {}, {}
    for c in cone_for:
        anchors[c] = fit = _anchor(c)
        quality[c] = _dc_plan_quality(dcs, site_names.get(c, ()), today)
        paces[c], src = _dc_cty_pace(c, fits[c], us_fit, pace_mode)
        if src != 'own':
            borrowed[c] = src
        traj[c] = _dc_cty_trajectories(
            steps_by[c], fit, grid, N_SAMPLES, pace=paces[c] if fit else None,
            today=today, slip_sigma=_dc_cty_slip_sigma(quality[c]))
    return dict(steps_by=steps_by, grid=grid, fits=fits, anchors=anchors,
                paces=paces, borrowed=borrowed, traj=traj, quality=quality,
                cone_for=cone_for, cn_key=cn_key, horizon_end=horizon_end)


_DC_RESET_KEYS = ["dc_metric", "dc_log", "dc_future", "dc_timing", "dc_pool_n",
                  "dc_party", "dc_start_year", "dc_end_year", "dc_cty_cones", "dc_cty_pace",
                  "dc_cty_since", _US_MODEL_LAG_KEY]
_DC_DEFAULTS = {
    "dc_metric": "Compute (H100-equiv)",
    "dc_party": "Tenant (who trains there)",
    "dc_log": True,
    "dc_future": True,
    "dc_timing": "Data center construction",
    "dc_pool_n": "Nearby + announced fabric",
    "dc_start_year": 2025,
    "dc_end_year": 2027,
    "dc_cty_cones": True,
    "dc_cty_pace": "China on its evidence band, others the US trend",
    "dc_cty_since": 2024,
    _US_MODEL_LAG_KEY: _US_MODEL_LAG,
}

# Chart/projection window options. The start clips the left edge of every chart
# in the tab; the end caps how far planned buildout is carried forward.
_DC_START_YEARS = [2023, 2024, 2025, 2026]
_DC_END_YEARS = [2026, 2027, 2028, 2029, 2030, 2031]

# What the networked-sites section may pool, ordered weakest-claim first after
# the default. Values name the cluster level fed to _dc_network_site_clusters();
# 'none' pools nothing (each site stands alone) and 'all' pools a company's
# whole fleet regardless of distance, kept only as a stated upper bound.
_DC_NETWORK_OPTIONS = {
    "Nearby + announced fabric": 'fabric',
    "Nearby + plausible fabric": 'plausible',
    "Nearby only": 'proximity',
    "Single site (no networking)": 'none',
    "Every site (implausible)": 'all',
}


def _dc_visible_vals(step_items, x_start):
    """Values a step series shows within [x_start, …]: points at/after x_start
    plus the forward-filled value carried in at the left edge."""
    out = []
    prior = None
    for item in step_items:
        d, v = item[0], item[1]
        if d >= x_start:
            out.append(v)
        elif v is not None:
            prior = v
    if prior is not None:
        out.append(prior)
    return out


def _dc_split_at(items, today, end_x):
    """Split a step series into actual (≤today) and projected (>today) polylines.

    `items` are tuples with [0]=date, [1]=value. Returns (actual_xy, proj_xy) as
    ([x…], [y…]) pairs. The two segments share a boundary point at `today` (the
    forward-filled value) so the solid and dashed lines meet, and each is flattened
    out to its right edge. proj_xy is (None, None) when there's nothing past today.
    """
    v_today = None
    fut = []
    for it in items:
        d, v = it[0], it[1]
        if d <= today:
            v_today = v
        else:
            fut.append((d, v))
    act_x = [it[0] for it in items if it[0] <= today]
    act_y = [it[1] for it in items if it[0] <= today]
    if not fut:
        # No projection; extend actual to the right edge.
        if act_x:
            act_x = act_x + [end_x]
            act_y = act_y + [act_y[-1]]
        return (act_x, act_y), (None, None)
    # Cap actual at today, then run the dashed projection from today onward.
    if v_today is not None:
        act_x = act_x + [today]
        act_y = act_y + [v_today]
        proj_x = [today] + [d for d, _ in fut] + [end_x]
        proj_y = [v_today] + [v for _, v in fut] + [fut[-1][1]]
    else:
        # All points are in the future (rare): dash everything.
        proj_x = [d for d, _ in fut] + [end_x]
        proj_y = [v for _, v in fut] + [fut[-1][1]]
    return (act_x, act_y), (proj_x, proj_y)


def _dc_yrange(values, log_scale):
    """Tight y-axis range from plotted values (log range in log10 units)."""
    vals = [v for v in values if v is not None and (v > 0 if log_scale else True)]
    if not vals:
        return None
    vmin, vmax = min(vals), max(vals)
    if log_scale:
        lo = float(np.floor(np.log10(max(vmin, 1e-9))))
        hi = float(np.ceil(np.log10(max(vmax, 10.0))))
        if hi <= lo:
            hi = lo + 1
        return [lo, hi]
    return [0, vmax * 1.1]


def _dc_tick_label(v, kind):
    """A tick's text, in the same units the value itself is reported in.

    Counts wide enough to need a suffix get one (`_dc_fmt_value`'s k/M), but
    trimmed for an axis: "2M", not "2.00M". Every other kind prints plainly.
    Never rescale a tick against its axis title instead, or ticks disagree
    with the raw-unit bar text, hovers and table (`TestDcAxisTicks`).
    """
    if kind == 'h100':
        if abs(v) >= 1e6:
            return f"{v / 1e6:g}M"
        if abs(v) >= 1e3:
            return f"{v / 1e3:g}k"
    return f"{v:g}"


def _dc_log_ticks(y_range, kind=None):
    """Explicit log-axis ticks: a tick at every 1–9 multiple, labelled with its
    full value at 1, 2 and 5 only (20 and 50 in the 10-100 decade, not Plotly's
    bare 2, 3, …), since 6–9 crowd into a few pixels. Powers of ten print larger
    so the decade hierarchy stays clear (`test_log_ticks_label_one_two_five`).
    """
    lo = int(np.floor(y_range[0]))
    hi = int(np.ceil(y_range[1]))
    vmin = 10.0 ** y_range[0]
    vmax = 10.0 ** y_range[1]
    vals, text = [], []
    for k in range(lo, hi + 1):
        base = 10.0 ** k
        for m in range(1, 10):
            v = m * base
            if v < vmin * 0.999 or v > vmax * 1.001:
                continue
            label = _dc_tick_label(v, kind)
            if m == 1:
                text.append(label)  # decade label at the axis tickfont size
            elif m in (2, 5):
                text.append(f"<span style=\"font-size:9px\">{label}</span>")
            else:
                text.append("")
            vals.append(v)
    return vals, text


def _dc_linear_ticks(y_range, kind=None):
    """Round linear-axis ticks with compact labels, for the kinds whose raw
    counts are too wide to print under a linear axis (H100-equivalents).

    Returns None for every other kind, leaving Plotly's own ticks alone.
    """
    if kind != 'h100' or not y_range:
        return None
    lo, hi = y_range
    span = hi - lo
    if span <= 0:
        return None
    raw = span / 6.0
    mag = 10.0 ** float(np.floor(np.log10(raw)))
    step = next((m * mag for m in (1, 2, 2.5, 5) if m * mag >= raw), 10 * mag)
    vals, text = [], []
    i = int(np.ceil(lo / step))
    while i * step <= hi * (1 + 1e-9):
        v = i * step
        vals.append(v)
        text.append(_dc_tick_label(v, kind))
        i += 1
    return (vals, text) if len(vals) >= 2 else None


# Round durations (in days) used as axis ticks for the 'traintime' metrics.
_DC_DURATION_TICK_DAYS = [
    1 / 24, 2 / 24, 6 / 24, 12 / 24,          # 1h, 2h, 6h, 12h
    1, 2, 4, 7, 14, 30.4375, 60, 91.3125,     # 1d … 3mo
    182.625, 365.25, 730.5, 1826.25,          # 6mo, 1y, 2y, 5y
]


def _dc_duration_ticks(y_range, log_scale):
    """Axis ticks labelled as durations for the 'traintime' metrics.

    The plotted number is runs-per-2mo, so the tick *text* has to be converted
    the same way `_dc_fmt_value` converts a value. Fewer ticks per decade than
    `_dc_log_ticks` because duration labels are much wider than bare numbers.
    """
    if y_range is None:
        return None
    vmin, vmax = ((10.0 ** y_range[0], 10.0 ** y_range[1]) if log_scale
                  else (max(y_range[0], 0.0), y_range[1]))
    # Tick at round durations (1 hour, 1 day, 1 week, …) rather than round
    # run-counts, so the labels read cleanly.
    vals = sorted(_DAYS_2MO / d for d in _DC_DURATION_TICK_DAYS)
    vals = [v for v in vals if vmin * 0.999 <= v <= vmax * 1.001]
    if not vals:
        return None
    return vals, [_dc_fmt_value(v, 'traintime') for v in vals]


def _dc_logop_ticks(y_range, log_scale):
    """Axis ticks labelled in log₁₀ operations for the 'flop' metrics.

    The plotted value is the raw operation count (so every aggregation in the
    tab stays a plain max/sum); only the tick *text* is converted, the same way
    `_dc_fmt_value` converts a value. On a log axis the ticks sit at round log
    values (…, 27.5, 28.0, …) rather than at decade minors, which would round
    to duplicate labels near the top of each decade.
    """
    if y_range is None:
        return None
    if not log_scale:
        # A linear axis is evenly spaced in raw ops, so the ticks are too and
        # only their labels are logged; consecutive labels that round the same
        # are dropped rather than printed twice.
        hi = float(y_range[1])
        if hi <= 0:
            return None
        lo = max(float(y_range[0]), 0.0)
        vals, text = [], []
        for i in range(7):
            v = lo + (hi - lo) * i / 6.0
            lab = _log_op(v)
            if v <= 0 or (text and lab == text[-1]):
                continue
            vals.append(v)
            text.append(lab)
        return (vals, text) if len(vals) >= 2 else None

    lo, hi = float(y_range[0]), float(y_range[1])
    span = hi - lo
    if not np.isfinite(span) or span <= 0:
        return None
    # 0.25 is skipped: a tick at 27.25 would print as "27.2", labelling
    # itself a notch below where it sits.
    step = next((c for c in (0.1, 0.2, 0.5, 1.0, 2.0) if span / c <= 8), 5.0)
    vals, text = [], []
    k = int(np.ceil(lo / step - 1e-9))
    while k * step <= hi + 1e-9:
        t = k * step
        v = 10.0 ** t
        lab = _log_op(v)
        # Whole decades keep the axis tickfont; the steps in between are
        # shrunk, matching the plain log-tick treatment.
        if abs(t - round(t)) > 1e-9:
            lab = f'<span style="font-size:9px">{lab}</span>'
        vals.append(v)
        text.append(lab)
        k += 1
    return (vals, text) if len(vals) >= 2 else None


def _dc_axis_ticks(y_range, log_scale, kind):
    """Tick positions (raw values) and labels for a capacity axis.

    One dispatcher, because the snapshot bar chart builds its own axis rather
    than going through `_dc_layout`: when the two branched separately the bars
    ended up under a differently-labelled axis than the chart above them.
    """
    if kind == 'traintime':
        ticks = _dc_duration_ticks(y_range, log_scale)
    elif kind == 'flop':
        ticks = _dc_logop_ticks(y_range, log_scale)
    elif log_scale and y_range is not None:
        ticks = _dc_log_ticks(y_range, kind)
    else:
        ticks = _dc_linear_ticks(y_range, kind)
    return ticks if ticks and ticks[0] else None


def _dc_layout(log_scale, y_title, x_start, x_end, y_range=None,
               height=440, show_legend=False, kind=None):
    yaxis = dict(title_text=y_title,
                 type='log' if log_scale else 'linear',
                 range=y_range,
                 gridcolor='rgba(0,0,0,0.12)',
                 tickfont=dict(color='#222222'), title_font=dict(color='#222222'))
    ticks = _dc_axis_ticks(y_range, log_scale, kind)
    if ticks is not None:
        yaxis.update(tickmode='array', tickvals=ticks[0], ticktext=ticks[1])
    return dict(
        height=height,
        plot_bgcolor='white', paper_bgcolor='white',
        margin=dict(l=60, r=30, t=10, b=40),
        font=dict(color='#222222'),
        showlegend=show_legend,
        legend=dict(font=dict(size=11, color='#222222'), groupclick='togglegroup'),
        xaxis=dict(gridcolor='rgba(0,0,0,0.12)', range=[x_start, x_end],
                   tickfont=dict(color='#222222'), title_font=dict(color='#222222')),
        yaxis=yaxis,
    )


def _dc_add_projection_band(fig, today, x_end,
                            label='planned / under construction \u2192'):
    """Shade the post-today region and draw a labelled 'Today' divider; `label`
    names what lies past it (a buildout plan, or a projection)."""
    fig.add_vrect(x0=today, x1=x_end, fillcolor='rgba(120,120,120,0.08)',
                  line_width=0, layer='below')
    fig.add_vline(x=today, line=dict(color='#999999', width=1.5, dash='dot'))
    # Position labels in paper coordinates so they sit at the top of the plot.
    fig.add_annotation(x=today, yref='paper', y=1.0, text='Today',
                       showarrow=False, xanchor='right', yanchor='bottom',
                       font=dict(size=10, color='#777777'))
    fig.add_annotation(x=x_end, yref='paper', y=1.0,
                       text=label,
                       showarrow=False, xanchor='right', yanchor='bottom',
                       font=dict(size=10, color='#999999'))


def _dc_cty_band(arr, kind):
    """'median (p10–p90)' in the metric's units; just the value where the
    samples agree (inside recorded data)."""
    lo, med, hi = (float(np.nanpercentile(arr, q)) for q in (10, 50, 90))
    if lo == hi:
        return _dc_fmt_value(med, kind)
    return (f"{_dc_fmt_value(med, kind)} ({_dc_fmt_value(lo, kind)}–"
            f"{_dc_fmt_value(hi, kind)})")


_DC_LEAD = ("**Who has the compute to train the next frontier model, and when?** "
            "Each line is the largest AI data center a company can train on; the "
            "networked chart further down joins sites that can train one model "
            "together.")
_DC_METRIC_HELP = (
    "Compute is in H100e, H100-equivalents: chips converted to the number of "
    "Nvidia H100s with the same compute. *log OP* is log10 of the operations "
    "one training run delivers; +1 is ten times more compute. *Time to GPT-5* "
    "(or Mythos) is how long the site takes to redo that model's training "
    "compute. Power, IT power and capital cost are as Epoch reports them.")
_DC_POOL_HELP = (
    "Networked sites are close enough, or linked by a dedicated fabric, to train "
    "one model together. *Nearby* pools sites on one campus or in one metro; "
    "*announced fabric* adds sites joined by a training network a company has "
    "announced; *plausible fabric* adds regions with no link announced; "
    "*every site* sums a company's whole fleet, an upper bound no one trains on.")


_CC_CN_COMPUTE_LO = 0.15   # ~1.4×/yr — export controls bite
_CC_CN_COMPUTE_HI = 0.30   # ~2×/yr — China's recent disclosed pace holds
# Under the export-control law the band keeps the share of its growth that
# China's in-China chips keep over 2026-30, and the sites abroad lose their
# premium over it, their access needing a licence (CHINA_COMPUTE_JUDGMENTS.md,
# 16; `TestExportLaw`).
_CC_CN_LAW_GROWTH_KEEP = 0.85


def _cc_cn_band():
    """(low, high) OOM/yr of the export-control band as the setting has it."""
    k = _CC_CN_LAW_GROWTH_KEEP if _export_law_on() else 1.0
    return _CC_CN_COMPUTE_LO * k, _CC_CN_COMPUTE_HI * k


def _dc_cty_cn_access_pace():
    """(low, high) OOM/yr of China-accessible sites, as the setting has it."""
    return _cc_cn_band() if _export_law_on() else _DC_CTY_CN_ACCESS_PACE


def _dc_meta_mtime():
    p = data_path('data_centers.csv')
    return os.path.getmtime(p) if os.path.exists(p) else 0


_PC_HORIZON = datetime(2031, 12, 1)   # crossing-search grid end


def _pc_projection(rows, dcs, today, since=None, ref_steps=None,
                   horizon=None):
    """(grid, label → sampled paths) for each entity, projected exactly as the
    by-country panel does it: recorded steps, then catalogued plans under
    quality-dependent slip, then — past the ~18-month plan horizon — the pace
    _dc_cty_pace gives it at mode 'band': China's rows on their evidence
    band, everyone else on the US trend, either widened by any disagreement
    with the entity's own fitted pace so the two readings show up as range
    rather than vanishing. The US itself extrapolates on its own fit.
    """
    plan_end = today + timedelta(days=_DC_CTY_PLAN_HORIZON_DAYS)
    grid = _dc_cty_month_grid(datetime(today.year, today.month, 1),
                              horizon or _PC_HORIZON)
    fits = {label: _dc_cty_fit(steps, since=since, t_end=plan_end)
            for label, _, steps, _ in rows}
    # The reference pace: the US country row when it is among the rows
    # (country attribution), else the fit of `ref_steps` — the US country
    # series the caller builds, so company entities borrow the same trend.
    us_fit = fits.get(_DC_CTY_US)
    if us_fit is None and ref_steps:
        us_fit = _dc_cty_fit(ref_steps, since=since, t_end=plan_end)
    out = {}
    for label, kind, steps, names in rows:
        own = fits[label]
        anchor = own
        if anchor is None and us_fit is not None and steps:
            # Too little history for a fit of its own: re-anchor the US pace
            # at the entity's own last step.
            t0 = min(steps[-1][0], plan_end)
            v0 = _dc_val_at([(s[0], s[1]) for s in steps], t0)
            anchor = dict(us_fit, t0=t0, v0=v0) if v0 and v0 > 0 else None
        pace, _ = _dc_cty_pace(label, own, us_fit)
        quality = _dc_plan_quality(dcs, names, today)
        out[label] = _dc_cty_trajectories(
            steps, anchor, grid, N_SAMPLES, pace=pace if anchor else None,
            today=today, slip_sigma=_dc_cty_slip_sigma(quality))
    return grid, out
