"""The RSI evidence tables and their fits: Anthropic's CoBench, research direction, code merged
per person, the R&D automation index, experiments and horizon."""

from datetime import datetime, timedelta
import csv
import statistics

import numpy as np
import streamlit as st

from tracker.config import data_path, N_SAMPLES
from tracker.stats import _dt_ci_t_widened, _dt_t_interval, _logit, fit_line
from tracker.data.eci import _eci_rows_by_version


# CoBench places a model at a historical snapshot of Anthropic's codebase,
# logs, internal messaging and docs and asks it to diagnose the root cause of
# an issue Anthropic engineers actually solved; 449 problems, model-graded
# against the root cause found in practice. The set is filtered for difficulty
# (mostly problems Mythos Preview failed at least once in three tries) and run
# at a 300k-token budget, so scores are not comparable to public AI R&D
# suites. Anthropic states that a model able to fully substitute for its
# research staff would score at least _RSI_SUBSTITUTION_BAR.
#
# Source: Anthropic, Redacted Risk Report (August 2026), §3.4.3 / Fig 3.4.3.A.
# Scores are read off that figure; Anthropic prints no table.
#
# `date_known` False marks a release date the record does not pin down, and is
# what puts the "~" in front of a date wherever it renders. Mythos Preview has
# no published release record (its date is read off AISI's narrow cyber
# figure); Model 2 (internal) is unreleased and its
# name redacted in the report, so its date is an estimate.
_RSI_SOURCE_URL = ("https://www-cdn.anthropic.com/f61d49fa5596956a5dec75fea0e973bf6a6a8378/"
                   "Redacted%20Risk%20Report%20August%202026%20.pdf#page=98.55")

# Anthropic's own bar: the score it thinks a model that could fully substitute
# for its Research Scientists and Engineers would reach.
_RSI_SUBSTITUTION_BAR = 85.0

# The Fable 5.1 & Mythos 5.1 system card (Sep 2026, Fig 2.3.4.1.A) reruns CoBench
# on a slightly larger problem set, where Mythos 5 scores 45.6 against the Risk
# Report's 50.3. Its newer models are carried onto the Risk Report's set by that
# ratio — an assumption, not a published score, which `note` says on hover.
_RSI_SYSCARD_URL = ("https://www-cdn.anthropic.com/0339e6a7c5c7b87f5c07798616dc32c215d14235/"
                    "Claude%20Fable%205.1%20&%20Claude%20Mythos%205.1%20System%20Card.pdf#page=37")
_RSI_SYSCARD_RESCALE = 50.3 / 45.6

# Add a row only when a card scores a set this series already uses. The Opus 5.5
# card (§2.3.4.1) scores "CoBench 2.1", 500 problems, rescoring only Opus 5 (59.6 ->
# 53.2) and Mythos 5.1 (57.6 -> 53.4): its scale orders those two the other way and
# calls them and Opus 5.5 (55.8) "not statistically distinguishable", so no rescale
# carries it here. It expects the 85% bar "to carry over to CoBench 2.1". The
# Sonnet 5.5, Haiku 5.5 and Fable 5.2 & Mythos 5.2 cards report no CoBench.
# Opus 5.5 card: https://www-cdn.anthropic.com/fc1b44717c85dc068bc6ba5024219938094694bd/Claude%20Opus%205.5%20System%20Card.pdf
# Fable 5.2 & Mythos 5.2 card: https://assets.claude.com/27d60918d218125e7504bc7354c4b4626ec56b11.pdf
_RSI_RAW = [
    {"name": "Claude Opus 4.6",       "date": "2026-02-05", "cobench": 15.6, "date_known": True},
    {"name": "Claude Mythos Preview", "date": "2026-04-07", "cobench": 54.8, "date_known": False},
    {"name": "Claude Mythos 5",       "date": "2026-06-09", "cobench": 50.3, "date_known": True},
    {"name": "Model 2 (internal)",    "date": "2026-07-06", "cobench": 62.8, "date_known": False},
    {"name": "Claude Opus 5",         "date": "2026-07-24",
     "cobench": round(59.6 * _RSI_SYSCARD_RESCALE, 1), "date_known": True,
     "note": "59.6% on the system card's larger set, rescaled by Mythos 5's 50.3/45.6"},
    {"name": "Claude Mythos 5.1",     "date": "2026-09-01",
     "cobench": round(57.6 * _RSI_SYSCARD_RESCALE, 1), "date_known": True,
     "note": "57.6% on the system card's larger set, rescaled by Mythos 5's 50.3/45.6"},
]


def _rsi_date_label(m, fmt='%b %d, %Y'):
    """Date string, prefixed "~" when the release date isn't on the record."""
    return ("" if m['date_known'] else "~") + m['date'].strftime(fmt)


# The internal researcher survey — the other series in the report's section on
# substituting models for Anthropic staff (§3.4.2). Self-reported output
# multiple against no AI assistance, per frontier model. The rounds do not all
# report the same statistic on the same sample, so each point carries its own
# `note` on hover; the numbers are self-reported to one significant figure,
# hence the "~" everywhere they render. Opus 4's own system-card round reported
# only a bound (under the 3x rule-out), so its point is METR's instead.
# Rows marked `metr` are digitized from METR's *Informal self-reported uplift*
# chart (Nov 2026, `_METR_ACCEL_SOURCE_URL`): Anthropic's targeted surveys and
# broad Slack polls, which METR calls very loose evidence. A METR reading of a
# round already listed here is not added twice.
_RSI_SURVEY = [
    {"name": "Claude 3.7 Sonnet", "date": "2025-02-24", "uplift": 1.2, "metr": True,
     "note": "targeted survey, hours saved (METR's chart)"},
    {"name": "Opus 4", "date": "2025-05-22", "uplift": 1.3, "metr": True,
     "note": "targeted survey, hours saved (METR's chart)"},
    {"name": "Opus 4.5", "date": "2025-11-24", "uplift": 2.0,
     "note": "n=18, top ~30 staff by internal Claude Code use · median (mean 3.2×)"
             "<br>0 of 18 thought it crossed AI R&D-4"},
    {"name": "Opus 4.6", "date": "2026-02-05", "uplift": 2.0, "lo": 1.3, "hi": 8.0,
     "note": "n=16, broadened past superusers · median (mean 2.5\u00d7), range 1.3\u20138\u00d7"
             "<br>2 of 16 said a drop-in L4 was already possible; both revised on "
             "follow-up"},
    {"name": "Mythos Preview", "date": "2026-04-07", "uplift": 4.0,
     "note": "n=130, opt-in Slack poll · geometric mean, past week's work output"
             "<br>1 of 18 in a separate poll said a drop-in L4 already exists; "
             "4 of 18 gave it ≥50% odds within 3 months"
             "<br>The last round: no survey after this (Aug 2026 Risk Report §3.4.2)"},
    {"name": "Opus 4.6 (broad poll)", "date": "2026-02-05", "uplift": 2.8, "metr": True,
     "note": "broad Slack poll (METR's chart)"},
    {"name": "Mythos 5", "date": "2026-06-09", "uplift": 5.1, "metr": True,
     "note": "broad Slack poll (METR's chart)"},
    {"name": "Model 4 (internal)", "date": "2026-09-24", "uplift": 12.0, "metr": True,
     "note": "broad Slack poll, first internal use (METR's chart; Anthropic's Dec 2026 "
             "AI R&D Risk Update gives the same 12\u00d7 average)"
             "<br>Anthropic calls it very poor evidence and likely a significant "
             "overestimate; its researcher interviews read ~2\u00d7 or more in Sep 2026"},
]

# Label positions where neighbouring rounds would collide (same or near dates).
_RSI_SURVEY_LABEL_AT = {"Opus 4.5": "top left", "Opus 4.6": "bottom right",
                        "Claude 3.7 Sonnet": "top center", "Opus 4": "bottom right",
                        "Model 4 (internal)": "top center"}

# The survey fan's position CI: the fitted multiple divided and multiplied by
# this. Self-reports to one significant figure don't support anything tighter.
_RSI_SURVEY_POS_FACTOR = 1.5

# The survey and code fans run to the tab's *Project through* year like every
# other chart, but their log axes stop at this multiple of the milestone bar:
# compounding to ~10^6x by 2028 would squash the measured points into the
# bottom decile, so the fan runs off the top instead.
_RSI_MULTIPLE_VIEW = 10


@st.cache_data
def load_rsi_survey():
    rows = [{**r, 'date': datetime.strptime(r['date'], '%Y-%m-%d')}
            for r in _RSI_SURVEY]
    rows.sort(key=lambda r: r['date'])
    return rows


# The third substitution series: Anthropic took `_RSI_DIR_N` moments from real
# January–March 2026 Claude Code research sessions where a researcher took a
# detour that sent the session off-track, showed each model only the work
# preceding the detour, and asked what it would do next. A separate Claude
# with the whole session in view — including how it was eventually resolved —
# judged whether the model's next step or the human's was better.
#
# Not apples-to-apples by construction: the turns were *selected* for having
# room for improvement, so the rate is not "how often Claude out-researches a
# human", it is how often it out-picks one at a turn already known to be a
# wrong one.
#
# `tie` is the share the judge called neither better; it is carried for the
# hover only. The series projected is `better`, the figure's own headline.
_RSI_DIR_SOURCE_URL = "https://www.anthropic.com/institute/recursive-self-improvement"
_RSI_DIR_N = 129                  # sampled detour turns

# The bar, and the only one the source names: the figure's annotated
# practical ceiling, which is what an *oracle* scores — a model shown the
# complete session, resolution included, judged against the same researchers.
# Reaching it means picking the better next step as often as something that
# already knows how the session ended.
_RSI_DIR_TARGET = 90.0

# 80% CI on where the frontier stands today, in points. The study reports
# whole percentages off n=129, whose binomial standard error at ~60% is ~4.3
# points, so ±5 is the sampling noise on a single figure rather than a guess.
_RSI_DIR_POS_CI = 5.0

_RSI_DIR_RAW = [
    {"name": "Claude Haiku 3",        "date": "2024-03-07", "better": 22.0, "tie": 10.0},
    {"name": "Claude Sonnet 4",       "date": "2025-05-22", "better": 48.0, "tie": 11.0},
    {"name": "Claude Sonnet 4.5",     "date": "2025-09-29", "better": 50.0, "tie": 11.0},
    {"name": "Claude Haiku 4.5",      "date": "2025-10-15", "better": 45.0, "tie": 11.0},
    {"name": "Claude Opus 4.5",       "date": "2025-11-24", "better": 51.0, "tie": 10.0},
    {"name": "Claude Opus 4.6",       "date": "2026-02-05", "better": 55.0, "tie": 14.0},
    {"name": "Claude Sonnet 4.6",     "date": "2026-02-17", "better": 45.0, "tie": 13.0},
    # Same unpublished date the CoBench series carries for this model, hence
    # `date_known` False. The figure prints Opus 4.7 above it, but that figure
    # is not date-ordered either (it puts Sonnet 4.6 above Opus 4.6, which
    # shipped twelve days earlier), so the dates stand and Opus 4.7 lands off
    # the running max.
    {"name": "Claude Mythos Preview", "date": "2026-04-07", "better": 64.0, "tie": 9.0,
     "date_known": False},
    {"name": "Claude Opus 4.7",       "date": "2026-04-16", "better": 59.0, "tie": 12.0},
]

# TasteVal (P-Zero Research, Jaffe & Sherburn, arXiv 2610.06824v2, Oct 2026):
# eight private AI R&D tasks on one H100 for 40 GPU hours, where the model only
# designs experiments and a fixed Coder (Opus 4.8) runs them. Taste is the
# compute multiplier: the GPU hours the best of >=2 human experts needs to reach
# a score over the hours the model needs, serial time on the same hardware.
# Every number below is transcribed from the paper's text, none digitized.
_TASTEVAL_SOURCE_URL = "https://arxiv.org/abs/2610.06824"
_TASTEVAL_BOARD_URL = "https://pzeroresearch.com/work/tasteval/leaderboard/"

# ECI points per doubling of the multiplier before and after the break its
# Chow scan places at GPT-5.2 (Figure 11; 95% CI 3.1-8.8 after). The break
# is statistically solid, but a steady final-score trend reproduces it: the
# multiplier climbs faster per unit of final score the closer a model gets to
# the expert's flattening score-vs-GPU-hours curve (their Table 2), and the
# post-break doubling stretches to ~7 months at a 5-hour budget (Figure 13).
# So both regimes are carried, not the post-break one alone.
_TASTEVAL_ECI_PER_DOUBLING = (15.7, 4.6)

# Its section 3.6: predicting an experiment's validation score from its
# description and the run's earlier results. A sigmoid in release date from
# the predict-the-last-score baseline (MASE 0.608) to the replication noise
# floor (0.211) closes 90% of that gap in October 2030, 95% CI October 2029
# to December 2031. Dated off released models. The dates below are this
# app's refit with Fable 5.2 (next block): its 90% crossing, and the paper's
# interval scaled by the same ratio in days from publication (the bootstrap
# itself is not public).
_TASTEVAL_PREDICT_TARGET = 90.0
_TASTEVAL_PREDICT_PUBLISHED = "2026-10-06"
_TASTEVAL_PREDICT_DATES = ("2029-06-30", "2030-05-26", "2031-06-15")

# The paper's sigmoid itself, read from the vector path Figure 7 draws
# (mase_release.svg): MASE falls from the last-score baseline to the noise
# floor as a logistic in release date, half the gap closed at the midpoint.
# The paper's path is midpoint 2026-07-09, rate 0.509 a year (90% in October
# 2030). This app refits it with the models P-Zero scored after the paper:
# the midpoint and rate below minimise the 1/CI-weighted squared error over
# Figure 7's ten models, digitized, plus those below. The same fit on the ten
# alone returns the paper's path (TestTasteVal holds both).
_TASTEVAL_PREDICT_BASELINE = 0.608
_TASTEVAL_PREDICT_FLOOR = 0.211
_TASTEVAL_PREDICT_MID = "2026-06-03"
_TASTEVAL_PREDICT_RATE = 0.552            # logistic rate, per year

# Models P-Zero scored after the paper, drawn on Figure 7's update (outside
# its fit) and inside this app's refit: name, release date, MASE, 95% CI low,
# high, read off the figure's PNG to about +/-0.005.
_TASTEVAL_PREDICT_HELDOUT = [
    ("Claude Fable 5.2", "2026-11-09", 0.360, 0.318, 0.410),
]

# Table 2 (Appendix H.3): each model's compute multiplier and 95% CI at its
# main setting (the highest reasoning available, GPT-5.2 at "high"); Opus 5's
# Super-Think, medium and low rows are left out. Dates are Epoch's release
# dates, except the two models Epoch does not catalogue. `fitted` is the
# frontier set: the paper's, GPT-4 to Opus 5.5 (`_TASTEVAL_PAPER_LAST`), plus
# the frontier models scored since. The Kimis, GLM 5.3 and Inkling are drawn
# but not fitted, and the two models that predate it or trail it sit outside.
# Models scored after the paper (Inkling, Kimi K3.1 Pro, Fable 5.2, GPT-6.2
# Astra) are transcribed from P-Zero's leaderboard (`_TASTEVAL_BOARD_URL`,
# updated 2026-11-24). P-Zero's own fits stop at the paper's set; this app's
# take Fable 5.2 and GPT-6.2 Astra, which the leaderboard marks frontier.
_TASTEVAL_BREAK = "2025-12-11"            # GPT-5.2, the Chow scan's break
_TASTEVAL_PAPER_LAST = "2026-09-22"       # Opus 5.5, the paper's newest model
_TASTEVAL_RAW = [
    # name, release date, multiplier, 95% CI low, high, setting, fitted
    ("GPT-4 (Jun 2023)",       "2023-06-13", 0.03, 0.01, 0.08, "gpt-4-0613", True),
    ("GPT-3.5 Turbo Instruct", "2023-09-18", 0.01, 0.00, 0.04, "gpt-3.5-turbo-instruct", False),
    ("GPT-4o (May 2024)",      "2024-05-13", 0.06, 0.02, 0.23, "gpt-4o-2024-05-13", True),
    ("Llama 3.1 70B",          "2024-07-23", 0.01, 0.00, 0.03, "", False),
    ("o1",                     "2024-12-17", 0.07, 0.03, 0.14, "high", True),
    ("o3",                     "2025-04-16", 0.08, 0.04, 0.16, "high", True),
    ("GPT-5",                  "2025-08-07", 0.12, 0.06, 0.21, "high", True),
    ("Claude Opus 4.5",        "2025-11-24", 0.12, 0.05, 0.24, "24k thinking budget", True),
    ("GPT-5.2",                "2025-12-11", 0.28, 0.16, 0.54, "high", True),
    ("Kimi K2.5",              "2026-01-27", 0.09, 0.04, 0.19, "max, 96k output", False),
    ("Claude Opus 4.6",        "2026-02-05", 0.40, 0.24, 0.85, "max", True),
    ("GPT-5.4",                "2026-03-05", 0.21, 0.12, 0.37, "xhigh", True),
    ("Claude Opus 4.7",        "2026-04-16", 0.50, 0.27, 0.95, "max", True),
    ("GPT-5.5",                "2026-04-23", 0.47, 0.24, 1.11, "xhigh", True),
    ("Claude Opus 4.8",        "2026-05-28", 0.84, 0.45, 1.78, "max", True),
    ("GPT-5.6 Sol",            "2026-07-09", 0.59, 0.31, 1.09, "max", True),
    ("Inkling",                "2026-07-15", 0.08, 0.04, 0.16, "default", False),
    ("Kimi K3",                "2026-07-16", 0.45, 0.31, 0.71, "reasoning on", False),
    ("Claude Opus 5",          "2026-07-24", 1.29, 0.69, 2.33, "max", True),
    ("GLM-5.3",                "2026-08-14", 0.59, 0.33, 1.49, "max", False),
    ("Claude Fable 5.1",       "2026-09-01", 1.72, 0.75, 3.70, "max", True),
    ("GPT-6 Astra",            "2026-09-03", 1.60, 0.77, 3.02, "max", True),
    ("Claude Opus 5.5",        "2026-09-22", 2.30, 1.15, 4.37, "max", True),
    ("Kimi K3.1 Pro",          "2026-10-23", 0.78, 0.49, 1.37, "max", False),
    ("Claude Fable 5.2",       "2026-11-09", 2.54, 1.38, 4.83, "max", True),
    ("GPT-6.2 Astra",          "2026-11-17", 4.86, 2.14, 11.16, "max", True),
]


def load_tasteval():
    """TasteVal's compute multipliers, oldest first."""
    return [{"name": n, "date": datetime.strptime(d, '%Y-%m-%d'), "mult": m,
             "lo": lo, "hi": hi, "setting": s, "fitted": f}
            for n, d, m, lo, hi, s, f in _TASTEVAL_RAW]


def _tasteval_fit(rows):
    """The paper's two log-linear trends in release date, split at GPT-5.2,
    which opens the later one. [(first date, last date, intercept, log2
    multiplier per year)], years counted from the break."""
    brk = datetime.strptime(_TASTEVAL_BREAK, '%Y-%m-%d')
    out = []
    for seg in ([r for r in rows if r['fitted'] and r['date'] < brk],
                [r for r in rows if r['fitted'] and r['date'] >= brk]):
        yrs = np.array([(r['date'] - brk).days / 365.25 for r in seg])
        icpt, slope = fit_line(yrs, np.log2([r['mult'] for r in seg]))
        out.append((seg[0]['date'], seg[-1]['date'], float(icpt), float(slope)))
    return out


# Frontier models P-Zero has not scored (or not yet published), drawn as an
# estimate from their Epoch ECI; drop a name once its measured row is in
# `_TASTEVAL_RAW`.
_TASTEVAL_ESTIMATE = []


def _tasteval_eci_estimate(rows, eci_rows=None):
    """Each `_TASTEVAL_ESTIMATE` model's multiplier read off ECI: log2
    multiplier on ECI over the fitted models from the break on, with an 80%
    range from the fit's residual sd. [{name, date, eci, mult, lo, hi}]."""
    brk = datetime.strptime(_TASTEVAL_BREAK, '%Y-%m-%d')
    eci = {r['version']: r for r in (eci_rows or _eci_rows_by_version())}
    post = [r for r in rows if r['fitted'] and r['date'] >= brk and r['name'] in eci]
    if len(post) < 3:
        return []
    x = np.array([eci[r['name']]['eci'] for r in post])
    y = np.log2([r['mult'] for r in post])
    slope, icpt = np.polyfit(x, y, 1)
    sd = float(np.std(y - (icpt + slope * x), ddof=2))
    out = []
    for name in _TASTEVAL_ESTIMATE:
        if name not in eci or any(r['name'] == name for r in rows):
            continue
        c = icpt + slope * eci[name]['eci']
        out.append({"name": name, "date": eci[name]['date'], "eci": eci[name]['eci'],
                    "mult": 2 ** c, "lo": 2 ** (c - 1.282 * sd),
                    "hi": 2 ** (c + 1.282 * sd), "per_doubling": 1 / slope})
    return out


def _tasteval_predict_mase(dates):
    """Figure 7's sigmoid: the MASE the paper's fit gives a model released on
    each date."""
    mid = datetime.strptime(_TASTEVAL_PREDICT_MID, '%Y-%m-%d')
    yrs = np.array([(d - mid).days / 365.25 for d in dates])
    gap = _TASTEVAL_PREDICT_BASELINE - _TASTEVAL_PREDICT_FLOOR
    return _TASTEVAL_PREDICT_BASELINE - gap / (1 + np.exp(-_TASTEVAL_PREDICT_RATE * yrs))


def _tasteval_predict_fan(dates, pcts=(10, 50, 90), n=400):
    """Percentiles of the prediction-error curve at each date, over the
    uncertainty `_pc_tasteval_predict_eta` gives the 90% crossing: each
    quantile's crossing date sets the sigmoid's rate (midpoint held), so the
    median is the paper's curve itself and the 80% band crosses the bar at the
    card's 80% dates. A quantile grid, not random draws."""
    mid = datetime.strptime(_TASTEVAL_PREDICT_MID, '%Y-%m-%d')
    anchor = datetime.strptime(_TASTEVAL_PREDICT_PUBLISHED, '%Y-%m-%d')
    lo, med, hi = ((datetime.strptime(d, '%Y-%m-%d') - anchor).days
                   for d in _TASTEVAL_PREDICT_DATES)
    sigma = (np.log(hi) - np.log(lo)) / (2 * 1.282)
    z = np.array([statistics.NormalDist().inv_cdf((k + 0.5) / n) for k in range(n)])
    lead = (anchor - mid).days
    rates = _TASTEVAL_PREDICT_RATE * (med + lead) / (np.exp(np.log(med) + sigma * z) + lead)
    yrs = np.array([(d - mid).days / 365.25 for d in dates])
    gap = _TASTEVAL_PREDICT_BASELINE - _TASTEVAL_PREDICT_FLOOR
    paths = _TASTEVAL_PREDICT_BASELINE - gap / (1 + np.exp(-rates[:, None] * yrs[None, :]))
    return {p: np.percentile(paths, p, axis=0) for p in pcts}


@st.cache_data
def load_rsi_direction():
    rows = [{**r, 'date': datetime.strptime(r['date'], '%Y-%m-%d'),
             'date_known': r.get('date_known', True)} for r in _RSI_DIR_RAW]
    rows.sort(key=lambda r: r['date'])

    max_score = -float('inf')
    for r in rows:
        r['is_frontier'] = r['better'] > max_score
        if r['is_frontier']:
            max_score = r['better']
    return rows


# The fourth substitution series, and the only one that counts output rather
# than scoring a benchmark: lines changed per active contributor, as a multiple
# of the 2021-2024 average, from `anthropic_code_per_contributor.csv` (its
# header carries the provenance), averaged by quarter.
_RSI_CODE_SOURCE_URL = "https://www.anthropic.com/research/ai-changing-ai-research"

# The bar: one contributor changing what that many did before 2025.
_RSI_CODE_TARGET = 30.0

# The quarters before it are the normalization's own baseline: charted, not
# fitted, and their mean is the calibration guard on the digitization.
_RSI_CODE_FIT_FROM = datetime(2025, 1, 1)

# Position CI: the fit's own residual scatter (80%), rather than the survey's
# one-significant-figure allowance — this series is counted, not self-reported.
_RSI_CODE_POS_FACTOR = 1.3

# Where the x-axis opens. The bars before it are flat by construction and
# only stretch the axis; they stay in the data.
_RSI_CODE_CHART_FROM = datetime(2024, 1, 1)


def _rsi_code_span(q):
    """(first day, first day of the next quarter) of a '2026Q2' label."""
    y, k = int(q[:4]), int(q[-1])
    return datetime(y, 3 * k - 2, 1), datetime(y + (k == 4), 3 * k % 12 + 1, 1)


def _rsi_code_hover(r):
    """One point's hover: the quarter, its multiple and why it draws as it does."""
    if r['partial']:
        tail = f"<br>partial quarter: through {r['through']:%b %d}"
    elif not r['fitted']:
        tail = "<br>pre-2025 baseline — charted, not fitted"
    else:
        tail = ""
    return f"{r['q'][:4]} {r['q'][4:]}<br>{r['mult']:.3g}× pre-2025 average" + tail


@st.cache_data
def load_rsi_code():
    """One row per quarter: the mean of its weeks, dated at the middle of the
    days it covers, so a quarter still running (`partial`: its last week ends
    over a week before the quarter does) is dated earlier than its midpoint."""
    with data_path('anthropic_code_per_contributor.csv').open() as f:
        return _rsi_code_quarters(
            [(datetime.strptime(r['date'], '%Y-%m-%d'), float(r['mult']))
             for r in csv.DictReader(line for line in f if not line.startswith('#'))])


def _rsi_code_quarters(points):
    """`load_rsi_code`'s quarterly rows from (date, multiple) points."""
    by_q = {}
    for d, mult in points:
        by_q.setdefault(f"{d.year}Q{(d.month + 2) // 3}", []).append((d, mult))
    rows = []
    for q, pts in sorted(by_q.items()):
        start, end = _rsi_code_span(q)
        last = max(d for d, _m in pts)
        partial = (end - last).days > 7
        rows.append({'q': q, 'date': start + ((last if partial else end) - start) / 2,
                     'mult': float(np.mean([m for _d, m in pts])),
                     'partial': partial, 'through': last,
                     'fitted': start >= _RSI_CODE_FIT_FROM})
    return rows


# OpenAI's lines changed per active contributor (Nov 2026 post, updated Dec), daily, on its own
# pre-2025 = 1x baseline: drawn beside Anthropic's series, with its own fit and milestone card
# (`load_rsi_openai_code_quarters`), never pooled: it leaves tests out where Anthropic's
# counts them.
_RSI_OPENAI_CODE_SOURCE_URL = (
    "https://openai.com/index/research-acceleration-jagged-frontier/")


@st.cache_data
def load_rsi_openai_code():
    """(date, multiple) rows from `openai_code_per_contributor.csv`, daily."""
    with data_path('openai_code_per_contributor.csv').open() as f:
        return [{'date': datetime.strptime(r['date'], '%Y-%m-%d'),
                 'mult': float(r['mult'])}
                for r in csv.DictReader(line for line in f if not line.startswith('#'))]


@st.cache_data
def load_rsi_openai_code_quarters():
    """OpenAI's daily series averaged by quarter, in `load_rsi_code`'s shape, so its
    card is fitted by the same rule."""
    return _rsi_code_quarters([(r['date'], r['mult']) for r in load_rsi_openai_code()])


def _rsi_openai_code_shown():
    """OpenAI's rows from the code chart's left edge on, one a week: the series
    is a 28-day trailing average, so daily points add bytes, not shape."""
    rows = [r for r in load_rsi_openai_code() if r['date'] >= _RSI_CODE_CHART_FROM]
    return rows[::-7][::-1]


# The most direct of the five: not a benchmark score or an output proxy, but
# the share of Anthropic's own AI R&D work a Claude judge rates at AL4 (AI
# leads, a human supervises) on Epoch's automation scale. Monthly, from
# `anthropic_rd_automation.csv`, whose header carries the provenance: weekly
# values digitized from the Dec 2026 figure, which prints only its last.
#
# Fitted in logit space like CoBench and the detour study: a share of a fixed
# basket is bounded, and a score-space line runs through 100%.
_RSI_AUTO_SOURCE_URL = "https://www.anthropic.com/research/ai-changing-ai-research"
_RSI_AUTO_VERSION = "Dec 2026"     # the edition: the post that carries the figure

# The bar. The post names no threshold, so this one is the app's: Claude
# leading all but a tenth of the work humans were doing. 90% and not a
# majority because the fitted trend has already passed a majority, and a bar
# today's fit puts in the past dates nothing.
# Note what it still does not claim: AL4 has a human supervising, and AL5
# (fully autonomous) is zero in every month measured.
_RSI_AUTO_TARGET = 90.0

# A share this close to the ceiling carries no rate information — one pixel of
# digitisation moves its log-odds further than a month of progress does — and
# the figure's own floor is about a pixel, ~0.3pt. Points outside the window
# are dropped before any level is fitted.
_RSI_AUTO_SAT_HI = 99.0
_RSI_AUTO_FLOOR = 0.3

# AL4 months under this share (%) are charted, not fitted: near zero a point or two
# is most of the log-odds climb, so those months would set the slope
# (`test_the_fit_tracks_the_readings_and_predicted_the_held_out_months`).
_RSI_AUTO_FIT_FROM = 5.0

# ...and under this one the figure gives no reading to quote: the post says only
# "under 1% in February", and its whiskers run into the axis.
_RSI_AUTO_READ_FROM = 1.0

# Weekly bars a month needs to be averaged (July 2025 has one).
_RSI_AUTO_MIN_BARS = 3

# The rungs with enough unsaturated months to fit. AL1+ is already at 95% in
# the first month and pinned at 100 from December, so it has no rate to
# measure; it is carried in the CSV for the composition check only.
_RSI_AUTO_LADDER = ('al2', 'al3', 'al4')
_RSI_AUTO_LABELS = {'al1': 'AL1+ (minimal AI or better)',
                    'al2': 'AL2+ (AI assists or better)',
                    'al3': 'AL3+ (AI collaborates or better)',
                    'al4': 'AL4+ (AI leads, human supervises)'}

# The reference share the ladder's lag is measured at. AL2 and AL3 are parallel in
# log-odds but AL4 climbs slower, so the AL3-to-AL4 gap widens with the share it is
# read at, and the section reports that spread rather than hiding it.
_RSI_AUTO_LADDER_REF = 50.0

# The lag is swept across these reference shares so the section can quote the
# spread rather than implying the gap between two rungs is a single number.
_RSI_AUTO_REF_SWEEP = (10.0, 25.0, 50.0, 75.0, 90.0)

# The ladder's clock: the first rated month, so rungs fitted over different
# windows are placed on one timeline.
_RSI_AUTO_EPOCH = datetime(2025, 8, 15)


@st.cache_data
def load_rsi_automation():
    """Monthly cumulative shares at each automation level, at month midpoints.

    Each month is the mean of its weekly bars, the rule that best reproduces the
    months the index's earlier edition published (the CSV's header has the
    errors); a month with under `_RSI_AUTO_MIN_BARS` bars is left out. `fitted`
    is off while AL4 is under `_RSI_AUTO_FIT_FROM`: charted, never fitted, as
    the pre-2025 code bars are. `lo`, `hi` and `al4_dig` are None under
    `_RSI_AUTO_READ_FROM`. `al4` is the figure's AL4+ line; `al4_dig`, the
    AL4 band's edge read the way the other rungs are, is only the calibration
    guard on that method.
    """
    months = {}
    with data_path('anthropic_rd_automation.csv').open() as f:
        for r in csv.DictReader(line for line in f if not line.startswith('#')):
            months.setdefault(r['date'][:7], []).append(r)
    rows = []
    for month, bars in months.items():
        if len(bars) < _RSI_AUTO_MIN_BARS:
            continue
        mean = {k: float(np.mean([float(b[k]) for b in bars]))
                for k in ('al1_plus', 'al2_plus', 'al3_plus', 'al4_plus', 'al4_band')}
        fitted = mean['al4_plus'] >= _RSI_AUTO_FIT_FROM
        read = mean['al4_plus'] >= _RSI_AUTO_READ_FROM
        rows.append({
            'month': month,
            'date': datetime(int(month[:4]), int(month[5:]), 15),
            'al1': mean['al1_plus'], 'al2': mean['al2_plus'], 'al3': mean['al3_plus'],
            'al4': mean['al4_plus'],
            'al4_dig': mean['al4_band'] if read else None,
            'lo': float(np.mean([float(b['lo90']) for b in bars])) if read else None,
            'hi': float(np.mean([float(b['hi90']) for b in bars])) if read else None,
            'fitted': fitted})
    rows.sort(key=lambda r: r['date'])
    return rows


def _rsi_auto_points(rows, key):
    """The months of `key` a logit fit can use.

    AL4 is restricted to its fitted months (`_RSI_AUTO_FIT_FROM`). Every level then drops whatever sits
    against the floor or the ceiling.
    """
    src = [r for r in rows if r['fitted']] if key == 'al4' else rows
    return [r for r in src
            if _RSI_AUTO_FLOOR < r[key] < _RSI_AUTO_SAT_HI]


def _rsi_auto_level_fit(rows, key):
    """OLS through one level's usable months in logit space.

    Every rung is a bounded share, so each is fitted on the log-odds the way
    CoBench is. Returns (base_date, intercept, slope_per_day).
    """
    pts = _rsi_auto_points(rows, key)
    base = pts[0]['date']
    days = np.array([(r['date'] - base).days for r in pts], dtype=float)
    ys = _logit(np.array([r[key] for r in pts]) / 100)
    if len(pts) < 2:
        return base, float(ys[0]), 0.0
    icpt, slope = fit_line(days, ys)
    return base, icpt, slope


def _rsi_auto_fit(rows):
    """The AL4 fit — the series the section's fan and milestone card read."""
    return _rsi_auto_level_fit(rows, 'al4')


# If the ramp bends, the latest months climb slower than the full fit. The slow edge
# is widened to hold their own reading, rather than refitting on four points.
_RSI_AUTO_RECENT_N = 4


def _rsi_auto_recent_rows(rows):
    """`rows` with only the last `_RSI_AUTO_RECENT_N` labelled AL4 months
    fitted; the other rungs are untouched."""
    keep = {id(r) for r in [r for r in rows if r['fitted']][-_RSI_AUTO_RECENT_N:]}
    return [dict(r, fitted=id(r) in keep) for r in rows]


def _rsi_auto_dt_ci(rows, fit_dt):
    """Default 80% CI on the AL4 odds-doubling time, in days.

    The full fit's t-widened interval, its slow edge stretched to the slow
    edge of the recent months' own 80% t-interval.
    """
    def _pts_xy(pts):
        return ([(r['date'] - pts[0]['date']).days for r in pts],
                _logit(np.array([r['al4'] for r in pts]) / 100))
    lo, hi = _dt_ci_t_widened(*_pts_xy(_rsi_auto_points(rows, 'al4')), fit_dt)
    recent = _rsi_auto_points(_rsi_auto_recent_rows(rows), 'al4')
    if len(recent) >= 3:
        x, y = _pts_xy(recent)
        icpt, slope = fit_line(np.asarray(x, dtype=float), y)
        tband = _dt_t_interval(x, y, icpt, slope)
        if tband:
            hi = max(hi, float(round(tband[1])))
    return lo, hi


def _rsi_auto_pos_sigma(row):
    """Position sigma in log-odds, from the figure's own 90% interval.

    Every other section picks a position CI by convention; this figure
    publishes one per month, so the latest month's whisker is used directly.
    The app's fans are quoted at 80%, hence the 1.645 of a 90% interval
    rather than the 1.282 the other sections divide by.
    """
    if row.get('lo') is None or row.get('hi') is None:
        return 0.0
    lo = min(max(row['lo'], 0.05), 99.95)
    hi = min(max(row['hi'], 0.05), 99.95)
    return max((_logit(hi / 100) - _logit(lo / 100)) / (2 * 1.645), 0.0)


def _rsi_auto_start(rows):
    """(latest labelled row, centre, sigma) for the projection's start, in
    log-odds.

    On the fitted line, the figure's own measurement sigma widened so the 80%
    band reaches the latest reading (`_fan_start_on_trend`).
    """
    base, icpt, slope = _rsi_auto_fit(rows)
    cur = [r for r in rows if r['fitted']][-1]
    fitted = icpt + slope * (cur['date'] - base).days
    observed = _logit(min(max(cur['al4'], 0.05), 99.95) / 100)
    return (cur,) + _fan_start_on_trend(fitted, observed, _rsi_auto_pos_sigma(cur))


def _fan_start_on_trend(fitted, observed, sigma):
    """(centre, sigma) of an evidence fan's start on its fitted line, `sigma`
    widened so the 80% band reaches the latest reading: the fan's median then
    continues the trend line, and the reading stays inside the band. Every
    fitted evidence fan and its card."""
    return fitted, float(np.hypot(sigma, abs(fitted - observed) / 1.282))


def _rsi_auto_reach(rows, key, share, epoch=None):
    """Days from `epoch` until `key`'s fitted curve reaches `share` percent.

    The ladder is built out of these crossings rather than out of intercepts,
    because the rungs are fitted over different windows and each one's own
    first month would put them on different clocks.
    """
    base, icpt, slope = _rsi_auto_level_fit(rows, key)
    if slope <= 0:
        return None
    days = (_logit(share / 100) - icpt) / slope
    return days + (base - (epoch or _RSI_AUTO_EPOCH)).days


def _rsi_auto_lag(rows, lower, upper, share=_RSI_AUTO_LADDER_REF):
    """Days by which `upper` trails `lower` at a given reference share."""
    a = _rsi_auto_reach(rows, lower, share)
    b = _rsi_auto_reach(rows, upper, share)
    if a is None or b is None:
        return None
    return b - a


def _rsi_auto_ladder(rows, share=_RSI_AUTO_LADDER_REF):
    """[(lower, upper, lag_days)] for each consecutive measurable pair."""
    out = []
    for lo, hi in zip(_RSI_AUTO_LADDER, _RSI_AUTO_LADDER[1:]):
        lag = _rsi_auto_lag(rows, lo, hi, share)
        if lag is not None:
            out.append((lo, hi, lag))
    return out


def _rsi_auto_lag_spread(rows, lower, upper):
    """(min, max) of a pair's lag over `_RSI_AUTO_REF_SWEEP`.

    AL4 climbs slower than the rungs under it, so its gap to AL3 depends on
    where it is measured. The sweep is what
    the section quotes instead of implying the lag is one number.
    """
    vals = [_rsi_auto_lag(rows, lower, upper, s) for s in _RSI_AUTO_REF_SWEEP]
    vals = [v for v in vals if v is not None]
    return (min(vals), max(vals)) if vals else None


# Each level trails the one below it: ~6.1 months (AL2->AL3), then ~8.9 at 50%
# (AL3->AL4, which climbs slower than the rungs under it, so 6 to 12 by share).
# Extrapolating the step gives an AL4->AL5 lag, and AL5(t) = AL4(t - lag): AL5 is
# assumed to climb at AL4's rate.
#
# What makes this an assumption rather than a fit: AL5 has NO observations.
# Every measured rung is "the model does more of the task while a human still
# supervises"; AL5 is the removal of the human, which is a different kind of
# step, and the post reports it at zero for every measured subset. Nothing in
# the data says the ladder's regular spacing survives that boundary, so the
# lag is exposed as a control and the caption says the structural uncertainty
# is not in the band.
#
# The zeros bound it from below: a lag shorter than the time since AL4 itself left
# the figure's floor would have AL5 visible by now. The larger of the two is the
# band's median; the shortest measured step is its floor.

# Deliberately the same level as `_RSI_AUTO_TARGET`: both rungs are dated
# against one bar, so the gap between where the two fans cross it is the
# ladder's own step made visible rather than a comparison of two thresholds.
_RSI_AL5_TARGET = 90.0

# The lag's 90th percentile, as a multiple of the central value: the
# judgement that removing the supervisor could be twice as long a step as any
# measured rung. It is a stated assumption, not a fitted quantity — there is
# nothing to fit it against.
_RSI_AL5_TAU_HI_MULT = 2.0

# ...and never under 4 years: a judgment (Peter, Nov 18 2026), not a fit, that the
# unsupervised step could take that long; a longer lag read off the ladder still wins.
_RSI_AL5_TAU_HI_MIN_DAYS = 1461.0

# With a lag set by hand, the floor is at most this share of it.
_RSI_AL5_FLOOR_MAX_SHARE = 0.8


def _rsi_auto_floor_day(rows):
    """Days from `_RSI_AUTO_EPOCH` to AL4's last crossing of `_RSI_AUTO_FLOOR`, read
    between the monthly readings; None if they never cross it."""
    for a, b in zip(rows[-2::-1], rows[:0:-1]):
        if a['al4'] <= _RSI_AUTO_FLOOR < b['al4']:
            part = (_RSI_AUTO_FLOOR - a['al4']) / (b['al4'] - a['al4'])
            return (a['date'] - _RSI_AUTO_EPOCH).days + part * (b['date'] - a['date']).days
    return None


def _rsi_al5_lag(rows):
    """The AL4->AL5 lag in days: ladder extrapolation, censored by the zeros.

    Returns {'ladder', 'censor', 'lag', 'slow', 'floor'} or None if the rungs
    will not fit. `lag`, the band's median, is the larger of `ladder` and `censor`.
    `ladder` continues the measured step-to-step increment. `censor` is how long
    before the last rated month AL4's own readings left the figure's floor
    (`_rsi_auto_floor_day`): a shorter lag would have AL5 visible by now. It is read
    off the readings because the AL4 line, run back into months it is not fitted to,
    leaves the floor far earlier than AL4 did. `slow` is the same lag with AL4 fitted
    on its recent months alone (see `_RSI_AUTO_RECENT_N`), never below `lag`; the
    band's 90th percentile is `_RSI_AL5_TAU_HI_MULT` times it. `floor` is the shortest
    measured step between rungs over `_RSI_AUTO_REF_SWEEP`, never above `lag`: no
    draw is shorter.
    """
    left_floor = _rsi_auto_floor_day(rows)
    censor = ((rows[-1]['date'] - _RSI_AUTO_EPOCH).days - left_floor
              if left_floor is not None else 0.0)

    def _ladder(rws):
        lags = [s[2] for s in _rsi_auto_ladder(rws)]
        return lags[-1] + (lags[-1] - lags[-2]) if len(lags) >= 2 else None
    ladder = _ladder(rows)
    if ladder is None:
        return None
    lag = max(ladder, censor)
    spreads = [_rsi_auto_lag_spread(rows, lo, hi) for lo, hi, _ in _rsi_auto_ladder(rows)]
    return {'ladder': ladder, 'censor': censor, 'lag': lag,
            'slow': max(lag, _ladder(_rsi_auto_recent_rows(rows)) or lag),
            'floor': min([lag] + [sp[0] for sp in spreads if sp])}


def _rsi_al5_gap_shape(lag_days, slow_days=None, floor_days=None):
    """(floor, mu, sigma) of the lag's shifted lognormal, in days: floor +
    exp(N(mu, sigma)) has its median at `lag_days` and its 90th percentile at
    `_RSI_AL5_TAU_HI_MULT` x max(lag_days, slow_days), at least
    `_RSI_AL5_TAU_HI_MIN_DAYS` when `slow_days` is given. The floor is
    `floor_days`, at most `_RSI_AL5_FLOOR_MAX_SHARE` of the lag (0 if None)."""
    lag_days = float(lag_days)
    hi = max(lag_days, slow_days or 0.0) * _RSI_AL5_TAU_HI_MULT
    if slow_days is not None:      # the ladder's own reading, not a lag set by hand
        hi = max(hi, _RSI_AL5_TAU_HI_MIN_DAYS)
    floor = min(floor_days or 0.0, _RSI_AL5_FLOOR_MAX_SHARE * lag_days)
    return floor, np.log(lag_days - floor), np.log((hi - floor) / (lag_days - floor)) / 1.282


def _rsi_al5_tau_draws(lag_days, n, slow_days=None, floor_days=None):
    """Draws for the lag: `floor_days` plus a lognormal, median `lag_days`,
    90th percentile `_RSI_AL5_TAU_HI_MULT` x max(lag_days, slow_days), at
    least `_RSI_AL5_TAU_HI_MIN_DAYS` with `slow_days` (`_rsi_al5_gap_shape`).

    The median is the central value; the long tail is the judgement
    above, applied to the slower reading of the ladder when one is given; the
    floor keeps every draw at or above the shortest step measured.
    """
    floor, mu, sigma = _rsi_al5_gap_shape(lag_days, slow_days, floor_days)
    return floor + np.random.lognormal(mu, sigma, n)


_RSI_EXPERIMENT_SOURCE_URL = (
    "https://openai.com/index/research-acceleration-jagged-frontier/")
_RSI_EXPERIMENT_TARGET = 10.0
_RSI_EXPERIMENT_POS_FACTOR = 1.3  # illustrative 80% position interval


def load_rsi_experiments():
    """Window-ending dates and multiples; 2025 is the 1x baseline."""
    with data_path('openai_experiment_velocity.csv').open() as f:
        return [{'date': datetime.strptime(r['date'], '%Y-%m-%d'),
                 'mult': float(r['mult'])}
                for r in csv.DictReader(line for line in f if not line.startswith('#'))]


def _rsi_experiment_window():
    """The experiment series' span as 'Jan–Oct 2026', the evidence window every
    calibration reading is measured over."""
    ex = load_rsi_experiments()
    a, b = ex[0]['date'], ex[-1]['date']
    return (f"{a:%b}–{b:%b %Y}" if a.year == b.year else f"{a:%b %Y}–{b:%b %Y}")


# OpenAI's internal task horizon (same post): the human task length at which
# its coding agents' sessions succeed with no intervention half the time.
_RSI_HORIZON_TARGET_HRS = 40.0


def _rsi_horizon_of(mid_min, success_pct, at=50):
    """Minutes at `at`% success: OLS of log-odds on log2 duration over the bins,
    METR's horizon definition applied to OpenAI's binned rates."""
    icpt, slope = fit_line(np.log2(mid_min),
                           _logit(np.clip(success_pct, 0.5, 99.5) / 100))
    return (float(2 ** ((_logit(at / 100) - icpt) / slope)) if slope < 0
            else float('inf'))


def load_rsi_completion():
    """Anthropic's autonomous completion by unit length, a row per month and bin
    (`anthropic_autonomous_completion.csv`)."""
    with data_path('anthropic_autonomous_completion.csv').open() as f:
        return [{'month': datetime.strptime(r['month'], '%Y-%m'), 'bin': r['bin'],
                 **{k: float(r[k]) for k in ('mid_h', 'success', 'lo90', 'hi90')}}
                for r in csv.DictReader(line for line in f if not line.startswith('#'))]


def load_rsi_completion_horizon():
    """Anthropic's 50% horizon in minutes by month, dated mid-month: the fit
    `load_rsi_horizon` makes of OpenAI's bins."""
    rows = load_rsi_completion()
    out = []
    for month in dict.fromkeys(r['month'] for r in rows):
        rs = [r for r in rows if r['month'] == month]
        out.append({'start': month, 'date': month + timedelta(days=14),
                    'h50_min': _rsi_horizon_of(np.array([60 * r['mid_h'] for r in rs]),
                                               np.array([r['success'] for r in rs]))})
    return out


def load_rsi_task_success():
    """OpenAI's zero-intervention success by task length (`openai_task_success.csv`),
    a row per month and bin, lengths in hours."""
    with data_path('openai_task_success.csv').open() as f:
        return [{'month': datetime.strptime(r['start'], '%Y-%m-%d'), 'bin': r['bin'],
                 'mid_h': float(r['mid_min']) / 60, 'success': float(r['success'])}
                for r in csv.DictReader(line for line in f if not line.startswith('#'))]


def load_rsi_by_type():
    """Share (0-1) of each Epoch O*NET task type at AL4 or above, by month
    (`anthropic_automation_by_type.csv`): (mid-month dates, {type: shares})."""
    return _rsi_monthly_shares('anthropic_automation_by_type.csv')


def load_rsi_by_fuzziness():
    """The same for whole workstreams, by fifth from crispest to fuzziest
    (`anthropic_automation_by_fuzziness.csv`)."""
    return _rsi_monthly_shares('anthropic_automation_by_fuzziness.csv')


def _rsi_monthly_shares(name):
    """(mid-month dates, {column: shares 0-1}) of a CSV with a `month` column."""
    with data_path(name).open() as f:
        raw = list(csv.DictReader(line for line in f if not line.startswith('#')))
    dates = [datetime.strptime(r['month'] + '-15', '%Y-%m-%d') for r in raw]
    return dates, {k: np.array([float(r[k]) / 100 for r in raw])
                   for k in raw[0] if k != 'month'}


def load_rsi_horizon():
    """One row per month (`openai_task_success.csv`): its window, its date at
    the window's midpoint, the 50% horizon in minutes and, as `lo_min` /
    `hi_min`, the same fit through every bin's sampling-envelope bound at
    once, so wider than a per-month interval."""
    with data_path('openai_task_success.csv').open() as f:
        raw = list(csv.DictReader(line for line in f if not line.startswith('#')))
    out = []
    for start in dict.fromkeys(r['start'] for r in raw):
        rs = [r for r in raw if r['start'] == start]
        a = datetime.strptime(start, '%Y-%m-%d')
        b = datetime.strptime(rs[0]['end'], '%Y-%m-%d')
        mid = np.array([float(r['mid_min']) for r in rs])
        h = {k: _rsi_horizon_of(mid, np.array([float(r[k]) for r in rs]))
             for k in ('success', 'env_lo', 'env_hi')}
        out.append({'start': a, 'end': b, 'date': a + (b - a) / 2,
                    'h50_min': h['success'], 'lo_min': h['env_lo'],
                    'hi_min': h['env_hi']})
    return out


def _rsi_horizon_fit(rows):
    """OLS of log(horizon) on the months' midpoint dates."""
    base = rows[0]['date']
    days = np.array([(r['date'] - base).days for r in rows], dtype=float)
    icpt, slope = fit_line(days, np.log([r['h50_min'] for r in rows]))
    return base, icpt, slope


# The slower stretch the chart draws beside the full trend; display only.
_RSI_HORIZON_RECENT_FROM = datetime(2026, 7, 1)


def _rsi_horizon_recent(rows):
    """`_rsi_horizon_fit` over the months from `_RSI_HORIZON_RECENT_FROM`, or
    None with too few months or no growth."""
    late = [r for r in rows if r['start'] >= _RSI_HORIZON_RECENT_FROM]
    fit = _rsi_horizon_fit(late) if len(late) >= 3 else None
    return fit if fit and fit[2] > 0 else None


def _rsi_horizon_draws(rows, n=None):
    """The fan's and card's (log-minute start, slope per day) draws: doubling
    time lognormal over DT/2..DT*2 at 80%, the start on the fit with the
    latest month's envelope read as a 95% interval and widened to reach that
    month. Its own generator, so the cards drawn after it keep their draws."""
    base, icpt, slope = _rsi_horizon_fit(rows)
    if slope <= 0:
        return None
    n = n or N_SAMPLES
    rng = np.random.default_rng(20261118)
    slopes = np.log(2) / np.maximum(
        rng.lognormal(np.log(np.log(2) / slope), np.log(2) / 1.282, n), 1.0)
    cur = rows[-1]
    fitted = icpt + slope * (cur['date'] - base).days
    sigma = (np.log(cur['hi_min']) - np.log(cur['lo_min'])) / (2 * 1.96)
    starts = rng.normal(*_fan_start_on_trend(fitted, np.log(cur['h50_min']), sigma), n)
    return starts, slopes


@st.cache_data
def load_rsi_data():
    models = [{
        'name': r['name'],
        'date': datetime.strptime(r['date'], '%Y-%m-%d'),
        'cobench': r['cobench'],
        'date_known': r['date_known'],
        'note': r.get('note'),
    } for r in _RSI_RAW]
    models.sort(key=lambda m: m['date'])

    # Frontier detection: running max, same convention as every other tab.
    max_score = -float('inf')
    for m in models:
        m['is_frontier'] = m['cobench'] > max_score
        if m['is_frontier']:
            max_score = m['cobench']

    return models


# Scale Labs' RSI Bench: 45 LLM R&D tasks (pre-/post-training, data, architecture,
# evals, infra, ...), each with a working baseline and up to 12 H100-hours; the
# submission is rerun on a hidden test. Score = 100 x (s - b) / (s* - b): 0 is
# the task's baseline, 100 its theoretical best ("isn't always achievable"),
# regressions kept to -100. Mean of 3 attempts per task, then over tasks; one
# harness per model (`harness`), so a score is model and harness together.
# No human baseline. Transcribed from the leaderboard's text, "±" level unstated.
_RSIBENCH_SOURCE_URL = "https://labs.scale.com/blog/rsi-bench"
_RSIBENCH_BOARD_URL = "https://labs.scale.com/leaderboard/rsi-bench"
_RSIBENCH_PUBLISHED = datetime(2026, 12, 2)
_RSIBENCH_TARGET = 90.0
# Terminus 2 is a generic open-source harness Scale used for the open-weight
# models; they are left out (`load_rsibench`), so every point is a lab's own agent.
_RSIBENCH_GENERIC_HARNESS = "terminus-2"
# (model, harness, score, ±, Epoch `Model version`)
_RSIBENCH_RAW = [
    ("GPT-6.2 Astra", "codex", 29.7, 1.9, "GPT-6.2 Astra"),
    ("Claude Fable 5.2", "claude-code", 27.4, 1.7, "Claude Fable 5.2"),
    ("Claude Opus 5.5", "claude-code", 26.4, 0.7, "Claude Opus 5.5"),
    ("Claude Sonnet 5.5", "claude-code", 26.3, 0.9, "Claude Sonnet 5.5"),
    ("GPT-6 Astra", "codex", 24.9, 1.3, "GPT-6 Astra"),
    ("GPT-6.1 Sol", "codex", 20.5, 1.5, "GPT-6.1 Sol"),
    ("Gemini 4 Carbon", "antigravity-sdk", 18.1, 2.0, "Gemini 4 Carbon"),
    ("Muse Wonder", "muse-code", 15.7, 1.1, "Muse Wonder"),
    ("GLM-5.3", "terminus-2", 9.1, 1.3, "GLM-5.3"),
    ("Kimi K3", "terminus-2", 8.4, 1.6, "Kimi K3"),
    ("Qwen3.8-Max", "terminus-2", 7.3, 1.9, "Qwen3.8 Max (0902)"),
    ("DeepSeek V4.1 Flash", "terminus-2", 5.3, 1.2, "DeepSeek V4.1 Flash"),
    ("Grok 4.7", "grok-build", 4.7, 2.0, "Grok 4.7"),
]


def load_rsibench():
    """RSI Bench rows run in their lab's own agent, joined to Epoch's ECI and
    release date: [{'name', 'harness', 'score', 'pm', 'eci', 'date'}], best first."""
    eci = {r['version']: r for r in _eci_rows_by_version()}
    return [{'name': n, 'harness': h, 'score': s, 'pm': pm, 'eci': eci[v]['eci'],
             'date': eci[v]['date']}
            for n, h, s, pm, v in _RSIBENCH_RAW if h != _RSIBENCH_GENERIC_HARNESS]
