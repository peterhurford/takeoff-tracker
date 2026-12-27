"""Fits behind the Takeoff tab's evidence half: doubling-time intervals, METR's AECI on Epoch's
scale, perplexity."""

from datetime import datetime, timedelta
import csv
import itertools

import numpy as np

from tracker import datasets
from tracker.dates import _today
from tracker.config import data_path, N_SAMPLES
from tracker.stats import _dt_ci_t_widened, _DT_T80, _dt_t_interval, _logit, fit_line
from tracker.data.eci import _eci_rows_by_version
from tracker.data.rsi import (
    _fan_start_on_trend, _RSI_AUTO_TARGET, _RSI_CODE_TARGET, _RSI_DIR_POS_CI, _RSI_DIR_TARGET,
    _RSI_EXPERIMENT_POS_FACTOR, _RSI_EXPERIMENT_TARGET, _RSI_HORIZON_TARGET_HRS,
    _RSI_SUBSTITUTION_BAR, load_rsi_automation, load_rsi_code, load_rsi_experiments,
    load_rsi_completion, load_rsi_horizon, load_rsi_survey, load_rsibench, _RSIBENCH_PUBLISHED, _RSIBENCH_TARGET, load_tasteval,
)
from tracker.models.eci import _METR_BREAK, _tk_trained_frontier


_RSI_RESET_KEYS = [
    "rsi_timing", "rsi_notyet", "rsi_notyet_ramp", "rsi_unseen_pct",
    "rsi_atc_penalty",
    "rsi_custom_dt_lo", "rsi_custom_dt_hi", "rsi_custom_dt_dist",
    "rsi_custom_pos_lo", "rsi_custom_pos_hi", "rsi_al5_lag_mo",
]

_RSI_DEFAULTS = {
    "rsi_timing": "Training run finished",
    "rsi_notyet": False,
    "rsi_notyet_ramp": 30.0,
    # Likelihood a crossing already made would still show no sign: the
    # reality check keeps that share of each pre-today draw (0 is the hard
    # cut).
    "rsi_unseen_pct": 50.0,
    "rsi_atc_penalty": 0,
    "rsi_custom_dt_dist": "Lognormal",
}


def _rsi_fit(frontier):
    """OLS through the frontier in logit space.

    CoBench is a bounded success rate, so the trend is fitted on the log-odds
    the way RLI is — a score-space line runs through 100%.
    Returns (base_date, intercept, slope_per_day).
    """
    base = frontier[0]['date']
    days = np.array([(m['date'] - base).days for m in frontier], dtype=float)
    logit = _logit(np.array([m['cobench'] / 100 for m in frontier]))
    if len(frontier) < 2:
        return base, logit[0], 0.0
    params = fit_line(days, logit)
    return base, params[0], params[1]


# The CoBench rate's slow edge, as a multiple of the slowest frontier step.
_RSI_SLOW_STEP_MULT = 2.0


def _rsi_dt_ci(frontier, fit_dt):
    """Default 80% CI on the odds-doubling time, in days.

    Every other tab defaults to the fitted rate halved and doubled, which
    assumes enough points for the fit to mean something. A handful of frontier
    points whose segment rates disagree do not, so the consecutive-segment rates
    widen that interval wherever they fall outside it, and the slope's own 80%
    t-interval (`_dt_t_interval`) widens it further — never narrow it. The
    slow edge reaches twice the slowest segment: one early jump sets the fit,
    and the later steps ran several times slower.
    """
    lo, hi = max(5.0, fit_dt / 2), fit_dt * 2
    for a, b in zip(frontier, frontier[1:]):
        d = (b['date'] - a['date']).days
        gain = _logit(b['cobench'] / 100) - _logit(a['cobench'] / 100)
        if d <= 0 or gain <= 0:
            continue
        seg_dt = np.log(2) * d / gain
        lo, hi = min(lo, seg_dt), max(hi, _RSI_SLOW_STEP_MULT * seg_dt)
    base, icpt, slope = _rsi_fit(frontier)
    tband = _dt_t_interval(
        [(m['date'] - base).days for m in frontier],
        _logit(np.array([m['cobench'] / 100 for m in frontier])), icpt, slope)
    if tband:
        lo, hi = min(lo, tband[0]), max(hi, tband[1])
    return float(round(max(5.0, lo))), float(round(hi))


def _rsi_log_gain(multiple):
    """log(multiple - 1): the gain over no AI, the quantity the survey fits."""
    return np.log(np.maximum(np.asarray(multiple, dtype=float) - 1, 0.01))


def _rsi_survey_fit(rows):
    """OLS through the staff survey on log(multiple - 1). The gain over no AI
    is what compounds (1x is no help, so log(multiple) bends upward while the
    gain is small). Returns (base_date, intercept, slope_per_day); the chart,
    the card and Takeoff's coding elasticity all read this one fit
    (`test_survey_fits_the_gain_over_no_ai`)."""
    base = rows[0]['date']
    days = np.array([(r['date'] - base).days for r in rows], dtype=float)
    icpt, slope = fit_line(days, _rsi_log_gain([r['uplift'] for r in rows]))
    return base, icpt, slope


def _rsi_survey_dt_ci(rows, fit_dt):
    """Default 80% CI on the doubling time of the survey's gain, in days.

    `_dt_ci_t_widened` over every point the fit uses, METR's digitized
    readings included, like the fit itself.
    """
    return _dt_ci_t_widened(
        [(r['date'] - rows[0]['date']).days for r in rows],
        _rsi_log_gain([r['uplift'] for r in rows]), fit_dt)


def _rsi_dir_fit(frontier):
    """OLS through the research-direction frontier, in logit space.

    A win rate is bounded, so it is fitted on the log-odds the way CoBench and
    RLI are. Returns (base_date, intercept, slope_per_day).
    """
    base = frontier[0]['date']
    days = np.array([(r['date'] - base).days for r in frontier], dtype=float)
    ys = _logit(np.array([r['better'] for r in frontier]) / 100)
    if len(frontier) < 2:
        return base, float(ys[0]), 0.0
    icpt, slope = fit_line(days, ys)
    return base, icpt, slope


def _rsi_dir_start(frontier):
    """(centre, sigma) in log-odds of the direction fan's start: the fit at
    the latest frontier model, widened to reach both its score's
    +/-`_RSI_DIR_POS_CI` points and the score itself (`_fan_start_on_trend`)."""
    base, icpt, slope = _rsi_dir_fit(frontier)
    cur = frontier[-1]
    sigma = (_logit((cur['better'] + _RSI_DIR_POS_CI) / 100)
             - _logit((cur['better'] - _RSI_DIR_POS_CI) / 100)) / (2 * 1.282)
    return _fan_start_on_trend(icpt + slope * (cur['date'] - base).days,
                               _logit(cur['better'] / 100), max(float(sigma), 0.0))


def _rsi_dir_dt_ci(frontier, fit_dt):
    """Default 80% CI on the odds-doubling time, in days: the t-widened
    [DT/2, DT*2], widened again to span every frontier step's own rate (the
    2025 steps ran three times slower than the fit)."""
    lo, hi = _dt_ci_t_widened(
        [(r['date'] - frontier[0]['date']).days for r in frontier],
        _logit(np.array([r['better'] for r in frontier]) / 100), fit_dt)
    for a, b in zip(frontier, frontier[1:]):
        d = (b['date'] - a['date']).days
        gain = _logit(b['better'] / 100) - _logit(a['better'] / 100)
        if d > 0 and gain > 0:
            step = np.log(2) * d / gain
            lo, hi = min(lo, step), max(hi, step)
    return float(round(max(5.0, lo))), float(round(hi))


def _rsi_code_fit(rows):
    """OLS on log(multiple) over the fitted bars. (base_date, icpt, slope).

    An output multiple has no ceiling, so it compounds the way the staff
    survey does rather than saturating like a percentage. Only the bars from
    `_RSI_CODE_FIT_FROM` are fitted — the earlier ones are the baseline the
    multiple is taken against.
    """
    fr = [r for r in rows if r['fitted']]
    base = fr[0]['date']
    days = np.array([(r['date'] - base).days for r in fr], dtype=float)
    logs = np.log(np.array([r['mult'] for r in fr]))
    if len(fr) < 2:
        return base, float(logs[0]), 0.0
    icpt, slope = fit_line(days, logs)
    return base, icpt, slope


def _rsi_code_dt_ci(rows, fit_dt):
    """Default 80% CI on the doubling time, in days."""
    fr = [r for r in rows if r['fitted']]
    return _dt_ci_t_widened([(r['date'] - fr[0]['date']).days for r in fr],
                            np.log([r['mult'] for r in fr]), fit_dt)


# The evidence charts' fans hold a sample per day per draw; past this year they
# outgrow memory, so they stop here whatever the tab's *Project through* says.
_RSI_MAX_END_YEAR = 2031


def _rsi_evidence_summary(key):
    """One line for an evidence section's collapsed header: its latest reading
    against the bar its milestone card dates."""
    def when(r):
        return f"{r['date']:%b %Y}"

    def reading(value, where, bar=None, crossed=None):
        line = f"Latest **{value}** ({where})"
        if bar:
            line += f" · bar {bar}" + (", passed" if crossed else "")
        return line

    if key == "automation":
        r = load_rsi_automation()[-1]
        return reading(f"{r['al4']:.0f}%", f"tasks at AL4+, {when(r)}",
                       f"{_RSI_AUTO_TARGET:.0f}%", r['al4'] >= _RSI_AUTO_TARGET)
    if key == "cobench":
        r = datasets.rsi_frontier_all()[-1]
        return reading(f"{r['cobench']:.0f}%", f"{r['name']}, {when(r)}",
                       f"{_RSI_SUBSTITUTION_BAR:.0f}%",
                       r['cobench'] >= _RSI_SUBSTITUTION_BAR)
    if key == "survey":
        r = load_rsi_survey()[-1]
        return reading(f"{r['uplift']:g}× speedup", f"{r['name']}, {when(r)}",
                       f"{_PC_RSI_SURVEY_TARGET_X:g}×",
                       r['uplift'] >= _PC_RSI_SURVEY_TARGET_X)
    if key == "code":
        r = load_rsi_code()[-1]
        return reading(f"{r['mult']:.0f}×", f"code per contributor, {r['q']}" + (" so far" if r['partial'] else ""),
                       f"{_RSI_CODE_TARGET:g}×", r['mult'] >= _RSI_CODE_TARGET)
    if key == "experiments":
        r = load_rsi_experiments()[-1]
        return reading(f"{r['mult']:g}×", f"experiments per week vs. 2025, {when(r)}",
                       f"{_RSI_EXPERIMENT_TARGET:g}×",
                       r['mult'] >= _RSI_EXPERIMENT_TARGET)
    if key == "completion":
        r = [r for r in load_rsi_completion() if r['bin'] == '2-4h'][-1]
        return reading(f"{r['success']:.0f}%",
                       f"2-4 hour work finished unaided, Anthropic, {r['month']:%b %Y}")
    if key == "horizon":
        r = load_rsi_horizon()[-1]
        return reading(f"{r['h50_min'] / 60:.1f}h", f"50% horizon, {r['start']:%b %Y}",
                       f"{_RSI_HORIZON_TARGET_HRS:g}h",
                       r['h50_min'] >= _RSI_HORIZON_TARGET_HRS * 60)
    if key == "direction":
        r = datasets.rsi_dir_frontier_all()[-1]
        return reading(f"{r['better']:.0f}%", f"better next step, {r['name']}",
                       f"{_RSI_DIR_TARGET:.0f}%", r['better'] >= _RSI_DIR_TARGET)
    if key == "tasteval":
        r = max(load_tasteval(), key=lambda r: r['mult'])
        return reading(f"{r['mult']:g}×", f"expert compute, {r['name']}, {when(r)}")
    if key == "rsibench":
        r = max(load_rsibench(), key=lambda r: r['score'])
        return reading(f"{r['score']:g}", f"{r['name']}, gap closed, {_RSIBENCH_PUBLISHED:%b %Y}",
                       f"{_RSIBENCH_TARGET:.0f}", r['score'] >= _RSIBENCH_TARGET)
    if key == "labrace":
        f = _race_frontiers()
        (_, ea, na), (_, eo, no) = f['anthropic'][-1], f['openai'][-1]
        lab, a, b = ("Anthropic", f['anthropic'], f['openai']) if ea >= eo else (
            "OpenAI", f['openai'], f['anthropic'])
        lead = _race_leads(a, b, _RACE_FROM)[-1]
        return (f"Latest **{lab}** ahead: {na} {ea:.1f} vs {no} {eo:.1f}, "
                f"unmatched for {lead[3]:.1f} months · internal, estimated: Anthropic "
                f"~{f['anthropic_internal'][-1][1]:.0f}, OpenAI ~{f['openai_internal'][-1][1]:.0f}")
    if key == "perplexity":
        r = min(load_openai_perplexity(), key=lambda r: r['ppl'])
        lo, hi = _PPL_WINDOW
        name = r['model'].lower() if r['kind'] == 'internal' else r['model']
        a = min(load_anthropic_loss(), key=lambda a: a['loss'])
        return (reading(f"{r['ppl']:.3f}", f"OpenAI {name}, {when(r)}")
                + f" · next window {lo:.2f}–{hi:.2f}" + (", entered" if r['ppl'] <= hi else "")
                + f" · Anthropic **{a['loss']:.3f}** ({a['model'].replace('Internal', 'internal')}, {when(a)}), "
                + "on a different scale")
    return ""


# The ladder's colours: a light-to-saturated ramp, so the rungs read as one
# scale rather than as unrelated series. AL4 keeps the app's frontier blue and
# AL5 — the rung that is projected rather than measured — is the purple the
# app uses elsewhere for a quantity standing apart from its neighbours.
_RSI_AUTO_COLORS = {'al2': '#b9c6d8', 'al3': '#7e9dc4', 'al4': '#4F8DFD',
                    'al5': '#8e44ad'}


def _rsi_experiment_fit(rows):
    """OLS in log space over every displayed week, preserving source dates."""
    base = rows[0]['date']
    days = np.array([(r['date'] - base).days for r in rows], dtype=float)
    logs = np.log([r['mult'] for r in rows])
    if len(rows) < 2:
        return base, float(logs[0]), 0.0
    icpt, slope = fit_line(days, logs)
    return base, icpt, slope


def _rsi_experiment_draws(rows, n=None):
    """Shared fan/card assumptions, not a confidence interval from OpenAI.

    Overlapping four-week averages are serially dependent. Use the app's
    broad DT/2–DT*2 convention, not an independent-week regression interval.
    """
    base, icpt, slope = _rsi_experiment_fit(rows)
    if slope <= 0:
        return None
    n = n or N_SAMPLES
    dt = np.log(2) / slope
    # Both tabs and the crossing card consume identical paths, independent
    # of which other panels happened to consume the app's global RNG first.
    rng = np.random.default_rng(20260907)
    slopes = np.log(2) / np.maximum(
        rng.lognormal(np.log(dt), np.log(2) / 1.282, n), 1.0)
    fitted = icpt + slope * (rows[-1]['date'] - base).days
    starts = rng.normal(*_fan_start_on_trend(fitted, np.log(rows[-1]['mult']),
                                    np.log(_RSI_EXPERIMENT_POS_FACTOR) / 1.282), n)
    return starts, slopes


_RSI_HORIZON_TICKS = (5 / 60, 0.25, 0.5, 1, 2, 4, 8, 16, 40, 80)


_PPL_SOURCE_URL = "https://openai.com/index/perplexity-and-intelligence/"
_PPL_WINDOW = (0.68, 0.70)              # the post's next "transformative" window

# The ECI-per-loss rates are fitted on models from here: OpenAI's 2026 run, which
# the post calls a steep acceleration (footnote 5).
_PPL_TREND_FROM = datetime(2025, 12, 1)


def load_openai_perplexity():
    """OpenAI's base-model log-perplexity per model
    (`openai_perplexity.csv`; source in its header)."""
    with data_path('openai_perplexity.csv').open() as f:
        return [{'model': r['model'], 'date': datetime.strptime(r['date'], '%Y-%m-%d'),
                 'ppl': float(r['log_ppl']), 'kind': r['kind'],
                 'milestone': r['milestone'] or None, 'epoch_model': r['epoch_model'] or None}
                for r in csv.DictReader(line for line in f if not line.startswith('#'))]


def _loss_piecewise(rows, value, log=False, max_segments=3):
    """Continuous piecewise-linear fit of `value` (its log, if `log`) on time
    over the released models: least squares, breaks searched by month with two
    models or more on the first segment and three on each later one, the number of
    segments by BIC. {'knots': [(date, value)] from first model to last, 'slopes':
    [a year, in fitted units], 'gain': BIC gain over a straight line}, or None
    under four models."""
    pts = sorted((r['date'], r[value]) for r in rows if r['kind'] != 'internal')
    n = len(pts)
    if n < 4:
        return None
    start = pts[0][0]
    t = np.array([(d - start).days / 365.25 for d, _ in pts])
    y = np.array([v for _, v in pts])
    y = np.log(y) if log else y

    def design(at, breaks):
        return np.column_stack([np.ones_like(at), at] + [np.maximum(0, at - b) for b in breaks])
    grid = np.arange(1, int(t[-1] * 12) + 1) / 12
    fits = []
    for k in range(max_segments):
        best = None
        for breaks in itertools.combinations(grid, k):
            edges = [-1.0, *breaks, np.inf]
            held = [int(((t >= a) & (t < b)).sum()) for a, b in zip(edges, edges[1:])]
            if held[0] < 2 or any(h < 3 for h in held[1:]):
                continue
            X = design(t, breaks)
            coef = np.linalg.lstsq(X, y, rcond=None)[0]
            sse = float(((y - X @ coef) ** 2).sum())
            if best is None or sse < best[0]:
                best = (sse, coef, breaks)
        if best:
            fits.append((n * np.log(best[0] / n) + (2 + 2 * k) * np.log(n), best))
    bic, (_, coef, breaks) = min(fits, key=lambda f: f[0])
    at = np.array([0.0, *breaks, t[-1]])
    fitted = design(at, breaks) @ coef
    fitted = np.exp(fitted) if log else fitted
    return {'knots': [(start + timedelta(days=365.25 * float(a)), float(v))
                      for a, v in zip(at, fitted)],
            'slopes': [float(c) for c in np.cumsum(coef[1:])],
            'gain': float(fits[0][0] - bic)}


def _ppl_window_dates(rows):
    """When the fit's last segment reaches each edge of `_PPL_WINDOW` (0.70, then
    0.68): {'public': [dates] run on from the fit, 'internal': [dates] at the same
    slope from the newest internal model, or None without one}, or None
    when that segment is not falling."""
    fit = _loss_piecewise(rows, 'ppl')
    if fit is None or fit['slopes'][-1] >= 0:
        return None
    slope = fit['slopes'][-1]

    def reach(date, value):
        return [date + timedelta(days=365.25 * (lvl - value) / slope)
                for lvl in sorted(_PPL_WINDOW, reverse=True)]
    internal = [r for r in rows if r['kind'] == 'internal']
    newest = max(internal, key=lambda r: r['date']) if internal else None
    return {'public': reach(*fit['knots'][-1]),
            'internal': reach(newest['date'], newest['ppl']) if newest else None}


def _ppl_eci_rate(rows, since=_PPL_TREND_FROM):
    """ECI points per unit drop in log-perplexity over the public models from
    `since` that Epoch scores (OLS of ECI on log-perplexity), with the newest
    such model as (log-perplexity, ECI): (rate, anchor), or None under three."""
    eci = {m['version']: m['eci'] for m in _eci_rows_by_version()}
    pts = [(r['ppl'], eci[r['epoch_model']], r['date']) for r in rows
           if r['kind'] == 'public' and r['date'] >= since and r['epoch_model'] in eci]
    if len(pts) < 3:
        return None
    slope = np.polyfit([p for p, _, _ in pts], [e for _, e, _ in pts], 1)[0]
    last = max(pts, key=lambda x: x[2])
    return float(-slope), (last[0], last[1])


_ANTH_LOSS_SOURCE_URL = "https://www.anthropic.com/research/measuring-capabilities-pacing-frontier"


def load_anthropic_loss():
    """Anthropic's base-model loss on its codebase per model
    (`anthropic_pretraining_loss.csv`; source in its header)."""
    with data_path('anthropic_pretraining_loss.csv').open() as f:
        return [{'model': r['model'], 'date': datetime.strptime(r['date'], '%Y-%m-%d'),
                 'loss': float(r['loss']), 'kind': r['kind'], 'epoch_model': r['epoch_model'] or None}
                for r in csv.DictReader(line for line in f if not line.startswith('#'))]


def _loss_eci_fit(rows, key, since=None, until=None):
    """OLS of Epoch's ECI on ln(loss) over the released models Epoch scores
    with dates in [since, until): {'per_pct' (ECI points per 1% drop in
    loss), 'r', 'n', 'anchor' (the newest such model as (loss, ECI))}, or
    None under three. Log loss puts the two labs' datasets on one footing,
    a share of the loss, though each dataset has its own entropy floor."""
    eci = {m['version']: m['eci'] for m in _eci_rows_by_version()}
    pts = [(r[key], eci[r['epoch_model']], r['date']) for r in rows
           if r['kind'] != 'internal' and r['epoch_model'] in eci
           and (since is None or r['date'] >= since) and (until is None or r['date'] < until)]
    if len(pts) < 3:
        return None
    x, y = np.log([p for p, _, _ in pts]), np.array([e for _, e, _ in pts])
    slope, icpt = np.polyfit(x, y, 1)
    last = max(pts, key=lambda p: p[2])
    return {'per_pct': float(-slope * np.log(1 / 0.99)), 'r': float(np.corrcoef(x, y)[0, 1]),
            'n': len(pts), 'anchor': (last[0], last[1]), 'slope': float(slope),
            'icpt': float(icpt), 'x_mean': float(x.mean()),
            'sxx': float(((x - x.mean()) ** 2).sum()),
            'resid_sd': float(np.sqrt(((y - icpt - slope * x) ** 2).sum() / (len(x) - 2)))}


def _loss_eci_at(fit, loss):
    """The ECI `fit` puts at `loss`, run from its anchor."""
    p0, e0 = fit['anchor']
    return e0 + fit['per_pct'] * np.log(p0 / loss) / np.log(1 / 0.99)


def _loss_eci_predict(fit, loss):
    """The fitted line's ECI at `loss` and its 80% prediction half-width
    (a new model's spread about the line, the slope's error included)."""
    x0 = np.log(loss)
    se = fit['resid_sd'] * np.sqrt(1 + 1 / fit['n'] + (x0 - fit['x_mean']) ** 2 / fit['sxx'])
    return fit['icpt'] + fit['slope'] * x0, _t80(fit['n'] - 2) * se


_RACE_FROM = datetime(2024, 1, 1)


def _race_frontiers():
    """Anthropic and OpenAI on Epoch's ECI from `_RACE_FROM`: {'anthropic',
    'openai'}: each lab's released record-setters as [(date, eci, name)],
    Pro variants left out (a separate, higher-inference product with no
    Anthropic equivalent) and listed under '<lab>_pro'; 'anthropic_internal',
    Anthropic's internal models from `_metr_on_eci` as (date, eci, name, lo,
    hi) (`_race_internal_bar`); 'openai_internal', OpenAI's the same way from
    `_oeci_internal_on_eci`; and 'openai_loss', the cross-check: its internal
    model mapped from loss on OpenAI's 2026 fit, which also leaves Pro out:
    (date, eci, 80% half-width)."""
    from tracker.models.eci import (
        _eci_entity_models, _eci_is_inference_tier, _metr_on_eci, _oeci_internal_on_eci,
    )
    out = {}
    for lab, key in (("Anthropic", 'anthropic'), ("OpenAI", 'openai')):
        models = sorted(((m['date'], m['eci_score'], m['display_name'], _eci_is_inference_tier(m))
                         for m in _eci_entity_models(lab, internal=False, trained=False)
                         if m['date'] >= _RACE_FROM), key=lambda p: p[0])
        out[key] = _race_merge([p[:3] for p in models if not p[3]], [])
        out[key + '_pro'] = [p[:3] for p in models if p[3]]
    for key, on in (('anthropic', _metr_on_eci()), ('openai', _oeci_internal_on_eci())):
        out[key + '_internal'] = [(r['date'], r['eci'], r['model'], *_race_internal_bar(r))
                                  for r in on
                                  if r['kind'] == 'internal' and r['date'] >= _RACE_FROM]
    rows = load_openai_perplexity()
    r = max((r for r in rows if r['kind'] == 'internal'), key=lambda r: r['date'])
    eci, half = _loss_eci_predict(_loss_eci_fit(rows, 'ppl', _PPL_TREND_FROM), r['ppl'])
    out['openai_loss'] = (r['date'], float(eci), float(half))
    return out


_t80_inf = 1.2816   # the 80% normal quantile, for `_metr_on_eci`'s residual sd


_RACE_GAP_WINDOW = timedelta(days=120)


def _race_internal_bar(row):
    """(lo, hi) around a `_metr_on_eci` or `_oeci_internal_on_eci` row: the
    range its own index gives on Epoch's scale less each gap to Epoch of the
    models both score in the `_RACE_GAP_WINDOW` before it, on the same chart
    (METR's AECI, Anthropic's own for newer models, or OpenAI's OECI), joined with 80% of the
    mapping's residual sd. A model Epoch scores gets (eci, eci)."""
    from tracker.data.aeci import (
        load_anthropic_aeci, load_metr_aeci, load_openai_oeci, load_openai_oeci_internal,
    )
    e = row['eci']
    if not row['projected']:
        return e, e
    eci = {m['version']: m['eci'] for m in _eci_rows_by_version()}
    metr = [r for r in load_metr_aeci() if r['chart'] == 'anthropic']
    own = [r for r in load_anthropic_aeci() if r['lab'] == 'Anthropic']
    oai = [dict(r, aeci=r['oeci'], epoch_model=r.get('epoch_model'))
           for r in load_openai_oeci() + load_openai_oeci_internal()]
    src = next((rows for rows in (metr, own, oai) if any(r['model'] == row['model'] for r in rows)), [])
    aeci = next((r['aeci'] for r in src if r['model'] == row['model']), None)
    gaps = [r['aeci'] - eci[r['epoch_model']] for r in src if r['epoch_model'] in eci
            and row['date'] - _RACE_GAP_WINDOW <= r['date'] <= row['date']]
    half = _t80_inf * row['sd']
    lo, hi = e - half, e + half
    if aeci is not None and gaps:
        lo, hi = min(lo, aeci - max(gaps)), max(hi, aeci - min(gaps))
    return lo, hi


def _race_records(lead, other):
    """Each of `lead`'s record-setters and when `other` first reached its
    score: [(date, eci, name, matched date or None)]. Both are [(date, eci,
    name)] in date order. A score `other` already had is matched on the
    record's own date (no lead); None is a lead still open."""
    out = []
    for d, e, n in lead:
        hit = next((d2 for d2, e2, _ in other if e2 >= e), None)
        out.append((d, e, n, None if hit is None else max(hit, d)))
    return out


def _race_leads(lead, other, since):
    """`lead`'s spells ahead of `other` from `since`: the record-setters
    `other` had not reached, as [(date, eci, name, months to match, open)],
    an open lead counted to today."""
    today = datetime.combine(_today(), datetime.min.time())
    out = []
    for d, e, n, hit in _race_records(lead, other):
        if d >= since and hit != d:
            out.append((d, e, n, ((hit or today) - d).days / 30.44, hit is None))
    return out


def _race_merge(pub, internal):
    """`pub` and `internal` points as one record-setting series, date order."""
    best, out = float('-inf'), []
    for d, e, n, *_ in sorted(pub + internal, key=lambda p: (p[0], -p[1])):
        if e > best:
            best = e
            out.append((d, e, n))
    return out


def _rsibench_eci_fit(rows):
    """OLS of RSI Bench's logit score on Epoch ECI across the models:
    {'slope', 'lo', 'hi' (logit per ECI point, 80% t-interval), 'x0', 'y0' (the
    means it pivots on), 'r', 'n'}."""
    x = np.array([r['eci'] for r in rows])
    y = np.array([_logit(r['score'] / 100) for r in rows])
    slope, icpt = np.polyfit(x, y, 1)
    dof = len(x) - 2
    se = np.sqrt(((y - (icpt + slope * x)) ** 2).sum() / dof / ((x - x.mean()) ** 2).sum())
    return {'slope': float(slope), 'lo': float(slope - _t80(dof) * se),
            'hi': float(slope + _t80(dof) * se), 'x0': float(x.mean()), 'y0': float(y.mean()),
            'r': float(np.corrcoef(x, y)[0, 1]), 'n': len(x)}


def _rsibench_eci_at(fit, pct, slope=None):
    """The ECI where the fit (at `slope`, default its own) reaches `pct`;
    None for a slope that is not rising."""
    b = fit['slope'] if slope is None else slope
    return fit['x0'] + (_logit(pct / 100) - fit['y0']) / b if b > 0 else None


def _rsibench_eta(rows, ppy, start, pct=_RSIBENCH_TARGET):
    """When the cross-model ECI fit reaches `pct`, climbing `ppy` ECI points a
    year from `start` (date, ECI): (early, mid, late) dates across the slope's
    80% interval, late None when that edge is flat; a level already passed
    gives `start`'s date."""
    fit = _rsibench_eci_fit(rows)
    t0, e0 = start

    def at(b):
        e = _rsibench_eci_at(fit, pct, b)
        return None if e is None else t0 + timedelta(days=365.25 * max(e - e0, 0) / ppy)
    return at(fit['hi']), at(fit['slope']), at(fit['lo'])


_METR_ACCEL_SOURCE_URL = (
    "https://metr.org/blog/2026-11-05-anthropic-ai-rd-acceleration-assessment")

_METR_WINDOW_FROM = datetime(2024, 2, 1)  # METR's charts open at Claude 3 Opus


def _t80(dof):
    """Two-sided 80% t multiplier (Cornish-Fisher past `_DT_T80`'s table)."""
    return _DT_T80.get(dof) or 1.2816 * (1 + (1.2816 ** 2 + 1) / (4 * dof))


def _metr_hinge(dates, ys, brk=_METR_BREAK):
    """METR's trend fit: least squares with the slope changing at `brk`.

    {'pre', 'post' (points a year), 'post_lo', 'post_hi', 'ratio', 'ratio_lo',
    'ratio_hi' (80% t-intervals; the ratio's by the delta method on its log),
    'icpt' (the fit at `brk`), 'n'}, or None under five points or a flat
    pre-break slope. Deterministic, so no seed is needed."""
    t = np.array([(d - brk).days / 365.25 for d in dates])
    y = np.asarray(ys, dtype=float)
    if len(t) < 5:
        return None
    X = np.c_[np.ones_like(t), t, np.maximum(t, 0)]
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    dof = len(t) - 3
    V = (((y - X @ b) ** 2).sum() / dof) * np.linalg.inv(X.T @ X)
    pre, post = b[1], b[1] + b[2]
    if pre <= 0 or post <= 0:
        return None
    var_post = V[1, 1] + V[2, 2] + 2 * V[1, 2]
    cov = V[1, 1] + V[1, 2]
    se_log = np.sqrt(max(var_post / post ** 2 + V[1, 1] / pre ** 2
                         - 2 * cov / (post * pre), 0.0))
    k = _t80(dof)
    return {'pre': pre, 'post': post, 'icpt': b[0], 'n': len(t),
            'post_lo': post - k * np.sqrt(var_post), 'post_hi': post + k * np.sqrt(var_post),
            'ratio': post / pre, 'ratio_lo': post / pre * np.exp(-k * se_log),
            'ratio_hi': post / pre * np.exp(k * se_log)}


# Bandwidth (years) of the kernel that smooths the frontier's ECI climb into a
# pace curve: ~6 months. Narrower lets single releases bend the line.
_METR_PACE_BW_YEARS = 0.5


def _metr_local_slope(dates, values, at, bw=_METR_PACE_BW_YEARS):
    """(points a year, its standard error) at each date in `at`: Gaussian-
    kernel local-linear regression of `values` on time, a smooth slope with
    no break imposed. Deterministic (no RNG)."""
    t = np.array([(d - _METR_BREAK).days / 365.25 for d in dates])
    y = np.asarray(values, dtype=float)
    out = []
    for d in at:
        t0 = (d - _METR_BREAK).days / 365.25
        w = np.exp(-0.5 * ((t - t0) / bw) ** 2)
        X = np.c_[np.ones_like(t), t - t0]
        A = np.linalg.inv(X.T @ (w[:, None] * X))
        beta = A @ X.T @ (w * y)
        r = y - X @ beta
        s2 = (w * r ** 2).sum() / max(w.sum() - 2, 1.0)
        cov = s2 * A @ (X.T @ ((w ** 2)[:, None] * X)) @ A
        out.append((float(beta[1]), float(np.sqrt(max(cov[1, 1], 0.0)))))
    return out


def _metr_pace_series():
    """The trained US frontier (`_tk_trained_frontier`) as (dates, values):
    the series research pace is read from."""
    fr = _tk_trained_frontier()
    return [m['date'] for m in fr], [m['eci_score'] for m in fr]


def _rsi_dir_label_positions(rows, gap_days=90, rise_pts=6.0):
    """Where each point's name goes, or '' for no label.

    Nine models inside twenty-five months collide at a fixed 'top center', so
    only the frontier is labelled — the rest are hollow markers with the name
    on hover — and a frontier point landing within
    `gap_days` of the last labelled one drops below the line instead — or, if
    it sits `rise_pts` above that one, stays up and moves right, since the two
    already clear each other vertically.
    """
    pos, last_top = [], None
    for r in rows:
        if not r['is_frontier']:
            pos.append('')
        elif (last_top is not None
              and (r['date'] - last_top[0]).days < gap_days):
            if r['better'] - last_top[1] > rise_pts:
                pos.append('top right')
                last_top = (r['date'], r['better'])
            else:
                pos.append('bottom center')
                last_top = None      # below the line; the next may go up again
        else:
            pos.append('top center')
            last_top = (r['date'], r['better'])
    return pos


# The staff-survey companion: when do Anthropic researchers self-report this
# much speedup. Once a round reaches the target, the milestone reads as reached
# from the data and no projection is drawn for it.
_PC_RSI_SURVEY_TARGET_X = 10.0
