"""Fits, distribution samplers and the seeded random stream.

Every rerun draws inside `_seeded_rng`, which holds a process-wide lock: sessions run
in threads sharing numpy's one global generator (`test_concurrent_seeded_blocks_keep_their_streams`)."""

from contextlib import contextmanager
import threading

import numpy as np
import streamlit as st

import takeoff_model as takeoff


def fit_line(x, y):
    A = np.column_stack([np.ones_like(x), x])
    params, *_ = np.linalg.lstsq(A, y, rcond=None)
    return params


def _fit_slope_p50_intercept_display(d, p50_y, disp_y):
    """Fit slope on p50, then compute best intercept for display data with that slope."""
    params_p50 = fit_line(d, p50_y)
    slope = params_p50[1]
    intercept = np.mean(disp_y - slope * d)
    return np.array([intercept, slope])


def _lognormal_from_ci(lo, hi, n):
    """Sample from lognormal fitted to 80% CI bounds [lo, hi]."""
    mu_ln = (np.log(lo) + np.log(hi)) / 2
    sigma_ln = (np.log(hi) - np.log(lo)) / (2 * 1.282)
    return np.random.lognormal(mu_ln, sigma_ln, n)


def _lognormal_around(median, lo, hi, n):
    """Lognormal with `median` and the spread of the 80% CI [lo, hi]: a fan's
    doubling time centred on its fit, so the fan's median follows the trend
    even when the CI was widened more on one side."""
    return np.random.lognormal(np.log(median), (np.log(hi) - np.log(lo)) / (2 * 1.282), n)


def _normal_from_ci(lo, hi, n):
    """Sample from normal fitted to 80% CI bounds [lo, hi], clipped at lo/10."""
    mu = (lo + hi) / 2
    sigma = (hi - lo) / (2 * 1.282)
    return np.maximum(np.random.normal(mu, sigma, n), lo / 10)


def _log_lognormal_from_ci(lo, hi, n):
    """Sample from log-lognormal fitted to 80% CI bounds [lo, hi].

    log(X) ~ Lognormal  (i.e. log(log(X)) ~ Normal).
    Gives a much fatter right tail than lognormal: the distribution is
    right-skewed even in log-space.  Requires lo > 1 and hi > 1.
    """
    log_lo, log_hi = np.log(lo), np.log(hi)
    mu_y = (np.log(log_lo) + np.log(log_hi)) / 2
    sigma_y = (np.log(log_hi) - np.log(log_lo)) / (2 * 1.282)
    log_x = np.random.lognormal(mu_y, max(sigma_y, 0), n)
    return np.exp(log_x)


def _split_from_ci(lo, hi, center, n, dist="Lognormal"):
    """Sample with median `center` (clipped into [lo, hi]) and 80% CI [lo, hi]:
    a two-piece normal in the `dist` space (Normal, Lognormal or Log-log), each
    side's spread set by its own edge, so a fit off the CI's midpoint stays the
    median rather than being pulled to it."""
    fwd, inv = {"Normal": (lambda x: x, lambda y: y),
                "Lognormal": (np.log, np.exp),
                "Log-log": (lambda x: np.log(np.log(x)), lambda y: np.exp(np.exp(y)))}[dist]
    y_lo, y_hi = fwd(lo), fwd(hi)
    y_c = min(max(fwd(center), y_lo), y_hi)
    z = np.random.normal(0.0, 1.0, n)
    y = y_c + z * np.where(z < 0, y_c - y_lo, y_hi - y_c) / 1.282
    out = inv(y)
    return np.maximum(out, lo / 10) if dist == "Normal" else out


def superexp_trajectory(days, dt_0, halflife, dt_floor):
    """Deterministic superexponential trajectory starting at 0.

    Returns the cumulative growth (in the same units as the y-axis) over `days`.
    DT decays exponentially: dt(t) = dt_0 * 2^(-t/halflife), floored at dt_floor.
    Growth = integral of 1/dt(t) dt, so:
      - Before floor hit: (H / (dt_0 * ln2)) * (2^(t/H) - 1)
      - After floor hit:  linear at rate 1/dt_floor

    dt_0 can be a 1-D array of shape (n_samples,); in that case days should be
    1-D (n_days,) and the result is (n_samples, n_days).
    """
    dt_0 = np.asarray(dt_0)
    if dt_0.ndim == 0:
        # scalar path (unchanged)
        t_cap = halflife * np.log2(dt_0 / dt_floor) if dt_0 > dt_floor else 0.0
        se_phase = np.minimum(days, t_cap)
        y_se = (halflife / (dt_0 * np.log(2))) * (2 ** (se_phase / halflife) - 1)
        linear_phase = np.maximum(days - t_cap, 0)
        y_lin = linear_phase / dt_floor
        return y_se + y_lin
    # vectorised path: dt_0 is (n_samples,), days is (n_days,)
    dt_0 = dt_0[:, None]                                 # (n, 1)
    days = np.asarray(days)[None, :]                      # (1, d)
    t_cap = np.where(dt_0 > dt_floor,
                     halflife * np.log2(dt_0 / dt_floor), 0.0)  # (n, 1)
    se_phase = np.minimum(days, t_cap)                    # (n, d)
    y_se = (halflife / (dt_0 * np.log(2))) * (2 ** (se_phase / halflife) - 1)
    linear_phase = np.maximum(days - t_cap, 0)            # (n, d)
    y_lin = linear_phase / dt_floor
    return y_se + y_lin                                   # (n, d)


def _pctiles(x, qs):
    """{q: x's q-th percentile along axis 0} for each q, from one partition of
    `x` rather than one per q (the same numbers, several times faster)."""
    return dict(zip(qs, np.percentile(x, qs, axis=0)))


def _fan_days(last):
    """Day offsets 0..`last` for a fan chart: weekly, plus `last` so the fan
    reaches the axis end. A day is under a pixel at these charts' spans, and
    daily points made the Takeoff tab ship ~4 MB of chart JSON."""
    return np.unique(np.append(np.arange(0, last + 1, 7, dtype=float), float(last)))


@st.cache_data(show_spinner=False, max_entries=32)
def _fan_pctiles(start, slope, days, qs, logit=False, shift=None):
    """`_pctiles` of the fan start + (days - shift) x slope, one row per draw,
    read as a % through the inverse logit or else through exp. Cached on the
    drawn arrays, which a rerun redraws identically from the same seed, so
    only the sampling is repeated, never the (draws x days) matrix."""
    t = days[None, :] if shift is None else days[None, :] - shift[:, None]
    x = start[:, None] + t * slope[:, None]
    return _pctiles(_inv_logit(x) * 100 if logit else np.exp(x), qs)


def _logit(p):
    """Logit transform: log(p / (1-p)). p in (0,1)."""
    p = np.clip(p, 1e-10, 1 - 1e-10)
    return np.log(p / (1 - p))


def _inv_logit(x):
    """Inverse logit (sigmoid): 1 / (1 + exp(-x))."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


# 80% two-sided Student-t multipliers by residual dof, for rate CIs fitted on
# very few points; 1.282 is the normal limit the table decays to.
_DT_T80 = {1: 3.078, 2: 1.886, 3: 1.638, 4: 1.533, 5: 1.476}

# Slow edge when a tiny-sample t-interval cannot exclude a flat slope:
# ~4-year doubling, effectively flat at every horizon the app offers.
_DT_CAP_DAYS = 1461.0


def _dt_t_interval(days, ys, intercept, slope):
    """80% t-interval on an OLS doubling time (days), or None under 3 points.

    With n points the slope has n-2 residual dof; at n=3 the multiplier is
    3.08, so the interval says what a three-point fit honestly can: not much.
    It tightens automatically as points accumulate. A slow bound past
    `_DT_CAP_DAYS` — including a slope CI reaching zero — returns the cap.
    """
    days = np.asarray(days, dtype=float)
    ys = np.asarray(ys, dtype=float)
    dof = len(days) - 2
    if dof < 1 or slope <= 0:
        return None
    resid = ys - intercept - slope * days
    sxx = float(((days - days.mean()) ** 2).sum())
    if sxx <= 0:
        return None
    se = np.sqrt(float(resid @ resid) / dof / sxx)
    t = _DT_T80.get(dof, 1.282)
    lo = np.log(2) / (slope + t * se)
    s_lo = slope - t * se
    hi = (_DT_CAP_DAYS if s_lo <= np.log(2) / _DT_CAP_DAYS
          else np.log(2) / s_lo)
    return float(lo), float(hi)


def _dt_ci_t_widened(days, ys, fit_dt):
    """[DT/2, DT*2] widened — never narrowed — to the slope's 80% t-interval.

    The convention every other tab uses, made honest about small samples: with
    few points `_dt_t_interval` is wide and dominates, and it tightens back to
    the convention as points accumulate.
    """
    days = np.asarray(days, dtype=float)
    ys = np.asarray(ys, dtype=float)
    icpt, slope = fit_line(days, ys)
    lo, hi = max(5.0, round(fit_dt / 2)), round(fit_dt * 2)
    tband = _dt_t_interval(days, ys, icpt, slope)
    if tband:
        lo, hi = min(lo, tband[0]), max(hi, tband[1])
    return float(round(max(5.0, lo))), float(round(hi))


# numpy's global generator is one per process and Streamlit runs each session in
# its own thread, so a seeded block holds this lock: two runs at once never draw
# from each other's stream. Kept on the model module, which outlives reruns.
_RNG_LOCK = takeoff.__dict__.setdefault("_vp_rng_lock", threading.RLock())


@contextmanager
def _seeded_rng(seed):
    """Seed numpy's global generator for the block (the samplers draw from
    it), then put back whatever state it had, so seeding one computation
    neither depends on nor shifts the draws around it. None leaves it alone.
    Other threads' seeded blocks wait (`test_concurrent_seeded_blocks_keep_their_streams`)."""
    if seed is None:
        yield
        return
    with _RNG_LOCK:
        state = np.random.get_state()
        np.random.seed(int(seed) % 2**32)
        try:
            yield
        finally:
            np.random.set_state(state)
