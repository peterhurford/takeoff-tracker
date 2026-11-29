"""Shared widget helpers: persisted number inputs, end-year choices, milestone-card rows."""

from datetime import datetime, timedelta

import numpy as np
import streamlit as st


_END_YEAR_CHOICES = 4  # *Project through* offers this year and the next three


def _end_year_options():
    """*Project through* choices: this year and the following ones."""
    y = datetime.now().year
    return list(range(y, y + _END_YEAR_CHOICES))


def _default_end_year(dates):
    """The year after this one or after the latest dated row, whichever is
    later, so a default projection runs at least a year; capped at the last
    choice `_end_year_options` offers."""
    y = max([datetime.now().year] + [d.year for d in dates]) + 1
    return min(y, _end_year_options()[-1])


def _proj_end(end_year, last_date):
    """A *Project through* year's Dec 31, or the day after `last_date` when the
    data already runs past it, so the projection has at least two days."""
    return max(datetime(int(end_year), 12, 31), last_date + timedelta(days=1))


_VIEW_MONTHS_AHEAD = 8


def _default_view_end(end_year, default_year, proj_end, last_date, today=None):
    """Where a projection chart's x-axis ends. On the default *Project through*
    year it is the first of the month `_VIEW_MONTHS_AHEAD` months past today,
    so the fan does not flatten the history and the view does not widen when
    the default year rolls over; any other year, or a cut within 90 days of
    the data or past the projection, shows the whole span."""
    today = today or datetime.now()
    m = today.month - 1 + _VIEW_MONTHS_AHEAD
    cut = datetime(today.year + m // 12, m % 12 + 1, 1)
    if (int(end_year) == int(default_year)
            and last_date + timedelta(days=90) < cut < proj_end):
        return cut
    return proj_end + timedelta(days=30)


def _arrival_row(traj, threshold, base, label, cis=(80,)):
    """A milestone's arrival row from `traj` (samples x days from `base`):
    percentiles over every sample, one that never crosses counting as past the
    window, so the dates do not pile up at the window's end and do not move
    with it. The median reads "Beyond range" when under half cross; a CI end
    past the window reads "beyond"."""
    idx = np.argmax(traj >= threshold, axis=1)
    first = idx.astype(float)
    # A large finite sentinel, so interpolating next to it never gives NaN.
    first[traj[np.arange(len(traj)), idx] < threshold] = 1e9

    def _d(q):
        v = float(np.percentile(first, q))
        return ((base + timedelta(days=int(v))).strftime('%b %Y')
                if v < traj.shape[1] else None)
    row = {"Milestone": label, "Median": _d(50) or "Beyond range"}
    for ci in cis:
        lo, hi = _d(50 - ci / 2), _d(50 + ci / 2)
        row[f"{ci}% CI"] = "—" if lo is None else f"{lo} – {hi or 'beyond'}"
    return row


def _card_targets(junes=(1,)):
    """Projection cards after today: each year end from this year's through
    three years on, plus June 30 of this year plus each offset in `junes`,
    labelled "End of 2026" and "End of Jun 2027"."""
    today = datetime.now()
    y = today.year
    out = [(f"End of Jun {y + k}", datetime(y + k, 6, 30)) for k in junes]
    out += [(f"End of {yr}", datetime(yr, 12, 31)) for yr in range(y, y + 4)]
    return [(label, d) for label, d in sorted(out, key=lambda t: t[1]) if d > today]


def _ss_number_input(parent, label, key, default, **kwargs):
    """number_input with session_state-driven default.

    Avoids Streamlit's conflict between value= and Session State API on reset:
    the widget has no explicit value= so there's never a clash, and session_state
    is initialised to *default* on first render (or after a reset pops the key).
    """
    if key not in st.session_state:
        st.session_state[key] = default
    return parent.number_input(label, key=key, **kwargs)


def _reset_on_as_of_change(seen_key, as_of, keys):
    """Pop `keys` (inputs whose defaults are fitted at the *Project as of*
    vantage point) when `as_of` differs from the last run's, so they re-derive
    there instead of keeping the full record's fit. The first run only records
    `as_of`, keeping values hydrated from a URL."""
    prev = st.session_state.get(seen_key)
    st.session_state[seen_key] = as_of
    if prev is not None and prev != as_of:
        for k in keys:
            st.session_state.pop(k, None)
