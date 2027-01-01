"""
Tests for visualize_projection.py helper functions and data loading.

Run: pytest test_visualize_projection.py -v
"""

import numpy as np
import re
import pytest
from datetime import datetime, timedelta
import csv
import os
from pathlib import Path
import sys

# ---------------------------------------------------------------------------
# Fake Streamlit module so visualize_projection.py can be imported in tests.
# ---------------------------------------------------------------------------

import types

# ---------------------------------------------------------------------------
# Build a comprehensive fake streamlit that no-ops everything.
# The module-level code in visualize_projection.py runs render_metr() etc.
# which call many st.* functions, so we need a catch-all.
# ---------------------------------------------------------------------------

class _Noop:
    """Object whose every attribute access / call returns another _Noop.
    Acts as a universal sink — you can call it, iterate it, index it,
    use it as a context manager, and it'll never raise."""
    def __call__(self, *a, **kw):
        return _Noop()
    def __getattr__(self, name):
        return _Noop()
    def __iter__(self):
        return iter([])
    def __bool__(self):
        return False
    def __enter__(self):
        return self
    def __exit__(self, *a):
        pass
    def __getitem__(self, key):
        return _Noop()
    def __setitem__(self, key, val):
        pass
    def __contains__(self, item):
        return False
    def __len__(self):
        return 0


class _FakeStreamlit(types.ModuleType):
    """Drop-in replacement for the `streamlit` module during testing.
    Only the functions actually used at import time need real behavior;
    everything else returns _Noop to silently absorb render calls."""

    def __init__(self):
        super().__init__("streamlit")
        self.session_state = {}
        self.query_params = {"tab": "metr"}
        self._testing = True

    # --- functions that need real behavior for data loading / setup ---
    def set_page_config(self, **kw):
        pass

    def cache_data(self, f=None, **kw):
        """Pass-through decorator so data loading functions work."""
        if f is not None:
            return f
        return lambda fn: fn

    def fragment(self, f=None, **kw):
        """Pass-through, so a fragment's body still runs."""
        return f if f is not None else (lambda fn: fn)

    def radio(self, label, options, **kw):
        """Return the option at `index` (default 0) so module-level code works."""
        idx = kw.get("index", 0)
        if options and 0 <= idx < len(options):
            return options[idx]
        return options[0] if options else ""

    def selectbox(self, label, options, **kw):
        idx = kw.get("index", 0)
        if options and 0 <= idx < len(options):
            return options[idx]
        return options[0] if options else ""

    def number_input(self, label, **kw):
        return kw.get("value", 0)

    def toggle(self, label, **kw):
        return kw.get("value", False)

    def columns(self, n, **kw):
        """Return n _Noop objects that act as column placeholders."""
        return [_Noop() for _ in (range(n) if isinstance(n, int) else range(len(n)))]

    def expander(self, *a, **kw):
        return _Noop()

    def stop(self):
        raise SystemExit("st.stop")

    def button(self, *a, **kw):
        return False

    # --- catch-all for everything else (header, caption, info, …) ---
    def __getattr__(self, name):
        return _Noop()


_fake_st = _FakeStreamlit()

# Temporarily replace streamlit so visualize_projection.py can be imported
# without a running Streamlit server.  We restore the real module afterward
# so other test files (e.g. test_integration.py) that need the real streamlit
# can coexist in the same pytest session.
_real_st = sys.modules.get("streamlit")
sys.modules["streamlit"] = _fake_st

# Tell the module to skip rendering during import
os.environ["_VP_TESTING"] = "1"

# Now import the app under test. Another test file may already have imported
# the `tracker` package under the real Streamlit: set it aside, import a copy
# bound to the fake one, then put the real modules back below.
_orig_dir = os.getcwd()
os.chdir(os.path.dirname(os.path.abspath(__file__)))

def _is_app(name):
    return name in ("tracker", "visualize_projection") or name.startswith("tracker.")

_real_app = {n: sys.modules.pop(n) for n in list(sys.modules) if _is_app(n)}
import visualize_projection  # noqa: E402,F401  (loads `tracker` under the fake Streamlit)
import takeoff_model  # noqa: E402
from tracker import app as tr_app
from tracker import backtest
from tracker import config
from tracker import datasets
from tracker import dates as tr_dates
from tracker import fig_memo
from tracker import fmt
from tracker import run_state
from tracker import ship_lag
from tracker import stats
from tracker import tab_names
from tracker import today_forward
from tracker import url_state
from tracker import widgets
from tracker.data import aeci as d_aeci
from tracker.data import datacenters as d_datacenters
from tracker.data import eci as d_eci
from tracker.data import metr as d_metr
from tracker.data import revenue as d_revenue
from tracker.data import rli as d_rli
from tracker.data import rsi as d_rsi
from tracker.models import china as m_china
from tracker.models import china_sources as m_china_sources
from tracker.models import datacenters as m_datacenters
from tracker.models import eci as m_eci
from tracker.models import eci_metr as m_eci_metr
from tracker.models import index_map as m_index
from tracker.models import lab_accel as m_lab_accel
from tracker.models import pacing as m_pacing
from tracker.models import pacing_plan as m_pacing_plan
from tracker.models import rsi_evidence as m_rsi_evidence
from tracker.models import takeoff as m_takeoff
from tracker.models import takeoff_china as m_takeoff_china
from tracker.models import takeoff_runs as m_takeoff_runs
from tracker.models import world_compute as m_world_compute
from tracker.tabs import china_takeoff as t_china_takeoff
from tracker.tabs import eci_gap as t_eci_gap
from tracker.tabs import metr as t_metr
from tracker.tabs import pacing as t_pacing
from tracker.tabs import revenue as t_revenue
from tracker.tabs import takeoff as t_takeoff

os.chdir(_orig_dir)

# The app's modules as this file imported them, for the tests that scan them all.
_APP_MODULES = {n: m for n, m in sys.modules.items() if _is_app(n) and n != "visualize_projection"}
_APP_DIR = os.path.dirname(os.path.abspath(__file__))


def _app_names():
    """(name, value) for every module-level name of the app's modules."""
    for mod in _APP_MODULES.values():
        yield from vars(mod).items()


def _patch_everywhere(monkeypatch, name, value):
    """Patch `name` in every app module that binds it: the one defining it and
    each that imports it by name."""
    hit = [m for m in _APP_MODULES.values() if name in vars(m)]
    assert hit, name
    for m in hit:
        monkeypatch.setattr(m, name, value)


@pytest.fixture
def no_export_law(monkeypatch):
    """US rules as of Nov 2026: CTS's path as stored."""
    _patch_everywhere(monkeypatch, "_export_law_on", lambda: False)


def _app_files():
    return sorted(Path(_APP_DIR, "tracker").rglob("*.py"))


def _app_source():
    """Every app module's source, joined."""
    return "\n".join(p.read_text() for p in _app_files())


def _app_tree():
    """Every app module's top-level statements, as one module."""
    import ast
    return ast.Module(body=[n for p in _app_files() for n in ast.parse(p.read_text()).body],
                      type_ignores=[])

# Restore the real streamlit module (if it was installed) so integration
# tests that import from streamlit.testing work correctly.
if _real_st is not None:
    sys.modules["streamlit"] = _real_st
else:
    del sys.modules["streamlit"]

# Drop this file's fake-Streamlit copy of the app and restore any real one, so
# integration tests (AppTest) run the app under the real Streamlit. This file
# keeps its own references to the copy above.
for _n in [n for n in sys.modules if _is_app(n)]:
    del sys.modules[_n]
sys.modules.update(_real_app)

# Clear the testing env var so integration tests render normally.
os.environ.pop("_VP_TESTING", None)


# The app no longer draws region totals or a single blended date; the tests below
# still check the region buckets and the blend's mixing through these.
def _dc_region_totals(series, country_of, grid):
    """Region label → the metric summed over its sites at each grid date.

    Every site's forward-filled value, added into the bucket its country falls
    in; a region with nothing anywhere on the grid is dropped. Values stay in
    the metric's own units, so the caller normalises. Only additive metrics
    mean anything here — every _DC_METRICS key is one, the two "time to
    train" ones because they store runs per window.
    """
    out = {}
    for name, v in series.items():
        vals = out.setdefault(m_datacenters._dc_region_of(country_of.get(name, '')),
                              [0.0] * len(grid))
        for i, d in enumerate(grid):
            x = m_datacenters._dc_val_at(v['pts'], d)
            if x:
                vals[i] += x
    order = [lab for lab, _ in m_datacenters._DC_REGIONS] + [m_datacenters._DC_REGION_OTHER]
    return {lab: out[lab] for lab in order
            if lab in out and any(x > 0 for x in out[lab])}


def _pc_rsi_blend(components, weights, origin, n=None):
    """(early, median, late) dates for the blend. See `_pc_rsi_blend_samples`."""
    out = m_pacing._pc_rsi_blend_samples(components, weights, origin, n)
    if out is None:
        return None
    return tuple(origin + timedelta(days=float(d))
                 for d in np.percentile(out, [10, 50, 90]))


# ===========================================================================
# pretty()
# ===========================================================================

class TestCacheKeys:
    def test_cached_functions_hash_their_file_mtime(self):
        """Streamlit skips arguments named with a leading underscore when it
        hashes a cache key, so an `_mtime` argument never invalidates the
        cache and an edited data file is ignored until restart."""
        import ast
        tree = _app_tree()
        bad = []
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef):
                continue
            cached = any("cache_data" in ast.unparse(d)
                         for d in fn.decorator_list)
            args = fn.args.args + fn.args.kwonlyargs
            if cached and any(a.arg.startswith("_") and "mtime" in a.arg
                              for a in args):
                bad.append(fn.name)
        assert not bad


class TestPretty:
    @pytest.mark.parametrize("name", ["some_unknown_model", ""])
    def test_unknown_name_passthrough(self, name):
        assert fmt.pretty(name) == name


# ===========================================================================
# log2min_to_label() / fmt_hrs()
# ===========================================================================

class TestLog2MinToLabel:
    @pytest.mark.parametrize("minutes,want", [
        (0.5, "30s"), (1, "1m"), (30, "30m"), (60, "1h"), (120, "2h"),
        (800, "13h20m"),   # under the 100h threshold, so hours, not days
    ])
    def test_label(self, minutes, want):
        assert fmt.log2min_to_label(np.log2(minutes)) == want


class TestFmtHrs:
    """Work-time units: 8h/d, 40h/w, 176h/mo, 2000h/y; hours below 100h."""

    @pytest.mark.parametrize("h,want", [
        (0, "0m"), (0.5, "30m"),
        (3, "3h"), (1.5, "1h30m"), (16, "16h"), (99, "99h"),
        (100, "2w2d"),                     # 100h crosses into work units
        (160, "4w"), (168, "4w1d"),        # under 4.4w stays in weeks
        (176, "1mo"),
        (2000, "1y"), (2176, "1y1mo"), (4000, "2y"),
    ])
    def test_format(self, h, want):
        assert fmt.fmt_hrs(h) == want

    @pytest.mark.parametrize("hours_only", [False, True])
    def test_minutes_that_round_to_an_hour_read_as_hours(self, hours_only):
        assert fmt.fmt_hrs(59.9 / 60, hours_only=hours_only) == "1h"
        assert fmt.fmt_hrs(59.4 / 60, hours_only=hours_only) == "59m"


# ===========================================================================
# fit_line()
# ===========================================================================

class TestFitLine:
    """fit_line returns [intercept, slope]; every caller indexes it that way."""

    @pytest.mark.parametrize("x,y,a,b", [
        ([0, 1, 2, 3, 4], [2, 5, 8, 11, 14], 2.0, 3.0),
        ([0, 1, 2, 3], [5, 5, 5, 5], 5.0, 0.0),
        ([0, 1, 2, 3], [10, 8, 6, 4], 10.0, -2.0),
        ([0, 10], [0, 30], 0.0, 3.0),
    ])
    def test_exact_line(self, x, y, a, b):
        params = stats.fit_line(np.array(x, dtype=float), np.array(y, dtype=float))
        np.testing.assert_allclose(params, [a, b], atol=1e-10)


# ===========================================================================
# _fit_slope_p50_intercept_display()
# ===========================================================================

class TestFitSlopeP50InterceptDisplay:
    def test_basic(self):
        d = np.array([0, 1, 2, 3], dtype=float)
        p50 = 1.0 + 2.0 * d
        disp = 3.0 + 2.0 * d  # same slope, different intercept
        params = stats._fit_slope_p50_intercept_display(d, p50, disp)
        np.testing.assert_allclose(params[1], 2.0, atol=1e-10)  # slope from p50
        np.testing.assert_allclose(params[0], 3.0, atol=1e-10)  # intercept from disp


# ===========================================================================
# Sampling functions
# ===========================================================================

class TestLognormalFromCi:
    def test_median_approximately_geometric_mean(self):
        np.random.seed(42)
        lo, hi = 50, 200
        samples = stats._lognormal_from_ci(lo, hi, 100_000)
        expected_median = np.sqrt(lo * hi)
        actual_median = np.median(samples)
        assert abs(actual_median - expected_median) / expected_median < 0.02

    def test_80_ci_coverage(self):
        """~80% of samples should fall within [lo, hi] since they define 80% CI."""
        np.random.seed(42)
        lo, hi = 50, 200
        samples = stats._lognormal_from_ci(lo, hi, 100_000)
        within = np.mean((samples >= lo) & (samples <= hi))
        assert abs(within - 0.80) < 0.02

    def test_equal_bounds(self):
        """Equal lo=hi means sigma=0, should return constant."""
        np.random.seed(42)
        samples = stats._lognormal_from_ci(100, 100, 100)
        np.testing.assert_allclose(samples, 100.0, rtol=1e-10)


class TestNormalFromCi:
    def test_mean_approximately_midpoint(self):
        np.random.seed(42)
        lo, hi = 50, 200
        samples = stats._normal_from_ci(lo, hi, 100_000)
        expected_mean = (lo + hi) / 2
        actual_mean = np.mean(samples)
        assert abs(actual_mean - expected_mean) / expected_mean < 0.02

    def test_80_ci_coverage(self):
        np.random.seed(42)
        lo, hi = 50, 200
        samples = stats._normal_from_ci(lo, hi, 100_000)
        within = np.mean((samples >= lo) & (samples <= hi))
        # Normal clipping at lo/10 shifts things slightly, allow wider tolerance
        assert abs(within - 0.80) < 0.05

    def test_clipped_at_lo_over_10(self):
        np.random.seed(42)
        lo, hi = 10, 20
        samples = stats._normal_from_ci(lo, hi, 100_000)
        assert np.all(samples >= lo / 10)

    def test_equal_bounds(self):
        """Equal lo=hi means sigma=0, should return constant."""
        np.random.seed(42)
        samples = stats._normal_from_ci(100, 100, 100)
        np.testing.assert_allclose(samples, 100.0, rtol=1e-10)


class TestLogLognormalFromCi:
    def test_heavier_right_tail_than_lognormal(self):
        """Log-lognormal should have fatter right tail."""
        np.random.seed(42)
        lo, hi = 10, 200
        ln_samples = stats._lognormal_from_ci(lo, hi, 50_000)
        lln_samples = stats._log_lognormal_from_ci(lo, hi, 50_000)
        # 99th percentile should be higher for log-lognormal
        assert np.percentile(lln_samples, 99) > np.percentile(ln_samples, 99)


# ===========================================================================
# _logit() and _inv_logit()
# ===========================================================================

class TestLogitInvLogit:
    @pytest.mark.parametrize("p,want", [
        (0.5, 0.0), (0.9, np.log(9)), (0.1, -np.log(9)),
    ])
    def test_logit(self, p, want):
        np.testing.assert_allclose(stats._logit(p), want, atol=1e-10)

    @pytest.mark.parametrize("x,want", [(0, 0.5), (100, 1.0), (-100, 0.0)])
    def test_inv_logit(self, x, want):
        np.testing.assert_allclose(stats._inv_logit(x), want, atol=1e-10)

    def test_roundtrip(self):
        """logit and inv_logit should be inverses."""
        for p in [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]:
            np.testing.assert_allclose(stats._inv_logit(stats._logit(p)), p, atol=1e-10)

    def test_arrays_elementwise(self):
        np.testing.assert_allclose(stats._logit(np.array([0.1, 0.5, 0.9])),
                                   [-np.log(9), 0.0, np.log(9)], atol=1e-10)
        np.testing.assert_allclose(stats._inv_logit(np.array([-2, 0, 2]))[1], 0.5)

    def test_logit_clips_at_boundaries(self):
        """Scores of 0% or 100% clip to 1e-10 from the edge instead of ±inf,
        so a logit-space fit stays finite."""
        lo, hi = stats._logit(1e-10), stats._logit(1 - 1e-10)
        assert np.isfinite(lo) and lo < 0 and np.isfinite(hi) and hi > 0
        for p in (0, 0.0, 1e-15):
            assert stats._logit(p) == lo
        for p in (1, 1.0, 1 - 1e-15):
            assert stats._logit(p) == hi

    def test_inv_logit_clips_before_exp(self):
        """The input clips at ±500 before exp, so extreme logits don't overflow."""
        with np.errstate(over='raise'):
            assert stats._inv_logit(1000) == 1.0
            assert 0.0 <= stats._inv_logit(-1000) < 1e-200


# ===========================================================================
# Data loading
# ===========================================================================

class TestLoadFrontier:
    def test_frontier_models_carry_p80(self):
        """The loader admits on p50 only; the p80 milestone and chart need p80
        on every frontier model too."""
        missing = [m['name'] for m in d_metr.load_frontier() if m['p80_min'] is None]
        assert missing == []

    def test_rerun_models_take_the_pooled_suite_values(self):
        """A model in both files appears once, under its yaml key, with the
        pooled value; the GPT-4o anchor still resolves."""
        by = {m['name']: m for m in datasets.metr_all()}
        assert len(by) == len(datasets.metr_all())
        for key in d_metr._METR_COMBINED_KEYS.values():
            assert by[key]['suite'] == 'combined', key
        assert by['gpt_4o_inspect']['p50_min'] == pytest.approx(7.11244)
        assert datasets.frontier_all()[datasets.gpt4o_idx()]['name'] == 'gpt_4o_inspect'
        assert sum(m['suite'] == 'combined' for m in datasets.metr_all()) == 15

    def test_frontier_only_rises_across_the_splice(self):
        """Two suites share one frontier, so its p50 never steps down, and the
        newest frontier model is a pooled-suite one."""
        p50 = [m['p50_min'] for m in datasets.frontier_all()]
        assert p50 == sorted(p50)
        assert datasets.frontier_all()[-1]['suite'] == 'combined'

    def test_2026_models_on_th11_alone_stay_out_of_the_frontier(self):
        """TH1.1 tops out at 30 h: a 2026 model METR did not rerun is charted
        but never fitted, whatever the yaml's is_sota says."""
        only = [m for m in datasets.metr_all() if m['suite'] == 'th11_only']
        assert {fmt.pretty(m['name']) for m in only} >= {'Claude Mythos'}
        assert all(m['date'].year >= 2026 and not m['is_sota'] for m in only)
        assert all(m['suite'] != 'th11' or m['date'].year < 2026 for m in datasets.metr_all())

    def test_pooled_p80_is_p50_scaled_by_the_models_own_slope(self):
        """METR publishes no pooled 80% series; the ratio comes from the
        figure 15 logistic slope, so it is below 1 and differs by model."""
        ratios = {m['name']: m['p80_min'] / m['p50_min']
                  for m in datasets.metr_all() if m['suite'] == 'combined'}
        assert all(0.05 < r < 0.5 for r in ratios.values()), ratios
        assert ratios['gpt_4o_inspect'] == pytest.approx(np.exp(np.log(4) / -0.8254), rel=1e-3)
        assert len({round(r, 3) for r in ratios.values()}) > 10

    def test_position_prior_uses_the_80_percent_bounds_when_published(self):
        """`p50_lo`/`p50_hi` are 95% bounds on pooled rows; the prior reads them
        as 80%, so it takes the 80% pair there and the yaml's pair elsewhere."""
        astra = datasets.frontier_all()[-1]
        lo, hi = d_metr._metr_pos_ci(astra, 'p50_min')
        assert (lo, hi) == (astra['p50_lo80'], astra['p50_hi80'])
        assert astra['p50_lo'] < lo < hi < astra['p50_hi']
        old = datasets.frontier_all()[0]
        assert d_metr._metr_pos_ci(old, 'p50_min') == (old['p50_lo'], old['p50_hi'])
        assert d_metr._metr_pos_ci({'p50_min': 5.0}, 'p50_min') == (5.0, 5.0)

    def test_frontier_names_do_not_overlap(self):
        """`_clear_label_positions` on the default view (GPT-4o on, log scale):
        no two name boxes intersect, and none sits on the rising trend line's
        sides (top right, bottom left) while a clear side exists."""
        fr = datasets.frontier_all()[datasets.gpt4o_idx():]
        x0 = fr[0]['date'] - timedelta(days=30)
        span = (datetime(2028, 1, 31) - x0).days
        y0, y1 = np.log2(fr[0]['p50_min']) - 1, np.log2(176 * 60) + 9
        pts = [((m['date'] - x0).days / span * m_eci._METR_PLOT_PX[0],
                (np.log2(m['p50_min']) - y0) / (y1 - y0) * m_eci._METR_PLOT_PX[1]) for m in fr]
        names = [fmt.pretty(m['name']) for m in fr]
        sides = m_eci._clear_label_positions(pts, names)
        assert set(sides) <= {'top left', 'bottom right'}

        def box(i):
            (x, y), w = pts[i], len(names[i]) * 5.4
            xa = x + 6 if sides[i].endswith('right') else x - 6 - w
            ya = y + 6 if sides[i].startswith('top') else y - 18
            return xa, ya, xa + w, ya + 12
        boxes = [box(i) for i in range(len(pts))]
        for i, a in enumerate(boxes):
            for j in range(i):
                b = boxes[j]
                assert not (a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]), \
                    (names[i], names[j])

    def test_default_view_does_not_widen_at_new_year(self):
        """`_default_view_end` counts months from today, not from the default
        *Project through* year, which moves on Jan 1."""
        last = datetime(2026, 9, 11)
        nov = widgets._default_view_end(2027, 2027, datetime(2027, 12, 31), last,
                                   today=datetime(2026, 11, 23))
        jan = widgets._default_view_end(2028, 2028, datetime(2028, 12, 31), last,
                                   today=datetime(2027, 1, 2))
        assert (nov, jan) == (datetime(2027, 7, 1), datetime(2027, 9, 1))
        # A year the user picked, or a cut past the projection, shows the span.
        assert widgets._default_view_end(2029, 2027, datetime(2029, 12, 31), last,
                                    today=datetime(2026, 11, 23)) == datetime(2030, 1, 30)
        assert widgets._default_view_end(2027, 2027, datetime(2027, 3, 1), last,
                                    today=datetime(2026, 11, 23)) == datetime(2027, 3, 31)

    def test_gpt4o_on_is_the_default(self):
        assert t_metr._METR_DEFAULTS['post_gpt4o'] is True

    def test_splice_caption_anchors_both_notes(self):
        for phrase in ('pooled suite', 'older suite alone', '80% interval'):
            assert phrase in t_metr._METR_SPLICE_CAPTION


def _assert_running_max_flags(data, score):
    """Every model is flagged exactly when it is its date's best and beats
    every earlier date's best."""
    for m in data:
        same_day = [o for o in data if o['date'] == m['date']]
        earlier = [o[score] for o in data if o['date'] < m['date']]
        want = (m is max(same_day, key=lambda o: o[score])
                and (not earlier or m[score] > max(earlier)))
        assert m['is_frontier'] == want, f"{m['name']}: flag {m['is_frontier']}"


class TestLoadEciFrontier:
    def test_frontier_is_running_max(self):
        data = d_eci.load_eci_frontier()
        assert any(m['is_frontier'] for m in data)
        _assert_running_max_flags(data, 'eci_score')

    def test_one_frontier_model_per_date(self):
        """Same-day releases are one release: only that date's best can take
        the frontier, so GPT-5.4 Pro is on it and GPT-5.4 is not."""
        for kw in ({}, {'full_window': True}, {'country': 'United States of America'}):
            data = d_eci.load_eci_frontier(**kw)
            frontier = [m for m in data if m['is_frontier']]
            dates = [m['date'] for m in frontier]
            assert len(dates) == len(set(dates)), f"two frontier models share a date: {kw}"
            for m in frontier:
                same_day = [o for o in data if o['date'] == m['date']]
                assert m['eci_score'] == max(o['eci_score'] for o in same_day), \
                    f"{m['name']} is not the best model of its date"

    def test_frontier_does_not_depend_on_row_order(self):
        """The old rule admitted both members of a same-date pair, and which
        one came first was CSV order."""
        d0, d1 = datetime(2025, 1, 1), datetime(2025, 6, 1)
        pair = [{'date': d1, 'eci_score': 150.0, 'name': 'lo'},
                {'date': d1, 'eci_score': 155.0, 'name': 'hi'}]
        for order in (pair, pair[::-1]):
            rows = [{'date': d0, 'eci_score': 140.0, 'name': 'old'}] + [dict(m) for m in order]
            flagged = d_eci._mark_eci_frontier(rows, 'eci_score')
            assert [m['name'] for m in flagged if m['is_frontier']] == ['old', 'hi']

    def test_full_window_extends_before_the_cutoff(self):
        """full_window=True skips the Feb-2024 cutoff and only that: the
        cutoff view must be exactly the full view's post-cutoff tail."""
        full = d_eci.load_eci_frontier(full_window=True)
        cut = d_eci.load_eci_frontier()
        cutoff = datetime(2024, 2, 29)
        assert min(m['date'] for m in full) < cutoff
        assert ({m['name'] for m in full if m['date'] >= cutoff}
                == {m['name'] for m in cut})



class TestLoadRliData:
    def test_frontier_is_running_max(self):
        data = d_rli.load_rli_data()
        assert any(m['is_frontier'] for m in data)
        _assert_running_max_flags(data, 'rli_score')

    def test_scores_in_reasonable_range(self):
        """RLI scores are percentages, should be 0-100."""
        data = d_rli.load_rli_data()
        for m in data:
            assert 0 <= m['rli_score'] <= 100, f"{m['name']}: score {m['rli_score']} out of range"


# ===========================================================================
# Backtest helpers
# ===========================================================================

class TestBacktestStats:
    def test_band_membership(self):
        """Models placed at the fan's centre, 1.45σ out (between the 80% and
        90% edges) and 6σ out land in the 50%, 90% and no band."""
        np.random.seed(42)
        start = datetime(2025, 1, 1)
        t = np.arange(60)
        trajs = 10 + 0.1 * t[np.newaxis, :] + np.random.normal(0, 0.5, (20000, 60))
        models = [
            {'date': start + timedelta(days=14), 'val': 11.4, 'name': 'centre'},
            {'date': start + timedelta(days=31), 'val': 13.1 + 1.45 * 0.5, 'name': 'tail'},
            {'date': start + timedelta(days=40), 'val': 14.0 + 3.0, 'name': 'out'},
        ]
        results = backtest._backtest_stats(
            models, trajs, start, datetime(2025, 3, 1),
            get_value=lambda m: m['val'], get_name=lambda m: m['name'])
        by = {r['name']: r for r in results}
        assert by['centre']['within_50'] and abs(by['centre']['percentile'] - 50) < 3
        assert (not by['tail']['within_80']) and by['tail']['within_90']
        assert not by['out']['within_90'] and by['out']['percentile'] == 100.0

    def test_excludes_models_outside_range(self):
        start = datetime(2025, 1, 1)
        end = datetime(2025, 3, 1)
        trajs = np.random.normal(10, 1, (100, 60))
        models = [
            {'date': datetime(2024, 12, 1), 'val': 10, 'name': 'Before'},  # before start
            {'date': datetime(2025, 1, 1), 'val': 10, 'name': 'AtStart'},  # at start (excluded: <=)
            {'date': datetime(2025, 6, 1), 'val': 10, 'name': 'After'},   # after end
        ]
        results = backtest._backtest_stats(
            models, trajs, start, end,
            get_value=lambda m: m['val'],
            get_name=lambda m: m['name'],
        )
        assert len(results) == 0


class TestBtColorFor:
    """The innermost band a result sits in sets its colour."""

    @pytest.mark.parametrize("flags,color", [
        ((True, True, True), '#27ae60'),
        ((False, True, True), '#f1c40f'),
        ((False, False, True), '#e67e22'),
        ((False, False, False), '#e74c3c'),
    ])
    def test_color(self, flags, color):
        r = dict(zip(('within_50', 'within_80', 'within_90'), flags))
        assert backtest._bt_color_for(r) == color


# ===========================================================================
# superexp_trajectory()
# ===========================================================================

class TestSuperexpTrajectory:
    def test_zero_days_gives_zero_growth(self):
        """At t=0, there should be no growth."""
        days = np.array([0.0])
        result = stats.superexp_trajectory(days, dt_0=100, halflife=365, dt_floor=10)
        np.testing.assert_allclose(result, [0.0], atol=1e-10)

    def test_monotonically_increasing(self):
        """Growth should always increase over time."""
        days = np.arange(0, 500, dtype=float)
        result = stats.superexp_trajectory(days, dt_0=100, halflife=365, dt_floor=10)
        diffs = np.diff(result)
        assert np.all(diffs >= 0), "Growth should be monotonically non-decreasing"

    def test_growth_rate_accelerates(self):
        """Before hitting the floor, growth should accelerate (superexponential)."""
        days = np.arange(0, 100, dtype=float)
        result = stats.superexp_trajectory(days, dt_0=100, halflife=365, dt_floor=5)
        diffs = np.diff(result)
        # Second derivative should be positive (acceleration)
        second_diffs = np.diff(diffs)
        assert np.all(second_diffs > -1e-10), "Growth rate should accelerate before floor"

    def test_linear_after_floor(self):
        """After DT hits floor, growth should become linear at rate 1/dt_floor."""
        dt_0, halflife, dt_floor = 100, 365, 10
        # t_cap = halflife * log2(dt_0/dt_floor) = 365 * log2(10) ≈ 1212 days
        t_cap = halflife * np.log2(dt_0 / dt_floor)
        days_after = np.array([t_cap + 100, t_cap + 200, t_cap + 300])
        result = stats.superexp_trajectory(days_after, dt_0, halflife, dt_floor)
        # After floor, growth per day should be 1/dt_floor
        diffs = np.diff(result) / np.diff(days_after)
        np.testing.assert_allclose(diffs, 1.0 / dt_floor, rtol=1e-6)

    def test_floor_already_hit(self):
        """If dt_0 <= dt_floor, should be linear from the start."""
        days = np.arange(0, 100, dtype=float)
        result = stats.superexp_trajectory(days, dt_0=10, halflife=365, dt_floor=10)
        # Should be purely linear: growth = days / dt_floor
        expected = days / 10
        np.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_dt_below_floor(self):
        """If dt_0 < dt_floor, should still be linear at floor rate."""
        days = np.arange(0, 100, dtype=float)
        result = stats.superexp_trajectory(days, dt_0=5, halflife=365, dt_floor=10)
        expected = days / 10
        np.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_short_halflife_faster_growth(self):
        """Shorter half-life should produce faster growth."""
        days = np.arange(0, 200, dtype=float)
        slow = stats.superexp_trajectory(days, dt_0=100, halflife=1000, dt_floor=5)
        fast = stats.superexp_trajectory(days, dt_0=100, halflife=100, dt_floor=5)
        # At the end of the period, faster halflife should have more growth
        assert fast[-1] > slow[-1]

    def test_lower_dt_0_faster_growth(self):
        """Lower initial DT should produce faster growth."""
        days = np.arange(0, 200, dtype=float)
        slow = stats.superexp_trajectory(days, dt_0=200, halflife=365, dt_floor=5)
        fast = stats.superexp_trajectory(days, dt_0=50, halflife=365, dt_floor=5)
        assert fast[-1] > slow[-1]

    def test_continuity_at_floor_transition(self):
        """At the floor, the pre- and post-floor rates both equal 1/dt_floor,
        so a 0.01-day step either side grows by 0.01/dt_floor."""
        dt_0, halflife, dt_floor = 100, 365, 10
        t_cap = halflife * np.log2(dt_0 / dt_floor)
        days = np.array([t_cap - 0.01, t_cap, t_cap + 0.01])
        result = stats.superexp_trajectory(days, dt_0, halflife, dt_floor)
        np.testing.assert_allclose(np.diff(result), 0.01 / dt_floor, rtol=1e-4)

    def test_scalar_day_input(self):
        """A scalar day gives the same value as a one-element array."""
        scalar = stats.superexp_trajectory(100.0, dt_0=100, halflife=365, dt_floor=10)
        arr = stats.superexp_trajectory(np.array([100.0]), dt_0=100, halflife=365, dt_floor=10)
        assert np.ndim(scalar) == 0 and scalar == arr[0] > 0


# ===========================================================================
# _ss_number_input widget-conflict regression
# ===========================================================================

class _SpyParent:
    """Records the kwargs passed to number_input so we can assert on them."""
    def __init__(self):
        self.calls = []

    def number_input(self, label, **kw):
        self.calls.append((label, kw))
        return kw.get("value", 0)


class TestSsNumberInput:
    """Regression guard for the widget-conflict crash on Streamlit Cloud.

    Passing both key= and value= to number_input when the session_state key
    is already set violates Streamlit's check_session_state_rules, logs a
    warning, and segfaulted the worker. _ss_number_input must pass key= only.
    """

    def _clear(self, key):
        _fake_st.session_state.pop(key, None)

    def test_does_not_pass_value_with_key(self):
        """The core regression: number_input is called with key but not value."""
        self._clear("_ss_test_key")
        parent = _SpyParent()
        widgets._ss_number_input(parent, "L", "_ss_test_key", 42, min_value=10, step=5)
        assert len(parent.calls) == 1
        _, kw = parent.calls[0]
        assert kw.get("key") == "_ss_test_key"
        assert "value" not in kw, "value= must not be passed alongside key="

    def test_initialises_session_state_to_default(self):
        """On first render the session_state key is seeded with the default."""
        self._clear("_ss_test_key2")
        parent = _SpyParent()
        widgets._ss_number_input(parent, "L", "_ss_test_key2", 99)
        assert _fake_st.session_state["_ss_test_key2"] == 99

    def test_preserves_existing_session_state(self):
        """If the key already exists, the default does not overwrite it."""
        _fake_st.session_state["_ss_test_key3"] = 7
        parent = _SpyParent()
        widgets._ss_number_input(parent, "L", "_ss_test_key3", 99)
        assert _fake_st.session_state["_ss_test_key3"] == 7

    def test_extra_kwargs_forwarded(self):
        """min_value/max_value/step are forwarded to number_input."""
        self._clear("_ss_test_key4")
        parent = _SpyParent()
        widgets._ss_number_input(parent, "L", "_ss_test_key4", 42,
                            min_value=10, max_value=2000, step=5)
        _, kw = parent.calls[0]
        assert kw["min_value"] == 10 and kw["max_value"] == 2000 and kw["step"] == 5


# ===========================================================================
# Name mapping completeness
# ===========================================================================

class TestNameMapping:
    def test_all_frontier_models_have_pretty_names(self):
        """Every METR frontier model should have a display name in _NAMES."""
        data = d_metr.load_frontier()
        missing = [m['name'] for m in data if m['name'] not in fmt._NAMES]
        assert missing == [], f"Missing pretty names for: {missing}"


# ===========================================================================
# URL parameter persistence
# ===========================================================================

class TestCoerceUrlValue:
    def test_bool_truthy(self):
        assert url_state._coerce_url_value("1", False) is True
        assert url_state._coerce_url_value("true", False) is True
        assert url_state._coerce_url_value("True", False) is True

    def test_bool_falsy(self):
        assert url_state._coerce_url_value("0", True) is False
        assert url_state._coerce_url_value("false", True) is False
        assert url_state._coerce_url_value("", True) is False

    def test_int_default(self):
        assert url_state._coerce_url_value("2027", 2026) == 2027
        assert isinstance(url_state._coerce_url_value("2027", 2026), int)

    def test_int_default_invalid_falls_back(self):
        assert url_state._coerce_url_value("not-an-int", 2026) == 2026

    def test_float_default(self):
        assert url_state._coerce_url_value("12.5", 1.0) == 12.5
        assert isinstance(url_state._coerce_url_value("12.5", 1.0), float)

    def test_float_default_invalid_falls_back(self):
        assert url_state._coerce_url_value("xyz", 1.0) == 1.0

    def test_string_default(self):
        assert url_state._coerce_url_value("Superexponential", "Linear") == "Superexponential"

    def test_bool_takes_priority_over_int(self):
        # bool is a subclass of int in Python — make sure we treat True/False as bool
        assert url_state._coerce_url_value("1", True) is True
        assert url_state._coerce_url_value("0", True) is False


class TestCoerceUnknownUrlValue:
    def test_pure_digits_become_int(self):
        v = url_state._coerce_unknown_url_value("123")
        assert v == 123 and isinstance(v, int)

    def test_negative_digits_become_int(self):
        v = url_state._coerce_unknown_url_value("-7")
        assert v == -7 and isinstance(v, int)

    def test_decimal_becomes_float(self):
        v = url_state._coerce_unknown_url_value("1.5")
        assert v == 1.5 and isinstance(v, float)

    def test_non_numeric_stays_string(self):
        assert url_state._coerce_unknown_url_value("Claude 4 Opus") == "Claude 4 Opus"


class TestAllTracked:
    @pytest.mark.parametrize("key", [
        "metr_proj_basis", "milestones", "log_scale", "eci_proj_basis",
        "ecicn_proj_basis", "rli_proj_basis", "emp_proj_basis",
        "rev_end_year",
    ])
    def test_includes_each_tabs_keys(self, key):
        keys, _ = url_state._all_tracked()
        assert key in keys
    def test_excludes_seg_config_internal_keys(self):
        keys, _ = url_state._all_tracked()
        seg_keys = [k for k in keys if k.endswith("_seg_config")]
        assert seg_keys == []

    def test_keys_are_deduped(self):
        keys, _ = url_state._all_tracked()
        assert len(keys) == len(set(keys))

    def test_defaults_cover_known_widgets(self):
        _, defaults = url_state._all_tracked()
        # Spot-check defaults from each tab
        assert defaults["metr_proj_basis"] == "Piecewise linear"
        assert defaults["log_scale"] is True
        assert defaults["rli_proj_basis"] == "Linear (logit)"
        assert defaults["rev_end_year"] in widgets._end_year_options()


class TestEndYearFromToday:
    """*Project through* choices, defaults and card dates come from today, and
    a projection never runs backwards when the data passes the chosen year."""

    def test_options_start_this_year(self):
        assert widgets._end_year_options()[0] == datetime.now().year

    def test_default_runs_past_the_latest_row(self):
        y = datetime.now().year
        assert widgets._default_end_year([datetime(y - 2, 1, 1)]) == y + 1
        assert widgets._default_end_year([datetime(y + 1, 3, 1)]) == y + 2
        _, defaults = url_state._all_tracked()
        for k in ("metr_end_year", "rli_end_year", "rev_end_year", "eci_end_year",
                  "emp_end_year"):
            assert defaults[k] in widgets._end_year_options(), k
            assert defaults[k] > y, k

    def test_projection_end_follows_data_past_the_year(self):
        last = datetime(2027, 3, 1)
        assert widgets._proj_end(2026, last) == last + timedelta(days=1)
        assert widgets._proj_end(2028, last) == datetime(2028, 12, 31)

    def test_revenue_projects_from_a_row_past_the_end(self):
        dates = [datetime(2025, 1, 1), datetime(2025, 7, 1), datetime(2026, 1, 1),
                 datetime(2027, 3, 1)]
        out = t_revenue._rev_fit_and_project(dates, [1.0, 2.0, 4.0, 9.0], 4,
                                      datetime(2026, 12, 31), n_samples=50)
        assert len(out[0]) >= 2 and len(out[1][50]) == len(out[0])

    def test_card_dates_are_after_today(self):
        today = datetime.now()
        for junes in ((0,), (1,)):
            cards = widgets._card_targets(junes)
            assert cards and all(d > today for _, d in cards)
            assert [d for _, d in cards] == sorted(d for _, d in cards)
        assert ("End of " + str(today.year + 1), datetime(today.year + 1, 12, 31)) \
            in widgets._card_targets()


class _MockStreamlit:
    """Context manager that swaps _fake_st.session_state and _fake_st.query_params
    with fresh dicts and restores them on exit."""
    def __init__(self, session_state=None, query_params=None):
        self.session_state = session_state if session_state is not None else {}
        self.query_params = query_params if query_params is not None else {}

    def __enter__(self):
        self._orig_ss = _fake_st.session_state
        self._orig_qp = _fake_st.query_params
        _fake_st.session_state = self.session_state
        _fake_st.query_params = self.query_params
        return self

    def __exit__(self, *a):
        _fake_st.session_state = self._orig_ss
        _fake_st.query_params = self._orig_qp


class TestHydrateSessionFromUrl:
    def test_hydrates_bool_from_url(self):
        with _MockStreamlit(query_params={"milestones": "0"}) as m:
            url_state._hydrate_session_from_url()
            assert m.session_state["milestones"] is False

    def test_hydrates_string_from_url(self):
        with _MockStreamlit(query_params={"metr_proj_basis": "Superexponential"}) as m:
            url_state._hydrate_session_from_url()
            assert m.session_state["metr_proj_basis"] == "Superexponential"

    def test_hydrates_int_from_url(self):
        with _MockStreamlit(query_params={"metr_end_year": "2028"}) as m:
            url_state._hydrate_session_from_url()
            assert m.session_state["metr_end_year"] == 2028

    def test_does_not_overwrite_existing_session_state(self):
        ss = {"metr_proj_basis": "Linear"}
        with _MockStreamlit(session_state=ss,
                            query_params={"metr_proj_basis": "Superexponential"}) as m:
            url_state._hydrate_session_from_url()
            assert m.session_state["metr_proj_basis"] == "Linear"

    def test_ignores_keys_not_in_url(self):
        with _MockStreamlit(query_params={}) as m:
            url_state._hydrate_session_from_url()
            assert "metr_proj_basis" not in m.session_state

    def test_hydrates_unknown_default_keys_via_inference(self):
        # custom_dt_lo has no entry in _METR_DEFAULTS — fall back to inference
        with _MockStreamlit(query_params={"custom_dt_lo": "75.5"}) as m:
            url_state._hydrate_session_from_url()
            assert m.session_state["custom_dt_lo"] == 75.5
            assert isinstance(m.session_state["custom_dt_lo"], float)


class TestSyncSessionToUrl:
    def test_non_default_values_written(self):
        ss = {"metr_proj_basis": "Superexponential", "milestones": False}
        with _MockStreamlit(session_state=ss, query_params={}) as m:
            url_state._sync_session_to_url()
            assert m.query_params["metr_proj_basis"] == "Superexponential"
            assert m.query_params["milestones"] == "0"

    def test_default_values_omitted(self):
        # metr_proj_basis default is "Piecewise linear", milestones default is True
        ss = {"metr_proj_basis": "Piecewise linear", "milestones": True}
        with _MockStreamlit(session_state=ss, query_params={"metr_proj_basis": "stale"}) as m:
            url_state._sync_session_to_url()
            assert "metr_proj_basis" not in m.query_params
            assert "milestones" not in m.query_params

    def test_bool_serialized_as_zero_or_one(self):
        ss = {"milestones": False, "labels": True, "log_scale": False}
        with _MockStreamlit(session_state=ss, query_params={}) as m:
            url_state._sync_session_to_url()
            assert m.query_params["milestones"] == "0"
            # labels default True, so omitted
            assert "labels" not in m.query_params
            assert m.query_params["log_scale"] == "0"

    def test_keys_not_in_session_state_removed_from_url(self):
        with _MockStreamlit(session_state={},
                            query_params={"metr_proj_basis": "Linear"}) as m:
            url_state._sync_session_to_url()
            assert "metr_proj_basis" not in m.query_params

    def test_seg_config_never_written(self):
        ss = {"_metr_seg_config": (2, ("Claude 4 Opus",))}
        with _MockStreamlit(session_state=ss, query_params={}) as m:
            url_state._sync_session_to_url()
            assert "_metr_seg_config" not in m.query_params

    def test_unknown_default_key_changed_from_baseline_written(self):
        # Baseline (initial widget value) was 50.0; user changed it to 80.0 → should appear in URL
        ss = {"custom_dt_lo": 80.0, "_url_baseline": {"custom_dt_lo": 50.0}}
        with _MockStreamlit(session_state=ss, query_params={}) as m:
            url_state._sync_session_to_url()
            assert m.query_params["custom_dt_lo"] == "80.0"

    def test_url_supplied_key_not_baselined(self):
        # Key came from URL on initial load → must NOT be captured as baseline,
        # otherwise an explicit non-default URL value would be silently treated as default.
        ss = {"custom_dt_lo": 75.5, "_url_keys_at_load": {"custom_dt_lo"}}
        with _MockStreamlit(session_state=ss, query_params={"custom_dt_lo": "75.5"}) as m:
            url_state._sync_session_to_url()
            # Value remains in URL since we don't know its true default
            assert m.query_params["custom_dt_lo"] == "75.5"
            # And the baseline did NOT capture it
            assert "custom_dt_lo" not in m.session_state.get("_url_baseline", {})

    def test_unknown_default_key_at_baseline_omitted(self):
        # First-call behavior: value gets captured as baseline and is treated as the default
        ss = {"custom_dt_lo": 80.0}
        with _MockStreamlit(session_state=ss, query_params={"custom_dt_lo": "stale"}) as m:
            url_state._sync_session_to_url()
            assert "custom_dt_lo" not in m.query_params
            # And the baseline got captured for future comparisons
            assert m.session_state["_url_baseline"]["custom_dt_lo"] == 80.0

    def test_round_trip_preserves_value(self):
        # Simulate user-modified values: prime the baseline so they're treated as non-default
        original = {
            "metr_proj_basis": "Superexponential",
            "milestones": False,
            "metr_end_year": datetime.now().year + 3,   # not the default, which is left out of the URL
            "custom_dt_lo": 75.5,
        }
        ss = dict(original)
        ss["_url_baseline"] = {"custom_dt_lo": 50.0}
        with _MockStreamlit(session_state=ss, query_params={}) as m:
            url_state._sync_session_to_url()
            # Now hydrate into a fresh session_state from the URL we just wrote
            qp = dict(m.query_params)
            m.session_state.clear()
            m.query_params = qp
            _fake_st.query_params = qp
            url_state._hydrate_session_from_url()
            for k, v in original.items():
                assert m.session_state[k] == v, f"{k}: {m.session_state[k]!r} != {v!r}"


# ===========================================================================
# Compute vs Capabilities tab — pure numerical helpers (_cc_*)
# ===========================================================================

def _ccrow(date, log10_flop, eci, **extra):
    """Build a model row shaped like the ones load_eci_compute() emits."""
    row = {"date": date, "log10_flop": log10_flop, "eci": eci}
    row.update(extra)
    return row


class TestCcLogOpAxis:
    """The compute charts label their log axis in log₁₀ operations."""

    def _fig(self, ys):
        import plotly.graph_objects as go
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(range(len(ys))), y=ys))
        return fig

    def test_number_and_label_helpers(self):
        assert fmt._logop_num(28.0) == "28"
        assert fmt._logop_num(28.34) == "28.3"
        assert fmt._logop_num(float('nan')) == "—"
        assert fmt._logop_lbl(26.83) == "26.8 log OP"
        assert fmt._logop_lbl(float('inf')) == "—"

    def test_axis_is_log_and_labelled_in_log_ops(self):
        fig = self._fig([1e25, 1e26, 3e26])
        m_china._cc_logop_yaxis(fig, "Training compute (log₁₀ OP)")
        ax = fig.layout.yaxis
        assert ax.type == 'log'
        assert ax.title.text == "Training compute (log₁₀ OP)"
        plain = [re.sub(r'<[^>]+>', '', t) for t in ax.ticktext]
        assert plain and all(24.0 <= float(t) <= 27.0 for t in plain)
        # Values stay raw; only the labels are logged.
        assert ax.tickvals == pytest.approx(
            tuple(10.0 ** float(t) for t in plain))
        # No explicit range — plotly keeps autoscaling.
        assert ax.range is None

    def test_no_positive_data_leaves_a_plain_log_axis(self):
        fig = self._fig([0, 0])
        m_china._cc_logop_yaxis(fig, "Training compute (log₁₀ OP)")
        ax = fig.layout.yaxis
        assert ax.type == 'log' and ax.title.text.endswith("OP)")
        assert ax.tickmode != 'array'


class TestCcLoglinearSlope:
    """_cc_loglinear_slope: OLS of log10(value) on years."""

    def test_known_line(self):
        # value = 10^(t years): one dex per year → slope ≈ 1.0 OOM/yr.
        d0 = datetime(2020, 1, 1)
        pts = [(d0, 1.0), (d0 + timedelta(days=365), 10.0)]
        slope, intercept, year0 = m_china._cc_loglinear_slope(pts)
        assert slope == pytest.approx(1.0, rel=0.01)
        assert intercept == pytest.approx(0.0, abs=1e-9)
        assert year0 == d0

    def test_returns_none_when_fewer_than_two_points(self):
        assert m_china._cc_loglinear_slope([(datetime(2020, 1, 1), 5.0)]) is None
        assert m_china._cc_loglinear_slope([]) is None

    def test_filters_nonpositive_and_none_values(self):
        # Only the two positive points are usable; the rest are dropped.
        d0 = datetime(2020, 1, 1)
        pts = [(d0, 10.0), (d0 + timedelta(days=365), 100.0),
               (d0 + timedelta(days=730), None), (d0 + timedelta(days=1095), -5.0)]
        slope, intercept, year0 = m_china._cc_loglinear_slope(pts)
        assert slope == pytest.approx(1.0, rel=0.01)  # 1→2 in log10 over ~1 yr
        assert year0 == d0

    def test_none_when_nonpositive_leaves_under_two(self):
        d0 = datetime(2020, 1, 1)
        assert m_china._cc_loglinear_slope([(d0, -1.0), (d0, 0.0), (d0, 5.0)]) is None


class TestCcSegmentFits:
    """_cc_segment_fits: per-segment growth of the FLOP frontier."""

    def test_increasing_and_decreasing_segments(self):
        today = datetime(2026, 7, 1)
        frontier_pts = [
            # Segment "2021–2023": +2 dex over ~2 yr → positive slope.
            (datetime(2021, 6, 1), 1e20), (datetime(2023, 6, 1), 1e22),
            # Segment "2023 H2 – 2025 H1": falling → slope ≤ 0.
            (datetime(2023, 8, 1), 1e22), (datetime(2025, 6, 1), 1e21),
        ]
        fits = m_china._cc_segment_fits(frontier_pts, today)
        by_label = {f["label"]: f for f in fits}
        rising = by_label["2021–2023"]
        assert rising["n"] == 2
        assert rising["slope_oom"] == pytest.approx(1.0, rel=0.02)
        assert rising["doubling_mo"] == pytest.approx(12 * np.log10(2) / rising["slope_oom"])
        falling = by_label["2023 H2 – 2025 H1"]
        assert falling["slope_oom"] < 0
        assert falling["doubling_mo"] == float("inf")

    def test_drops_segments_with_under_two_points(self):
        today = datetime(2026, 7, 1)
        # Only one point lands in any segment → nothing fittable.
        fits = m_china._cc_segment_fits([(datetime(2022, 1, 1), 1e21)], today)
        assert fits == []


class TestEciMetrFit:
    """The ECI -> METR horizon conversion: one lab-neutral fit, stored, refit by
    `refit_eci_metr.py --write` (docs/tabs.md, ECI row)."""

    def test_eci_metr_fit_matches_the_data(self):
        assert m_eci_metr._eci_metr_fit() == m_eci_metr._ECI_METR_FIT, (
            "METR or ECI data moved the fit: run `python refit_eci_metr.py --write`")

    def test_every_recent_metr_model_has_an_eci_score(self):
        matched = {m['name'] for m, _ in m_eci_metr._eci_metr_pairs()}
        missing = [m['name'] for m in datasets.metr_all() if m['date'] >= datetime(2025, 1, 1)
                   and m['suite'] != 'th11_only' and m['name'] not in matched
                   and m['name'] not in m_eci_metr._METR_ECI_UNSCORED]
        assert not missing, f"add to _METR_ECI_ALIASES or _METR_ECI_UNSCORED: {missing}"

    def test_conversion_tracks_measured_recent_models(self):
        sd = m_eci_metr._ECI_METR_FIT['p50'][2]
        for m, e in m_eci_metr._eci_metr_pairs():
            if m['date'] >= datetime(2026, 1, 1):
                off = abs(np.log2(m_eci_metr._eci_to_metr_p50_min(e)[0] / m['p50_min']))
                assert off < 3 * sd, (m['name'], off)


class TestEciOrgMatching:
    """Every per-company view on the ECI tab resolves a company by substring
    match on Epoch's `Organization`, which Epoch spells several ways."""

    def _eci_rows(self):
        return list(csv.DictReader(open(
            os.path.join(_APP_DIR,
                         "epoch_capabilities_index.csv"))))

    def test_all_google_spellings_resolve(self):
        for spelling in ("Google DeepMind", "Google", "Google DeepMind,Google",
                         "Google,Google DeepMind"):
            hits = {n for n, c in m_eci._ECI_COMPANIES.items()
                    if any(o.lower() in spelling.lower() for o in c["orgs"])}
            assert hits == {"Google"}, spelling

    def test_no_org_string_matches_two_companies(self):
        # Substring matching is only safe while no Organization string contains
        # two different companies. Guard it against future Epoch pulls.
        for org in {(r["Organization"] or "").strip() for r in self._eci_rows()}:
            hits = {n for n, c in m_eci._ECI_COMPANIES.items()
                    if any(o.lower() in org.lower() for o in c["orgs"])}
            assert len(hits) <= 1, f"{org!r} matches multiple companies: {hits}"

    def test_registry_rows_are_well_formed(self):
        # Derivation guarantees every company reaches both tabs, so what is left
        # to check is that each registry row carries what the derivations read.
        seen_slugs = set()
        for name, c in m_eci._ECI_COMPANIES.items():
            assert set(c) == {"orgs", "country", "color", "slug"}, name
            assert c["orgs"] and all(o.strip() for o in c["orgs"]), name
            assert c["country"] in t_eci_gap._ECG_FLAG, name
            assert c["color"].startswith("#"), name
            assert c["slug"] and c["slug"] == c["slug"].lower(), name
            assert c["slug"] not in seen_slugs, f"duplicate slug: {c['slug']}"
            seen_slugs.add(c["slug"])

    def test_country_entities_lead_the_dropdown(self):
        # _ECI_ENTITY_OPTIONS[0] is the ECI tab's default benchmark, so the
        # country aggregates must stay ahead of the companies.
        assert m_eci._ECI_ENTITY_OPTIONS[0] == "US best"
        n = len(m_eci._ECI_COUNTRY_ENTITIES)
        assert m_eci._ECI_ENTITY_OPTIONS[:n] == list(m_eci._ECI_COUNTRY_ENTITIES)
        assert m_eci._ECI_ENTITY_OPTIONS[n:] == list(m_eci._ECI_COMPANIES)

    def test_slugs_round_trip(self):
        # The registry check dedupes company slugs among themselves; this one
        # also catches a company slug colliding with a country's ("us", "china").
        for label, slug in m_eci._ECI_ENTITY_SLUG.items():
            assert m_eci._ECI_ENTITY_FOR_SLUG[slug] == label


class TestEciGap:
    """Months behind: a subject's frontier releases against the reference's
    full-window frontier."""

    def _fr(self, label):
        return t_eci_gap._eci_gap_frontier(label)

    def test_the_frontier_never_trails_itself(self):
        ref = self._fr(m_eci._ECI_FRONTIER_LABEL)
        hist = t_eci_gap._eci_gap_history(ref, ref)
        assert all(p["gap_months"] < 1e-9 for p in hist)
        assert t_eci_gap._eci_gap_now(ref, hist, datetime.now())["level"]

    def test_gaps_reach_back_past_the_projection_window(self):
        # The projection's Feb-2024 cutoff would date Llama 3-70B against Claude
        # 3 Opus (~1.6mo); GPT-4 had shipped above it over a year earlier.
        ref = self._fr(m_eci._ECI_FRONTIER_LABEL)
        hist = t_eci_gap._eci_gap_history(ref, self._fr("Meta"))
        [llama] = [p for p in hist if p["name"] == "Llama 3-70B"]
        assert llama["gap_months"] > 12

    def test_a_lab_never_trails_another_by_more_than_the_frontier_holding_it(self):
        # Dated by interpolation, Gemini 4 Argon trailed OpenAI 2.7mo but the
        # frontier, which holds OpenAI, by 1.0mo.
        g = self._fr("Google")
        to = lambda lab: t_eci_gap._eci_gap_history(self._fr(lab), g)
        for f, o in zip(to(m_eci._ECI_FRONTIER_LABEL), to("OpenAI")):
            assert o["gap_months"] <= f["gap_months"] + 1e-9, (f, o)

    def test_projected_gap_runs_from_the_release_gap_at_the_reference_rate(self):
        d = lambda y, m: datetime(y, m, 1)
        at = [d(2026, 7), d(2027, 1), d(2027, 7)]
        # Rate 1 ECI a month, 5mo behind at release: a path gaining 1 a month
        # holds 5, a flat one falls 6 further behind in half a year, one gaining
        # 2 a month closes a month a month. Straight lines, whatever the
        # reference frontier's steps.
        paths = np.array([[150.0, 156.0, 162.0], [150.0, 150.0, 150.0],
                          [150.0, 162.0, 174.0]])
        gap = t_eci_gap._eci_projected_gap(5.0, 1.0, at, paths)
        assert gap[0] == pytest.approx([5, 5, 5], abs=0.1)
        assert gap[1] == pytest.approx([5, 11, 17], abs=0.1)
        assert gap[2] == pytest.approx([5, -1, -7], abs=0.1)

    def test_split_sampler_keeps_the_fit_as_median_and_the_ci_as_edges(self):
        np.random.seed(0)
        for dist in ("Normal", "Lognormal", "Log-log"):
            x = stats._split_from_ci(20.0, 30.0, 22.0, 200_000, dist)
            assert np.percentile(x, [10, 50, 90]) == pytest.approx([20, 22, 30], rel=0.01)
        x = stats._split_from_ci(20.0, 30.0, 40.0, 200_000)  # a fit outside is held inside
        assert np.median(x) == pytest.approx(30, rel=0.01)

    def test_training_finish_dates_fable_5_2_as_model_3_early(self):
        """Anthropic's models take METR's finish date, others release less a lag."""
        ms = {m['version']: m for m in m_eci._eci_entity_models(
            "US best", full_window=True, internal=False, trained=True)}
        f52 = ms["Claude Fable 5.2"]
        assert f52['date'] == datetime(2026, 9, 1)
        assert f52['released'] == datetime(2026, 11, 9)
        assert ms["GPT-5.5"]['date'] == datetime(2026, 4, 9) - m_eci._AECI_FINISH_LEAD
        g = ms["Gemini 4 Neon"]
        assert (g['released'] - g['date']).days == m_eci._eci_snapshot_lag_days()
        # A Pro model is its base model run with more compute: one finish.
        assert ms["GPT-5.5 Pro"]['date'] == ms["GPT-5.5"]['date']
        assert ms["o3-pro"]['date'] == ms["o3"]['date']

    def test_the_best_split_leaves_the_last_segment_90_days(self):
        """Three models trained within weeks do not set a projection's slope."""
        days = [0, 60, 120, 180, 240, 300, 360, 375, 390]
        fr = [{"date": datetime(2025, 1, 1) + timedelta(days=d), "eci_score": float(s),
               "display_name": str(d)}
              for d, s in zip(days, [100, 102, 104, 106, 108, 110, 112, 117, 122])]
        assert m_eci._eci_default_break_idx(fr, named=None, min_days=0) == 6
        assert days[-1] - days[m_eci._eci_default_break_idx(fr, named=None)] >= 90

    def test_the_undated_us_lag_is_both_labs_median(self):
        rows = m_eci._rl_release_rows()
        assert {r['lab'] for r in rows} == {"OpenAI", "Anthropic"} and len(rows) >= 35
        assert m_eci._eci_snapshot_lag_days() == round(np.median([r['days'] for r in rows]))

    def test_internal_models_join_only_their_own_lab(self):
        inner = lambda e: {m['name'] for m in m_eci._eci_entity_models(
            e, full_window=True, internal=True, trained=True) if m.get('internal')}
        assert "Gacrux" in inner("OpenAI") and "Model 7" not in inner("OpenAI")
        assert "Model 7" in inner("Anthropic") and "Gacrux" not in inner("Anthropic")
        assert inner("US best") == inner("OpenAI") | inner("Anthropic")
        assert not inner("Google") and not inner("China best")

    def test_a_model_already_beaten_at_first_use_has_no_lead(self):
        """GPT-5.2 Pro was out before Altair's first evaluation, so Altair led nobody."""
        rows = {r['model']: r for r in m_eci._rl_lead_rows()}
        assert (rows['Altair']['state'], rows['Altair']['release']) == ('behind', 'GPT-5.2 Pro')
        assert rows['Altair']['days_use'] is None
        g = rows['Gacrux']
        assert (g['state'], g['release'], g['days'], g['days_use']) == ('matched', 'GPT-Ada', 49, 42)

    def test_the_us_lag_default_sits_near_its_two_measurements(self):
        """`us_ship_lag` lies within 10 days of the span from the trained US frontier's
        mean lead at each new best release to its mean lead at each ECI level, both
        since August 2026. The slack is for the first, a mean of a few releases: one
        internal model's estimate crossing one release's score moved it 8 days."""
        since = datetime(2026, 8, 1)
        leads = dict(m_eci._rl_release_leads(since))
        assert (leads['Claude Fable 5.2'], leads['GPT-Ada']) == (69, 48)
        lo, hi = sorted((np.mean(list(leads.values())), np.mean(m_eci._rl_level_leads(since))))
        assert lo - 10 <= ship_lag._SHIP_LAG_DEFAULTS["us_ship_lag"] <= hi + 10

    def test_the_data_center_lag_is_the_median_releases_own(self):
        """Data Centers' US lag is the median 2026 release's days from training
        finish to its own release, within a few days."""
        days = [r['days'] for r in m_eci._rl_release_rows()
                if datetime(2026, 1, 1) <= r['released'] <= datetime(2026, 12, 28)]
        assert abs(m_eci._rl_median(days) - ship_lag._US_MODEL_LAG) <= 4

    def test_models_with_a_known_release_are_not_matched_on_score(self):
        """Anthropic says what Models 3 and 6 became, so they count to their own
        release; the rest count to the first release at their ECI."""
        named = {r['model']: (r['epoch_model'], r['days_use']) for r in m_eci._rl_named_rows()}
        assert named == {'Model 3 Early': ('Claude Fable 5.2', 62),
                         'Model 3': ('Claude Fable 5.2', 49),
                         'Model 6': ('Claude Opus 5.6', 45)}
        rows = m_eci._rl_lead_rows()
        assert {r['model']: (r['release'], r['days_use']) for r in rows if r['same']} == named
        for r in rows:
            if r['eci'] and not r['same']:
                assert r['index'] - r['gap'] == pytest.approx(r['eci'])
                assert r['state'] == 'open' or r['release_eci'] >= r['eci']

    def test_piecewise_breaks_at_the_named_model_else_at_the_best_fit(self):
        fr = [{"date": datetime(2025, m, 1), "eci_score": float(s),
               "display_name": f"M{m}"}
              for m, s in zip(range(1, 10), [100, 101, 102, 103, 104, 110, 116, 122, 128])]
        assert m_eci._eci_default_break_idx(fr) == 4          # the kink
        first, fallback = m_eci._ECI_DEFAULT_BREAK
        fr[5]["display_name"] = fallback
        assert m_eci._eci_default_break_idx(fr) == 5          # the fallback, absent the first
        fr[6]["display_name"] = first
        assert m_eci._eci_default_break_idx(fr) == 6          # the first named wins
        assert m_eci._eci_default_break_idx(fr, named=False) == 4
        fr[5]["display_name"] = "M6"
        fr[6]["display_name"], fr[7]["display_name"] = "M7", first
        assert m_eci._eci_default_break_idx(fr) == 4          # <3 after it: best fit
        cn = m_eci._eci_entity_data("China best")[1]
        i = m_eci._eci_default_break_idx(cn, m_eci._ECI_DEFAULT_BREAKS["China best"])
        assert cn[i]["display_name"] == "GLM-5.1"

    def test_rate_ci_defaults_to_the_slowest_and_fastest_year_on_record(self, monkeypatch):
        d = lambda y, m: datetime(y, m, 1)
        fr = [{"date": d(2025, 1), "eci_score": 100.0},
              {"date": d(2025, 7), "eci_score": 104.0},
              {"date": d(2026, 1), "eci_score": 115.0},
              {"date": d(2027, 1), "eci_score": 121.0}]
        # Release to release, per year: Jan 25 -> Jan 26 +15; Jul 25 -> Jan 27
        # +17 over 18 months, ~11.3; Jan 26 -> Jan 27 +6.
        # Under six windows the record is too thin to bound the rate.
        assert m_eci._eci_yearly_gain_range(fr) is None
        _patch_everywhere(monkeypatch, "_ECI_MIN_GAIN_WINDOWS", 3)
        assert m_eci._eci_yearly_gain_range(fr) == (6.0, 15.0)
        monkeypatch.undo()
        assert m_eci._eci_yearly_gain_range(m_eci._eci_entity_data("Mistral")[1]) is None
        lo, hi = m_eci._eci_yearly_gain_range(m_eci._eci_entity_data("China best")[1])
        assert lo < 14 < hi < 20  # under twice China's ~14/yr fit

    def test_close_edge_labels_stack_and_far_ones_stay_apart(self):
        groups = m_eci._eci_edge_label_groups(
            [(166.4, "B", "#111"), (170.0, "C", "#222"), (166.8, "A", "#333")], 1.0)
        assert [round(y, 1) for y, _ in groups] == [170.0, 166.6]
        assert groups[1][1].index(">A<") < groups[1][1].index(">B<")

    def test_neighbouring_frontier_names_sit_on_opposite_sides(self):
        d0 = datetime(2025, 1, 1)
        fr = [{'date': d0 + timedelta(days=60 * i)} for i in range(5)]
        assert m_eci._eci_label_positions(fr) == [
            'bottom right', 'top right', 'bottom right', 'top left', 'bottom right']
        # A model days after the one before goes above it, else each name sits
        # beside the other's point (China's DeepSeek V4.1 Flash 1017, Kimi K3.1 Pro).
        fr.append({'date': fr[-1]['date'] + timedelta(days=6)})
        fr.append({'date': fr[-1]['date'] + timedelta(days=60)})
        assert m_eci._eci_label_positions(fr)[3:] == [
            'top left', 'bottom right', 'top left', 'bottom right']
        fr[4]['date'] = fr[3]['date'] + timedelta(days=6)
        assert m_eci._eci_label_positions(fr)[3:5] == ['bottom right', 'top left']

    def test_a_lab_inside_the_reference_is_at_it_not_ahead_of_it(self):
        assert t_eci_gap._eci_level_word("US best", "Anthropic") == "At US best"
        assert t_eci_gap._eci_level_word("US best", "DeepSeek") == "Level or ahead"
        assert t_eci_gap._eci_level_word(m_eci._ECI_FRONTIER_LABEL, "DeepSeek") == "At frontier"
        assert t_eci_gap._eci_ref_name("US best") == "US best"

    def test_behind_now_is_the_release_measure_taken_today(self):
        # One measure for the chart, headline and table: months since the
        # reference first released a model scoring above the lab's best. The
        # reference's own best reads 0 however old it is.
        d = lambda y, m: datetime(y, m, 1)
        ref = [{"date": d(2025, 1), "eci_score": 100.0},
               {"date": d(2026, 1), "eci_score": 112.0}]
        hist = [{"date": d(2025, 12), "score": 111.0, "name": "m"}]
        now = t_eci_gap._eci_gap_now(ref, hist, d(2026, 10))
        assert now["eci_gap"] == pytest.approx(1.0)
        assert now["gap_now"] == pytest.approx(9.0, abs=0.1)
        assert not now["level"]
        lead = t_eci_gap._eci_gap_now(ref, [{"date": d(2026, 1), "score": 112.0, "name": "r"}],
                               d(2026, 10))
        assert lead["level"] and lead["gap_now"] == 0



class TestCcForwardMatch:
    """_cc_forward_match: the cluster → release direction, in three tiers.

    Tier 1 is the ordinary "first frontier release in the window", widened by
    _CC_EARLY_GRACE_DAYS so a model that beat the 90d pipeline by a few days
    still counts. Tier 2 defers to the backward match so the panel's two tables
    can't name different releases for one cluster. Tier 3 admits a non-record
    release rather than rendering a blank row.
    """

    TODAY = datetime(2026, 8, 22)

    def _step(self, y, m, d, name="Cluster"):
        return (datetime(y, m, d), 1.0, name)

    def _pred(self, step):
        from datetime import timedelta
        return step[0] + timedelta(days=m_china._CC_RELEASE_LAG_DAYS)

    def test_grace_is_shorter_than_the_backward_floor(self):
        # The forward grace deliberately does not open all the way to what the
        # 60d training floor would allow (30d early). At 30d several clusters
        # start claiming the same, earlier model and the forward table goes
        # degenerate — see the constant's comment.
        slack = m_china._CC_RELEASE_LAG_DAYS - m_china._CC_TRAIN_FLOOR_DAYS
        assert 0 < m_china._CC_EARLY_GRACE_DAYS < slack

    def test_tier1_takes_first_frontier_release_in_window(self):
        step = self._step(2026, 1, 1)
        pred = self._pred(step)
        early = (pred + timedelta(days=5), 100.0, "First")
        later = (pred + timedelta(days=60), 110.0, "Second")
        got, fb = m_china._cc_forward_match(step, [early, later], [], {}, self.TODAY)
        assert got[2] == "First" and fb is False

    def test_tier1_reaches_back_over_the_grace_window(self):
        # A model that shipped inside the grace window still belongs to the step.
        step = self._step(2026, 1, 1)
        pred = self._pred(step)
        for early_by in (1, m_china._CC_EARLY_GRACE_DAYS):
            rel = (pred - timedelta(days=early_by), 100.0, "Fast shipper")
            got, fb = m_china._cc_forward_match(step, [rel], [], {}, self.TODAY)
            assert got[2] == "Fast shipper" and fb is False

    def test_tier1_stops_at_the_grace_window(self):
        # One day past the grace, tier 1 declines — and with no backward tie and
        # no other release, the step reports nothing at all.
        step = self._step(2026, 1, 1)
        rel = (self._pred(step) - timedelta(days=m_china._CC_EARLY_GRACE_DAYS + 1),
               100.0, "Too early")
        got, fb = m_china._cc_forward_match(step, [rel], [], {}, self.TODAY)
        assert got is None and fb is False

    def test_tier2_defers_to_the_backward_match(self):
        # A release tied to this step by the 60d backward floor but sitting
        # further back than the 7d forward grace is still this step's release —
        # otherwise the two tables would disagree about the same cluster.
        step = self._step(2026, 1, 1)
        rel = (self._pred(step) - timedelta(days=24), 100.0, "Shipped early")
        got, fb = m_china._cc_forward_match(step, [rel], [], {(rel[0], rel[2]): step},
                                       self.TODAY)
        assert got[2] == "Shipped early" and fb is False

    def test_tier2_prefers_the_earliest_release_tied_to_the_step(self):
        step = self._step(2026, 1, 1)
        pred = self._pred(step)
        a = (pred - timedelta(days=24), 100.0, "Earlier")
        b = (pred - timedelta(days=12), 110.0, "Later")
        resp = {(a[0], a[2]): step, (b[0], b[2]): step}
        got, _fb = m_china._cc_forward_match(step, [a, b], [], resp, self.TODAY)
        assert got[2] == "Earlier"

    def test_tier2_ignores_releases_tied_to_a_different_step(self):
        step = self._step(2026, 1, 1, "Mine")
        other = self._step(2025, 6, 1, "Someone else's")
        rel = (self._pred(step) - timedelta(days=24), 100.0, "Not mine")
        got, fb = m_china._cc_forward_match(step, [rel], [], {(rel[0], rel[2]): other},
                                       self.TODAY)
        assert got is None and fb is False

    def test_tier3_admits_a_non_record_release(self):
        step = self._step(2026, 1, 1)
        pred = self._pred(step)
        other = (pred + timedelta(days=3), 90.0, "Not a record")
        got, fb = m_china._cc_forward_match(step, [], [other], {}, self.TODAY)
        assert got[2] == "Not a record" and fb is True

    def test_tier3_only_fires_when_no_frontier_release_qualifies(self):
        step = self._step(2026, 1, 1)
        pred = self._pred(step)
        record = (pred + timedelta(days=30), 100.0, "Record")
        other = (pred + timedelta(days=3), 90.0, "Not a record")
        got, fb = m_china._cc_forward_match(step, [record], [other], {}, self.TODAY)
        assert got[2] == "Record" and fb is False

    def test_planned_cluster_never_falls_back(self):
        # A DC that is not online yet has no releases to explain; it should read
        # "still future", not borrow some unrelated model.
        step = self._step(2027, 1, 1)
        other = (self._pred(step) + timedelta(days=3), 90.0, "Not a record")
        got, fb = m_china._cc_forward_match(step, [], [other], {}, self.TODAY)
        assert got is None and fb is False


class TestGapHover:
    """`_gap_hover` tags a figure with its two lines as drawn, for the page
    script that draws the gap bars."""

    def test_lines_are_joined_in_date_order_with_steps_as_corners(self):
        import plotly.graph_objects as go
        d = lambda m: datetime(2026, m, 1)
        ms = lambda m: int((d(m) - datetime(1970, 1, 1)).total_seconds()) * 1000
        fig = go.Figure([
            go.Scatter(x=[d(5), d(7)], y=[150, 160], name="later"),
            go.Scatter(x=[d(1), d(3)], y=[140, 145], name="stepped",
                       line=dict(shape="hv")),
            go.Scatter(x=[d(1), d(7)], y=[130, 140], name="low"),
            go.Scatter(x=[d(1)], y=[999], name="ignored")])
        today_forward._gap_hover(fig, ["stepped", "later"], ["low"], ("a {gap}", "b {gap}"))
        g = fig.layout.meta["vpGap"]
        assert [list(p) for p in g["top"]] == [
            [ms(1), 140.0], [ms(3), 140.0], [ms(3), 145.0], [ms(5), 150.0], [ms(7), 160.0]]
        assert [list(p) for p in g["bottom"]] == [[ms(1), 130.0], [ms(7), 140.0]]
        assert g["v"] == ["a {gap}", "b {gap}"] and g["h"] is None
        # A point's tooltip hides the bars, so it must take a pointer on the dot.
        assert fig.layout.hoverdistance == today_forward._GAP_HOVER_DISTANCE < 20
        assert fig.layout.hoverlabel.font.size == 11

    def test_today_forward_gives_the_bars_today(self):
        """In today-forward mode the bars date the pointer relative to today."""
        import plotly.graph_objects as go
        fig = go.Figure([go.Scatter(x=[datetime(2026, 1, 1), datetime(2028, 1, 1)],
                                    y=[1, 2], name="a")])
        today_forward._gap_hover(fig, ["a"], ["a"], ("{gap}", "{gap}"), names=("A", "B"))
        assert "today" not in fig.layout.meta["vpGap"]
        today_forward._today_forward(fig, datetime(2026, 11, 14))
        g = fig.layout.meta["vpGap"]
        assert g["today"] == int((datetime(2026, 11, 14) - datetime(1970, 1, 1))
                                 .total_seconds()) * 1000
        assert g["names"] == ["A", "B"] and len(g["top"]) == 2


class TestTodayForward:
    """Today-forward mode: `_rel_date_label`, `_relativize_dates` and the
    figure post-process `_today_forward`."""

    T = datetime(2026, 9, 3)

    def _d(self, days):
        return self.T + timedelta(days=days)

    def test_labels_count_days_to_thirty_then_calendar_units(self):
        lab = lambda n: today_forward._rel_date_label(self._d(n), self.T)
        assert lab(0) == "today"
        assert lab(1) == "1 day from today"
        assert lab(30) == "30 days from today"
        assert lab(33) == "1mo 3d from today"
        assert lab(-3) == "3 days ago"
        assert lab(-45) == "1mo 14d ago"

    def test_labels_keep_two_units_and_use_calendar_months(self):
        # Sep 3 → Nov 11 two years on is 2y 2mo 8d; the days drop.
        assert today_forward._rel_date_label(datetime(2028, 11, 11), self.T) == "2y 2mo from today"
        # Calendar units: Oct 3 is 30 days (still counted in days), Nov 3 is
        # two whole months, and the day before it is one month plus October's
        # leftover.
        assert today_forward._rel_date_label(datetime(2026, 10, 3), self.T) == "30 days from today"
        assert today_forward._rel_date_label(datetime(2026, 11, 3), self.T) == "2mo from today"
        assert today_forward._rel_date_label(datetime(2026, 11, 2), self.T) == "1mo 30d from today"
        assert today_forward._rel_date_label(datetime(2027, 9, 3), self.T) == "1y from today"

    def test_relativize_rewrites_every_date_form_and_nothing_else(self):
        got = today_forward._relativize_dates(
            "Sep 03, 2026 · 2026-10-06 · Mar 2028 · ECI 5.4 · 2027-13-40", self.T)
        assert got == ("today · 1mo 3d from today · ~1y 6mo from today · ECI 5.4"
                       " · 2027-13-40")

    def _fig(self):
        import plotly.graph_objects as go
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[self._d(-30), self._d(60)], y=[1, 2],
                                 hovertemplate='%{x|%b %Y}<br>v %{y}'))
        fig.add_trace(go.Scatter(x=[self._d(10)], y=[1], mode='markers',
                                 hovertext=[f"{self._d(10):%b %d, %Y}"]))
        fig.add_trace(go.Scatter(x=[self._d(10)], y=[1], mode='markers',
                                 hoverinfo='text', text=["Sep 13, 2026"]))
        fig.add_trace(go.Scatter(x=[self._d(10)], y=[1], mode='markers+text',
                                 hoverinfo='text', text=["Sep 13, 2026"]))
        fig.update_layout(hovermode='x unified',
                          xaxis=dict(range=[self._d(-400), self._d(500)]))
        return fig

    def test_figure_opens_at_today_and_keeps_its_end(self):
        fig = today_forward._today_forward(self._fig(), self.T)
        assert fig.layout.xaxis.range[0] == self.T
        assert fig.layout.xaxis.range[1] == self._d(500)
        # A unified hover would print the calendar date as its header.
        assert fig.layout.hovermode == 'closest'

    def test_figure_without_a_range_ends_at_its_data(self):
        fig = self._fig()
        fig.update_layout(xaxis=dict(range=None))
        today_forward._today_forward(fig, self.T)
        assert fig.layout.xaxis.range[0] == self.T
        assert fig.layout.xaxis.range[1] == self._d(60)

    def test_hovers_go_relative(self):
        fig = today_forward._today_forward(self._fig(), self.T)
        t0, t1, t2, t3 = fig.data
        assert t0.hovertemplate == '%{customdata}<br>v %{y}'
        assert list(t0.customdata) == ["30 days ago", "1mo 30d from today"]
        assert list(t1.hovertext) == ["10 days from today"]
        # `text` is rewritten only when it serves as hover text, never when it
        # is drawn on the chart.
        assert list(t2.text) == ["10 days from today"]
        assert list(t3.text) == ["Sep 13, 2026"]

    def test_existing_customdata_is_left_alone(self):
        import plotly.graph_objects as go
        fig = go.Figure(go.Scatter(x=[self._d(5)], y=[1], customdata=["k"],
                                   hovertemplate='%{x|%b %Y} %{customdata}'))
        today_forward._today_forward(fig, self.T)
        assert list(fig.data[0].customdata) == ["k"]
        assert fig.data[0].hovertemplate == '%{x|%b %Y} %{customdata}'

    def _ramp(self, ys, **layout):
        import plotly.graph_objects as go
        xs = [self._d(d) for d in range(-300, 300, 10)]
        fig = go.Figure(go.Scatter(x=xs, y=ys(len(xs))))
        fig.add_trace(go.Scatter(x=[xs[0], xs[-1]], y=[50, 50], hoverinfo='skip'))
        fig.update_layout(xaxis=dict(range=[xs[0], xs[-1]]), **layout)
        return fig

    def test_y_axis_refits_to_the_forward_data(self):
        # History sized the axis; forward data sits in a sliver, so it refits —
        # and the two-point reference level at 50 is not data.
        fig = self._ramp(lambda n: [0.1 + 0.01 * i for i in range(n)],
                         yaxis=dict(range=[-10, 60]))
        today_forward._today_forward(fig, self.T)
        lo, hi = fig.layout.yaxis.range
        assert 0.35 < lo < 0.4 and 0.69 < hi < 0.75

    def test_log_axis_refits_in_log10(self):
        fig = self._ramp(lambda n: [10 ** (i / 20) for i in range(n)],
                         yaxis=dict(type='log', range=[-1, 4]))
        today_forward._today_forward(fig, self.T)
        lo, hi = fig.layout.yaxis.range
        assert 1.4 < lo < 1.5 and 3.0 < hi < 3.1

    def test_a_categorical_y_axis_is_left_alone(self):
        import plotly.graph_objects as go
        fig = go.Figure(go.Scatter(x=[self._d(5), self._d(9)], y=["US", "China"],
                                   mode='markers'))
        today_forward._today_forward(fig, self.T)
        assert fig.layout.yaxis.range is None

    def test_a_range_the_data_mostly_spans_is_kept(self):
        fig = self._ramp(lambda n: list(np.linspace(-70, 90, n)),
                         yaxis=dict(range=[0, 100]))
        today_forward._today_forward(fig, self.T)
        assert tuple(fig.layout.yaxis.range) == (0, 100)

    def test_toggle_is_url_tracked_and_reset_by_no_tab(self):
        keys, defaults = url_state._all_tracked()
        assert today_forward._TODAY_FWD_KEY in keys and defaults[today_forward._TODAY_FWD_KEY] is False
        for name, value in _app_names():
            if name.endswith("_RESET_KEYS"):
                assert today_forward._TODAY_FWD_KEY not in value, name


class TestCcResponsibleCluster:
    """_cc_responsible_cluster: the release → cluster direction, with pins.

    The rule takes the latest record step online a training run before the
    release; a `_CC_TRAINED_ON` pin restricts that to one site and falls back
    to the rule when the site has no eligible step.
    """

    FLOOR = timedelta(days=m_china._CC_TRAIN_FLOOR_DAYS)

    def _steps(self):
        return [(datetime(2026, 1, 1), 1.0, "Small"),
                (datetime(2026, 3, 1), 2.0, "Big")]

    def test_default_is_the_latest_eligible_step(self):
        rel = datetime(2026, 3, 1) + self.FLOOR
        got, pinned = m_china._cc_responsible_cluster(rel, "Unpinned", "Lab",
                                                 self._steps())
        assert got[2] == "Big" and pinned is False

    def test_a_step_exactly_one_training_run_before_qualifies(self):
        # The floor is inclusive: online exactly _CC_TRAIN_FLOOR_DAYS before
        # the release counts, one day later does not.
        rel = datetime(2026, 6, 1)
        exact = (rel - self.FLOOR, 5.0, "Exactly one training run")
        short = (rel - self.FLOOR + timedelta(days=1), 9.0, "One day short")
        got, pinned = m_china._cc_responsible_cluster(rel, "X", "Lab", [exact, short])
        assert got[2] == "Exactly one training run" and pinned is False

    def test_nothing_predates_the_release(self):
        got, pinned = m_china._cc_responsible_cluster(datetime(2025, 1, 1), "X",
                                                 "Lab", self._steps())
        assert got is None and pinned is False

    def test_pin_takes_the_named_site(self, monkeypatch):
        _patch_everywhere(monkeypatch, "_CC_TRAINED_ON", {("Lab", "Model"): "Small"})
        rel = datetime(2026, 3, 1) + self.FLOOR
        got, pinned = m_china._cc_responsible_cluster(rel, "Model (high)", "Lab",
                                                 self._steps())
        assert got[2] == "Small" and pinned is True

    def test_pin_falls_back_when_the_site_has_no_eligible_step(self, monkeypatch):
        # Pinned to a site whose only step came online after the release.
        _patch_everywhere(monkeypatch, "_CC_TRAINED_ON", {("Lab", "Model"): "Big"})
        rel = datetime(2026, 1, 1) + self.FLOOR
        got, pinned = m_china._cc_responsible_cluster(rel, "Model", "Lab",
                                                 self._steps())
        assert got[2] == "Small" and pinned is False

    def test_pin_is_per_lab(self, monkeypatch):
        _patch_everywhere(monkeypatch, "_CC_TRAINED_ON", {("Other", "Model"): "Small"})
        rel = datetime(2026, 3, 1) + self.FLOOR
        got, pinned = m_china._cc_responsible_cluster(rel, "Model", "Lab",
                                                 self._steps())
        assert got[2] == "Big" and pinned is False

    def test_every_pin_names_a_live_model_and_site(self):
        # A pin naming a model Epoch no longer lists, or a site outside the
        # lab's own milestone series, is dead weight — surface it on refresh.
        attr = m_china._cc_lab_attribution(mtime=m_datacenters._dc_meta_mtime())
        rel = m_china._cc_company_all_releases(mtime=d_eci._eci_mtime())
        assert m_china._CC_TRAINED_ON, "the pin table exists to hold pins"
        for (lab, model), site in m_china._CC_TRAINED_ON.items():
            assert lab in m_china._CC_PANEL_LABS
            hits = [t for t in rel.get(lab, []) if t[2] == model]
            assert hits, f"{model!r} is not an Epoch {lab} release"
            ms = m_china._cc_lab_dc_milestones(lab, attr, key='perf')
            assert any(m[2] == site for m in ms), f"{site!r} sets no {lab} record"
            got, pinned = m_china._cc_responsible_cluster(hits[0][0], model, lab, ms)
            assert pinned and got[2] == site, f"pin for {model!r} does not bind"


class TestCcCompanyAllReleases:
    """_cc_company_all_releases: the tier-3 fallback pool."""

    def test_keys_on_model_name_and_release_date(self, monkeypatch):
        # A model's reasoning-effort rows (one Model name, one date, several
        # Display names) are one release carrying the best score; the same
        # Model name on another date is a separate release.
        def row(display, name, date, eci):
            return {"Organization": "OpenAI", "Display name": display,
                    "Model name": name, "Release date": date, "ECI Score": eci}
        rows = [row("GPT-X (low)", "GPT-X", "2026-01-01", "140"),
                row("GPT-X (high)", "GPT-X", "2026-01-01", "150"),
                row("GPT-X (high)", "GPT-X", "2026-03-01", "152"),
                row("Other", "Other", "2026-01-01", "")]
        _patch_everywhere(monkeypatch, "csv",
                            types.SimpleNamespace(DictReader=lambda _f: rows))
        # Under real Streamlit (an AppTest earlier on this worker) the loader is
        # cached: bypass it so the fixture is read and never cached.
        fn = getattr(m_china._cc_company_all_releases, "__wrapped__",
                     m_china._cc_company_all_releases)
        assert fn()["OpenAI"] == [
            (datetime(2026, 1, 1), 150.0, "GPT-X"),
            (datetime(2026, 1, 1), None, "Other"),
            (datetime(2026, 3, 1), 152.0, "GPT-X")]

    def test_keeps_redated_revisions_of_one_model_name_apart(self):
        # GPT-4o shipped dated revisions; collapsing them would lose releases
        # the frontier series has. Epoch has spelled them both as one Model
        # name and as dated names ("GPT-4o (May 2024)"), so match either.
        # Asserted as a superset — Epoch can add revisions.
        rel = m_china._cc_company_all_releases()["OpenAI"]
        gpt4o = {t[0] for t in rel
                 if t[2] == "GPT-4o" or t[2].startswith("GPT-4o (")}
        assert {datetime(2024, 5, 13), datetime(2024, 8, 6)} <= gpt4o
        assert len(gpt4o) >= 3

    def test_same_day_releases_are_ordered_strongest_first(self):
        # A step matching a shared release date should be offered the
        # flagship, not whichever row sorted first.
        groups = 0
        for lab, rel in m_china._cc_company_all_releases().items():
            by_date = {}
            for t in rel:
                by_date.setdefault(t[0], []).append(t[1] or 0)
            for d, ecis in by_date.items():
                if len(ecis) > 1:
                    groups += 1
                    assert ecis == sorted(ecis, reverse=True), (lab, d)
        assert groups, "no same-day releases left to order"

    def test_is_a_superset_of_the_frontier(self):
        # Every running-max release must exist in the pool on the same date, or
        # tier 3 could contradict tier 1.
        allr = m_china._cc_company_all_releases()
        for lab, front in m_china._cc_company_frontier_models().items():
            dates = {t[0] for t in allr[lab]}
            for d, _e, _n in front:
                assert d in dates, f"{lab}: frontier date {d} missing from pool"


class TestCcDcDerivation:
    """The CC tab derives its compute inputs from the DC tab's machinery."""

    def test_lab_attribution_reads_the_loaders_fields(self):
        """Every site→lab mapping is explainable by the loader's own operator
        or aliased-users fields, and a fallback-labelled site never maps to a
        lab — so a spelling change Epoch makes is fixed in the loader once."""
        attr = m_china._cc_lab_attribution()
        by_name = {dc['name']: dc for dc in datasets.dc_all()}
        assert set(attr) == set(by_name)
        mapped = 0
        for name, lab in attr.items():
            dc = by_name[name]
            if lab is None:
                continue
            mapped += 1
            assert dc['attributed'], name
            cands = {dc['operator']}
            cands |= set(dc['users'])
            assert any(c == lab or (lab == 'Google' and c.startswith('Google'))
                       for c in cands), (name, lab, cands)
        assert mapped > 0

    def test_colossus_is_spacexsis_buildout_not_its_tenants(self):
        """Operator outranks tenants here (unlike the DC/Pacing shared-tenancy
        rule): Colossus 2 lists Anthropic first among its users, but the
        release-timing panel credits the buildout to its builder, SpaceXSI, whose
        name the live CSV must still carry."""
        attr = m_china._cc_lab_attribution()
        spacex = [dc['name'] for dc in datasets.dc_all() if dc['operator'] == 'SpaceXSI']
        assert spacex, "no SpaceXSI-operated site in the live CSV — retire the alias?"
        for name in spacex:
            assert attr[name] == 'SpaceXSI', name

    def test_milestones_match_the_shared_envelope(self):
        """_cc_lab_dc_milestones is the DC envelope filtered to record steps:
        one milestone per date, values strictly increasing."""
        attr = m_china._cc_lab_attribution()
        for lab in m_china._CC_PANEL_LABS:
            ms = m_china._cc_lab_dc_milestones(lab, attr, key='train_flop')
            dates = [d for d, _v, _n in ms]
            vals = [v for _d, v, _n in ms]
            assert dates == sorted(dates)
            assert len(set(dates)) == len(dates), f"{lab}: duplicate-date record"
            assert all(b > a for a, b in zip(vals, vals[1:])), lab

    def test_run_window_scales_levels_only(self):
        """The 6-month frontier is the 2-month one scaled by the window ratio
        and slid one window later — same leaders, same structure — so the
        sidebar's Run length toggle changes levels and dates, never which
        sites make the frontier."""
        cap = datetime(2028, 12, 31)
        fr2 = m_china._cc_trainflop_frontier(datasets.dc_all(), cap, key='train_flop',
                                        run_days=d_datacenters._DAYS_2MO)
        fr6 = m_china._cc_trainflop_frontier(datasets.dc_all(), cap, key='train_flop_6mo',
                                        run_days=d_datacenters._DAYS_6MO)
        assert len(fr2) == len(fr6) > 0
        ratio = d_datacenters._SECONDS_6MO / d_datacenters._SECONDS_2MO
        dshift = timedelta(days=d_datacenters._DAYS_6MO - d_datacenters._DAYS_2MO)
        for (d2, v2), (d6, v6) in zip(fr2, fr6):
            assert d6 == d2 + dshift
            assert abs(v6 / v2 - ratio) < 1e-9

    def test_us_pace_cross_check_agrees_across_tabs(self):
        """The 'recent built' segment fit (this tab) and the by-country engine's
        US fit (DC tab) measure the same buildout two ways; they may differ —
        lab-only vs any-landlord, event points vs monthly samples — but a gap
        beyond twice the country fit's own pace uncertainty means one of the
        two engines drifted."""
        today = datetime.now()
        cap = datetime(2028, 12, 31) + timedelta(days=d_datacenters._DAYS_2MO)
        fits = m_china._cc_segment_fits(m_china._cc_trainflop_frontier(datasets.dc_all(), cap),
                                   today)
        # The recent segment is the one that ends today.
        recent = next(lab for lab, start, end in m_china._CC_SEGMENTS
                      if start is not None and end is None)
        g_recent = next(f['slope_oom'] for f in fits if f['label'] == recent)
        chk = m_china._cc_country_pace_check(today)[m_datacenters._DC_CTY_US]
        assert chk is not None
        assert abs(g_recent - chk['g']) < 2 * chk['sigma_g'], \
            (g_recent, chk['g'], chk['sigma_g'])


class TestCcCnComputeBand:
    """The hand-set China compute band vs the DC tab's catalogued paces."""

    def test_band_sits_at_or_below_the_catalogue_paces(self):
        """The band claims coherent-single-run growth, a strictly harder thing
        than building halls, so it must not exceed what the catalogue shows:
        HI ≤ the China-accessible ramp, LO ≤ the domestic-sites pace. If an
        Epoch refresh breaks this, retarget the constants deliberately (the
        catalogue slowing below the band means the judgment is now optimistic)
        rather than loosening the test."""
        chk = m_china._cc_country_pace_check(datetime.now())
        ca, cd = chk[m_datacenters._DC_CTY_CN_ACCESS], chk[m_datacenters._DC_CTY_CN_DOMESTIC]
        assert ca is not None and cd is not None, (
            "Epoch no longer catalogues enough Chinese sites to fit — the "
            "cross-check (and the captions quoting it) are dead weight")
        assert m_datacenters._CC_CN_COMPUTE_HI <= ca['g'], (m_datacenters._CC_CN_COMPUTE_HI, ca['g'])
        assert m_datacenters._CC_CN_COMPUTE_LO <= cd['g'], (m_datacenters._CC_CN_COMPUTE_LO, cd['g'])


class TestCcDecomp:
    """_cc_decomp: regress ECI on log10(FLOP) and time."""

    def _rows(self):
        base = datetime(2022, 1, 1)
        # FLOP chosen to be uncorrelated with time so the joint fit is identified.
        flops = [23.0, 24.0, 23.5, 25.0, 24.2, 23.8, 24.9, 23.2, 25.1, 24.4,
                 23.6, 24.7]
        rows = []
        for i, lf in enumerate(flops):
            d = base + timedelta(days=90 * i)
            t = (d - base).days / 365.25
            rows.append(_ccrow(d, lf, 3.0 * lf + 5.0 * t))  # exact ECI = 3·lc + 5·t
        # Mark a monotone (date & FLOP increasing) subset as the ECI frontier.
        for i in (0, 1, 3):
            rows[i]["is_eci_frontier"] = True
        return rows

    def test_recovers_known_coefficients(self):
        d = m_china._cc_decomp(self._rows())
        assert d["n"] == 12
        assert d["a_partial"] == pytest.approx(3.0, abs=1e-6)
        assert d["b_time"] == pytest.approx(5.0, abs=1e-6)
        assert d["r2_joint"] == pytest.approx(1.0, abs=1e-9)

    def test_frontier_subset_growth(self):
        d = m_china._cc_decomp(self._rows())
        assert d["n_frontier"] == 3
        assert d["frontier_compute_oom"] > 0     # FLOP rising along the frontier
        assert d["eci_frontier_slope"] > 0

    def test_no_frontier_subset_leaves_none(self):
        rows = self._rows()
        for r in rows:
            r.pop("is_eci_frontier", None)
        d = m_china._cc_decomp(rows)
        assert d["n_frontier"] == 0
        assert d["frontier_compute_oom"] is None
        assert d["eci_frontier_slope"] is None


class TestCcEfficiency:
    """_cc_efficiency: compute needed for a fixed ECI falls over time."""

    def _rows(self):
        # log10(FLOP) = 0.05·ECI − 0.4·t + 10  →  exchange rate 20 ECI/dex,
        # iso-ECI compute falling 0.4 OOM/yr.
        base = datetime(2022, 1, 1)
        # A ≥5-member band around ECI 115, with ECI decorrelated from time.
        band = [(112, 0.0), (118, 0.5), (113, 1.0), (117, 1.5),
                (114, 2.0), (116, 2.5), (115, 3.0)]
        extras = [(104, 0.3), (106, 1.2), (124, 0.8), (126, 2.2)]
        rows = []
        for eci, t in band + extras:
            d = base + timedelta(days=round(t * 365.25))
            rows.append(_ccrow(d, 0.05 * eci - 0.4 * t + 10.0, eci))
        return rows

    def test_recovers_exchange_rate_and_efficiency(self):
        e = m_china._cc_efficiency(self._rows())
        assert e["eci_per_oom"] == pytest.approx(20.0, rel=1e-3)  # 1/alpha
        assert e["g_inv"] == pytest.approx(0.4, rel=1e-3)
        assert 0.0 < e["g_central"] < 1.0
        assert e["bands"], "the ECI-115 band should produce a fit line"

    def test_times_are_monotonic_and_bracketed(self):
        e = m_china._cc_efficiency(self._rows())
        t2, t5, t10 = e["times"][2], e["times"][5], e["times"][10]
        # More compute reduction → more months to match capability.
        assert 0 < t2["central"] < t5["central"] < t10["central"]
        # lo uses the faster efficiency rate (g_hi) → fewer months.
        assert t2["lo"] <= t2["central"] <= t2["hi"]


class TestCcIsoCompute:
    """_cc_iso_compute: hold compute fixed, watch ECI rise."""

    def _rows(self):
        base = datetime(2022, 1, 1)
        # A ≥5-member band around log10(FLOP) 24.5, ECI = 10·t + 100.
        band = [24.2, 24.3, 24.4, 24.5, 24.6, 24.7]
        rows = []
        for i, lf in enumerate(band):
            t = 0.4 * i
            rows.append(_ccrow(base + timedelta(days=round(t * 365.25)), lf,
                               10.0 * t + 100.0))
        # Padding well below every compute band (< 23.0) to clear the 10-row
        # minimum without polluting the ECI-24.5 band.
        for i in range(4):
            rows.append(_ccrow(base + timedelta(days=30 * i), 22.0 + 0.2 * i, 90 + i))
        return rows

    def test_recovers_capability_rate(self):
        r = m_china._cc_iso_compute(self._rows())
        assert r["eci_per_yr"] == pytest.approx(10.0, rel=1e-2)
        assert r["lo"] <= r["eci_per_yr"] <= r["hi"]


@pytest.mark.parametrize("fn, rows", [
    (lambda r: m_china._cc_decomp(r), lambda: TestCcDecomp()._rows()),
    (lambda r: m_china._cc_efficiency(r), lambda: TestCcEfficiency()._rows()),
    (lambda r: m_china._cc_iso_compute(r), lambda: TestCcIsoCompute()._rows()),
    (lambda r: m_china._cc_pooled_decomp(r)[0], lambda: TestCcPooledDecomp()._rows()),
], ids=["decomp", "efficiency", "iso_compute", "pooled_decomp"])
def test_cc_fits_decline_under_ten_rows(fn, rows):
    """Each model-level CC fit returns nothing on fewer than ten rows."""
    assert fn(rows()[:9]) is None


class TestCcIsoComputeRate:
    """_cc_iso_compute_rate: one country's ECI/yr at a fixed compute budget."""

    def _rows(self, country="China", n=8, rate=8.0):
        base = datetime(2023, 1, 1)
        rows = []
        for i in range(n):
            t = 0.3 * i
            # FLOP clustered within ±0.4 dex of the median so the band holds.
            lf = 24.6 + (0.1 if i % 2 else -0.1)
            rows.append(_ccrow(base + timedelta(days=round(t * 365.25)), lf,
                               rate * t + 90.0, country=country))
        return rows

    def test_returns_rate_for_dense_country(self):
        rate, n, med = m_china._cc_iso_compute_rate(self._rows(), "China")
        assert rate == pytest.approx(8.0, rel=1e-2)
        assert n == 8
        assert med == pytest.approx(24.6, abs=0.11)

    @pytest.mark.parametrize("n, country", [(5, "China"), (8, "Narnia")],
                             ids=["sparse", "unknown"])
    def test_too_few_rows_for_the_country_returns_none(self, n, country):
        rate, got_n, med = m_china._cc_iso_compute_rate(self._rows(n=n), country)
        assert rate is None and got_n == 0 and med is None


class TestCcQuarterEnds:
    """_cc_quarter_ends: quarter-end dates strictly after start, through end."""

    def test_full_year(self):
        out = m_china._cc_quarter_ends(datetime(2026, 1, 15), datetime(2026, 12, 31))
        assert out == [datetime(2026, 3, 31), datetime(2026, 6, 30),
                       datetime(2026, 9, 30), datetime(2026, 12, 31)]

    def test_start_on_quarter_end_is_exclusive(self):
        out = m_china._cc_quarter_ends(datetime(2026, 3, 31), datetime(2026, 9, 30))
        assert out == [datetime(2026, 6, 30), datetime(2026, 9, 30)]

    def test_empty_when_no_quarter_in_range(self):
        assert m_china._cc_quarter_ends(datetime(2026, 4, 1), datetime(2026, 5, 1)) == []


class TestCcCountryFrontier:
    """_cc_country_frontier: running-max ECI frontier within one country."""

    def _models(self):
        return [
            {"country": "US", "eci_score": 100, "date": datetime(2024, 1, 1),
             "display_name": "a"},
            {"country": "US", "eci_score": 95, "date": datetime(2024, 6, 1),
             "display_name": "b"},          # not a new max → skipped
            {"country": "US", "eci_score": 120, "date": datetime(2024, 9, 1),
             "display_name": "c"},
            {"country": "China", "eci_score": 200, "date": datetime(2024, 3, 1),
             "display_name": "x"},          # other country → excluded
        ]

    def test_running_max_and_country_filter(self):
        fr = m_china._cc_country_frontier(self._models(), "US")
        assert [s for _, s, _ in fr] == [100, 120]
        assert [n for _, _, n in fr] == ["a", "c"]


class TestCcCountryComputeFrontier:
    """_cc_country_compute_frontier: running-max FLOP frontier + growth rate."""

    def test_growth_over_rising_frontier(self):
        base = datetime(2023, 1, 1)
        rows = [
            _ccrow(base, 24.0, 100, country="US", name="m0"),
            _ccrow(base + timedelta(days=365), 23.5, 105, country="US", name="dip"),
            _ccrow(base + timedelta(days=730), 25.0, 120, country="US", name="m2"),
        ]
        pts, g = m_china._cc_country_compute_frontier(rows, "US")
        assert [round(lf, 2) for _, lf, _, _ in pts] == [24.0, 25.0]  # dip skipped
        assert g == pytest.approx(0.5, rel=0.02)  # +1 dex over ~2 yr

    def test_single_point_has_no_slope(self):
        rows = [_ccrow(datetime(2023, 1, 1), 24.0, 100, country="US", name="m0")]
        pts, g = m_china._cc_country_compute_frontier(rows, "US")
        assert len(pts) == 1 and g is None


class TestCcFrontierEciSlope:
    """_cc_frontier_eci_slope: OLS ECI/yr from a cutoff onward."""

    def _fr(self):
        return [
            (datetime(2023, 1, 1), 100, "a"),
            (datetime(2024, 1, 1), 110, "b"),
            (datetime(2025, 1, 1), 120, "c"),
        ]

    def test_slope_from_cutoff(self):
        s = m_china._cc_frontier_eci_slope(self._fr(), datetime(2023, 1, 1))
        assert s == pytest.approx(10.0, rel=0.01)  # +10 ECI/yr

    def test_none_when_cutoff_leaves_under_two(self):
        assert m_china._cc_frontier_eci_slope(self._fr(), datetime(2025, 6, 1)) is None


class TestCcPooledDecomp:
    """_cc_pooled_decomp: joint ECI decomposition over US+China models."""

    def _rows(self, n=12):
        base = datetime(2022, 1, 1)
        flops = [23.0, 24.0, 23.5, 25.0, 24.2, 23.8, 24.9, 23.2, 25.1, 24.4,
                 23.6, 24.7]
        rows = []
        for i in range(n):
            lf = flops[i % len(flops)]
            d = base + timedelta(days=90 * i)
            t = (d - base).days / 365.25
            country = "United States of America" if i % 2 else "China"
            rows.append(_ccrow(d, lf, 3.0 * lf + 5.0 * t, country=country))
        return rows

    def test_recovers_coefficients(self):
        a, b = m_china._cc_pooled_decomp(self._rows())
        assert a == pytest.approx(3.0, abs=1e-6)
        assert b == pytest.approx(5.0, abs=1e-6)

    def test_ignores_other_countries(self):
        rows = self._rows()
        for r in rows:
            r["country"] = "France"       # none in {US, China} → too few
        a, b = m_china._cc_pooled_decomp(rows)
        assert a is None and b is None


class TestCcCnTargetYears:
    """_cc_cn_target_years: China's ETA to a target ECI, from compute + algo."""

    # Deterministic inputs: algo pinned at 10, compute 0.2 OOM/yr × 10 pts/OOM =
    # 2 → 12 ECI/yr, so a 12-point gap is exactly one year before any spread.
    _ARGS = dict(anchor_eci=100.0, target=112.0, algo_lo=10.0, algo_mid=10.0,
                 algo_hi=10.0, a_partial=10.0, g_lo=0.2, g_hi=0.2)

    @pytest.fixture(autouse=True)
    def _seeded(self):
        """The samplers draw from the global np.random: seed it, then restore."""
        state = np.random.get_state()
        np.random.seed(0)
        yield
        np.random.set_state(state)

    def test_central_case_is_gap_over_rate(self):
        # Every range is degenerate here, so this also covers the padding that
        # keeps np.random.triangular from raising on lo == hi.
        y, r = m_china._cc_cn_target_years(pace_lo=1.0, pace_hi=1.0, n=2000, **self._ARGS)
        assert np.all(np.isfinite(y)) and np.all(r > 0)
        assert np.median(r) == pytest.approx(12.0, rel=0.02)
        assert np.median(y) == pytest.approx(1.0, rel=0.05)

    def test_wider_pace_widens_the_band_both_ways(self):
        narrow, _ = m_china._cc_cn_target_years(pace_lo=0.95, pace_hi=1.05, n=4000,
                                           **self._ARGS)
        wide, _ = m_china._cc_cn_target_years(pace_lo=0.6, pace_hi=1.4, n=4000,
                                         **self._ARGS)
        spread = lambda a: np.percentile(a, 90) - np.percentile(a, 10)
        assert spread(wide) > spread(narrow)
        # A slower pace takes *longer*, so the wide band must reach further out.
        assert np.percentile(wide, 90) > np.percentile(narrow, 90)

    def test_release_wait_only_pushes_dates_later(self):
        base, _ = m_china._cc_cn_target_years(pace_lo=1.0, pace_hi=1.0, n=4000,
                                         **self._ARGS)
        waited, _ = m_china._cc_cn_target_years(pace_lo=1.0, pace_hi=1.0, n=4000,
                                           release_gap_days=60.0, **self._ARGS)
        # Exponential(60d) adds ~0.16 yr on average, and can never subtract.
        assert np.median(waited) > np.median(base)
        assert np.mean(waited) == pytest.approx(np.mean(base) + 60 / 365.25, abs=0.03)

    def test_faster_compute_growth_pulls_the_date_in(self):
        args = dict(self._ARGS, g_lo=0.4, g_hi=0.4)
        fast, _ = m_china._cc_cn_target_years(pace_lo=1.0, pace_hi=1.0, n=2000, **args)
        slow, _ = m_china._cc_cn_target_years(pace_lo=1.0, pace_hi=1.0, n=2000,
                                         **self._ARGS)
        assert np.median(fast) < np.median(slow)

    def test_algo_mode_outside_range_is_clamped(self):
        args = dict(self._ARGS, algo_lo=8.0, algo_mid=99.0, algo_hi=12.0)
        _, r = m_china._cc_cn_target_years(pace_lo=1.0, pace_hi=1.0, n=4000, **args)
        # Mode clamps to algo_hi=12, so no sample can exceed the envelope — the
        # widest algo, compute, and pace draws, each including the ±pad the helper
        # adds to the degenerate g and pace ranges.
        assert r.max() <= (12.0 + 10.0 * (0.2 + 0.01)) * 1.05 + 1e-9
        # ...and a mode pinned at the top skews the draw high, not to the middle.
        assert np.median(r) > 0.5 * ((8.0 + 1.9) + (12.0 + 2.1))


class TestCcInnovationAlgoBand:
    def test_band_is_ordered_and_below_the_measured_central(self):
        cc = d_eci.load_eci_compute()
        band = m_china._cc_innovation_algo_band(cc)
        assert band is not None
        lo, hi = band
        assert 0 < lo < hi
        # The indigenous band sits at or below the distillation-inclusive
        # central rate — the premise of the correction.
        assert hi <= m_china._cc_iso_compute(cc)['eci_per_yr'] + 1.0


class TestCcFrontierGradeAlgo:
    def test_time_coefficient_slows_at_the_frontier(self):
        """The surviving distillation fingerprint is one-way: frontier-grade
        models (near-frontier ECI at frontier-scale compute) gain ECI at
        fixed compute well below the pooled fit's rate — followers ride a
        teacher, the frontier cannot. No assertion on a_partial rising: the
        old two-way gradient was an artifact of the ECI tab's Feb-2024
        cutoff auto-admitting every earlier model as near-frontier."""
        cc = d_eci.load_eci_compute()
        eci = d_eci.load_eci_frontier(full_window=True)
        dec = m_china._cc_decomp(cc)
        r = m_china._cc_frontier_grade_algo(cc, eci, margin=5.0)
        assert r is not None, "margin 5 too thin to fit"
        assert r['b_time'] < dec['b_time']
        pure = m_china._cc_pure_innovation_band(cc, eci)
        assert pure is not None and pure[0] < pure[1], "pure-innovation band collapsed"

    def test_flop_screen_drops_the_low_compute_distillers(self):
        """Without the compute screen the 'can't-distill' subset admits the
        models nearest the frontier at the least compute — the heaviest
        distillers — and its time coefficient drifts up toward the pooled
        fit's. The screen must both admit extra rows and slow the fit."""
        cc = d_eci.load_eci_compute()
        eci = d_eci.load_eci_frontier(full_window=True)
        tight = m_china._cc_frontier_grade_algo(cc, eci, margin=5.0)
        loose = m_china._cc_frontier_grade_algo(cc, eci, margin=5.0, flop_margin=99.0)
        assert tight is not None and loose is not None
        assert loose['n'] > tight['n']
        assert loose['b_time'] > tight['b_time']

    def test_rows_before_the_frontier_series_are_dropped_not_admitted(self):
        """A cc row predating eci_all's coverage has no frontier to compare
        against; it must be excluded from the refit, never auto-admitted as
        near-frontier (the old behavior, via the frontier-of-zero fallback)."""
        base = datetime(2025, 1, 1)
        eci = [{'date': base + timedelta(days=30 * i), 'eci_score': 100.0 + i}
               for i in range(12)]
        good = [{'date': base + timedelta(days=30 * i), 'eci': 100.0 + i,
                 'log10_flop': 25.0 + 0.05 * i} for i in range(12)]
        early = [{'date': base - timedelta(days=600 - 30 * i), 'eci': 50.0,
                  'log10_flop': 24.0} for i in range(12)]
        r = m_china._cc_frontier_grade_algo(early + good, eci, margin=5.0)
        assert r is not None and r['n'] == len(good)


class TestCcRateCalibration:
    def test_scales_a_build_up_rate_to_the_observed_slope(self):
        """A calibrated rate reproduces the frontier's own since-2024 slope,
        so a projected line fits its history; no data leaves it unscaled."""
        base = m_china._CC_CALIB_SINCE
        fr = [(base + timedelta(days=90 * i), 140.0 + 15.0 * 90 * i / 365.25, "m")
              for i in range(8)]
        k = m_china._cc_rate_calibration(fr, 12.0)
        assert k * 12.0 == pytest.approx(15.0, rel=1e-6)
        assert m_china._cc_rate_calibration(fr[:1], 12.0) == 1.0
        assert m_china._cc_rate_calibration(fr, 0.0) == 1.0

    def test_live_us_build_up_under_runs_its_frontier(self):
        """The case the calibration exists for: on live data the US build-up
        rate falls short of the observed slope. Retarget if a refresh flips it."""
        eci_all = d_eci.load_eci_frontier(mtime=d_eci._eci_mtime())
        us_fr = m_china._cc_country_frontier(eci_all, 'United States of America')
        rows = d_eci.load_eci_compute(mtime=d_eci._eci_mtime())
        fgm = m_china._cc_frontier_grade_algo(
            rows, d_eci.load_eci_frontier(mtime=d_eci._eci_mtime(), full_window=True))
        _, lo, hi = m_china._cc_us_compute_band(datetime.now(), datetime(2029, 12, 31))
        k = m_china._cc_rate_calibration(
            us_fr, fgm['b_time'] + fgm['a_partial'] * 0.5 * (lo + hi))
        assert k > 1.0


class TestCcComputeVsUs:
    """China's installed compute by channel beside the US's, year by year:
    China's is the by-source chart's stock, the US's the Pacing tab's."""

    def test_rows_are_the_mix_and_pacings_us(self):
        today = datetime(2026, 11, 11)
        rows = m_china._cc_compute_vs_us(today)
        data = m_china_sources.load_china_compute_sources(m_china_sources._cn_src_mtime())
        stock = {**data["stock"], **m_china_sources._cn_src_projection(data)["stock"]}
        assert [r[0] for r in rows] == list(stock)
        for y, cn, us in rows:
            assert cn == {k: stock[y][k][0] for k, _l, _c in m_china_sources._CN_SOURCES}
            t = (datetime(int(y), 12, 31) - today).days / 365.25
            assert us == pytest.approx(float(m_china._pc_us_installed(today, np.array([t]))[0]))
            assert us > sum(cn.values())


class TestCcCnDrivers:
    """The China tab's breakdown of China's ECI gain by source: each period's
    parts add to its total, compute's chip split adds to compute, and the
    projected bars average the middle of the run."""

    @staticmethod
    def _cn():
        years = np.linspace(0.0, 5.0, 61)
        n = 50
        scale = np.linspace(0.5, 1.5, n)[:, None] * years[None, :]
        src = {"Compute": 1.0 * scale, "Own research": 3.0 * scale,
               "Distillation": 2.0 * scale, "US software leaked": 1.5 * scale,
               "US software stolen": 0 * scale, "Weights stolen": 0 * scale,
               "Early trend floor": 0 * scale}
        level = np.full(n, 150.0)
        return {"years": years, "level": level, "sources": src,
                "paths": level[:, None] + sum(src.values()),
                "cal": {"ch": {"obs": 15.0, "compute": 3.0, "innovation": 4.0,
                               "diffusion": 4.0, "distillation": 4.0}}}

    def test_parts_add_up_and_compute_splits_by_channel(self):
        today = datetime(2026, 11, 11)
        rows = m_china._cc_cn_drivers(self._cn(), today, [datetime(2027, 12, 31),
                                                     datetime(2035, 12, 31)])
        assert [r[0] for r in rows][1:] == ["Today–end-2027 (takeoff)"]
        chans = [k for k, _l, _c in m_china_sources._CN_SOURCES]
        t = (today - m_china._CC_CALIB_SINCE).days / 365.25
        for i, (_lab, d, tot) in enumerate(rows):
            assert sum(d.values()) == pytest.approx(tot, rel=1e-9)
            assert all(d[k] > 0 for k in chans)
            if i == 0:
                assert tot == pytest.approx(15.0 * t)
                assert sum(d[k] for k in chans) == pytest.approx(3.0 * t)
        # The middle of the run: the scenarios around the median, scale ~1.
        u = rows[1][1]
        assert u["own"] / sum(u[k] for k in chans) == pytest.approx(3.0, rel=1e-9)

    def test_a_chip_cut_today_is_the_same_all_day(self, monkeypatch):
        """The counterfactual's inputs to China's takeoff do not move with the
        clock time, so a rerun hits `_cn_tk_simulate`'s cache."""
        years = np.linspace(0.0, 4.0, 49)
        run = {"result": {"workflow_progress": {"years": years}}}
        _patch_everywhere(monkeypatch, "_cn_tk_run", lambda today, run, pacing: pacing)
        oom = np.array([0.5, 0.25])
        seen = []
        for hour in (9, 17):
            pc = t_china_takeoff._cc_cn_chip_counterfactual(datetime(2026, 11, 11, hour, 3, 7), run,
                                               {"smug_cut": 1.0})
            seen.append((pc["experiment_offset"], pc["compute_rate"](years, oom)))
        assert np.array_equal(seen[0][0], seen[1][0])
        assert np.array_equal(seen[0][1], seen[1][1])
        assert seen[0][0].min() < 0          # the cut does lower China's compute

    def test_a_lost_stock_stalls_training_growth_until_made_up(self):
        years = np.linspace(0.0, 4.0, 49)
        log_r = np.where(years >= 0.5, np.log(0.1), 0.0)     # lose 1 OOM at 6 months
        g = m_china._cc_cn_setback_rate(years, log_r)(years, np.array([0.5, 0.25]))
        assert g[0, 2] == pytest.approx(0.5) and g[1, 2] == pytest.approx(0.25)
        stalled = (years > 0.6) & (years < 2.4)     # 0.5 OOM/yr takes 2 years
        assert np.all(g[0, stalled] < 1e-9) and g[0, -1] == pytest.approx(0.5)
        assert np.all(g[1, (years > 0.6) & (years < 3.9)] < 1e-9)   # 4 years at 0.25
        assert np.all(g >= 0)

    def test_chips_added_spread_each_years_flow_over_it(self):
        a = m_china._cc_cn_chips_added(datetime(2025, 1, 1), datetime(2026, 1, 1))
        flow = m_china_sources.load_china_compute_sources(m_china_sources._cn_src_mtime())["flow"]["2025"]
        for k, v in a.items():
            assert v == pytest.approx(flow[k][0], rel=1e-9)
        half = m_china._cc_cn_chips_added(datetime(2025, 1, 1), datetime(2025, 7, 2))
        assert half["domestic"] == pytest.approx(0.5 * flow["domestic"][0], rel=0.01)


class TestCcCnChannels:
    def test_channels_sum_to_the_observed_slope_and_feed_the_sim(self):
        """The China tab and the Pacing sim share one split of China's
        growth: the channels add to its observed slope, and the sim's
        bands, re-centred on them, start China at that slope."""
        rows = d_eci.load_eci_compute(mtime=d_eci._eci_mtime())
        eci_all = d_eci.load_eci_frontier(mtime=d_eci._eci_mtime())
        cn_fr = m_china._cc_country_frontier(eci_all, 'China')
        fgm = m_china._cc_frontier_grade_algo(
            rows, d_eci.load_eci_frontier(mtime=d_eci._eci_mtime(), full_window=True))
        ch = m_china._cc_cn_channels(rows, cn_fr, fgm['a_partial'])
        parts = (ch['compute'] + ch['innovation'] + ch['diffusion']
                 + ch['distillation'])
        assert parts == pytest.approx(ch['obs'], abs=1e-9)
        assert ch['distillation'] > 0 and ch['diffusion'] > 0
        np.random.seed(0)
        _, grid, traj = m_china._cc_cn_crossing_sim(
            150.0, 1e9, us_anchor=1e6, us_rate=0.0, a_partial=fgm['a_partial'],
            g_lo=m_datacenters._CC_CN_COMPUTE_LO, g_hi=m_datacenters._CC_CN_COMPUTE_HI,
            algo_lo=ch['algo'][0], algo_mid=ch['algo'][1], algo_hi=ch['algo'][2],
            inno_lo=ch['inno'][0], inno_hi=ch['inno'][1],
            pure_lo=ch['pure'][0], pure_hi=ch['pure'][1],
            pace_lo=1.0, pace_hi=1.0, horizon_yrs=1.0, n=4000)
        # The sim starts China at its observed slope less the compute
        # slowdown: forward growth (the band) under the window's.
        first_month = (traj[:, 1] - 150.0).mean() / grid[1]
        assert ch['compute_fwd'] < ch['compute']
        assert first_month == pytest.approx(
            ch['obs'] - ch['compute'] + ch['compute_fwd'], abs=0.3)


class TestCcCrossingBacktest:
    def test_level_noise_brings_the_80pct_band_near_80pct(self):
        """Rolling origins over China's 2025-26 releases: the crossing sim's
        paths cover about 80% of later releases inside their 80% band with
        `_cc_frontier_level_sd`, and far fewer from the rate spread alone."""
        rows = d_eci.load_eci_compute(mtime=d_eci._eci_mtime())
        eci_all = d_eci.load_eci_frontier(mtime=d_eci._eci_mtime())
        cn_fr = m_china._cc_country_frontier(eci_all, 'China')
        us_fr = m_china._cc_country_frontier(eci_all, 'United States of America')
        fgm = m_china._cc_frontier_grade_algo(
            rows, d_eci.load_eci_frontier(mtime=d_eci._eci_mtime(), full_window=True))
        us_algo, _, _ = m_china._cc_iso_compute_rate(rows, 'United States of America')
        cn_algo, _, _ = m_china._cc_iso_compute_rate(rows, 'China')
        inno = m_china._cc_innovation_algo_band(rows)
        a, g_lo, g_hi = fgm['a_partial'], m_datacenters._CC_CN_COMPUTE_LO, m_datacenters._CC_CN_COMPUTE_HI
        _, ug_lo, ug_hi = m_china._cc_us_compute_band(datetime.now(), datetime(2029, 12, 31))
        us_rate = (m_china._cc_rate_calibration(us_fr, fgm['b_time'] + a * 0.5 * (ug_lo + ug_hi))
                   * (fgm['b_time'] + a * 0.5 * (ug_lo + ug_hi)))
        pace_lo, pace_hi, _ = m_china._cc_cn_pace_band(cn_fr, cn_algo + a * 0.5 * (g_lo + g_hi))
        gap_d = m_china._cc_release_gap_days(cn_fr, since=datetime.now() - timedelta(days=730))

        def best_at(fr, d):
            return max(s for dd, s, n in fr if dd <= d)

        def coverage(level_sd):
            inside = total = 0
            origins = [datetime(2025, 1, 1)] + [d for d, s, n in cn_fr
                                                if d.year >= 2025][:-2]
            for d0 in origins:
                np.random.seed(0)
                _, grid, traj = m_china._cc_cn_crossing_sim(
                    best_at(cn_fr, d0), 1e9, us_anchor=best_at(us_fr, d0),
                    us_rate=us_rate, a_partial=a, g_lo=g_lo, g_hi=g_hi,
                    algo_lo=min(us_algo, cn_algo), algo_mid=cn_algo,
                    algo_hi=max(us_algo, cn_algo), inno_lo=inno[0],
                    inno_hi=inno[1], pace_lo=pace_lo, pace_hi=pace_hi,
                    horizon_yrs=2.0, n=2000, level_sd=level_sd,
                    level_ramp_yrs=gap_d / 365.25)
                p10, p90 = (np.percentile(traj, q, axis=0) for q in (10, 90))
                for d, s, n in cn_fr:
                    if d > d0:
                        t = (d - d0).days / 365.25
                        total += 1
                        inside += np.interp(t, grid, p10) <= s <= np.interp(t, grid, p90)
            return inside / total

        assert coverage(0.0) < 0.4
        assert 0.65 <= coverage(m_china._cc_frontier_level_sd(cn_fr)) <= 0.95

        # Dates, as the catch-up card reports them: from each origin, the
        # date China first reached each later release's level should land
        # inside the 80% crossing range about 80% of the time, with misses
        # on both sides. A release wait on top skews it late.
        def date_coverage(wait):
            inside = early = late = 0
            origins = [datetime(2025, 1, 1)] + [d for d, s, n in cn_fr
                                                if d.year >= 2025][:-1]
            for d0 in origins:
                c0 = best_at(cn_fr, d0)
                for d_hit, target in [(d, s) for d, s, n in cn_fr
                                      if d > d0 and s > c0]:
                    np.random.seed(0)
                    yrs, _, _ = m_china._cc_cn_crossing_sim(
                        c0, target, us_anchor=best_at(us_fr, d0),
                        us_rate=us_rate, a_partial=a, g_lo=g_lo, g_hi=g_hi,
                        algo_lo=min(us_algo, cn_algo), algo_mid=cn_algo,
                        algo_hi=max(us_algo, cn_algo), inno_lo=inno[0],
                        inno_hi=inno[1], pace_lo=pace_lo, pace_hi=pace_hi,
                        horizon_yrs=3.0, n=800,
                        release_gap_days=gap_d if wait else None,
                        level_sd=m_china._cc_frontier_level_sd(cn_fr),
                        level_ramp_yrs=gap_d / 365.25)
                    lo, hi = np.percentile(yrs[np.isfinite(yrs)], [10, 90])
                    t = (d_hit - d0).days / 365.25
                    early += t < lo
                    late += t > hi
                    inside += lo <= t <= hi
            return inside / (inside + early + late), early, late

        cov, early, late = date_coverage(wait=False)
        assert 0.65 <= cov <= 0.95 and early > 0 and late > 0
        _, early_w, late_w = date_coverage(wait=True)
        assert early_w > 2 * late_w


class TestCcCnLevelOffset:
    def test_recovers_a_constructed_level_premium(self):
        base = datetime(2024, 6, 1)
        rows = []
        for i in range(12):
            d = base + timedelta(days=60 * i)
            fl = 24.3 if i % 2 else 24.7
            rows.append({'date': d, 'country': 'United States of America',
                         'eci': 100.0 + 12.0 * (d - base).days / 365.25,
                         'log10_flop': fl})
            rows.append({'date': d, 'country': 'China',
                         'eci': 106.0 + 12.0 * (d - base).days / 365.25,
                         'log10_flop': fl})
        off, n = m_china._cc_cn_level_offset(rows)
        assert n == 24
        assert off == pytest.approx(6.0, abs=0.2)

    def test_live_offset_is_a_positive_level_in_points(self):
        """The measured distillation edge quoted in the CC control caption
        and the Pacing distillation checkbox: China sits a few ECI above US
        models at matched compute and date. If an Epoch refresh pushes it
        out of this range, re-check the captions before loosening."""
        lvl = m_china._cc_cn_level_offset(d_eci.load_eci_compute())
        assert lvl is not None
        off, n = lvl
        assert n >= 20
        assert 0.0 < off < 12.0


class TestCcCnPaceBand:
    def test_degenerate_input_falls_back(self):
        lo, hi, obs = m_china._cc_cn_pace_band([], 14.0)
        assert (lo, hi, obs) == (0.85, 1.15, None)


class TestCcFrontierAnchor:
    """A projection starts from the newest record blended with the previous
    one carried to its date on trend, spread across the two."""

    @staticmethod
    def _fr(*pts):
        return [(datetime(2026, m, 1), s, f"m{m}") for m, s in pts]

    def test_a_near_flat_record_keeps_part_of_the_trend_since(self):
        # 1 ECI a month on trend, then a record a hair above the last.
        fr = self._fr((1, 150.0), (3, 152.0), (5, 154.0), (6, 155.0),
                      (9, 155.5))
        d, mid, half, name = m_china._cc_frontier_anchor(fr)
        rate = m_china._cc_frontier_eci_slope(fr, m_china._CC_CALIB_SINCE)
        carried = 155.0 + rate * (fr[-1][0] - fr[-2][0]).days / 365.25
        assert (d, name) == (fr[-1][0], "m9")
        assert mid == pytest.approx(0.5 * (155.5 + carried))
        assert 155.5 < mid < carried
        assert half == pytest.approx(0.5 * (carried - 155.5))

    def test_a_jump_above_trend_is_pulled_back_halfway(self):
        fr = self._fr((1, 150.0), (3, 152.0), (5, 154.0), (6, 160.0))
        _, mid, half, _ = m_china._cc_frontier_anchor(fr)
        assert mid < 160.0 and mid + half == pytest.approx(160.0)

    def test_one_record_is_its_own_anchor(self):
        assert m_china._cc_frontier_anchor(self._fr((1, 150.0))) == (
            datetime(2026, 1, 1), 150.0, 0.0, "m1")


class TestCcCnCrossingSim:
    KW = dict(a_partial=8.0, g_lo=0.15, g_hi=0.30, algo_lo=11.0,
              algo_mid=12.5, algo_hi=13.0, pace_lo=0.9, pace_hi=1.1, n=4000)

    @pytest.fixture(autouse=True)
    def _seeded(self):
        """The samplers draw from the global np.random: seed it, then restore."""
        state = np.random.get_state()
        np.random.seed(0)
        yield
        np.random.set_state(state)

    def test_distil_saturated_matches_constant_rate(self):
        # With the US pulling away (gap/gap0 >= 1 throughout) the decay never
        # binds and the sim reduces to the constant-rate sampler.
        y_sim, _, _ = m_china._cc_cn_crossing_sim(
            150.0, 160.0, us_anchor=165.0, us_rate=25.0,
            inno_lo=3.0, inno_hi=4.0, **self.KW)
        y_const, _ = m_china._cc_cn_target_years(
            150.0, 160.0, 11.0, 12.5, 13.0, 8.0, 0.15, 0.30,
            pace_lo=0.9, pace_hi=1.1, n=4000)
        assert abs(np.nanmedian(y_sim) - np.nanmedian(y_const)) < 0.15

    def test_pause_is_slower_for_the_same_bar(self):
        # Frozen US: the gap dries up en route, distillation decays to the
        # indigenous rate, and the same bar takes longer to cross.
        y_pause, _, _ = m_china._cc_cn_crossing_sim(
            150.0, 160.0, us_anchor=160.0, us_rate=0.0,
            inno_lo=3.0, inno_hi=4.0, **self.KW)
        y_move, _, _ = m_china._cc_cn_crossing_sim(
            150.0, 160.0, us_anchor=160.0, us_rate=15.0,
            inno_lo=3.0, inno_hi=4.0, **self.KW)
        assert np.nanmedian(y_pause) > np.nanmedian(y_move)

    def test_already_there_crosses_immediately(self):
        y, _, _ = m_china._cc_cn_crossing_sim(
            150.0, 149.0, us_anchor=160.0, us_rate=0.0,
            inno_lo=3.0, inno_hi=4.0, **self.KW)
        assert np.nanmedian(y) <= 1.0 / 12.0 + 1e-9

    def test_anchor_spread_widens_the_start_and_keeps_channels_summing(self):
        chan = {}
        _, _, traj = m_china._cc_cn_crossing_sim(
            150.0, 170.0, us_anchor=165.0, us_rate=15.0, inno_lo=3.0,
            inno_hi=4.0, anchor_spread=1.5, channels=chan, **self.KW)
        assert traj[:, 0].min() >= 148.5 and traj[:, 0].max() <= 151.5
        assert np.median(traj[:, 0]) == pytest.approx(150.0, abs=0.1)
        total = sum(chan[k] for k in chan if k != 'compute_domestic')
        assert np.allclose(total, traj - 150.0)

    def test_pause_to_frozen_bar_lands_after_161_with_us_moving(self):
        """The tab-level ordering on live data: the Pacing tab's pause panel (frozen
        US best, distillation drying up) must cross later than the CC section's
        161 bar (US moving, distillation active) — same anchor, same pace band."""
        cc = d_eci.load_eci_compute()
        eci = d_eci.load_eci_frontier()
        us_fr = m_china._cc_country_frontier(eci, 'United States of America')
        cn_fr = m_china._cc_country_frontier(eci, 'China')
        us_best = max(us_fr, key=lambda x: x[1])
        cn_best = max(cn_fr, key=lambda x: x[1])
        target = us_best[1] - 1.0     # about where the US frontier is now
        assert cn_best[1] < target, "China already past today's US frontier"
        a_partial, b_algo = m_china._cc_pooled_decomp(cc)
        us_algo, _, _ = m_china._cc_iso_compute_rate(cc, 'United States of America')
        cn_algo, _, _ = m_china._cc_iso_compute_rate(cc, 'China')
        inno = m_china._cc_innovation_algo_band(cc)
        a_lo, a_hi = min(us_algo, cn_algo), max(us_algo, cn_algo)
        g_mid = 0.5 * (m_datacenters._CC_CN_COMPUTE_LO + m_datacenters._CC_CN_COMPUTE_HI)
        pace_lo, pace_hi, _ = m_china._cc_cn_pace_band(cn_fr, cn_algo + a_partial * g_mid)
        kw = dict(a_partial=a_partial, g_lo=m_datacenters._CC_CN_COMPUTE_LO,
                  g_hi=m_datacenters._CC_CN_COMPUTE_HI, algo_lo=a_lo, algo_mid=cn_algo,
                  algo_hi=a_hi, inno_lo=inno[0], inno_hi=inno[1],
                  pace_lo=pace_lo, pace_hi=pace_hi, n=4000)
        y_cc, _, _ = m_china._cc_cn_crossing_sim(
            cn_best[1], target, us_anchor=us_best[1],
            us_rate=15.0, **kw)
        y_pause, _, _ = m_china._cc_cn_crossing_sim(
            cn_best[1], us_best[1], us_anchor=us_best[1], us_rate=0.0, **kw)
        assert np.nanmedian(y_pause) >= np.nanmedian(y_cc)

    def test_diffusion_decay_slows_a_pause(self):
        """With a pause, splitting the no-distillation band into diffusion
        (drying up on the publication clock) and innovation makes the same
        crossing later than treating it all as never-decaying."""
        common = dict(self.KW, inno_lo=8.0, inno_hi=10.0)
        y_two, _, _ = m_china._cc_cn_crossing_sim(
            150.0, 160.0, us_anchor=160.0, us_rate=0.0, **common)
        y_three, _, _ = m_china._cc_cn_crossing_sim(
            150.0, 160.0, us_anchor=160.0, us_rate=0.0,
            pure_lo=3.0, pure_hi=4.0, t_pause=0.0, **common)
        assert np.nanmedian(y_three) > np.nanmedian(y_two)

    def test_diffusion_split_is_inert_without_a_pause(self):
        """t_pause=None keeps D(t)=1, so the three-channel law reduces to the
        two-channel one whatever the pure band says."""
        common = dict(self.KW, inno_lo=8.0, inno_hi=10.0)
        y_two, _, _ = m_china._cc_cn_crossing_sim(
            150.0, 160.0, us_anchor=165.0, us_rate=15.0, **common)
        y_three, _, _ = m_china._cc_cn_crossing_sim(
            150.0, 160.0, us_anchor=165.0, us_rate=15.0,
            pure_lo=3.0, pure_hi=4.0, **common)
        assert abs(np.nanmedian(y_three) - np.nanmedian(y_two)) < 0.06

    def test_crossing_is_later_for_a_higher_pause_bar(self):
        """us_pause_level: the US climbs to the bar then freezes; a higher
        bar means a longer climb and a later Chinese crossing."""
        y_lo, _, _ = m_china._cc_cn_crossing_sim(
            150.0, 158.0, us_anchor=158.0, us_rate=15.0, us_pause_level=158.0,
            inno_lo=3.0, inno_hi=4.0, **self.KW)
        y_hi, _, _ = m_china._cc_cn_crossing_sim(
            150.0, 165.0, us_anchor=158.0, us_rate=15.0, us_pause_level=165.0,
            inno_lo=3.0, inno_hi=4.0, **self.KW)
        assert np.nanmedian(y_hi) > np.nanmedian(y_lo)

    def test_traj_is_nondecreasing(self):
        _, grid, traj = m_china._cc_cn_crossing_sim(
            150.0, 160.0, us_anchor=160.0, us_rate=0.0,
            inno_lo=3.0, inno_hi=4.0, **self.KW)
        assert traj.shape == (self.KW['n'], len(grid))
        assert (np.diff(traj, axis=1) >= -1e-9).all()

    # With the US holding the gap wide (where gap decay never bites):
    # t_dist_stop cuts the teacher channel; comp_dead zeroes the compute term
    # inside its window (a level setback being regrown); a dist_teacher below
    # the bar dries distillation before the crossing.
    @pytest.mark.parametrize("lever", [
        dict(t_dist_stop=0.0), dict(comp_dead=(0.0, 50.0)),
        dict(dist_teacher=152.0)],
        ids=["dist_stop", "comp_dead", "teacher_withheld"])
    def test_lever_slows_the_crossing(self, lever):
        common = dict(self.KW, inno_lo=8.0, inno_hi=10.0,
                      us_anchor=165.0, us_rate=25.0)
        y_on, _, _ = m_china._cc_cn_crossing_sim(150.0, 160.0, **common)
        y_off, _, _ = m_china._cc_cn_crossing_sim(150.0, 160.0, **lever, **common)
        assert np.nanmedian(y_off) > np.nanmedian(y_on)

    # The same levers dated past the horizon, or a teacher above the US level.
    @pytest.mark.parametrize("lever", [
        dict(t_dist_stop=50.0), dict(comp_dead=(40.0, 50.0)),
        dict(dist_teacher=1e9)],
        ids=["dist_stop", "comp_dead", "teacher_withheld"])
    def test_lever_out_of_reach_is_inert(self, lever):
        common = dict(self.KW, inno_lo=8.0, inno_hi=10.0,
                      us_anchor=165.0, us_rate=25.0)
        y_none, _, _ = m_china._cc_cn_crossing_sim(150.0, 160.0, **common)
        y_far, _, _ = m_china._cc_cn_crossing_sim(150.0, 160.0, **lever, **common)
        assert abs(np.nanmedian(y_far) - np.nanmedian(y_none)) < 0.06

    def test_defense_schedule_only_ever_slows_china(self):
        """A schedule that keeps the whole channel reproduces no schedule
        exactly, and a faster one never brings the crossing sooner."""
        common = dict(self.KW, inno_lo=8.0, inno_hi=10.0,
                      us_anchor=165.0, us_rate=25.0)

        def run(sched):
            np.random.seed(0)
            return m_china._cc_cn_crossing_sim(150.0, 160.0, dist_sched=sched,
                                          **common)[0]
        none = run(None)
        np.testing.assert_array_equal(run(lambda t: 1.0), none)
        slow = run(lambda t: m_pacing._pc_sec_keep(t, 0.0, 0.5, 2.0))
        fast = run(lambda t: m_pacing._pc_sec_keep(t, 0.0, 0.5, 0.5))
        assert (np.nan_to_num(slow, nan=99) >= np.nan_to_num(none, nan=99)
                - 1e-12).all()
        assert (np.nan_to_num(fast, nan=99) >= np.nan_to_num(slow, nan=99)
                - 1e-12).all()
        assert np.nanmedian(fast) > np.nanmedian(none)

    def test_theft_only_ever_helps_china(self):
        """Software theft with nothing compromised and no reallocation is
        no theft at all; real theft, of software or weights, never brings
        the crossing later, and a weight theft at the start lifts China to
        the US level at once."""
        common = dict(self.KW, inno_lo=8.0, inno_hi=10.0,
                      us_anchor=165.0, us_rate=25.0)

        def run(**kw):
            np.random.seed(0)
            return m_china._cc_cn_crossing_sim(150.0, 160.0, **kw, **common)
        none = run()[0]
        np.testing.assert_array_equal(
            run(theft_soft=(0.0, 0.0, 5.0, 0.0, 0.5))[0], none)
        later = lambda a, b: (np.nan_to_num(a, nan=99)
                              <= np.nan_to_num(b, nan=99) + 1e-12).all()
        soft = run(theft_soft=(0.5, 1.0, 5.0, 4.0, 0.5))[0]
        assert later(soft, none) and np.nanmedian(soft) < np.nanmedian(none)
        assert later(run(theft_weights=(1.0, False))[0], none)
        _, grid, traj = run(theft_weights=(0.0, False))
        assert (traj[:, 1] >= 165.0 - 1e-9).all()

    def test_defenses_shrink_software_theft(self):
        """A schedule that keeps everything is no schedule; tightening one
        never brings the crossing sooner and does slow a thief."""
        common = dict(self.KW, inno_lo=8.0, inno_hi=10.0,
                      us_anchor=165.0, us_rate=25.0)
        theft = (0.5, 1.0, 5.0, 4.0, 0.5)

        def run(*sched):
            np.random.seed(0)
            return m_china._cc_cn_crossing_sim(150.0, 160.0,
                                          theft_soft=theft + sched,
                                          **common)[0]
        bare = run()
        np.testing.assert_array_equal(run(lambda t: 1.0), bare)
        held = run(lambda t: m_pacing._pc_sec_keep(t, 0.0, 0.5, 0.5))
        assert (np.nan_to_num(held, nan=99)
                >= np.nan_to_num(bare, nan=99) - 1e-12).all()
        assert np.nanmedian(held) > np.nanmedian(bare)

    def test_stolen_software_lands_with_the_leak(self):
        """Stolen software adds to the diffusion channel, one US-software
        row; stolen weights get a theft channel only when on; the channels
        still sum to the path."""
        kw = dict(self.KW, inno_lo=8.0, inno_hi=10.0, us_anchor=165.0,
                  us_rate=25.0)
        soft = (0.5, 1.0, 5.0, 4.0, 0.5)
        runs = {}
        for name, extra in (("none", {}), ("soft", {"theft_soft": soft}),
                            ("both", {"theft_soft": soft,
                                      "theft_weights": (2.0, False)})):
            chan = {}
            np.random.seed(0)
            _, _, traj = m_china._cc_cn_crossing_sim(150.0, 160.0, channels=chan,
                                                **extra, **kw)
            total = sum(chan[k] for k in chan if k != 'compute_domestic')
            np.testing.assert_allclose(total, traj - 150.0, atol=1e-9)
            runs[name] = chan
        assert 'theft' not in runs["soft"]
        assert (runs["soft"]['diffusion'][:, -1]
                > runs["none"]['diffusion'][:, -1]).all()
        assert (runs["both"]['theft'][:, -1] > 0).all()

    def test_comp_slow_only_bites_after_its_cut(self):
        """comp_slow drops the compute term from t_cut on: cutting at t=0 is
        the same as sampling the slow band throughout, and a cut past the
        horizon is inert."""
        common = dict(self.KW, inno_lo=8.0, inno_hi=10.0,
                      us_anchor=165.0, us_rate=25.0)
        slow = np.full(self.KW['n'], self.KW['a_partial'] * 0.05)
        y_none, _, _ = m_china._cc_cn_crossing_sim(150.0, 160.0, **common)
        y_now, _, _ = m_china._cc_cn_crossing_sim(
            150.0, 160.0, comp_slow=(0.0, slow), **common)
        y_late, _, _ = m_china._cc_cn_crossing_sim(
            150.0, 160.0, comp_slow=(50.0, slow), **common)
        assert np.nanmedian(y_now) > np.nanmedian(y_none)
        assert abs(np.nanmedian(y_late) - np.nanmedian(y_none)) < 0.06
        y_mid, _, _ = m_china._cc_cn_crossing_sim(
            150.0, 160.0, comp_slow=(0.5, slow), **common)
        assert np.nanmedian(y_none) <= np.nanmedian(y_mid) + 0.06
        assert np.nanmedian(y_mid) <= np.nanmedian(y_now) + 0.06
        # A third entry keeps that share of each sample's own term: all of it
        # and nothing added is no change.
        n = self.KW['n']
        y_keep, _, _ = m_china._cc_cn_crossing_sim(
            150.0, 160.0, comp_slow=(0.0, np.zeros(n), np.ones(n)), **common)
        assert abs(np.nanmedian(y_keep) - np.nanmedian(y_none)) < 0.06


class TestCcReleaseGapDays:
    """_cc_release_gap_days: how often a frontier actually steps up."""

    def _fr(self):
        base = datetime(2025, 1, 1)
        return [(base + timedelta(days=d), 100 + i, f"m{i}")
                for i, d in enumerate((0, 30, 60, 120))]   # gaps 30, 30, 60

    def test_median_gap(self):
        assert m_china._cc_release_gap_days(self._fr()) == pytest.approx(30.0)

    def test_since_filters_old_releases(self):
        # Keeps only the last two points → a single 60-day gap, but that is under
        # the three-point floor, so it declines to guess.
        assert m_china._cc_release_gap_days(self._fr(), since=datetime(2025, 3, 1)) is None

    def test_too_few_points(self):
        assert m_china._cc_release_gap_days(self._fr()[:2]) is None


class TestEciMonthsBehind:
    """_eci_months_behind: months a score lags the US ECI trend."""

    def test_behind_the_trend(self):
        base = datetime(2023, 1, 1)
        us_fr = [(base, 100, "a"),
                 (base + timedelta(days=365), 110, "b")]  # +10 ECI/yr
        # Score 100 evaluated a year after the US hit it → ~12 months behind.
        months = m_china._eci_months_behind(us_fr, 100, base + timedelta(days=365))
        assert months == pytest.approx(12.0, rel=0.02)

    def test_declining_trend_is_nan(self):
        # A flat-or-declining US trend has no forward crossing → NaN.
        base = datetime(2023, 1, 1)
        declining = [(base, 110, "a"), (base + timedelta(days=365), 100, "b")]
        assert np.isnan(m_china._eci_months_behind(declining, 100, base))


class TestTabChips:
    """The style block hides the chips of the tabs under *More*; its hardcoded
    nth-child cutoff must sit one past `_TAB_MAIN_N`."""

    def test_css_cutoff_matches_main_count(self):
        src = _app_source()
        assert f':nth-child(n+{tab_names._TAB_MAIN_N + 1})' in src
        assert "METR Horizon" in tab_names._TAB_OPTIONS[tab_names._TAB_MAIN_N:]


class TestRsi:
    """CoBench, the RSI tab's only feed."""

    def test_slugs_round_trip(self):
        assert tab_names._TAB_OPTIONS[tab_names._TAB_SLUG["takeoff"]] == "Takeoff"
        assert "RSI" not in tab_names._TAB_OPTIONS
        assert set(tab_names._TAB_SLUG) == set(tab_names._SLUG_FOR_TAB.values())

    def test_defaults_and_url_tracking_cover_the_widgets(self):
        keys, defaults = url_state._all_tracked()
        for k in m_rsi_evidence._RSI_RESET_KEYS:
            assert k in keys
        assert set(m_rsi_evidence._RSI_DEFAULTS) <= set(m_rsi_evidence._RSI_RESET_KEYS)
        for k, v in m_rsi_evidence._RSI_DEFAULTS.items():
            assert defaults[k] == v

    def test_loader_sorts_and_flags_running_max(self):
        rows = d_rsi.load_rsi_data()
        assert [m['name'] for m in rows] == [
            "Claude Opus 4.6", "Claude Mythos Preview",
            "Claude Mythos 5", "Model 2 (internal)",
            "Claude Opus 5", "Claude Mythos 5.1"]
        assert [m['date'] for m in rows] == sorted(m['date'] for m in rows)
        best = -float('inf')
        for m in rows:
            assert m['is_frontier'] == (m['cobench'] > best)
            best = max(best, m['cobench'])

    def test_unknown_dates_render_with_a_tilde(self):
        by_name = {m['name']: m for m in d_rsi.load_rsi_data()}
        assert d_rsi._rsi_date_label(by_name["Claude Opus 4.6"]) == "Feb 05, 2026"
        assert d_rsi._rsi_date_label(by_name["Claude Mythos 5"]) == "Jun 09, 2026"
        assert d_rsi._rsi_date_label(by_name["Claude Mythos Preview"]) == "~Apr 07, 2026"
        assert d_rsi._rsi_date_label(by_name["Model 2 (internal)"], '%b %Y') == "~Jul 2026"

    def test_dt_ci_default_spans_both_segment_rates(self):
        """Three points whose segments disagree ~8x: the conventional
        fit/2..fit*2 interval must widen, never narrow."""
        fr = [m for m in d_rsi.load_rsi_data() if m['is_frontier']]
        _, _, slope = m_rsi_evidence._rsi_fit(fr)
        fit_dt = np.log(2) / slope
        lo, hi = m_rsi_evidence._rsi_dt_ci(fr, fit_dt)
        assert lo <= max(5.0, fit_dt / 2) and hi >= fit_dt * 2
        for a, b in zip(fr, fr[1:]):
            seg = np.log(2) * (b['date'] - a['date']).days / (
                stats._logit(b['cobench'] / 100) - stats._logit(a['cobench'] / 100))
            assert lo <= round(seg) <= hi

    def test_dt_t_interval_reflects_sample_size(self):
        """A perfect line collapses to the fit, under 3 points there is no
        interval, and one residual dof with a flat segment reaches the cap."""
        days = np.arange(0, 500, 50, dtype=float)
        lo, hi = stats._dt_t_interval(days, 0.01 * days, 0.0, 0.01)
        assert abs(lo - np.log(2) / 0.01) < 1 and abs(hi - np.log(2) / 0.01) < 1
        assert stats._dt_t_interval([0.0, 50.0], [0.0, 0.5], 0.0, 0.01) is None
        days3 = np.array([0.0, 73.0, 134.0])
        ys3 = np.log(np.array([2.0, 2.0, 4.0]))
        icpt, slope = stats.fit_line(days3, ys3)
        lo3, hi3 = stats._dt_t_interval(days3, ys3, icpt, slope)
        assert hi3 == stats._DT_CAP_DAYS
        assert lo3 < np.log(2) / slope

    def test_small_sample_ci_widens_both_rsi_fits(self):
        """Live data: CoBench's four frontier points leave two residual dof, so
        its slow edge widens past the convention but stays under the cap. The
        survey's eight rounds (METR's readings added) no longer need widening:
        its interval is the convention, never narrower. If a new round moves
        either, update this."""
        fr = [m for m in d_rsi.load_rsi_data() if m['is_frontier']]
        _, _, slope = m_rsi_evidence._rsi_fit(fr)
        dt = np.log(2) / slope
        assert round(dt * 2) < m_rsi_evidence._rsi_dt_ci(fr, dt)[1] < stats._DT_CAP_DAYS
        rows = d_rsi.load_rsi_survey()
        _, _, sslope = m_rsi_evidence._rsi_survey_fit(rows)
        sdt = np.log(2) / sslope
        slo, shi = m_rsi_evidence._rsi_survey_dt_ci(rows, sdt)
        assert round(sdt * 2) <= shi < stats._DT_CAP_DAYS
        assert slo <= round(sdt / 2)

    def test_survey_eta_fits_every_round_metrs_included(self, monkeypatch):
        """The card fits and anchors on every round the tab fits, METR's
        digitized Slack-poll readings included; the latest is Model 4's."""
        rows = d_rsi.load_rsi_survey()
        assert rows[-1]['name'] == "Model 4 (internal)" and rows[-1].get('metr')
        assert not any(r.get('estimated') for r in rows)
        seen = []
        real = m_rsi_evidence._rsi_survey_dt_ci
        _patch_everywhere(monkeypatch, '_rsi_survey_dt_ci',
                            lambda r, dt: seen.append(dt) or real(r, dt))
        anchor, _days = m_pacing._pc_rsi_survey_eta(rows, samples=True)
        assert anchor == rows[-1]['date']

        assert seen == [pytest.approx(np.log(2) / m_rsi_evidence._rsi_survey_fit(rows)[2])]

    def test_survey_fits_the_gain_over_no_ai(self):
        """The one survey fit is OLS on log(multiple - 1): a series whose gain
        over no AI doubles every 100 days is recovered exactly, where a fit on
        log(multiple) would read it slower. The card dates its bar on the same
        line, and Takeoff's coding elasticity is that growth against
        capability's, with no transfer term."""
        t0 = datetime(2025, 1, 1)
        rows = [{'date': t0 + timedelta(days=d), 'uplift': 1 + 0.2 * 2 ** (d / 100)}
                for d in (0, 100, 200, 300, 400)]
        base, icpt, slope = m_rsi_evidence._rsi_survey_fit(rows)
        assert base == t0 and np.exp(icpt) == pytest.approx(0.2)
        assert np.log(2) / slope == pytest.approx(100)
        ex = [{'date': t0}, {'date': t0 + timedelta(days=365.25)}]
        yearly = 2 ** 3.6525
        assert m_takeoff._tk_survey_coding(rows, ex, yearly ** 2) == pytest.approx(0.5, abs=0.005)
        assert m_takeoff._tk_survey_coding(rows, ex, yearly ** 2, copies_yearly=yearly) \
            == takeoff_model.DEFAULTS["coding_slope"]


class TestRsiDirection:
    """Anthropic's Claude Code detour study, the RSI tab's third series."""

    def test_loader_sorts_and_flags_running_max(self):
        rows = d_rsi.load_rsi_direction()
        assert [r['date'] for r in rows] == sorted(r['date'] for r in rows)
        best = -float('inf')
        for r in rows:
            assert r['is_frontier'] == (r['better'] > best)
            best = max(best, r['better'])
        # The published figure is not date-ordered (it prints Sonnet 4.6 above
        # Opus 4.6, which shipped twelve days earlier), so the dates decide the
        # frontier: Opus 4.7 ships after Mythos Preview and scores under it.
        assert [r['name'] for r in rows if r['is_frontier']] == [
            "Claude Haiku 3", "Claude Sonnet 4", "Claude Sonnet 4.5",
            "Claude Opus 4.5", "Claude Opus 4.6", "Claude Mythos Preview"]
        assert not next(r for r in rows
                        if r['name'] == "Claude Opus 4.7")['is_frontier']

    def test_dates_are_the_published_release_dates(self):
        """Every model the study scored is an Epoch-catalogued release, so the
        dates are checkable — the calibration guard on the digitization. Only
        Mythos Preview, which has no release record, is carried over."""
        eci = {m['display_name'].split(' (')[0]: m['date']
               for m in d_eci.load_eci_frontier(orgs=["Anthropic"],
                                             full_window=True)}
        checked = 0
        for r in d_rsi.load_rsi_direction():
            if not r['date_known']:
                assert r['name'] == "Claude Mythos Preview"
                # Same unpublished date the CoBench series carries.
                assert r['date'] == next(m['date'] for m in d_rsi.load_rsi_data()
                                         if m['name'] == r['name'])
                continue
            match = [d for name, d in eci.items() if name in r['name']
                     or r['name'] in name]
            if match:
                assert r['date'] in match, r['name']
                checked += 1
        assert checked >= 4

    def test_fit_is_logit_space_against_the_studys_own_ceiling(self):
        """A bounded win rate, so the trend runs on the log-odds like CoBench's
        — and the bar is the figure's own annotated practical ceiling, the only
        threshold the source names."""
        fr = datasets.rsi_dir_frontier_all()
        base, icpt, slope = m_rsi_evidence._rsi_dir_fit(fr)
        assert slope > 0
        days = np.array([(r['date'] - base).days for r in fr], dtype=float)
        want = stats.fit_line(days,
                           stats._logit(np.array([r['better'] for r in fr]) / 100))
        assert (icpt, slope) == pytest.approx(tuple(want))
        # Every frontier point sits under the bar, so the crossing is ahead.
        assert max(r['better'] for r in fr) < d_rsi._RSI_DIR_TARGET

class TestRsiExperiments:
    def test_research_pace_uses_2025_units_and_rebases_draws_before_quantiles(self):
        params = dict(years=1, **takeoff_model.POINT_ESTIMATE)
        onset = np.ones(20)
        starts = np.linspace(np.log(1.5), np.log(2.5), 20)
        slopes = np.full(20, np.log(2))
        a = m_takeoff._tk_simulate(params, onset, "2025-test", starts, slopes)
        b = m_takeoff._tk_simulate(params, onset, "2025-test", starts, slopes, baseline_yield=2)
        h = a['workflow_progress']
        for key in ['pace_2025_quantiles', 'reference_2025_quantiles']:
            np.testing.assert_allclose(h[key][0], np.quantile(np.exp(starts), [.1, .5, .9]))
            assert h[key][0, 1] > 1
        for key in ['pace_2025_quantiles', 'reference_2025_quantiles', 'cumulative_2025_quantiles']:
            np.testing.assert_allclose(b['workflow_progress'][key], 2 * h[key])
        np.testing.assert_array_equal(h['cumulative_2025_quantiles'][0], 0)
        raw = takeoff_model.simulate(params, n=20, onset_years=onset,
                                  experiment_slopes=slopes)['workflow_progress']
        for key, sample_key in [('pace_2025_quantiles', 'pace'),
                                ('reference_2025_quantiles', 'reference_pace'),
                                ('cumulative_2025_quantiles', 'validated_baseline_months')]:
            np.testing.assert_allclose(h[key], np.quantile(
                raw[sample_key] * np.exp(starts)[:, None], [.1, .5, .9], axis=0).T)
            assert sample_key not in h      # dropped from the cached result
        np.testing.assert_array_equal(a['software_log'], b['software_log'])

    def test_capability_pace_holds_headcount_compute_and_difficulty_at_todays(self):
        """Only the AI and judgment factors move the capability pace, which starts
        at the net pace and runs above it."""
        params = dict(years=3)
        onset, starts, slopes = np.ones(40), np.full(40, np.log(1.7)), np.full(40, 0.3)
        wp = m_takeoff._tk_simulate(params, onset, "cap-test", starts, slopes)['workflow_progress']
        f = takeoff_model.simulate(params, n=40, onset_years=onset,
                                experiment_slopes=slopes)['workflow_progress']['pace_factors']
        moved = (f["ai"] - f["ai"][:, :1]) + (f["judgment"] - f["judgment"][:, :1])
        pace0 = f["resources"][:, :1] + f["judgment"][:, :1] - f["difficulty"][:, :1]
        np.testing.assert_allclose(wp['capability_2025_quantiles'], np.quantile(
            np.exp(np.minimum(pace0 + moved, 700)) * 1.7, [.1, .5, .9], axis=0).T, rtol=1e-6)
        cap, pace = wp['capability_2025_quantiles'], wp['pace_2025_quantiles']
        np.testing.assert_allclose(cap[0], pace[0], rtol=1e-6)
        assert cap[-1, 1] > pace[-1, 1]

    def test_takeoff_inherits_the_same_activity_paths_without_changing_global_rng(self):
        rows = d_rsi.load_rsi_experiments()
        before = np.random.get_state()
        starts, daily = m_rsi_evidence._rsi_experiment_draws(rows, n=20)
        after = np.random.get_state()
        np.testing.assert_array_equal(before[1], after[1])
        assert before[2:] == after[2:]
        today = datetime(2026, 9, 7)
        current, annual = m_takeoff._tk_rsi_activity(rows, today, 20)
        days = (today - rows[-1]['date']).days
        np.testing.assert_array_equal(current, starts + daily * days)
        np.testing.assert_array_equal(annual, daily * 365.25)
        params = dict(years=1, **takeoff_model.POINT_ESTIMATE)
        onset = np.ones(20)
        a = m_takeoff._tk_simulate(params, onset, "test", current, annual)
        b = m_takeoff._tk_simulate(params, onset, "test", current + np.log(2), annual)
        # Relative growth informs dynamics; a different historical activity
        # normalization must not multiply today's productivity a second time.
        np.testing.assert_array_equal(a['software_log'], b['software_log'])
        expected = np.exp(starts[:, None] + daily[:, None] *
                          (days + a['workflow_progress']['years'] * 365.25))
        np.testing.assert_allclose(a['workflow_progress']['rsi_activity_quantiles'],
                                   np.quantile(expected, [.1, .5, .9], axis=0).T)

    def test_source_rows_are_consecutive_weeks(self):
        rows = d_rsi.load_rsi_experiments()
        assert all((b['date'] - a['date']).days == 7 for a, b in zip(rows, rows[1:]))

    def test_threshold_dates_use_the_same_draws_as_the_fan(self, monkeypatch):
        rows = d_rsi.load_rsi_experiments()
        # At a fixed 100-day doubling time, 1.25x reaches 10x in 300 days.
        _patch_everywhere(monkeypatch, '_rsi_experiment_draws',
                            lambda rows, n=None: (np.full(20, np.log(1.25)),
                                                   np.full(20, np.log(2) / 100)))
        anchor, days = m_pacing._pc_rsi_experiment_eta(rows, samples=True)
        assert anchor == rows[-1]['date']
        assert days == pytest.approx(np.full(20, 300.0))

    def test_declining_series_has_no_future_crossing(self):
        rows = [{'date': datetime(2026, 1, 5), 'mult': 2.0},
                {'date': datetime(2026, 1, 12), 'mult': 1.0}]
        assert m_pacing._pc_rsi_experiment_eta(rows) is None


class TestRsiCompletion:
    """Anthropic's autonomous completion by unit length, beside OpenAI's."""

    def test_the_file_reads_as_the_post_states_it(self):
        rows = d_rsi.load_rsi_completion()
        assert len(rows) == 28
        assert all(r['lo90'] <= r['success'] <= r['hi90'] for r in rows)
        # "about 20% to about 50%" at two to four hours; OpenAI's 23% to 45%.
        ours = [r['success'] for r in rows if r['bin'] == '2-4h']
        theirs = [r['success'] for r in d_rsi.load_rsi_task_success() if r['bin'] == '2-4h']
        assert (ours[0], ours[-1]) == (21, 51)
        assert (round(theirs[0]), round(theirs[-1])) == (23, 45)

    def test_anthropic_horizon_uses_openais_fit(self):
        rows = d_rsi.load_rsi_completion_horizon()
        assert [round(r['h50_min']) for r in rows] == [33, 50, 59, 113]
        assert rows[-1]['date'] == datetime(2026, 10, 15)
        slope = d_rsi._rsi_horizon_fit(rows)[2]
        assert np.log(2) / slope / 30.44 == pytest.approx(5.4, abs=0.1)


class TestTakeoffStageTrend:
    """Research stages on Anthropic's task-type trends instead of one index."""
    TYPED = [i for i, a in enumerate(m_takeoff._TK_ACTIVITIES)
             if a[0] in m_takeoff._OPENAI_ONET_FOR_ACTIVITY]

    def test_the_file_reads_as_the_post_prints_october(self):
        dates, shares = d_rsi.load_rsi_by_type()
        assert dates[-1] == datetime(2026, 10, 15)
        assert {k: round(100 * v[-1]) for k, v in shares.items()} == {
            "Analyze": 78, "Build": 74, "Communicate": 70, "Run": 64, "Design": 32, "Decide": 14}

    def test_scaled_types_average_to_the_index(self):
        days = np.array([-120.0, 0.0, 120.0, 400.0])
        index = m_takeoff._tk_ladder_start()[1] \
            + d_rsi._rsi_auto_fit(d_rsi.load_rsi_automation())[2] * days
        w = np.array([m_takeoff._TK_ACTIVITIES[i][2][0] for i in self.TYPED])
        al4 = stats._inv_logit(m_takeoff._tk_split_al4(days, True))[:, 0]
        assert w @ al4[self.TYPED] / w.sum() == pytest.approx(stats._inv_logit(index), rel=1e-6)

    def test_types_on_the_index_reproduce_the_one_trend(self, monkeypatch):
        """With every type on the index's own line, the split is the ladder."""
        centre = m_takeoff._tk_ladder_start()[1]
        slope = d_rsi._rsi_auto_fit(d_rsi.load_rsi_automation())[2]
        monkeypatch.setattr(m_takeoff, "_tk_type_draws", lambda n, seed: (
            np.full((6, n), centre), np.full((6, n), slope)))
        args = (m_takeoff._TK_AL_HUMAN_HOURS, 20, 42)
        t, _all, same = m_takeoff._tk_ladder_curves(*args)
        for trend in m_takeoff._TK_STAGE_TRENDS[1:]:
            _t, _o, split = m_takeoff._tk_ladder_curves(*args, trend)
            for a, b in zip(same, split):
                assert b == pytest.approx(a, abs=5e-3)
            assert m_takeoff._tk_al5_years(20, 42, trend, 0.5) == pytest.approx(
                m_takeoff._tk_al5_years(20, 42, m_takeoff._TK_TREND_SAME, 0.5), abs=0.06)

    def test_deciding_trails_building_and_own_rates_are_slower(self):
        names = [a[0] for a in m_takeoff._TK_ACTIVITIES]
        decide, build = names.index("High-level direction"), names.index("Writing code")
        scaled, own = (m_takeoff._tk_split_al4([0.0, 365.0], s)[:, 0] for s in (True, False))
        assert (scaled[decide] < scaled[build]).all() and (own[decide] < own[build]).all()
        assert own[decide, 1] < scaled[decide, 1]

    def test_line_draws_centre_on_the_fit_and_never_fall(self):
        icpt, slope = m_takeoff._tk_type_draws(20000, 42)
        fits = np.array(list(m_takeoff._tk_type_fits().values()))
        assert np.median(icpt, axis=1) == pytest.approx(fits[:, 0], abs=0.05)
        assert (slope > 0).all()
        assert np.median(slope, axis=1) == pytest.approx(fits[:, 1], rel=0.1)

    def test_each_trend_starts_the_stages_at_its_own_shares(self):
        """The defaults are the default trend's starts, so a run can tell an untouched
        setting and give it the chosen trend's."""
        for key, share in m_takeoff._tk_stage_starts(
                m_takeoff._TK_DEFAULTS["tk_stage_trend"],
                m_takeoff._TK_DEFAULTS["tk_index_speed_prior"] / 100).items():
            assert m_takeoff._TK_DEFAULTS[key] == share
        same = m_takeoff._tk_stage_starts(m_takeoff._TK_TREND_SAME, 0.5)
        assert same["tk_human_direction"] != m_takeoff._TK_DEFAULTS["tk_human_direction"]

    def test_the_mixture_draws_its_odds(self, monkeypatch):
        odds = m_takeoff._tk_index_speed_odds
        assert odds(0) == 0 and odds(1) == 1
        assert odds(0.25) < odds(0.5) < odds(0.75)
        # Tasks moved into October nearer their own rates, workstreams nearer the index's.
        tasks, streams = m_takeoff._tk_speed_evidence()
        assert abs(tasks[0]) > abs(tasks[1]) and abs(streams[0]) < abs(streams[1])
        both = odds(0.5)
        with monkeypatch.context() as m:
            m.setattr(m_takeoff, "_tk_speed_evidence", lambda: [tasks])
            alone = odds(0.5)
            m.setattr(m_takeoff, "_tk_speed_evidence", lambda: [streams])
            assert alone < 0.5 < odds(0.5) and alone < both < odds(0.5)
        shared, _lines = m_takeoff._tk_split_draws(m_takeoff._TK_TREND_MIX, 1000, 42, 0.5)
        assert shared.mean() == pytest.approx(odds(0.5), abs=0.001)


class TestAl5FollowsTheRun:
    """The AL5 date read off a run: its gap at the run's own pace, by RSI at the latest."""

    def test_pace_and_rsi_set_the_date(self, monkeypatch):
        import tracker.models.takeoff_runs as runs
        monkeypatch.setattr(runs, "_tk_al5_years", lambda *a: np.array([1.0, 1.0, 1.0]))
        years = np.linspace(0, 4, 49)
        run = {"params": {"seed": 1, "rsi_autopilot": 1.0},
               "result": {"events": {"RSI": np.array([3.0, 3.0, 0.5])},
                          "capability_rate": np.array([2.0, 2.0, 2.0]),
                          # today's pace, twice it, today's
                          "workflow_progress": {"years": years, "capability_log": np.array(
                              [2 * years, 4 * years, 2 * years])}}}
        assert runs._tk_al5_at(run) == pytest.approx([1.0, 0.5, 0.5])
        run["params"]["rsi_autopilot"] = 0.0
        assert runs._tk_al5_at(run) == pytest.approx([1.0, 0.5, 1.0])


class TestRsiHorizon:
    """OpenAI's internal 50% task horizon, fitted per month from its binned
    zero-intervention success rates."""

    def test_each_month_fits_a_horizon_inside_its_envelope(self):
        rows = d_rsi.load_rsi_horizon()
        assert len(rows) == 9
        assert [round(r['h50_min']) for r in rows] == [36, 41, 45, 67, 87, 89, 97, 98, 117]
        assert all(r['lo_min'] < r['h50_min'] < r['hi_min'] for r in rows)
        # November covers the 1st to the 24th, dated at that window's middle.
        assert rows[-1]['date'] == datetime(2026, 11, 12, 12)

    def test_the_horizon_is_where_the_fitted_curve_crosses_half(self):
        mid = np.array([10.0, 20.0, 40.0, 80.0])
        # log-odds falling one per doubling, zero at 40 min.
        p = 100 * stats._inv_logit(np.log2(40.0 / mid))
        assert d_rsi._rsi_horizon_of(mid, p) == pytest.approx(40.0)
        assert d_rsi._rsi_horizon_of(mid, p[::-1]) == float('inf')

    def test_the_card_reads_the_fans_draws_without_touching_global_rng(self, monkeypatch):
        rows = d_rsi.load_rsi_horizon()
        before = np.random.get_state()
        d_rsi._rsi_horizon_draws(rows, n=20)
        after = np.random.get_state()
        np.testing.assert_array_equal(before[1], after[1])
        # 60 min doubling every 100 days reaches 40h (2400 min) in 100*log2(40) days.
        _patch_everywhere(monkeypatch, '_rsi_horizon_draws',
                            lambda rows, n=None: (np.full(20, np.log(60.0)),
                                                   np.full(20, np.log(2) / 100)))
        anchor, days = m_pacing._pc_rsi_horizon_eta(rows, samples=True)
        assert anchor == rows[-1]['date']
        assert days == pytest.approx(np.full(20, 100 * np.log2(40)))

    def test_the_card_joins_the_coder_blend_at_equal_weight(self):
        assert m_pacing._PC_RSI_WEIGHTS["oai_horizon_40h"] == m_pacing._PC_RSI_WEIGHTS["experiments_10x"]
        assert "oai_horizon_40h" not in m_pacing._PC_RSI_CARD_ONLY

    def test_the_recent_trend_is_slower_and_leaves_the_fan_alone(self, monkeypatch):
        rows = d_rsi.load_rsi_horizon()
        base, _, slope = d_rsi._rsi_horizon_recent(rows)
        assert base == rows[4]['date']
        assert np.log(2) / slope / 30.44 == pytest.approx(10.0, abs=0.1)
        assert slope < d_rsi._rsi_horizon_fit(rows)[2]
        before = d_rsi._rsi_horizon_draws(rows, n=20)
        monkeypatch.setattr(d_rsi, '_RSI_HORIZON_RECENT_FROM', datetime(2027, 1, 1))
        assert d_rsi._rsi_horizon_recent(rows) is None
        np.testing.assert_array_equal(before, d_rsi._rsi_horizon_draws(rows, n=20))

    def test_metr_growth_is_read_over_the_same_months(self):
        from tracker.tabs import takeoff_evidence as ev
        m0, m1, o0, o1 = ev._rsi_horizon_vs_metr(d_rsi.load_rsi_horizon(), ev._rsi_horizon_metr())
        assert (m0['name'], m1['name']) == ('gpt_5_4', 'GPT-6 Astra')
        assert (o0['start'].month, o1['start'].month) == (3, 9)
        assert m1['p50_min'] / m0['p50_min'] == pytest.approx(6.8, abs=0.05)
        assert o1['h50_min'] / o0['h50_min'] == pytest.approx(2.7, abs=0.05)
        note = ev._rsi_horizon_gap_caveat(m0, m1, o0, o1)
        assert "from 13 to 2,645 hours" in note and "2.2×, below the 2.7×" in note

    def test_declining_series_has_no_future_crossing(self):
        rows = [{'date': datetime(2026, 3, 15), 'h50_min': 60.0, 'lo_min': 40.0, 'hi_min': 90.0},
                {'date': datetime(2026, 4, 15), 'h50_min': 30.0, 'lo_min': 20.0, 'hi_min': 45.0}]
        assert m_pacing._pc_rsi_horizon_eta(rows) is None


class TestRsiCode:
    """Code changed per Anthropic contributor, the RSI tab's fourth series."""

    def test_loader_dates_each_quarter_at_the_middle_of_its_days(self):
        rows = d_rsi.load_rsi_code()
        at = {r['q']: r for r in rows}
        assert len(rows) == 23
        assert [r['date'] for r in rows] == sorted(r['date'] for r in rows)
        assert at["2026Q2"]['date'] == datetime(2026, 5, 16, 12)
        assert at["2025Q4"]['date'] == datetime(2025, 11, 16)
        # The quarter still running is dated inside the days it covers.
        assert [r['q'] for r in rows if r['partial']] == ["2026Q4"]
        assert rows[-1]['through'] == datetime(2026, 11, 26)
        assert rows[-1]['date'] == datetime(2026, 10, 29)

    def test_the_series_reads_as_the_post_states_it(self):
        """146x on the endpoint (printed), about 150x in November, and about
        30x growth from January to October."""
        with open('anthropic_code_per_contributor.csv') as f:
            weeks = [(r['date'], float(r['mult'])) for r in
                     csv.DictReader(l for l in f if not l.startswith('#'))]
        assert weeks[-1] == ('2026-11-26', 146.0)
        month = lambda m: np.mean([v for d, v in weeks if d.startswith(m)])
        assert month('2026-11') == pytest.approx(150, rel=0.06)
        assert 25 < month('2026-10') / month('2026-01') < 40

    def test_fitted_quarters_are_the_ones_from_2025(self):
        rows = d_rsi.load_rsi_code()
        for r in rows:
            assert r['fitted'] == (r['date'] >= d_rsi._RSI_CODE_FIT_FROM)

    def test_pre_2025_bars_average_to_the_baseline_they_define(self):
        """The calibration guard on the digitization: the unlabelled bars are
        the average the whole series is a multiple of, so they must come back
        out at ~1 — and they are charted, not fitted, for that reason."""
        pre = [r['mult'] for r in d_rsi.load_rsi_code() if not r['fitted']]
        assert len(pre) == 15
        assert abs(np.mean(pre) - 1.0) < 0.05
        assert max(pre) < 1.5

    def test_chart_opens_in_2024_without_dropping_the_baseline(self):
        """The flat quarters before 2024 only stretch the axis, so the chart
        opens there — but every bar stays in the data: their mean is the
        calibration guard, and no fitted bar may fall off the left edge."""
        rows = d_rsi.load_rsi_code()
        assert any(r['date'] < d_rsi._RSI_CODE_CHART_FROM for r in rows)
        assert all(r['date'] >= d_rsi._RSI_CODE_CHART_FROM
                   for r in rows if r['fitted'])

    def test_fit_runs_on_the_2025_bars_only(self):
        """A flat baseline in the fit would halve the slope, and the baseline
        carries no trend by construction."""
        rows = d_rsi.load_rsi_code()
        fitted = [r for r in rows if r['fitted']]
        base, icpt, slope = m_rsi_evidence._rsi_code_fit(rows)
        assert base == fitted[0]['date'] and slope > 0
        days = np.array([(r['date'] - base).days for r in fitted], dtype=float)
        want = stats.fit_line(days, np.log([r['mult'] for r in fitted]))
        assert (icpt, slope) == pytest.approx(tuple(want))
        all_days = np.array([(r['date'] - rows[0]['date']).days for r in rows],
                            dtype=float)
        pooled = stats.fit_line(all_days, np.log([r['mult'] for r in rows]))[1]
        assert pooled < slope / 2

    def test_openai_line_sits_on_its_own_baseline_outside_the_fit(self):
        """OpenAI's daily series is drawn beside Anthropic's on the same axis only
        because both are multiples of their own pre-2025 average: its pre-2025
        days must average ~1, it must match the post's Q2 2026 level, and the
        chart must thin it weekly without dropping the latest reading. The fit
        reads Anthropic's rows alone."""
        rows = d_rsi.load_rsi_openai_code()
        pre = [r['mult'] for r in rows if r['date'] < datetime(2025, 1, 1)]
        assert abs(np.mean(pre) - 1.0) < 0.02
        q2 = [r['mult'] for r in rows
              if datetime(2026, 4, 1) <= r['date'] < datetime(2026, 7, 1)]
        assert np.mean(q2) == pytest.approx(4.28, abs=0.01)
        assert rows[-1] == {'date': datetime(2026, 11, 24), 'mult': 7.15}
        shown = d_rsi._rsi_openai_code_shown()
        assert shown[-1] == rows[-1]
        assert shown[0]['date'] >= d_rsi._RSI_CODE_CHART_FROM
        assert {(b['date'] - a['date']).days for a, b in zip(shown, shown[1:])} == {7}
        base, icpt, slope = m_rsi_evidence._rsi_code_fit(d_rsi.load_rsi_code())
        fitted = [r for r in d_rsi.load_rsi_code() if r['fitted']]
        days = np.array([(r['date'] - base).days for r in fitted], dtype=float)
        assert (icpt, slope) == pytest.approx(
            tuple(stats.fit_line(days, np.log([r['mult'] for r in fitted]))))

    def test_fan_start_is_the_fit_and_reaches_the_reading(self):
        """A reading at twice the fit: the fan starts on the fit and its 80%
        band still reaches the reading."""
        fitted, observed = np.log(20.0), np.log(41.7)
        centre, sigma = d_rsi._fan_start_on_trend(fitted, observed, np.log(1.3) / 1.282)
        assert centre == fitted and observed <= centre + 1.282 * sigma
        assert d_rsi._fan_start_on_trend(fitted, fitted, 0.2) == pytest.approx((fitted, 0.2))


class TestRsiAutomation:
    """Anthropic's R&D Automation Index — the AL4+ share (AI leads, a human
    supervises).

    Every value is digitized from the Dec 2026 figure, which prints only its
    last (51%); the bracket checks below and the band-edge guard in
    TestRsiAutomationLadder are the calibration guards on that digitization.
    """

    def test_loader_dates_each_month_at_its_midpoint(self):
        rows = d_rsi.load_rsi_automation()
        assert len(rows) == 16
        assert [r['date'] for r in rows] == sorted(r['date'] for r in rows)
        assert rows[0]['date'] == datetime(2025, 8, 15)
        assert rows[-1]['date'] == datetime(2026, 11, 15)
        assert len([r for r in rows if r['fitted']]) == 7
        assert rows[-1]['al4'] == pytest.approx(47.8, abs=0.1)

    @staticmethod
    def _bars():
        with open('anthropic_rd_automation.csv') as f:
            return list(csv.DictReader(l for l in f if not l.startswith('#')))

    def test_the_last_bar_reads_as_printed(self):
        """The figure prints one value: 51% on its last bar."""
        bars = self._bars()
        assert bars[-1]['date'] == '2026-11-28'
        assert round(float(bars[-1]['al4_plus'])) == 51
        days = [datetime.strptime(b['date'], '%Y-%m-%d') for b in bars]
        assert {(b - a).days for a, b in zip(days, days[1:])} == {7}

    def test_monthly_means_reproduce_the_earlier_editions_months(self):
        """The index's July 2026 edition published months; averaging this one's
        weekly bars by month lands on them, which taking each month's last bar
        does not (2.9 points RMSE on AL4+, 4.6 on AL3+)."""
        al4 = {'2026-03': 1, '2026-04': 3, '2026-05': 12, '2026-06': 14,
               '2026-07': 22, '2026-08': 26}
        al3 = {'2025-10': 7.25, '2025-12': 23.62, '2026-02': 36.16,
               '2026-04': 65.87, '2026-06': 90.07, '2026-08': 95.8}
        rows = {r['month']: r for r in d_rsi.load_rsi_automation()}
        rmse = lambda old, k: np.sqrt(np.mean([(rows[m][k] - v) ** 2
                                               for m, v in old.items()]))
        assert rmse(al4, 'al4') < 2.0 and rmse(al3, 'al3') < 2.0

    def test_every_interval_brackets_its_marker(self):
        """A whisker that misses its own marker is a bad read."""
        read = [r for r in d_rsi.load_rsi_automation() if r['lo'] is not None]
        assert len(read) == 9
        for r in read:
            assert r['lo'] < r['al4'] < r['hi'], r['month']
            # The figure's whiskers are a few points wide, never a whole band.
            assert r['hi'] - r['lo'] < 15.0, r['month']

    def test_unlabelled_months_are_charted_but_never_fitted(self):
        """Months near zero would set the slope; under 1% there is no reading
        at all, the post saying only that February 2026 was "under 1%"."""
        rows = d_rsi.load_rsi_automation()
        unfit = [r for r in rows if not r['fitted']]
        assert len(unfit) == 9
        assert all(r['al4'] < d_rsi._RSI_AUTO_FIT_FROM for r in unfit)
        for r in rows:
            read = r['al4'] >= d_rsi._RSI_AUTO_READ_FROM
            assert read == (r['date'] >= datetime(2026, 3, 1))
            assert (r['lo'] is not None) == (r['hi'] is not None) == read
        base, _icpt, _slope = d_rsi._rsi_auto_fit(rows)
        assert base == datetime(2026, 5, 15)

    def test_the_fit_tracks_the_readings_and_predicted_the_held_out_months(self):
        """Every fitted month sits within 2 points of the line, and refits on
        the months before each of the last four predicted it within 3; with the
        near-zero months in, those predictions run over 10 points high."""
        rows = d_rsi.load_rsi_automation()
        base, icpt, slope = d_rsi._rsi_auto_fit(rows)
        at = lambda fit, r: 100 * stats._inv_logit(fit[1] + fit[2] * (r['date'] - fit[0]).days)
        for r in rows:
            if r['fitted']:
                assert at((base, icpt, slope), r) == pytest.approx(r['al4'], abs=2), r['month']
        every = [dict(r, fitted=r['lo'] is not None) for r in rows]
        for n in range(len(rows) - 4, len(rows)):
            assert at(d_rsi._rsi_auto_fit(rows[:n]), rows[n]) == pytest.approx(
                rows[n]['al4'], abs=3), rows[n]['month']
            assert at(d_rsi._rsi_auto_fit(every[:n]), rows[n]) > rows[n]['al4'] + 10

    def test_fit_is_logit_space_over_the_labelled_months(self):
        """A bounded share, fitted on the log-odds like CoBench and the
        detour study — a score-space line runs through 100%."""
        rows = d_rsi.load_rsi_automation()
        fitted = [r for r in rows if r['fitted']]
        base, icpt, slope = d_rsi._rsi_auto_fit(rows)
        assert slope > 0
        days = np.array([(r['date'] - base).days for r in fitted], dtype=float)
        want = stats.fit_line(days, stats._logit(
            np.array([r['al4'] for r in fitted]) / 100))
        assert (icpt, slope) == pytest.approx(tuple(want))

    def test_rate_ci_is_the_shared_widener_stretched_slow(self):
        """The fast edge is the shared t-widened rule's; only the slow edge
        may move, and only outward."""
        rows = d_rsi.load_rsi_automation()
        dt = np.log(2) / d_rsi._rsi_auto_fit(rows)[2]
        lo, hi = d_rsi._rsi_auto_dt_ci(rows, round(dt))
        fitted = [r for r in rows if r['fitted']]
        full = stats._dt_ci_t_widened(
            [(r['date'] - fitted[0]['date']).days for r in fitted],
            stats._logit(np.array([r['al4'] for r in fitted]) / 100), round(dt))
        assert lo == full[0] and hi >= full[1]

    def test_rate_ci_reaches_the_recent_months_slow_edge(self):
        """The slow edge holds the climb since the bend, not just the full
        fit's: it is at least the recent months' own fitted doubling time."""
        rows = d_rsi.load_rsi_automation()
        recent = d_rsi._rsi_auto_points(d_rsi._rsi_auto_recent_rows(rows), 'al4')
        assert len(recent) == d_rsi._RSI_AUTO_RECENT_N
        x = np.array([(r['date'] - recent[0]['date']).days for r in recent], float)
        _icpt, slope = stats.fit_line(x, stats._logit(
            np.array([r['al4'] for r in recent]) / 100))
        dt = np.log(2) / d_rsi._rsi_auto_fit(rows)[2]
        assert d_rsi._rsi_auto_dt_ci(rows, round(dt))[1] >= np.log(2) / slope

    def test_start_is_the_fit_and_reaches_the_latest_reading(self):
        """The projection starts on the fitted line, and its 80% band
        reaches the latest month."""
        rows = d_rsi.load_rsi_automation()
        cur, centre, sigma = d_rsi._rsi_auto_start(rows)
        base, icpt, slope = d_rsi._rsi_auto_fit(rows)
        fitted = icpt + slope * (cur['date'] - base).days
        observed = stats._logit(cur['al4'] / 100)
        assert centre == pytest.approx(fitted)
        assert sigma >= d_rsi._rsi_auto_pos_sigma(cur)
        assert 1.282 * sigma >= abs(fitted - observed) - 1e-12

    def test_unlabelled_month_has_no_position_interval(self):
        """The figure prints no whisker for it, so there is nothing to read
        and nothing to crash on."""
        assert d_rsi._rsi_auto_pos_sigma(
            {'al4': 0.0, 'lo': None, 'hi': None}) == 0.0

    def test_target_is_above_what_the_fit_already_reached(self):
        """A bar the trend has passed dates nothing — the low ECI card's
        lesson. The fitted share today is already a majority, which is why
        the bar is 90% and not 50%."""
        rows = d_rsi.load_rsi_automation()
        base, icpt, slope = d_rsi._rsi_auto_fit(rows)
        today = stats._inv_logit(
            icpt + slope * (datetime(2026, 12, 21) - base).days) * 100
        assert today > 50.0
        assert d_rsi._RSI_AUTO_TARGET > today

    def test_declining_series_has_no_future_crossing(self):
        rows = [{'date': datetime(2026, 3, 15), 'al4': 20.0, 'lo': 15.0,
                 'hi': 25.0, 'fitted': True},
                {'date': datetime(2026, 4, 15), 'al4': 10.0, 'lo': 5.0,
                 'hi': 15.0, 'fitted': True}]
        assert m_pacing._pc_rsi_auto_eta(rows) is None


class TestRsiAutomationLadder:
    """The AL2+/AL3+/AL4+ rungs and the lag between them.

    The rungs are cumulative shares digitized from the same stacked figure.
    AL4 is the only level the figure also draws as a line, so AL4's band edge
    vs its line is the calibration guard on the whole method.
    """

    def test_band_edges_reproduce_the_al4_line(self):
        """The guard: the same pixel method that produced AL2+ and AL3+,
        applied to the one band the figure also draws as a line."""
        rows = [r for r in d_rsi.load_rsi_automation() if r['al4_dig'] is not None]
        assert len(rows) == 9
        errs = [abs(r['al4_dig'] - r['al4']) for r in rows]
        assert max(errs) < 0.4, errs
        assert np.mean(errs) < 0.15, errs

    def test_levels_are_cumulative_and_nest(self):
        """al1 >= al2 >= al3 >= al4 at every month, all inside [0, 100].
        A cumulative share cannot be exceeded by a stricter one."""
        for r in d_rsi.load_rsi_automation():
            assert 100.0 >= r['al1'] >= r['al2'] >= r['al3'] >= r['al4'] >= 0.0, r

    def test_every_level_climbs_monotonically(self):
        rows = d_rsi.load_rsi_automation()
        for key in ('al1', 'al2', 'al3'):
            vals = [r[key] for r in rows]
            assert vals == sorted(vals), key

    def test_saturated_and_floor_months_are_dropped_before_fitting(self):
        """A share pinned against 100 carries no rate — one pixel moves its
        log-odds further than a month of progress does."""
        rows = d_rsi.load_rsi_automation()
        for key in ('al1', 'al2', 'al3', 'al4'):
            for r in d_rsi._rsi_auto_points(rows, key):
                assert d_rsi._RSI_AUTO_FLOOR < r[key] < d_rsi._RSI_AUTO_SAT_HI
        # AL2 saturates partway through; AL3 is the one full climb.
        assert len(d_rsi._rsi_auto_points(rows, 'al2')) < len(rows)
        assert len(d_rsi._rsi_auto_points(rows, 'al3')) == len(rows)
        # AL4 is additionally restricted to its fitted months.
        assert all(r['fitted'] for r in d_rsi._rsi_auto_points(rows, 'al4'))

    def test_al1_is_not_a_rung(self):
        """It is already at 93% in the first rated month and at 100 from
        December, so it never shows a climb to measure."""
        assert 'al1' not in d_rsi._RSI_AUTO_LADDER
        rows = d_rsi.load_rsi_automation()
        assert all(r['al1'] > 92.0 for r in d_rsi._rsi_auto_points(rows, 'al1'))

    def test_al4_climbs_slower_than_the_parallel_rungs_below(self):
        """AL5 is AL4 shifted by a lag read off the rungs' spacing. AL2 and AL3
        are parallel; AL4 is slower, so the lag is only roughly defined, and
        past 2x apart the shift model needs rethinking."""
        rows = d_rsi.load_rsi_automation()
        al2, al3, al4 = (np.log(2) / d_rsi._rsi_auto_level_fit(rows, k)[2]
                         for k in d_rsi._RSI_AUTO_LADDER)
        assert al2 == pytest.approx(al3, rel=0.1)
        assert al3 < al4 < 2 * al3

    def test_lag_is_positive_ordered_and_smaller_in_spread_than_itself(self):
        rows = d_rsi.load_rsi_automation()
        steps = d_rsi._rsi_auto_ladder(rows)
        assert [s[:2] for s in steps] == [('al2', 'al3'), ('al3', 'al4')]
        assert all(s[2] > 0 for s in steps)
        for lo, hi, days in steps:
            spread = d_rsi._rsi_auto_lag_spread(rows, lo, hi)
            assert spread[0] <= days <= spread[1]
            # Where the gap is read moves it by less than the gap itself.
            assert spread[1] - spread[0] < 0.75 * days, (lo, hi, spread)


class TestRsiAl5:
    """Full autonomy: projected, never measured."""

    def test_al5_has_no_column_at_all(self):
        """The whole point of the section's warning. If a refresh ever adds
        AL5 data this test should fail and the section be rebuilt on it."""
        rows = d_rsi.load_rsi_automation()
        assert all('al5' not in r for r in rows)
        with open('anthropic_rd_automation.csv') as f:
            header = next(l for l in f if not l.startswith('#'))
        assert 'al5' not in header

    def test_ladder_extrapolation_continues_the_measured_step(self):
        rows = d_rsi.load_rsi_automation()
        steps = [s[2] for s in d_rsi._rsi_auto_ladder(rows)]
        lag = d_rsi._rsi_al5_lag(rows)
        assert lag['ladder'] == pytest.approx(steps[-1] + (steps[-1] - steps[-2]))

    def test_the_absent_al5_band_censors_the_lag_from_below(self):
        """AL5 is still on the figure's floor, so it trails AL4 by at least the
        time since AL4's own readings left it, and a ladder step shorter than
        that yields to it."""
        rows = d_rsi.load_rsi_automation()
        lag = d_rsi._rsi_al5_lag(rows)
        left = d_rsi._RSI_AUTO_EPOCH + timedelta(days=d_rsi._rsi_auto_floor_day(rows))
        assert datetime(2026, 1, 15) < left < datetime(2026, 2, 15)
        assert lag['censor'] == pytest.approx((rows[-1]['date'] - left).days, abs=1)
        assert lag['lag'] == lag['ladder'] > lag['censor']
        early = [dict(r, al4=max(r['al4'], 0.5)) if r['date'] > datetime(2025, 9, 1) else r
                 for r in rows]
        held = d_rsi._rsi_al5_lag(early)
        assert held['ladder'] == pytest.approx(lag['ladder'])
        assert held['lag'] == held['censor'] > held['ladder']

    def test_al5_is_the_al4_curve_shifted(self):
        """Not a second fit: same rung, plus a lag. A zero lag must reproduce
        the AL4 card at the same bar."""
        rows = d_rsi.load_rsi_automation()
        anchor4, d4 = m_pacing._pc_rsi_auto_eta(rows, d_rsi._RSI_AL5_TARGET, n=6000,
                                          samples=True)
        anchor5, d5 = m_pacing._pc_rsi_al5_eta(rows, lag_days=1e-9, n=6000,
                                         samples=True)
        assert anchor5 == anchor4
        assert np.median(d5) == pytest.approx(np.median(d4), rel=0.1)

    def test_a_longer_assumed_lag_only_moves_it_later(self):
        rows = d_rsi.load_rsi_automation()
        med = []
        for mo in (6, 12, 24):
            _a, d = m_pacing._pc_rsi_al5_eta(rows, lag_days=mo * 30.44, n=6000,
                                       samples=True)
            med.append(np.median(d))
        assert med == sorted(med)
        # Doubling the lag moves the median by about the lag, not by more.
        assert 0.7 < (med[2] - med[1]) / (12 * 30.44) < 1.6

    def test_lag_slow_edge_reads_the_recent_al4_months(self):
        """A slower recent AL4 climb would lengthen the lag's slow reading,
        which sets the band's slow edge; it never falls below the lag."""
        rows = d_rsi.load_rsi_automation()
        lag = d_rsi._rsi_al5_lag(rows)
        assert lag['slow'] >= lag['lag']
        slowed = [dict(r) for r in rows]
        for r, v in zip(slowed[-4:], (30.0, 32.0, 34.0, 36.0)):
            r['al4'] = v
        bent = d_rsi._rsi_al5_lag(slowed)
        assert bent['slow'] > bent['lag']
        draws = d_rsi._rsi_al5_tau_draws(lag['lag'], 20000, lag['slow'], lag['floor'])
        assert np.percentile(draws, 90) == pytest.approx(max(
            lag['slow'] * d_rsi._RSI_AL5_TAU_HI_MULT, d_rsi._RSI_AL5_TAU_HI_MIN_DAYS), rel=0.05)

    def test_lag_tail_is_at_least_four_years(self):
        """The 90th percentile never falls under `_RSI_AL5_TAU_HI_MIN_DAYS` (a
        judgment), and a lag set long enough to imply a longer tail still sets it."""
        lag = d_rsi._rsi_al5_lag(d_rsi.load_rsi_automation())
        assert lag['slow'] * d_rsi._RSI_AL5_TAU_HI_MULT < d_rsi._RSI_AL5_TAU_HI_MIN_DAYS == 1461
        floor, mu, sigma = d_rsi._rsi_al5_gap_shape(lag['lag'], lag['slow'], lag['floor'])
        assert floor + np.exp(mu + 1.282 * sigma) == pytest.approx(1461)
        assert floor + np.exp(mu) == pytest.approx(lag['lag'])
        floor, mu, sigma = d_rsi._rsi_al5_gap_shape(1000.0, None, lag['floor'])
        assert floor + np.exp(mu + 1.282 * sigma) == pytest.approx(2000)

    def test_lag_band_is_a_long_tail_above_the_shortest_measured_step(self):
        """Median on the lag, no draw below the shortest step any
        two rungs show over the reference sweep, and the tail on the slow
        side only."""
        rows = d_rsi.load_rsi_automation()
        lag = d_rsi._rsi_al5_lag(rows)
        steps = [d_rsi._rsi_auto_lag_spread(rows, lo, hi)[0]
                 for lo, hi, _ in d_rsi._rsi_auto_ladder(rows)]
        assert lag['floor'] == pytest.approx(min(steps)) and lag['floor'] < lag['lag']
        draws = d_rsi._rsi_al5_tau_draws(lag['lag'], 20000, lag['slow'], lag['floor'])
        assert draws.min() >= lag['floor']
        assert np.median(draws) == pytest.approx(lag['lag'], rel=0.03)
        assert (np.percentile(draws, 90) - lag['lag']
                > 5 * (lag['lag'] - np.percentile(draws, 10)))
        # A lag set by hand below the floor still draws around itself.
        low = d_rsi._rsi_al5_tau_draws(lag['floor'] / 2, 20000, None, lag['floor'])
        assert np.median(low) == pytest.approx(lag['floor'] / 2, rel=0.03)

    def test_both_rungs_are_dated_against_the_same_bar(self):
        """One level, two crossings: the gap between them is the ladder's own
        step. If these diverge the chart's single bar starts lying."""
        assert d_rsi._RSI_AL5_TARGET == d_rsi._RSI_AUTO_TARGET


class TestRsiMilestoneCards:
    """Each RSI section's milestone card is that section's own fit, so the
    card and the fan cannot date the same bar differently."""

    @staticmethod
    def _case(which):
        if which == 'nextstep':
            rows = datasets.rsi_dir_frontier_all()
            return (rows[-1]['date'], m_rsi_evidence._rsi_dir_fit(rows),
                    stats._logit(d_rsi._RSI_DIR_TARGET / 100),
                    m_pacing._pc_nextstep_eta(rows, n=4000, samples=True))
        if which in ('code', 'oai_code'):
            rows = (d_rsi.load_rsi_code() if which == 'code'
                    else d_rsi.load_rsi_openai_code_quarters())
            return (rows[-1]['date'], m_rsi_evidence._rsi_code_fit(rows),
                    np.log(d_rsi._RSI_CODE_TARGET),
                    m_pacing._pc_rsi_code_eta(rows, n=4000, samples=True))
        rows = d_rsi.load_rsi_automation()
        return ([r for r in rows if r['fitted']][-1]['date'],
                d_rsi._rsi_auto_fit(rows), stats._logit(d_rsi._RSI_AUTO_TARGET / 100),
                m_pacing._pc_rsi_auto_eta(rows, n=4000, samples=True))

    @pytest.mark.parametrize("which", ["nextstep", "code", "oai_code", "rdauto"])
    def test_eta_reproduces_the_section_defaults(self, which):
        """Same anchor, and a median around the deterministic crossing of
        the section's fitted line."""
        want_anchor, (base, icpt, slope), target_y, (anchor, days) = \
            self._case(which)
        assert anchor == want_anchor
        start = icpt + slope * (anchor - base).days
        deterministic = (target_y - start) / slope
        if deterministic <= 0:            # the trend is past the bar already
            assert np.median(days) == 0
        else:
            assert 0.6 * deterministic < np.median(days) < 1.6 * deterministic

    def test_milestone_cards_are_weighted_in_the_blend(self):
        """Weights are keyed by slugs built from the target constants, so a
        retargeted bar must still find its weight."""
        slugs = [f"nextstep_{d_rsi._RSI_DIR_TARGET:.0f}",
                 f"code_{d_rsi._RSI_CODE_TARGET:.0f}x",
                 f"oai_code_{d_rsi._RSI_CODE_TARGET:.0f}x",
                 f"rdauto_{d_rsi._RSI_AUTO_TARGET:.0f}"]
        for slug in slugs:
            assert m_pacing._PC_RSI_WEIGHTS.get(slug, 0) > 0, slug
        # AL5 and TasteVal's experiment prediction are cards only: no
        # weight, no row in the projection.
        for only in (f"al5_{d_rsi._RSI_AL5_TARGET:.0f}",
                     f"tasteval_predict_{d_rsi._TASTEVAL_PREDICT_TARGET:.0f}"):
            assert only in m_pacing._PC_RSI_CARD_ONLY and only not in m_pacing._PC_RSI_WEIGHTS

    def test_tasteval_prediction_card_reproduces_the_papers_dates(self):
        """The card is the refit's crossing (`_TASTEVAL_PREDICT_DATES`), its 95%
        interval read as an 80% band, drawn off a quantile grid so it
        never touches the seeded stream the other cards share."""
        state = np.random.get_state()
        early, med, late = m_pacing._pc_tasteval_predict_eta(n=2000)
        assert np.random.get_state()[1].tolist() == state[1].tolist()
        lo, mid, hi = (datetime.strptime(d, '%Y-%m-%d')
                       for d in d_rsi._TASTEVAL_PREDICT_DATES)
        assert abs((med - mid).days) < 3
        assert abs((early - lo).days) < 45 and abs((late - hi).days) < 45
        assert early < med < late


class TestTasteVal:
    """TasteVal's section: Table 2 transcribed, Figure 7's sigmoid read off
    its vector path."""

    def test_table_reproduces_the_papers_quoted_values(self):
        rows = {r['name']: r for r in d_rsi.load_tasteval()}
        assert (rows["Claude Opus 5.5"]['mult'], rows["Claude Opus 5.5"]['lo'],
                rows["Claude Opus 5.5"]['hi']) == (2.30, 1.15, 4.37)
        assert rows["o1"]['mult'] == 0.07
        # Scored after the paper, off P-Zero's leaderboard; the frontier two are fitted.
        board = {"Inkling": (0.08, 0.04, 0.16), "Kimi K3.1 Pro": (0.78, 0.49, 1.37),
                 "Claude Fable 5.2": (2.54, 1.38, 4.83), "GPT-6.2 Astra": (4.86, 2.14, 11.16)}
        for name, score in board.items():
            assert (rows[name]['mult'], rows[name]['lo'], rows[name]['hi']) == score
        assert {n for n, r in rows.items() if not r['fitted']} == {
            "Kimi K2.5", "Kimi K3", "GLM-5.3", "GPT-3.5 Turbo Instruct",
            "Llama 3.1 70B", "Inkling", "Kimi K3.1 Pro"}

    def test_fit_reproduces_the_papers_doubling_times(self):
        """The calibration guard on the transcription and the frontier set:
        on the paper's models, 14.0 months a doubling before GPT-5.2 and 3.0
        from it. The live fit adds the frontier models scored since (2.7
        months; retarget when a new frontier score lands)."""
        rows = d_rsi.load_tasteval()
        last = datetime.strptime(d_rsi._TASTEVAL_PAPER_LAST, '%Y-%m-%d')
        paper = [r for r in rows if r['date'] <= last]
        (_, _, _, before), (_, _, _, after) = d_rsi._tasteval_fit(paper)
        assert abs(12 / before - 14.0) < 1.0
        assert abs(12 / after - 3.0) < 0.15
        (_, _, _, live_before), (_, d1, _, live) = d_rsi._tasteval_fit(rows)
        assert live_before == before and d1 == rows[-1]['date']
        assert 12 / live == pytest.approx(2.74, abs=0.02)

    def test_unscored_models_are_estimated_from_eci(self, monkeypatch):
        """A named unscored model (Gemini 4 Neon here; none is listed now)
        reads ~3× off the post-break ECI line, inside its 80% range, and one
        with a measured row (Fable 5.2) drops out."""
        rows = d_rsi.load_tasteval()
        assert d_rsi._tasteval_eci_estimate(rows) == []
        monkeypatch.setattr(d_rsi, "_TASTEVAL_ESTIMATE",
                            ["Gemini 4 Neon", "Claude Fable 5.2"])
        (est,) = d_rsi._tasteval_eci_estimate(rows)
        assert est['name'] == "Gemini 4 Neon"
        assert 2.0 < est['mult'] < 4.5 and est['lo'] < est['mult'] < est['hi']
        assert 4.0 < est['per_doubling'] < 6.0

    def test_dates_are_epochs_release_dates(self):
        with open(os.path.join(_APP_DIR,
                               "epoch_capabilities_index.csv")) as f:
            epoch = {r['Model version']: r['Release date'] for r in csv.DictReader(f)}
        missing = []
        for r in d_rsi.load_tasteval():
            if r['name'] in epoch:
                assert epoch[r['name']] == r['date'].strftime('%Y-%m-%d'), r['name']
            else:
                missing.append(r['name'])
        assert missing == ["GPT-3.5 Turbo Instruct", "Llama 3.1 70B"]

    # Figure 7's ten fitted models, digitized: release date, MASE, 95% CI half-width.
    _FIG7 = [("2024-04-09", .532, .055), ("2024-12-04", .476, .053),
             ("2025-04-15", .450, .050), ("2025-08-06", .446, .050),
             ("2025-11-23", .444, .050), ("2026-05-27", .436, .050),
             ("2026-07-09", .427, .051), ("2026-07-25", .427, .050),
             ("2026-09-01", .393, .050), ("2026-09-21", .374, .046)]

    @staticmethod
    def _refit(pts):
        """1/CI-weighted least-squares logistic (midpoint, rate per year)
        between the paper's fixed baseline and floor, on a grid."""
        b, f = d_rsi._TASTEVAL_PREDICT_BASELINE, d_rsi._TASTEVAL_PREDICT_FLOOR
        ref = datetime(2026, 1, 1)
        yr = np.array([(datetime.strptime(d, '%Y-%m-%d') - ref).days / 365.25
                       for d, _, _ in pts])
        m = np.array([p[1] for p in pts]); w = 1 / np.array([p[2] for p in pts])
        mids = np.arange(-0.5, 1.5, 1 / 365.25)
        rates = np.arange(0.40, 0.70, 0.001)
        pred = b - (b - f) / (1 + np.exp(-rates[None, :, None]
                                         * (yr[None, None, :] - mids[:, None, None])))
        sse = (((m - pred) * w) ** 2).sum(-1)
        i, j = np.unravel_index(sse.argmin(), sse.shape)
        return ref + timedelta(days=float(mids[i]) * 365.25), float(rates[j])

    def test_refit_reproduces_the_paper_then_adds_the_later_models(self):
        """On Figure 7's ten models alone the refit lands on the paper's path
        (2026-07-09, 0.509); with `_TASTEVAL_PREDICT_HELDOUT` it gives the
        midpoint and rate the app uses."""
        mid, rate = self._refit(self._FIG7)
        assert abs((mid - datetime(2026, 7, 9)).days) < 10 and abs(rate - 0.509) < 0.015
        held = [(d, m, (hi - lo) / 2) for _, d, m, lo, hi in d_rsi._TASTEVAL_PREDICT_HELDOUT]
        mid, rate = self._refit(self._FIG7 + held)
        want = datetime.strptime(d_rsi._TASTEVAL_PREDICT_MID, '%Y-%m-%d')
        assert abs((mid - want).days) < 4 and abs(rate - d_rsi._TASTEVAL_PREDICT_RATE) < 0.003

    def test_prediction_curve_crosses_where_the_card_dates(self):
        """The sigmoid closes 90% of the gap within a month of the card's
        median, and half of it before the paper went up."""
        days = [datetime(2026, 1, 1) + timedelta(days=k) for k in range(2500)]
        mase = d_rsi._tasteval_predict_mase(days)
        gap = d_rsi._TASTEVAL_PREDICT_BASELINE - d_rsi._TASTEVAL_PREDICT_FLOOR
        bar = d_rsi._TASTEVAL_PREDICT_BASELINE - d_rsi._TASTEVAL_PREDICT_TARGET / 100 * gap
        crossed = next(d for d, m in zip(days, mase) if m <= bar)
        printed = datetime.strptime(d_rsi._TASTEVAL_PREDICT_DATES[1], '%Y-%m-%d')
        assert abs((crossed - printed).days) < 31
        half = next(d for d, m in zip(days, mase)
                    if m <= d_rsi._TASTEVAL_PREDICT_BASELINE - gap / 2)
        assert half < datetime.strptime(d_rsi._TASTEVAL_PREDICT_PUBLISHED, '%Y-%m-%d')


class TestDcAxisTicks:
    """Ticks and value labels have to read in the same units.

    They didn't: the H100 metric was called "Compute (x1M H100-equiv)" and its
    ticks were divided by a million, while `_dc_fmt_value` kept feeding the bar
    text, hovers and the quarterly table raw counts — so a bar labelled "1.11M"
    sat under a tick labelled "1". The divisor is gone; ticks now carry the same
    k/M suffixes the values do.
    """

    @staticmethod
    def _plain(texts):
        return [re.sub(r"<[^>]+>", "", t) for t in texts]

    def test_log_ticks_label_the_value_they_sit_at(self):
        vals, text = m_datacenters._dc_log_ticks([5.0, 7.0], 'h100')
        plain = self._plain(text)
        assert vals[0] == 1e5 and plain[0] == "100k"
        assert plain[vals.index(1e6)] == "1M"
        assert plain[vals.index(2e6)] == "2M"   # trimmed, not "2.00M"

    def test_log_ticks_label_one_two_five(self):
        vals, text = m_datacenters._dc_log_ticks([5.0, 7.0], 'h100')
        plain = dict(zip(vals, self._plain(text)))
        assert plain[5e5] == "500k" and plain[2e6] == "2M"
        assert plain[3e6] == plain[7e6] == plain[9e5] == ""
        assert 7e6 in vals   # the tick (and its gridline) stays

    def test_log_ticks_stay_plain_for_other_kinds(self):
        _, text = m_datacenters._dc_log_ticks([5.0, 6.0])
        assert self._plain(text)[0] == "100000"

    def test_linear_ticks_are_round_and_suffixed(self):
        vals, text = m_datacenters._dc_linear_ticks([0, 5.5e6], 'h100')
        assert text == ["0", "1M", "2M", "3M", "4M", "5M"]
        assert vals[-1] == 5e6

    def test_linear_ticks_absent_where_plotly_reads_fine(self):
        assert m_datacenters._dc_linear_ticks([0, 5e6], 'mw') is None
        assert m_datacenters._dc_linear_ticks(None, 'h100') is None
        assert m_datacenters._dc_linear_ticks([3.0, 3.0], 'h100') is None

    def test_a_tick_and_a_value_agree_at_the_same_number(self):
        """The invariant the old divisor broke, stated directly."""
        for v in (11470.0, 768769.0, 1111673.0):
            tick = m_datacenters._dc_tick_label(v, 'h100')
            val = m_datacenters._dc_fmt_value(v, 'h100')
            # Same number at the precision each prints, so a bar's text
            # can't contradict its axis.
            assert tick[-1] in "kM" and val[-1] in "kM"
            scale = {'k': 1e3, 'M': 1e6}
            assert float(tick[:-1]) * scale[tick[-1]] == pytest.approx(v, rel=0.01)
            assert float(val[:-1]) * scale[val[-1]] == pytest.approx(v, rel=0.05)

    def test_layout_labels_both_axis_types(self):
        log = m_datacenters._dc_layout(True, "Compute (H100-equiv)",
                            datetime(2024, 1, 1), datetime(2028, 1, 1),
                            y_range=[5.0, 7.0], kind='h100')
        assert self._plain(log['yaxis']['ticktext'])[0] == "100k"
        lin = m_datacenters._dc_layout(False, "Compute (H100-equiv)",
                            datetime(2024, 1, 1), datetime(2028, 1, 1),
                            y_range=[0, 5.5e6], kind='h100')
        assert lin['yaxis']['ticktext'] == ["0", "1M", "2M", "3M", "4M", "5M"]

    def test_dispatcher_covers_every_metric_kind(self):
        """The snapshot bar chart builds its own axis through `_dc_axis_ticks`,
        so the dispatcher — not `_dc_layout` — is what keeps it in step. It used
        to hand-roll the same branching and had no 'flop' case, printing raw
        operation counts under bars labelled in log OP."""
        assert self._plain(m_datacenters._dc_axis_ticks([27.0, 28.5], True, 'flop')[1])[0] \
            == "27"
        assert "month" in m_datacenters._dc_axis_ticks([0.0, 2.0], True, 'traintime')[1][0]
        assert self._plain(m_datacenters._dc_axis_ticks([4.0, 7.0], True, 'h100')[1])[0] \
            == "10k"
        assert m_datacenters._dc_axis_ticks(None, False, 'h100') is None

    def test_values_and_hovers_stay_raw_counts(self):
        """Nothing downstream is rescaled — _dc_fmt_value still takes raw
        counts, so the hovers and _cc_company_buildout keep working."""
        assert m_datacenters._dc_fmt_value(1824153.6, 'h100') == "1.82M"
        assert m_datacenters._dc_fmt_value(816321, 'h100') == "816k"
        ser = m_datacenters._dc_series_for_metric(datasets.dc_all(), 'h100')
        biggest = max(v for d in ser.values() for _, v in d['pts'])
        assert biggest > 1e6, "series must still hold raw H100 counts"


class TestDcCompanyAliases:
    """Distinct Epoch labels that presentation treats as one company.

    Google is the case that motivated the map: every Google site is
    Owner="Google", but only some carry Users="Google DeepMind #speculative",
    and company_for() is user-first — so one TPU fleet split in two on nothing
    but whether Epoch filled an optional cell. The split drew two Google lines
    (Google blue landing on the smaller one), made the pooled Columbus cluster
    depend on both its Google sites happening to share a tag, and left the
    quarterly table reporting the minority series."""

    def _dc_meta_rows(self):
        return list(csv.DictReader(open(
            os.path.join(_APP_DIR, "data_centers.csv"))))

    def test_no_aliased_label_survives_into_company_labels(self):
        labels = {dc['company'] for dc in datasets.dc_all()}
        for alias, target in d_datacenters._DC_COMPANY_ALIASES.items():
            assert alias not in labels, f"{alias!r} was not merged into {target!r}"
            assert target in labels, f"alias target {target!r} matches no site"

    def test_every_google_owned_site_is_one_company(self):
        """Against the live CSV, so a refresh that tags (or untags) a site's
        Users cell can't re-split the fleet."""
        by_name = {dc['name']: dc['company'] for dc in datasets.dc_all()}
        owned = {(r.get('Name') or '').strip()
                 for r in self._dc_meta_rows()
                 if d_datacenters._dc_clean_owner(r.get('Owner', '')).startswith('Google')}
        assert len(owned) > 1
        labelled = {by_name[n] for n in owned if n in by_name}
        assert labelled == {'Google'}, labelled

    def test_merge_is_load_bearing(self):
        """Both spellings are actually present upstream — if Epoch ever stops
        emitting the DeepMind tag the map is dead weight and can go."""
        users = {d_datacenters._dc_clean_owner((r.get('Users', '') or '').split(',')[0])
                 for r in self._dc_meta_rows()}
        assert 'Google DeepMind' in users
        assert 'Google' in {d_datacenters._dc_clean_owner(r.get('Owner', ''))
                            for r in self._dc_meta_rows()}

    def test_no_company_label_is_a_qualified_form_of_another(self):
        """Catches the next "Meta AI" vs "Meta" style split before it ships."""
        labels = {dc['company'] for dc in datasets.dc_all()}
        for a in labels:
            for b in labels:
                if a != b and b.startswith(a + ' '):
                    pytest.fail(f"{b!r} looks like a split-off of {a!r}; "
                                "add it to _DC_COMPANY_ALIASES")

    def test_alias_targets_keep_their_brand_colour(self):
        """The merged label is the one that draws, so it's the one that needs
        the colour — under the split, Google blue went to the smaller line."""
        for target in set(d_datacenters._DC_COMPANY_ALIASES.values()):
            assert target in m_datacenters._DC_COLORS

    def test_headline_companies_resolve_without_aliasing(self):
        """_dc_company_series() keys are the merged labels; the quarterly table
        that used to sit on the tab carried its own alias tuple and silently
        picked the minority Google series, which is the failure guarded here."""
        series = {n: v for n, v in
                  m_datacenters._dc_series_for_metric(datasets.dc_all(), 'h100').items()
                  if v['company'] not in m_datacenters._DC_EXCLUDE_COMPANIES}
        comp = m_datacenters._dc_company_series(series)
        assert comp.get("Google"), "Google has no series"
        # Compared against every Google-*owned* site in the CSV, not just the
        # ones currently labelled Google, so the column can't quietly fall back
        # to a subset of the fleet the way the old alias tuple did.
        owned = {(r.get('Name') or '').strip()
                 for r in self._dc_meta_rows()
                 if d_datacenters._dc_clean_owner(r.get('Owner', '')).startswith('Google')}
        pts = [val for n in owned if n in series
               for _d, val in series[n]['pts']]
        assert max(v for _d, v, _n in comp['Google']) == max(pts)


class TestDcHiddenCompanies:
    """Size gates the colocation/neutral-host exclusion.

    _DC_EXCLUDE_COMPANIES names companies that aren't AI labs. Hiding them
    unconditionally would understate "Largest single data center" whenever one
    of their sites is the largest."""

    def _peak(self, co, cap=None):
        return m_datacenters._dc_company_peak_h100(datasets.dc_all(), cap_date=cap).get(co, 0.0)

    def test_hidden_is_a_subset_of_the_exclude_list(self):
        """The size gate only ever un-hides — it must never drop an AI lab."""
        hidden = m_datacenters._dc_hidden_companies(datasets.dc_all())
        assert hidden <= m_datacenters._DC_EXCLUDE_COMPANIES

    def test_a_big_host_is_charted_and_a_small_one_is_not(self):
        hidden = m_datacenters._dc_hidden_companies(datasets.dc_all())
        cap = datetime.now() + timedelta(days=m_datacenters._DC_EXCLUDE_HORIZON_DAYS)
        for co in m_datacenters._DC_EXCLUDE_COMPANIES:
            big = self._peak(co, cap) >= m_datacenters._DC_EXCLUDE_MIN_H100
            assert (co not in hidden) == big, (
                f"{co!r} peak {self._peak(co, cap):,.0f} vs threshold "
                f"{m_datacenters._DC_EXCLUDE_MIN_H100:,}")

    def test_the_largest_site_in_the_data_is_actually_charted(self):
        """The bug that motivated the change: whoever owns the biggest site,
        the envelope has to end on it."""
        series = {n: v for n, v in
                  m_datacenters._dc_series_for_metric(datasets.dc_all(), 'h100').items()
                  if v['company'] not in m_datacenters._dc_hidden_companies(datasets.dc_all())}
        env = m_datacenters._dc_envelope(series)
        biggest = max((p['h100'], dc['name']) for dc in datasets.dc_all()
                      for p in dc['points'] if p.get('h100') is not None)
        assert max(v for _d, v, _n, _c in env) == biggest[0]
        assert biggest[1] in {n for _d, _v, n, _c in env}

    def test_current_roster_is_what_the_tab_says_it_is(self):
        """The calibration guard. The tab's scope caption names who the rule
        adds, so a roster move has to be looked at rather than absorbed
        silently. A company leaves this set two ways: its largest site drops
        under _DC_EXCLUDE_MIN_H100 inside the rolling horizon, or Epoch
        re-attributes its capacity to a real tenant so the landlord label
        stops owning any site at all. DayOne left that way when Epoch filled
        Nusajaya's Owner, and rejoined on the 2026-09-29 pull, which blanked it
        again and added Kempas (also no Owner/Users). The horizon is pinned at
        _ROSTER_ASOF, so this fails only when the data changes; the rolling
        roster (STACK joins ~six months later) is
        test_roster_only_ever_grows_as_the_horizon_rolls's job. When this
        fails, retarget deliberately (accept the joiner, or move
        _DC_EXCLUDE_MIN_H100 / _DC_EXCLUDE_HORIZON_DAYS) rather than
        loosening it."""
        charted = m_datacenters._DC_EXCLUDE_COMPANIES - m_datacenters._dc_hidden_companies(
            datasets.dc_all(), now=self._ROSTER_ASOF)
        assert charted == {'QTS', 'Microsoft', 'Vantage', 'DayOne'}, charted

    _ROSTER_ASOF = datetime(2026, 10, 12)

    def test_roster_only_ever_grows_as_the_horizon_rolls(self):
        """Who appears may move as planned buildout comes inside the horizon —
        Vantage did — but a company already charted must never drop back out
        as time passes, which would read as a site ceasing to exist."""
        now = datetime.now()
        prev = None
        for off in (-365, -183, 0, 183, 365):
            charted = (m_datacenters._DC_EXCLUDE_COMPANIES
                       - m_datacenters._dc_hidden_companies(
                           datasets.dc_all(), now=now + timedelta(days=off)))
            if prev is not None:
                assert prev <= charted, (off, prev, charted)
            prev = charted

    def test_roster_ignores_the_users_projection_window(self):
        """dc_end_year caps the charts, never the roster — otherwise sites blink
        in and out as the slider moves. Cutting the catalogue at each offered
        end year past the horizon leaves the roster alone; an uncapped peak
        would not (STACK clears the bar only on its post-horizon plan)."""
        now = self._ROSTER_ASOF
        roster = m_datacenters._dc_hidden_companies(datasets.dc_all(), now=now)
        horizon = now + timedelta(days=m_datacenters._DC_EXCLUDE_HORIZON_DAYS)
        for year in m_datacenters._DC_END_YEARS:
            cut = max(datetime(year, 12, 31), horizon)
            dcs = [dict(dc, points=[p for p in dc['points'] if p['date'] <= cut])
                   for dc in datasets.dc_all()]
            assert m_datacenters._dc_hidden_companies(dcs, now=now) == roster, year
        # And the function takes no metric/window argument that could vary it.
        import inspect
        params = set(inspect.signature(m_datacenters._dc_hidden_companies).parameters)
        assert params == {'dcs', 'now'}

    def test_uncapped_peaks_would_defeat_the_exclusion(self):
        """Why the horizon exists: on buildout announced for 2028+, nearly
        every listed host clears the bar and the list stops meaning anything."""
        uncapped = m_datacenters._dc_company_peak_h100(datasets.dc_all())
        clears = {co for co in m_datacenters._DC_EXCLUDE_COMPANIES
                  if uncapped.get(co, 0.0) >= m_datacenters._DC_EXCLUDE_MIN_H100}
        assert clears > (m_datacenters._DC_EXCLUDE_COMPANIES
                         - m_datacenters._dc_hidden_companies(datasets.dc_all()))

    def test_compute_capabilities_frontier_stays_lab_only(self):
        """The two tabs differ on purpose: a compute-vs-capability frontier
        needs every point attributable to a lab that ships models, so it keeps
        the unconditional exclusion even for the hosts the DC tab now charts."""
        cap = datetime.now() + timedelta(days=365)
        front = m_china._cc_trainflop_frontier(datasets.dc_all(), cap, with_names=True)
        by_name = {dc['name']: dc['company'] for dc in datasets.dc_all()}
        leaders = {name for _d, _v, name, _sd in front}
        assert leaders
        for site in leaders:
            assert by_name.get(site) not in m_datacenters._DC_EXCLUDE_COMPANIES, site
        # A host site ten times the biggest lab site leads the DC tab's
        # envelope and still never enters this frontier — otherwise the half
        # above could pass only because no host happens to lead.
        host = sorted(m_datacenters._DC_EXCLUDE_COMPANIES)[0]
        big = max(datasets.dc_all(), key=lambda dc: max(
            (p.get('h100') or 0) for p in dc['points'] if p['date'] <= cap))
        fake = dict(big, name='Synthetic host site', company=host,
                    tenant=host, operator=host, users=[], attributed=False,
                    points=[{k: (v * 10 if isinstance(v, float) else v)
                             for k, v in p.items()} for p in big['points']])
        dcs = datasets.dc_all() + [fake]
        front = m_china._cc_trainflop_frontier(dcs, cap, with_names=True)
        assert fake['name'] not in {name for _d, _v, name, _sd in front}
        series = {n: v for n, v in
                  m_datacenters._dc_series_for_metric(dcs, 'h100', cap_date=cap).items()
                  if v['company'] not in m_datacenters._dc_hidden_companies(dcs)}
        assert fake['name'] in {n for _d, _v, n, _c in m_datacenters._dc_envelope(series)}


class TestDcUnattributedCompanies:
    """The † mark: capacity Epoch records no tenant for."""

    def test_marks_exactly_the_name_token_fallbacks(self):
        un = m_datacenters._dc_unattributed_companies(datasets.dc_all())
        for dc in datasets.dc_all():
            if dc['company'] in un:
                assert not dc['attributed'], (
                    f"{dc['name']} has a recorded user/owner but its company "
                    f"{dc['company']!r} is marked unattributed")
        # And the converse: a company with no attributed site is marked.
        attributed = {dc['company'] for dc in datasets.dc_all() if dc['attributed']}
        assert {dc['company'] for dc in datasets.dc_all()} - attributed == un

    def test_one_attributed_site_clears_the_whole_company(self):
        """Microsoft is listed as its own sites' user, so it is charted plain
        even though it shares the exclude list with the landlords."""
        un = m_datacenters._dc_unattributed_companies(datasets.dc_all())
        assert 'Microsoft' not in un
        assert m_datacenters._dc_co_label('Microsoft', un) == 'Microsoft'

    def test_landlord_labels_carry_the_mark(self):
        un = m_datacenters._dc_unattributed_companies(datasets.dc_all())
        charted = m_datacenters._DC_EXCLUDE_COMPANIES - m_datacenters._dc_hidden_companies(datasets.dc_all())
        marked = [c for c in charted if c in un]
        assert marked, "no charted host is unattributed — is the mark dead?"
        for co in marked:
            assert m_datacenters._dc_co_label(co, un) == co + m_datacenters._DC_UNATTRIBUTED_MARK

    def test_labs_are_never_marked(self):
        un = m_datacenters._dc_unattributed_companies(datasets.dc_all())
        for co in ["OpenAI", "Anthropic", "Google", "Meta"]:
            assert co not in un

    def test_and_list_reads_as_prose(self):
        assert fmt._and_list([]) == ""
        assert fmt._and_list(["a"]) == "a"
        assert fmt._and_list(["a", "b"]) == "a and b"
        assert fmt._and_list(["a", "b", "c"]) == "a, b and c"


class TestDcNetworkClusters:
    """The curated map of sites that could share one training job."""

    def test_every_clustered_site_exists_in_the_live_csv(self):
        """The registry is hand-written, so a data refresh that renames a site
        must fail here rather than silently drop it out of its cluster."""
        known = {dc['name'] for dc in datasets.dc_all()}
        for label, _basis, names in m_datacenters._DC_NETWORK_CLUSTERS:
            for name in names:
                assert name in known, f"{label}: unknown site {name!r}"

    def test_registry_is_well_formed(self):
        labels = set()
        for label, basis, names in m_datacenters._DC_NETWORK_CLUSTERS:
            assert basis in m_datacenters._DC_NETWORK_LEVELS, label
            assert len(names) >= 2, f"{label} is not a cluster"
            assert len(set(names)) == len(names), label
            assert label not in labels, f"{label} is used twice"
            labels.add(label)
        # Within one basis a site may belong to at most one cluster, or
        # "largest group" would depend on dict ordering.
        for basis in m_datacenters._DC_NETWORK_LEVELS:
            seen = set()
            for label, b, names in m_datacenters._DC_NETWORK_CLUSTERS:
                if b != basis:
                    continue
                for name in names:
                    assert name not in seen, f"{name} is in two {basis} clusters"
                    seen.add(name)

    def test_a_wider_basis_subsumes_the_clusters_it_touches(self):
        """The levels are nested by overwriting, so a 'plausible' region that
        names *some* of a metro cluster's sites would re-cut that cluster rather
        than widen it — and the wider setting could then show less capacity."""
        by_basis = {}
        for label, basis, names in m_datacenters._DC_NETWORK_CLUSTERS:
            by_basis.setdefault(basis, []).append((label, set(names)))
        for i, basis in enumerate(m_datacenters._DC_NETWORK_LEVELS):
            for label, names in by_basis.get(basis, []):
                for lower in m_datacenters._DC_NETWORK_LEVELS[:i]:
                    for lo_label, lo_names in by_basis.get(lower, []):
                        if names & lo_names:
                            assert lo_names <= names, (
                                f"{label} splits {lo_label}: missing "
                                f"{sorted(lo_names - names)}")

    def test_each_level_is_a_superset_of_the_one_before(self):
        prox = m_datacenters._dc_network_site_clusters('proximity')
        fab = m_datacenters._dc_network_site_clusters('fabric')
        plaus = m_datacenters._dc_network_site_clusters('plausible')
        assert set(prox) < set(fab) < set(plaus)
        assert m_datacenters._dc_network_site_clusters() == fab, "default is 'fabric'"
        assert "Microsoft Fairwater Wisconsin" in fab
        assert "Microsoft Fairwater Wisconsin" not in prox
        # A proximity cluster keeps its own label until a wider basis absorbs
        # it whole. Every metro cluster is absorbed today (Memphis into the
        # Mid-South region); a cluster no region names would keep its label.
        assert prox["Colossus 2"] == fab["Colossus 2"] == "Memphis, TN"
        assert plaus["Colossus 2"] == "Mid-South"

    def test_every_plausible_region_pools_something(self):
        """A region where every site belongs to a different company pools
        nothing — the speculative level lists only groups that act."""
        companies = {dc['name']: dc['company'] for dc in datasets.dc_all()}
        for label, basis, names in m_datacenters._DC_NETWORK_CLUSTERS:
            if basis != 'plausible':
                continue
            cos = [companies[n] for n in names]
            assert len(cos) > len(set(cos)), f"{label} pools nothing"

    def test_network_options_registry_is_well_formed(self):
        assert m_datacenters._DC_DEFAULTS["dc_pool_n"] in m_datacenters._DC_NETWORK_OPTIONS
        assert m_datacenters._DC_DEFAULTS["dc_pool_n"] == "Nearby + announced fabric"
        assert "dc_pool_n" in m_datacenters._DC_RESET_KEYS
        assert set(m_datacenters._DC_NETWORK_OPTIONS.values()) == {
            'fabric', 'plausible', 'proximity', 'none', 'all'}
        assert set(m_datacenters._DC_NETWORK_LEVELS) <= set(m_datacenters._DC_NETWORK_OPTIONS.values())


class TestDcCompanyNetworkedSeries:
    """Pooling a company's largest networkable group of sites."""

    @staticmethod
    def _series():
        d = datetime
        return {
            # Two sites in one cluster, one far away, plus a second company.
            "NearA": {"company": "LabA", "pts": [(d(2025, 1, 1), 10.0),
                                                 (d(2026, 1, 1), 40.0)]},
            "NearB": {"company": "LabA", "pts": [(d(2025, 6, 1), 20.0)]},
            "Far":   {"company": "LabA", "pts": [(d(2025, 6, 1), 25.0)]},
            "Solo":  {"company": "LabB", "pts": [(d(2025, 1, 1), 7.0)]},
        }

    _CLUSTERS = {"NearA": "Metro", "NearB": "Metro"}

    def test_no_clusters_reproduces_the_single_largest_series(self):
        """cluster_of={} must be the chart directly above this one, exactly —
        the two sit together and would look broken if they drifted."""
        ser = self._series()
        net = m_datacenters._dc_company_networked_series(ser, {})
        single = m_datacenters._dc_company_series(ser)
        assert set(net) == set(single)
        for co in single:
            assert ([(d, v) for d, v, _, _ in net[co]]
                    == [(d, v) for d, v, _ in single[co]])

    def test_pools_only_within_a_cluster(self):
        steps = m_datacenters._dc_company_networked_series(self._series(),
                                                self._CLUSTERS)["LabA"]
        by_date = {d: (v, names, label) for d, v, names, label in steps}
        # Jan 2025: only NearA exists — a lone site, so no cluster label.
        assert by_date[datetime(2025, 1, 1)] == (10.0, ("NearA",), None)
        # Jun 2025: the clustered pair (10+20) beats the bigger lone site (25).
        assert by_date[datetime(2025, 6, 1)] == (30.0, ("NearB", "NearA"),
                                                 "Metro")
        # Jan 2026: NearA scales up; "Far" is never added in.
        assert by_date[datetime(2026, 1, 1)] == (60.0, ("NearA", "NearB"),
                                                 "Metro")

    def test_a_lone_site_can_beat_a_cluster(self):
        """The biggest *group* wins, which is sometimes a single building."""
        ser = self._series()
        ser["Far"]["pts"] = [(datetime(2025, 6, 1), 500.0)]
        steps = m_datacenters._dc_company_networked_series(ser, self._CLUSTERS)["LabA"]
        last = steps[-1]
        assert last[1] == 500.0 and last[2] == ("Far",) and last[3] is None

    def test_unrestricted_pools_the_whole_fleet(self):
        steps = m_datacenters._dc_company_networked_series(self._series(), None)["LabA"]
        _d, val, names, label = steps[-1]
        assert val == 40.0 + 20.0 + 25.0
        assert names == ("NearA", "Far", "NearB") and label == "all sites"

    def test_clustering_never_reduces_capacity_on_live_data(self):
        """Every basis is a superset of the one below it, so the lines can only
        rise as networking is allowed."""
        ser = m_datacenters._dc_series_for_metric(datasets.dc_all(), 'h100')
        ser = {n: d for n, d in ser.items()
               if d['company'] not in m_datacenters._DC_EXCLUDE_COMPANIES}
        runs = [
            m_datacenters._dc_company_networked_series(ser, {}),
            *[m_datacenters._dc_company_networked_series(
                ser, m_datacenters._dc_network_site_clusters(level))
              for level in m_datacenters._DC_NETWORK_LEVELS],
            m_datacenters._dc_company_networked_series(ser, None),
        ]
        at = datetime(2027, 6, 30)

        def val(steps):
            cur = [s for s in steps if s[0] <= at]
            return cur[-1][1] if cur else None

        for co in runs[0]:
            vals = [v for v in (val(r[co]) for r in runs) if v is not None]
            assert vals == sorted(vals), co

    def test_clusters_actually_change_a_real_company(self):
        """Guards against a registry that silently matches nothing."""
        ser = m_datacenters._dc_series_for_metric(datasets.dc_all(), 'h100')
        ser = {n: d for n, d in ser.items()
               if d['company'] not in m_datacenters._DC_EXCLUDE_COMPANIES}
        plain = m_datacenters._dc_company_networked_series(ser, {})
        clustered = m_datacenters._dc_company_networked_series(
            ser, m_datacenters._dc_network_site_clusters())
        at = datetime(2027, 6, 30)

        def val(steps):
            cur = [s for s in steps if s[0] <= at]
            return cur[-1][1] if cur else None

        assert any(val(clustered[co]) > val(plain[co]) for co in plain
                   if val(plain[co]) is not None)

    def test_traintime_metric_pools_as_a_sum(self):
        """'Capacity' metrics store runs-per-2mo, so networking sites adds runs
        (and therefore shortens the displayed time to train one model): a pooled
        step is exactly its sites' runs added, and beats the largest site."""
        ser = m_datacenters._dc_series_for_metric(datasets.dc_all(), 'mythos')
        ser = {n: d for n, d in ser.items()
               if d['company'] not in m_datacenters._DC_EXCLUDE_COMPANIES}
        one = m_datacenters._dc_company_networked_series(ser, {})
        net = m_datacenters._dc_company_networked_series(ser,
                                              m_datacenters._dc_network_site_clusters())
        at = datetime(2027, 6, 30)
        pooled_cos = set()
        for co, steps in net.items():
            cur = [s for s in steps if s[0] <= at]
            if not cur or len(cur[-1][2]) < 2:
                continue
            d, v, names, _label = cur[-1]
            assert v == pytest.approx(sum(m_datacenters._dc_val_at(ser[n]['pts'], d)
                                          for n in names)), co
            single = [s for s in one[co] if s[0] <= at][-1][1]
            assert v > single, co
            pooled_cos.add(co)
        assert pooled_cos, "no company pools two sites by mid-2027"


class TestDcProjectionRange:
    """The Data Centers tab's chart window is a sidebar range, URL-tracked."""

    def test_projection_range_registry_is_well_formed(self):
        assert m_datacenters._DC_DEFAULTS["dc_start_year"] in m_datacenters._DC_START_YEARS
        assert m_datacenters._DC_DEFAULTS["dc_end_year"] in m_datacenters._DC_END_YEARS
        # No allowed pairing can invert the window.
        assert max(m_datacenters._DC_START_YEARS) <= min(m_datacenters._DC_END_YEARS)
        keys, defaults = url_state._all_tracked()
        for k in ("dc_start_year", "dc_end_year"):
            assert k in m_datacenters._DC_RESET_KEYS       # reset button clears it
            assert k in keys                    # and it round-trips through the URL
            assert defaults[k] == m_datacenters._DC_DEFAULTS[k]


class TestDcTrainFlopWindows:
    """The 2mo and 6mo train-FLOP metrics differ only in the run window."""

    def test_six_month_flop_is_three_times_the_two_month_flop(self):
        """And a point with no performance figure carries neither."""
        pts = [p for dc in d_datacenters.load_data_centers() for p in dc['points']]
        assert any(p['perf'] is not None for p in pts)
        for p in pts:
            if p['perf'] is None:
                assert p['train_flop'] is None and p['train_flop_6mo'] is None
            else:
                assert p['train_flop_6mo'] == pytest.approx(3 * p['train_flop'])

    # label → (stored key, kind, run_days); every other metric has no run
    # length and is neither a FLOP nor a train-time metric.
    _RUN_METRICS = {
        "2mo train log OP": ("train_flop", "flop", d_datacenters._DAYS_2MO),
        "6mo train log OP": ("train_flop_6mo", "flop", d_datacenters._DAYS_6MO),
        "Capacity (time to GPT-5)": ("gpt5s", "traintime", None),
        "Capacity (time to Mythos)": ("mythos", "traintime", None),
    }

    @pytest.mark.parametrize("label", list(m_datacenters._DC_METRICS))
    def test_metric_registry_row(self, label):
        """Only the train-OP metrics carry a run length, which the hover
        milestones and timing shifts read."""
        cfg = m_datacenters._DC_METRICS[label]
        if label in self._RUN_METRICS:
            key, kind, run_days = self._RUN_METRICS[label]
            assert (cfg["key"], cfg["kind"]) == (key, kind)
            assert cfg.get("run_days") == run_days
        else:
            assert "run_days" not in cfg
            assert cfg["kind"] not in ("flop", "traintime")

    def test_timing_shift_follows_the_metric_run_length(self):
        # Construction is the site's own date; the other two milestones are one
        # training run (and, for release, the trained-to-release lag) later.
        lag = ship_lag._SHIP_LAG_DEFAULTS["us_ship_lag"]
        assert m_datacenters._dc_timing_shift("Data center construction", d_datacenters._DAYS_6MO) == 0
        assert m_datacenters._dc_timing_shift("Training run finished") == d_datacenters._DAYS_2MO
        assert m_datacenters._dc_timing_shift("Training run finished", d_datacenters._DAYS_6MO) == d_datacenters._DAYS_6MO
        assert m_datacenters._dc_timing_shift("Model release") == d_datacenters._DAYS_2MO + lag
        assert (m_datacenters._dc_timing_shift("Model release", d_datacenters._DAYS_6MO)
                == d_datacenters._DAYS_6MO + lag)
        assert m_datacenters._DC_DEFAULTS["dc_timing"] in m_datacenters._DC_TIMING_OPTIONS
        # Chinese sites, at home or abroad, release on China's lag.
        cn = ship_lag._SHIP_LAG_DEFAULTS["cn_ship_lag"]
        assert m_datacenters._dc_release_lag(country=m_datacenters._DC_CTY_CN) == cn
        assert m_datacenters._dc_release_lag(country=m_datacenters._DC_CTY_CN_ACCESS) == cn
        assert m_datacenters._dc_release_lag(m_datacenters._DC_CN_ACCESS_ABROAD[0], "Malaysia") == cn
        # A US site's is one model's own lag, not the frontier's lead.
        assert (m_datacenters._dc_release_lag("Any US site", m_datacenters._DC_CTY_US)
                == ship_lag._US_MODEL_LAG)
        assert (m_datacenters._dc_timing_shift("Model release", d_datacenters._DAYS_2MO, cn)
                == d_datacenters._DAYS_2MO + cn)

    def test_value_reads_as_log10_operations(self):
        assert m_datacenters._dc_fmt_value(1e28, 'flop') == "28 log OP"
        assert m_datacenters._dc_fmt_value(2e28, 'flop') == "28.3 log OP"
        assert m_datacenters._dc_fmt_value(3.16e26, 'flop') == "26.5 log OP"
        assert m_datacenters._dc_fmt_value(0, 'flop') == "—"
        assert m_datacenters._dc_fmt_value(None, 'flop') == "—"

    def test_stored_values_stay_raw_counts(self):
        # Only the display is logged — pooling several sites is still a plain
        # sum of operation counts, which logging would silently break.
        dcs = d_datacenters.load_data_centers()
        pts = [p for dc in dcs for p in dc['points'] if p['train_flop']]
        assert max(p['train_flop'] for p in pts) > 1e20

    def test_axis_ticks_are_round_log_values(self):
        vals, text = m_datacenters._dc_logop_ticks([27.0, 28.3], log_scale=True)
        plain = [re.sub(r'<[^>]+>', '', t) for t in text]
        assert plain == ["27", "27.2", "27.4", "27.6", "27.8", "28", "28.2"]
        assert vals == pytest.approx([10.0 ** float(t) for t in plain])
        # Whole decades keep the full tickfont; the steps between are shrunk.
        assert text[0] == "27" and "font-size" in text[1]

    def test_axis_ticks_never_repeat_a_label(self):
        for rng, log in (([24.0, 29.0], True), ([27.9, 28.05], True),
                         ([1e27, 3e27], False), ([0, 3e27], False)):
            out = m_datacenters._dc_logop_ticks(rng, log_scale=log)
            plain = [re.sub(r'<[^>]+>', '', t) for t in out[1]]
            assert plain == sorted(plain, key=float)
            assert len(set(plain)) == len(plain)

    def test_axis_ticks_none_without_a_usable_range(self):
        assert m_datacenters._dc_logop_ticks(None, log_scale=True) is None
        assert m_datacenters._dc_logop_ticks([0.0, 0.0], log_scale=False) is None

    def test_layout_labels_the_flop_axis_in_log_ops(self):
        lay = m_datacenters._dc_layout(True, "6mo train log OP",
                            datetime(2024, 1, 1), datetime(2028, 1, 1),
                            y_range=[27.0, 28.3], kind='flop')
        assert lay['yaxis']['tickmode'] == 'array'
        assert "28" in [re.sub(r'<[^>]+>', '', t)
                        for t in lay['yaxis']['ticktext']]
        # No raw 1e+28-style label survives.
        assert not any('e+' in t for t in lay['yaxis']['ticktext'])


class TestDcTrainTime:
    """The two 'Capacity' metrics store runs-per-2mo but display time-to-train."""

    def test_duration_units_scale_with_magnitude(self):
        assert fmt._fmt_duration_days(0.02) == "~29 min"
        assert fmt._fmt_duration_days(0.25) == "~6 hours"
        assert fmt._fmt_duration_days(1) == "~1 day"
        assert fmt._fmt_duration_days(7) == "~1 week"
        assert fmt._fmt_duration_days(30.4375) == "~1 month"
        assert fmt._fmt_duration_days(365.25) == "~1 year"

    def test_duration_rejects_nonpositive_and_missing(self):
        for bad in (None, 0, -3, float('nan'), float('inf')):
            assert fmt._fmt_duration_days(bad) == "—"

    def test_value_is_the_time_for_one_run(self):
        # v = runs the site fits in the 2-month window, so 1 run == 2 months
        # and 60 runs == one day each.
        assert m_datacenters._dc_fmt_value(1.0, 'traintime') == "~2 months"
        assert m_datacenters._dc_fmt_value(60.0, 'traintime') == "~1 day"
        assert m_datacenters._dc_fmt_value(0.0, 'traintime') == "—"
        assert m_datacenters._dc_fmt_value(None, 'traintime') == "—"
        # A bigger stored value (more runs) reads as less time.
        assert [m_datacenters._dc_fmt_value(v, 'traintime') for v in (0.5, 5.0, 50.0)] \
            == ["~3.9 months", "~1.7 weeks", "~1.2 days"]

    def test_axis_ticks_are_round_durations_inside_the_range(self):
        vals, text = m_datacenters._dc_duration_ticks([0.0, 2.0], log_scale=True)
        assert all(1.0 <= v <= 100.0 for v in vals)
        assert text == [m_datacenters._dc_fmt_value(v, 'traintime') for v in vals]
        assert "~1 day" in text and "~2 months" in text
        # Strictly increasing positions == strictly decreasing durations.
        assert vals == sorted(vals)

    def test_axis_ticks_none_without_a_range(self):
        assert m_datacenters._dc_duration_ticks(None, log_scale=True) is None
        assert m_datacenters._dc_duration_ticks([6.0, 8.0], log_scale=True) is None

    def test_layout_labels_the_axis_in_durations(self):
        lay = m_datacenters._dc_layout(True, "Capacity (time to Mythos)",
                            datetime(2024, 1, 1), datetime(2028, 1, 1),
                            y_range=[0.0, 2.0], kind='traintime')
        assert lay['yaxis']['tickmode'] == 'array'
        assert "~1 day" in lay['yaxis']['ticktext']
        # Other kinds keep the plain numeric log ticks.
        plain = m_datacenters._dc_layout(True, "2mo train log OP",
                              datetime(2024, 1, 1), datetime(2028, 1, 1),
                              y_range=[0.0, 2.0])
        assert "~1 day" not in plain['yaxis']['ticktext']


class TestDcByCountry:
    """The by-country panel at the bottom of the Data Centers tab."""

    def _series(self, key='h100', cap=datetime(2027, 12, 31)):
        return m_datacenters._dc_series_for_metric(datasets.dc_all(), key, cap_date=cap)

    def _country_of(self):
        return {dc['name']: m_datacenters._dc_site_country(dc) for dc in datasets.dc_all()}

    def test_loader_carries_country(self):
        by = {dc['name']: dc['country'] for dc in datasets.dc_all()}
        assert by["VNET Bayin Ulanqab"] == "China"
        assert by["OpenAI Stargate Abilene"] == "United States"

    def test_country_fallback_only_names_sites_epoch_left_blank(self):
        """The fallback exists for timeline-only names with no metadata row. A
        refresh that gives them a row (or renames them) should retire it, and
        a new blank needs one: the two sets are equal (both empty today)."""
        blank = {dc['name'] for dc in datasets.dc_all() if not dc['country']}
        assert set(m_datacenters._DC_COUNTRY_FALLBACK) == blank
        assert all(m_datacenters._dc_site_country(dc) for dc in datasets.dc_all()), \
            "a site has no country even after the fallback"

    def test_china_abroad_sites_exist_and_are_not_in_china(self):
        by = {dc['name']: m_datacenters._dc_site_country(dc) for dc in datasets.dc_all()}
        for name in m_datacenters._DC_CN_ACCESS_ABROAD:
            assert name in by, name
            assert by[name] != m_datacenters._DC_CTY_CN, name

    def test_abroad_scope_moves_sites_rather_than_copying_them(self):
        series = self._series()
        dom = m_datacenters._dc_country_groups(series, self._country_of(), 'domestic')
        abroad = m_datacenters._dc_country_groups(series, self._country_of(), 'abroad')
        assert set(dom[m_datacenters._DC_CTY_CN]) < set(abroad[m_datacenters._DC_CTY_CN_ACCESS])
        moved = set(abroad[m_datacenters._DC_CTY_CN_ACCESS]) - set(dom[m_datacenters._DC_CTY_CN])
        assert moved == set(m_datacenters._DC_CN_ACCESS_ABROAD)
        # Nothing is counted twice: every site lands in exactly one group.
        for groups in (dom, abroad):
            names = [n for g in groups.values() for n in g]
            assert len(names) == len(set(names))
            assert set(names) == set(series)
        # Only the tuple moves: every other Malaysian site stays in Malaysia.
        my = {n for n, c in self._country_of().items()
              if c == "Malaysia" and n in series}
        assert set(abroad.get("Malaysia", ())) == my - set(m_datacenters._DC_CN_ACCESS_ABROAD)
        assert m_datacenters._DC_CTY_CN not in abroad

    def test_sites_abroad_pool_as_one_party_only_on_a_hypothetical_link(self):
        """China-accessible pools its sites abroad as one tenant, but only a
        'plausible' cluster joins them, and the detail says the link is
        hypothetical."""
        series = self._series()
        names = m_datacenters._dc_country_groups(series, self._country_of(),
                                      'abroad')[m_datacenters._DC_CTY_CN_ACCESS]
        abroad = [n for n in m_datacenters._DC_CN_ACCESS_ABROAD if n in series]
        assert len(abroad) >= 2

        def last(level):
            return m_datacenters._dc_country_steps(series, names, 'company',
                                        m_datacenters._dc_network_site_clusters(level))[-1]
        _, v_fab, det_fab = last('fabric')
        _, v_pl, det_pl = last('plausible')
        assert "hypothetical" not in det_fab
        assert v_pl > v_fab
        assert det_pl.startswith(m_datacenters._DC_CN_ABROAD_PARTY)
        assert det_pl.endswith("(hypothetical link)")

    def test_pooling_modes_nest(self):
        """Single site ≤ per-company networked group ≤ whole country, at every
        date, for the US with the default clusters."""
        series = self._series()
        groups = m_datacenters._dc_country_groups(series, self._country_of(), 'abroad')
        cl = m_datacenters._dc_network_site_clusters('fabric')
        us = groups[m_datacenters._DC_CTY_US]
        site = m_datacenters._dc_country_steps(series, us, 'site', cl)
        comp = m_datacenters._dc_country_steps(series, us, 'company', cl)
        whole = m_datacenters._dc_country_steps(series, us, 'country', cl)
        assert site and comp and whole
        for d in (datetime(2025, 6, 1), datetime(2026, 6, 1), datetime(2027, 12, 1)):
            s = m_datacenters._dc_val_at([(x[0], x[1]) for x in site], d)
            c = m_datacenters._dc_val_at([(x[0], x[1]) for x in comp], d)
            w = m_datacenters._dc_val_at([(x[0], x[1]) for x in whole], d)
            assert s <= c <= w, (d, s, c, w)
        # Single site per company is the plain envelope, redrawn.
        comp_none = m_datacenters._dc_country_steps(series, us, 'company', {})
        assert [(x[0], x[1]) for x in comp_none] == [(x[0], x[1]) for x in site]

    def test_fit_anchors_on_last_recorded_step(self):
        series = self._series()
        groups = m_datacenters._dc_country_groups(series, self._country_of(), 'abroad')
        cl = m_datacenters._dc_network_site_clusters('fabric')
        steps = m_datacenters._dc_country_steps(series, groups[m_datacenters._DC_CTY_US], 'site', cl)
        fit = m_datacenters._dc_cty_fit(steps, since=2024)
        assert fit['t0'] == steps[-1][0] and fit['v0'] == steps[-1][1]
        assert 0.3 < fit['g'] < 0.7, "US largest-site pace left ×2–5/yr"
        assert fit['sigma_g'] >= m_datacenters._DC_CTY_SIGMA_G_FLOOR
        assert fit['sigma_g'] >= fit['se']

    def test_fit_refuses_a_short_history(self):
        steps = [(datetime(2027, 1, 1), 1e5, 'x'), (datetime(2027, 3, 1), 2e5, 'x')]
        assert m_datacenters._dc_cty_fit(steps) is None
        assert m_datacenters._dc_cty_fit([]) is None
        assert m_datacenters._dc_cty_fit([(datetime(2027, 1, 1), 0.0, 'x')]) is None

    def test_trajectories_reproduce_the_record_then_fan_out(self):
        steps = [(datetime(2024, 1, 1) + timedelta(days=30 * i), 1e4 * 2 ** i, 'x')
                 for i in range(24)]
        grid = m_datacenters._dc_cty_month_grid(datetime(2024, 1, 1), datetime(2028, 12, 1))
        fit = m_datacenters._dc_cty_fit(steps)
        traj = m_datacenters._dc_cty_trajectories(steps, fit, grid, 200)
        assert traj.shape == (200, len(grid))
        for j, d in enumerate(grid):
            if d <= fit['t0']:
                v = m_datacenters._dc_val_at([(s[0], s[1]) for s in steps], d)
                assert (traj[:, j] == v).all(), d
        last = traj[:, -1]
        assert last.std() > 0 and (last > fit['v0']).mean() > 0.9
        # The cone widens with horizon.
        j1 = grid.index(datetime(2026, 6, 1))
        spread = lambda col: np.log10(np.percentile(col, 90) / np.percentile(col, 10))
        assert spread(traj[:, -1]) > spread(traj[:, j1])
        # Without a fit there is no extrapolation, only the record.
        bare = m_datacenters._dc_cty_trajectories(steps, None, grid, 3)
        assert np.isnan(bare[:, -1]).all()

    def test_borrowed_pace_reanchors(self):
        steps = [(datetime(2024, 1, 1) + timedelta(days=30 * i), 1e4 * 2 ** i, 'x')
                 for i in range(24)]
        other = [(datetime(2026, 1, 1), 5e4, 'y'), (datetime(2027, 1, 1), 7e4, 'y')]
        grid = m_datacenters._dc_cty_month_grid(datetime(2024, 1, 1), datetime(2028, 12, 1))
        fit = m_datacenters._dc_cty_fit(steps)
        traj = m_datacenters._dc_cty_trajectories(other, dict(fit, t0=other[-1][0],
                                                   v0=other[-1][1]), grid, 100,
                                       pace=fit)
        j = grid.index(datetime(2027, 1, 1))
        assert (traj[:, j] == 7e4).all()
        assert np.median(traj[:, -1]) > 7e4

    def test_lag_months(self):
        grid = m_datacenters._dc_cty_month_grid(datetime(2025, 1, 1), datetime(2025, 12, 1))
        leader = np.array([[10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]],
                          dtype=float)
        follower = np.array([[np.nan, 10, 10, 20, 45, 200, 200, 200, 200, 200,
                              200, 200]], dtype=float)
        lag, unresolved = m_datacenters._dc_cty_lag_months(follower, leader, grid)
        assert np.isnan(lag[0, 0]) and not unresolved[0, 0]
        assert lag[0, 1] == 1 and lag[0, 2] == 2      # 10 reached at month 0
        assert lag[0, 3] == 2                          # 20 reached at month 1
        assert lag[0, 4] == 0                          # 45 → first ≥ is 50, month 4
        # 200 is never reached: floored one month past the grid, and flagged.
        assert lag[0, 5] == 5 - 12 and unresolved[0, 5]
        assert lag[0, 11] == -1 and unresolved[0, 11]

    def test_defaults_and_reset_keys(self):
        for k in ("dc_cty_pace", "dc_cty_since", "dc_cty_cones"):
            assert k in m_datacenters._DC_RESET_KEYS and k in m_datacenters._DC_DEFAULTS
        assert m_datacenters._DC_DEFAULTS["dc_cty_pace"] in m_datacenters._DC_CTY_PACE_OPTIONS
        assert m_datacenters._DC_DEFAULTS["dc_cty_since"] in m_datacenters._DC_CTY_SINCE_YEARS
        # The selectboxes have no index= so their first option must be the
        # default, and China-on-the-band is the default on purpose.
        assert list(m_datacenters._DC_CTY_PACE_OPTIONS)[0] == m_datacenters._DC_DEFAULTS["dc_cty_pace"]
        assert m_datacenters._DC_CTY_PACE_OPTIONS[m_datacenters._DC_DEFAULTS["dc_cty_pace"]] == 'band'

    @pytest.mark.usefixtures("no_export_law")
    def test_china_extrapolates_on_the_export_control_band(self):
        """Past its plans mainland China runs on _CC_CN_COMPUTE_LO/HI, the
        pace the China tab uses, and China-accessible on the
        offshore buildout's _DC_CTY_CN_ACCESS_PACE; each is widened to keep
        its own fit in the 80% cone, and every other country still borrows
        the US trend. The offshore band sits above the export-controlled one
        and below the US's own pace (CHINA_COMPUTE_JUDGMENTS.md)."""
        us = {'g': 0.49, 'sigma_g': 0.10, 't0': datetime(2028, 1, 1)}
        own = {'g': 0.40, 'sigma_g': 0.12}
        dom = (m_datacenters._CC_CN_COMPUTE_LO + m_datacenters._CC_CN_COMPUTE_HI) / 2
        acc = sum(m_datacenters._DC_CTY_CN_ACCESS_PACE) / 2
        assert m_datacenters._CC_CN_COMPUTE_LO < m_datacenters._DC_CTY_CN_ACCESS_PACE[0] < acc
        assert dom < acc < m_datacenters._DC_CTY_CN_ACCESS_PACE[1] < us['g']
        for label in m_datacenters._DC_CTY_CN_LABELS:
            mid = acc if label == m_datacenters._DC_CTY_CN_ACCESS else dom
            pace, src = m_datacenters._dc_cty_pace(label, own, us)
            assert src == 'band' and pace['g'] == pytest.approx(mid)
            assert mid + 1.282 * pace['sigma_g'] >= own['g'] - 1e-12
            assert m_datacenters._dc_cty_pace(label, None, us)[0]['g'] == \
                pytest.approx(mid)
            assert m_datacenters._dc_cty_pace(label, own, us, 'us')[1] == 'us'
            assert m_datacenters._dc_cty_pace(label, own, us, 'own') == (own, 'own')
        assert m_datacenters._dc_cty_pace("Norway", own, us) == \
            (dict(us, sigma_g=0.10), 'us')
        assert m_datacenters._dc_cty_pace(m_datacenters._DC_CTY_US, us, us) == (us, 'own')

    def test_china_largest_site_stays_inside_the_named_plans(self):
        """China's median largest site at end-2029, in facility MW, stays
        within the ~1–3 GW SemiAnalysis's China Datacenter Model (Sep 2026)
        names for its biggest campuses (ByteDance's Ulanqab and Horinger,
        ~1 GW planned each through 2029, 2–3 GW upside). If a refresh moves it
        out, re-check against newer reporting rather than loosening the range."""
        series = m_datacenters._dc_series_for_metric(datasets.dc_all(), 'power')
        country_of = {dc['name']: m_datacenters._dc_site_country(dc) for dc in datasets.dc_all()}
        rows = []
        for label, country in ((m_datacenters._DC_CTY_US, m_datacenters._DC_CTY_US),
                               (m_datacenters._DC_CTY_CN_DOMESTIC, m_datacenters._DC_CTY_CN)):
            names = [n for n in series if country_of.get(n) == country]
            rows.append((label, 'country',
                         m_datacenters._dc_country_steps(series, names, 'site', {}), names))
        grid, traj = m_datacenters._pc_projection(
            rows, datasets.dc_all(), datetime(2026, 9, 27),
            since=m_datacenters._DC_DEFAULTS["dc_cty_since"],
            horizon=datetime(2029, 12, 31))
        j = grid.index(datetime(2029, 12, 1))
        assert 1000 < np.nanmedian(traj[m_datacenters._DC_CTY_CN_DOMESTIC][:, j]) < 3000

    def test_us_pace_is_above_the_offshore_band_on_live_data(self):
        """The offshore band is capped below the US's own largest-site pace:
        Chinese tenants abroad build on US-supplied chips in someone else's
        halls, so they should not outrun the leader's own buildout."""
        series = m_datacenters._dc_series_for_metric(datasets.dc_all(), 'train_flop')
        country_of = {dc['name']: m_datacenters._dc_site_country(dc) for dc in datasets.dc_all()}
        us = [n for n in series if country_of.get(n) == m_datacenters._DC_CTY_US]
        fit = m_datacenters._dc_cty_fit(m_datacenters._dc_country_steps(series, us, 'site', {}),
                             since=m_datacenters._DC_DEFAULTS["dc_cty_since"],
                             t_end=datetime(2026, 9, 27) + timedelta(
                                 days=m_datacenters._DC_CTY_PLAN_HORIZON_DAYS))
        assert m_datacenters._DC_CTY_CN_ACCESS_PACE[1] < fit['g']


class TestDcRegionShare:
    """The region buckets (`_DC_REGIONS`) the world-share charts use."""

    def _series(self, key='h100', cap=datetime(2028, 12, 31)):
        return m_datacenters._dc_series_for_metric(datasets.dc_all(), key, cap_date=cap)

    def _country_of(self):
        return {dc['name']: m_datacenters._dc_site_country(dc) for dc in datasets.dc_all()}

    def _grid(self):
        return m_datacenters._dc_cty_month_grid(datetime(2022, 1, 1), datetime(2028, 12, 31))

    def test_regions_match_the_labels_the_chart_promises(self):
        assert [lab for lab, _ in m_datacenters._DC_REGIONS] == \
            ["US domestic", "China domestic", "SEA", "Europe/UK", "UAE"]
        for country, region in (("United States", "US domestic"),
                                ("China", "China domestic"),
                                ("Malaysia", "SEA"), ("Indonesia", "SEA"),
                                ("United Kingdom", "Europe/UK"),
                                ("Portugal", "Europe/UK"),
                                # Europe's non-EU hosts belong with them.
                                ("Norway", "Europe/UK"),
                                ("United Arab Emirates", "UAE"),
                                ("Australia", "Other"), ("", "Other")):
            assert m_datacenters._dc_region_of(country) == region, country

    def test_every_catalogued_country_is_placed_deliberately(self):
        """A share chart drops nothing, so an unnamed country lands in Other.
        Other stays a sliver of catalogued capacity, today and at end-2028; a
        refresh that grows it past that names a country worth a region."""
        series, country_of = self._series(), self._country_of()
        for d in (datetime.now(), datetime(2028, 12, 31)):
            totals = _dc_region_totals(series, country_of, [d])
            whole = sum(v[0] for v in totals.values())
            assert whole > 0, d
            other = totals.get(m_datacenters._DC_REGION_OTHER, [0.0])[0]
            residual = sorted({c for c in country_of.values()
                               if m_datacenters._dc_region_of(c) == m_datacenters._DC_REGION_OTHER})
            assert other / whole < 0.05, (d, other / whole, residual)

    def test_no_country_falls_in_two_regions(self):
        seen = set()
        for _, members in m_datacenters._DC_REGIONS:
            assert not (members & seen)
            seen |= members

class TestNoDuplicateDefinitions:
    """One definition per name at module level.

    A scripted edit that splices on a marker appearing more than once
    duplicates a whole region of the file, and the later copy silently wins at
    import — the app then runs stale code while the tests still pass, because
    the stale copy is self-consistent. Cheap to check, and nothing else does.
    """

    def test_every_top_level_name_is_defined_once(self):
        import ast as _ast
        tree = _app_tree()
        names = [n.name for n in tree.body
                 if isinstance(n, (_ast.FunctionDef, _ast.ClassDef))]
        dupes = sorted({n for n in names if names.count(n) > 1})
        assert not dupes, dupes


class TestExportLaw:
    """The Export Controls Modernization Act, on by default
    (CHINA_COMPUTE_JUDGMENTS.md, 16)."""

    def _stock(self, law):
        d = m_china_sources.load_china_compute_sources(m_china_sources._cn_src_mtime(law=law))
        return d["flow"], d["stock"]

    def test_the_law_is_the_default_and_starts_in_2027(self):
        assert m_china_sources._cn_src_mtime()[1] is True
        (f0, s0), (f1, s1) = self._stock(False), self._stock(True)
        for y in ("2022", "2025", "2026"):
            assert f1[y] == f0[y] and s1[y] == s0[y]

    def test_each_channel_keeps_its_share_and_the_books_balance(self):
        """Domestic and smuggled flows and the rented stock keep their stated
        shares, legal sales are untouched, stocks move by the flows' change
        and every row keeps its order."""
        cs = m_china_sources
        (f0, s0), (f1, s1) = self._stock(False), self._stock(True)
        for key, keep in (("domestic", cs._CN_LAW_DOMESTIC_KEEP),
                          ("smuggled", cs._CN_LAW_SMUGGLED_KEEP)):
            for y, k in keep.items():
                assert f1[str(y)][key][0] == pytest.approx(k * f0[str(y)][key][0])
        for y, k in cs._CN_LAW_REMOTE_KEEP.items():
            assert s1[str(y)]["remote"][0] == pytest.approx(k * s0[str(y)]["remote"][0])
            assert (f1[str(y)]["legal"], s1[str(y)]["legal"]) == (
                f0[str(y)]["legal"], s0[str(y)]["legal"])
            for key in ("domestic", "smuggled", "remote"):
                assert s1[str(y)][key][0] - s1[str(y - 1)][key][0] == pytest.approx(
                    f1[str(y)][key][0], rel=2e-3)
                assert s1[str(y)][key][1] <= s1[str(y)][key][0] <= s1[str(y)][key][2]

    def test_the_result_sits_between_ctss_cases(self):
        """End-2030 use: under no new controls (113M H100e), and above CTS's
        targeted case (23M B300e), which also has steps the act lacks."""
        use = {law: sum(r[0] for r in self._stock(law)[1]["2030"].values())
               for law in (False, True)}
        assert 23e6 * 2.5265 < use[True] < 0.65 * use[False]

    def test_the_training_band_loses_the_growth_the_chips_do(self, monkeypatch):
        """The band keeps the share of its log growth that China's in-China
        stock keeps over 2026-30; off, both bands are the stored ones."""
        def growth(law):
            s = self._stock(law)[1]
            at = lambda y: sum(s[y][k][0] for k in m_china_sources._CN_SRC_IN_CHINA)
            return np.log(at("2030") / at("2026"))
        dc = m_datacenters
        assert growth(True) / growth(False) == pytest.approx(dc._CC_CN_LAW_GROWTH_KEEP, abs=0.01)
        assert dc._cc_cn_band()[1] < dc._CC_CN_COMPUTE_HI
        assert dc._dc_cty_cn_access_pace() == dc._cc_cn_band()
        _patch_everywhere(monkeypatch, "_export_law_on", lambda: False)
        assert dc._cc_cn_band() == (dc._CC_CN_COMPUTE_LO, dc._CC_CN_COMPUTE_HI)
        assert dc._dc_cty_cn_access_pace() == dc._DC_CTY_CN_ACCESS_PACE

    def test_past_2030_domestic_output_follows_the_banned_ceiling(self):
        d = m_china_sources.load_china_compute_sources(m_china_sources._cn_src_mtime())
        duv = m_china_sources.load_duv_production(m_china_sources._duv_mtime())
        cap = {y: m for y, _l, m, _h in duv[f"banned_{m_china_sources._DUV_BAN_ALLOC}"]}
        f = m_china_sources._cn_src_with_policy(datetime(2026, 12, 23), data=d)["flow"]
        assert f["2033"]["domestic"][0] / f["2032"]["domestic"][0] == pytest.approx(
            cap[2033] / cap[2032])

    def test_the_default_distillation_is_the_labs_reported_cut(self):
        """The low end of Anthropic's 90-99%, at IFP's loss per 10x less data."""
        assert m_takeoff._TK_DEFAULTS["tk_cn_distill"] == pytest.approx(
            100 * m_pacing._pc_dist_keep(90))

    def test_the_law_reaches_experiments_as_a_policy_path(self):
        """The calibration's forward rate is the pre-law one: folded into it,
        the cut would count only at the fitted share, 0 for most scenarios."""
        import inspect
        src = inspect.getsource(m_takeoff_runs._cn_tk_run)
        assert "_cn_src_mtime(law=False)" in src and "_cn_law_ratio" in src
        r = m_china_sources._cn_law_ratio(datetime(2026, 12, 23), datetime(2026, 12, 23))
        assert r(0.0) == 1.0 and 0.5 < r(4.0) < 0.65 < r(2.0) < 1.0


@pytest.mark.usefixtures("no_export_law")
class TestChinaComputeSources:
    """China's compute by source: flows add up to stocks, and the
    hatched-estimate rows are exactly the ones with no published number."""

    def _data(self):
        return m_china_sources.load_china_compute_sources(m_china_sources._cn_src_mtime())

    def test_every_period_has_every_source_and_a_valid_interval(self):
        d = self._data()
        keys = {k for k, *_ in m_china_sources._CN_SOURCES}
        assert list(d["flow"]) == list(d["stock"])
        for kind in ("flow", "stock"):
            for p, rows in d[kind].items():
                assert set(rows) == keys, (kind, p)
                for s, (v, lo, hi, basis) in rows.items():
                    assert lo <= v <= hi, (kind, p, s)
                    assert basis in m_china_sources._CN_SRC_BASIS

    def test_stocks_are_the_running_sum_of_flows(self):
        """Except smuggling, whose stock is Epoch's own cumulative row."""
        d = self._data()
        for s in ("legal", "domestic", "remote"):
            run = 0.0
            for p in d["flow"]:
                run += d["flow"][p][s][0]
                assert run == pytest.approx(d["stock"][p][s][0], rel=1e-3)

    def test_only_our_own_history_is_hatched(self):
        """Before the projection, only remote access is ours."""
        d = self._data()
        est = {(p, s) for p, rows in d["flow"].items()
               for s, r in rows.items() if r[3] == "estimate"}
        assert est == {(p, "remote") for p in ("2022", "2023", "2024", "2025")}
        assert {r[3] for p in ("2026", "2027", "2028", "2029", "2030")
                for r in d["flow"][p].values()} == {"cts"}

    def test_projection_follows_its_stated_rules(self):
        """At the default rates the projection is CTS's stored path; another
        rate tilts its channel's flow by (rate / default) per year past
        2027, the stocks moving by the flows' change."""
        d = self._data()
        p = m_china_sources._cn_src_projection(d)
        years = m_china_sources._CN_SRC_PROJ_YEARS
        assert list(p["flow"]) == [str(y) for y in years]
        flows = {**d["flow"], **p["flow"]}
        for y in years:
            assert p["flow"][str(y)] == d["flow"][str(y)]
            # Stored stocks, less each cohort `_CHIP_LIFE_YEARS` old.
            for k, r in d["stock"][str(y)].items():
                gone = sum(flows[q][k][0] for q in flows
                           if int(q) <= y - m_china_sources._CHIP_LIFE_YEARS)
                assert p["stock"][str(y)][k][0] == pytest.approx(r[0] - gone)
        g0 = m_china_sources._DUV_CN_OUTPUT_GROWTH
        slow = m_china_sources._cn_src_projection(d, growth=g0 / 2)
        run = 0.0
        for y in years:
            f, f0 = slow["flow"][str(y)]["domestic"], d["flow"][str(y)]["domestic"]
            for i in range(3):
                assert f[i] == pytest.approx(f0[i] * 0.5 ** (y - 2027))
            assert f[3] == "projected"
            run += f[0] - f0[0]
            assert slow["stock"][str(y)]["domestic"][0] == pytest.approx(
                p["stock"][str(y)]["domestic"][0] + run)
        # A faster rate stops at the lithography ceiling the levers read.
        duv = m_china_sources.load_duv_production(m_china_sources._duv_mtime())
        cap = {y: m * 1e6 for y, _l, m, _h in
               duv[f"continue_{m_china_sources._DUV_BAN_ALLOC}"]}
        fast = m_china_sources._cn_src_projection(d, growth=2 * g0)["flow"]
        assert fast["2030"]["domestic"][0] == pytest.approx(cap[2030])
        assert fast["2028"]["domestic"][0] == pytest.approx(
            2 * d["flow"]["2028"]["domestic"][0])

    def test_chip_count_growth_moves_only_its_own_channel(self):
        """CTS's path puts ~10.5M H100e of legal and ~24.7M of smuggled
        chips in China by end-2030, net of retirements (~91.5M in China,
        ~111M with remote); a slower smuggling count tilts its flow by the
        ratio of the rates each year, and each rate moves only its own
        channel."""
        d = self._data()
        s30 = m_china_sources._cn_src_projection(d)["stock"]["2030"]
        assert s30["legal"][0] == pytest.approx(10.5e6, rel=0.01)
        assert s30["smuggled"][0] == pytest.approx(24.7e6, rel=0.01)
        in_cn = sum(s30[k][0] for k in ("domestic", "legal", "smuggled"))
        assert in_cn == pytest.approx(91.5e6, rel=0.01)
        assert in_cn + s30["remote"][0] == pytest.approx(110.6e6, rel=0.01)
        held = m_china_sources._cn_src_projection(d, smug_growth=0.0)["flow"]
        g0 = 1.0 + m_china_sources._CN_SRC_SMUGGLED_COUNT_GROWTH
        for y in m_china_sources._CN_SRC_PROJ_YEARS:
            assert held[str(y)]["smuggled"][0] == pytest.approx(
                d["flow"][str(y)]["smuggled"][0] / g0 ** (y - 2027))
        base = m_china_sources._cn_src_projection(d)["flow"]["2030"]
        fast = m_china_sources._cn_src_projection(d, legal_growth=0.5)["flow"]["2030"]
        assert fast["legal"][0] > base["legal"][0]
        for k in ("domestic", "smuggled", "remote"):
            assert fast[k] == base[k]

    def test_the_default_rates_are_the_stored_paths(self):
        """The slider defaults are the yearly growth CTS's stored flows
        amount to from 2027 to 2030: domestic output in compute, legal and
        smuggled chips in count at the per-chip trend (to the sliders' 5%
        step)."""
        f = self._data()["flow"]
        rate = lambda k: (f["2030"][k][0] / f["2027"][k][0]) ** (1 / 3)
        hw = m_china_sources._CN_SRC_CHIP_PERF_GROWTH
        assert rate("domestic") == pytest.approx(
            m_china_sources._DUV_CN_OUTPUT_GROWTH, abs=0.05)
        assert rate("legal") / hw - 1 == pytest.approx(
            m_china_sources._CN_SRC_LEGAL_COUNT_GROWTH, abs=0.025)
        assert rate("smuggled") / hw - 1 == pytest.approx(
            m_china_sources._CN_SRC_SMUGGLED_COUNT_GROWTH, abs=0.025)

    def test_the_mix_runs_on_past_2030_with_the_ceiling_and_us_output(self):
        """Past CTS's last year the mix runs to 2035: domestic output grows
        with the lithography ceiling the levers read, the US-chip channels
        with US-and-allied output, each cohort retiring five years on, so
        China's in-China stock stays under a fifth of the world's."""
        today = datetime(2026, 12, 6)
        pol = m_china_sources._cn_src_with_policy(today)
        assert max(int(p) for p in pol["stock"]) == m_china_sources._CN_SRC_EXT_LAST
        duv = m_china_sources.load_duv_production(m_china_sources._duv_mtime())
        cap = {y: m for y, _l, m, _h in
               duv[f"continue_{m_china_sources._DUV_BAN_ALLOC}"]}
        us = {y: m for y, _l, m, _h in duv["us"]}
        f = pol["flow"]
        for y in range(2031, 2036):
            assert f[str(y)]["domestic"][0] == pytest.approx(
                f[str(y - 1)]["domestic"][0] * cap[y] / cap[y - 1])
            for k in ("legal", "smuggled", "remote"):
                assert f[str(y)][k][0] == pytest.approx(
                    f[str(y - 1)][k][0] * us[y] / us[y - 1])
            for k in f[str(y)]:
                assert pol["stock"][str(y)][k][0] == pytest.approx(
                    pol["stock"][str(y - 1)][k][0] + f[str(y)][k][0]
                    - f[str(y - 5)][k][0])
        t = (datetime(2035, 12, 31) - today).days / 365.25
        world, china = m_world_compute._wc_stocks(today, [t])
        assert 0.10 < float(china[0, 0] / world[0, 0]) < 0.20

    def test_tilted_channels_keep_the_stored_relative_range(self):
        """A tilted flow's low and high keep the stored flow's ratio to
        central."""
        d = self._data()
        f30 = m_china_sources._cn_src_projection(
            d, growth=2.0, legal_growth=0.1, smug_growth=0.1)["flow"]["2030"]
        for k in ("domestic", "legal", "smuggled", "remote"):
            r = d["flow"]["2030"][k]
            for i in (1, 2):
                assert f30[k][i] / f30[k][0] == pytest.approx(r[i] / r[0])
            assert f30[k][1] < f30[k][0] < f30[k][2]

    def test_compute_payoff_default_is_the_mean_of_ours_and_ifps(self):
        """IFP's 10.8 months per 10x at the US's 15.7 ECI/yr is ~14 ECI;
        the default sits halfway between it and our fit."""
        f = m_pacing._pc_compute_payoff
        assert f(6.3, 15.7, "fit") == 6.3
        assert f(6.3, 15.7, "ifp") == pytest.approx(14.13, abs=0.01)
        assert f(6.3, 15.7, "average") == pytest.approx((6.3 + 14.13) / 2,
                                                       abs=0.01)
        assert m_pacing._PC_PAYOFF_OPTIONS[m_pacing._PC_DEFAULTS["pc_payoff"]] == "average"

    def test_distillation_keeps_a_quarter_less_per_tenfold_data_cut(self):
        """IFP: ~25% of distilled capability per 10x less harvested data,
        so 90% keeps 75%, 99% keeps 50%, and only a total cut stops it."""
        k = m_pacing._pc_dist_keep
        assert k(90) == pytest.approx(0.75)
        assert k(99) == pytest.approx(0.50)
        assert k(100) == 0.0
        opts = m_pacing._PC_DIST_CUT_OPTIONS
        assert [k(c) for c in opts] == sorted((k(c) for c in opts),
                                              reverse=True)
        assert m_pacing._pc_dist_cut_label(99) == "99% \u00b7 keeps 50% (30\u201360%)"

    def test_defenses_sprint_then_halve(self):
        """The schedule leaves the whole channel before its start, removes
        the sprint's share over six months, then halves every period; an
        infinite halving time holds it at the sprint's level."""
        k = m_pacing._pc_sec_keep
        np.testing.assert_allclose(k([-1.0, 0.0, 0.25, 0.5, 1.5, 2.5],
                                     0.0, 0.5, 1.0),
                                   [1.0, 1.0, 0.75, 0.5, 0.25, 0.125])
        assert k(9.0, 1.0, 0.0, np.inf) == 1.0
        assert k(9.0, 1.0, 0.5, np.inf) == 0.5

    def test_vendor_cutoff_removes_its_share_then_recovers(self):
        """Before the cutoff the leak is whole; at it the vendors' share goes,
        and China's own vendors restore it linearly over the replace time."""
        k = m_pacing._pc_vendor_keep
        np.testing.assert_allclose(k([-1.0, 1.0, 1.75, 2.5, 9.0], 1.0, 0.4, 1.5),
                                   [1.0, 0.6, 0.8, 1.0, 1.0])

    def test_channel_cut_grows_with_the_cut_and_vanishes_without_one(self):
        """Stopping a channel removes a share of China's in-China compute
        growth: none for no cut or an empty window, more for a deeper cut,
        and stopping two channels removes more than either."""
        s, e = datetime(2027, 7, 1), datetime(2031, 12, 31)
        cut = m_china_sources._cn_src_channel_cut
        assert cut(s, e, {"smuggled": 0.0}) == 0.0
        assert cut(e, s, {"smuggled": 1.0}) == 0.0
        half, full = cut(s, e, {"smuggled": 0.5}), cut(s, e, {"smuggled": 1.0})
        assert 0 < half < full < 1
        legal = cut(s, e, {"legal": 1.0})
        both = cut(s, e, {"smuggled": 0.5, "legal": 1.0})
        assert both > max(half, legal)

    def test_policy_mix_only_removes_and_matches_baseline_without_levers(self):
        today, start = datetime(2026, 10, 19), datetime(2029, 1, 1)
        d = self._data()
        base = m_china_sources._cn_src_with_policy(today, data=d)
        proj = m_china_sources._cn_src_projection(d)
        for p, rows in {**d["stock"], **proj["stock"]}.items():
            for k, r in rows.items():
                assert base["stock"][p][k][0] == pytest.approx(r[0])
        pol = m_china_sources._cn_src_with_policy(today, smug_start=start, smug_cut=0.5,
                                     legal_start=start,
                                     legal_cut=1.0, remote_cut=today,
                                     dom_cut=0.4, data=d)
        for p in base["stock"]:
            for k in base["stock"][p]:
                assert pol["stock"][p][k][0] <= base["stock"][p][k][0] + 1e-6
        # Nothing changes before the pacing date but remote access, lost
        # from its own cut date; legal sales stop after it.
        assert pol["stock"]["2028"]["legal"] == base["stock"]["2028"]["legal"]
        assert pol["stock"]["2026"]["remote"][0] == 0.0
        # A part cut takes that share of the remote stock and of new access.
        part = m_china_sources._cn_src_with_policy(
            today, remote_cut=today, remote_share=0.25, data=d)
        for tbl in ("stock", "flow"):
            assert part[tbl]["2030"]["remote"][0] == pytest.approx(
                0.75 * base[tbl]["2030"]["remote"][0])
        assert (pol["flow"]["2030"]["legal"][0] == 0.0
                < base["flow"]["2030"]["legal"][0])

    def test_levers_cut_the_growing_channels_by_their_own_share(self):
        """Faster-growing legal and smuggled channels are still cut: the
        smuggling cut halves its flow from the pacing year, stopping legal
        sales zeroes it (a part cut takes that share), and the share of
        China's growth they remove (the supply cut) rises with the channels'
        growth."""
        today, start = datetime(2026, 10, 19), datetime(2028, 1, 1)
        d = self._data()
        grow = dict(legal_growth=0.5, smug_growth=0.7)
        base = m_china_sources._cn_src_with_policy(today, data=d, **grow)
        pol = m_china_sources._cn_src_with_policy(today, smug_start=start, smug_cut=0.5,
                                     legal_start=start, legal_cut=1.0,
                                     data=d, **grow)
        for y in ("2029", "2030"):
            assert pol["flow"][y]["smuggled"][0] == pytest.approx(
                0.5 * base["flow"][y]["smuggled"][0])
            assert pol["flow"][y]["legal"][0] == 0.0
        part = m_china_sources._cn_src_with_policy(
            today, legal_start=start, legal_cut=0.25, data=d, **grow)
        assert part["flow"]["2030"]["legal"][0] == pytest.approx(
            0.75 * base["flow"]["2030"]["legal"][0])
        e = datetime(2031, 12, 31)
        for ch in ({"smuggled": 1.0}, {"legal": 1.0}):
            assert (m_china_sources._cn_src_channel_cut(start, e, ch, **grow)
                    > m_china_sources._cn_src_channel_cut(start, e, ch))

    def test_compute_ratio_is_one_without_levers_and_scales_with_power(self):
        today = datetime(2026, 10, 19)
        none = m_china_sources._cn_src_compute_ratio(today, today, {}, 0.5)
        assert none(0.0) == pytest.approx(1.0)
        assert none(3.0) == pytest.approx(1.0)
        mix = dict(remote_cut=today, dom_cut=0.4)
        half = m_china_sources._cn_src_compute_ratio(today, today, mix, 0.5)
        full = m_china_sources._cn_src_compute_ratio(today, today, mix, 1.0)
        assert half(0.0) == pytest.approx(1.0)
        assert 0 < full(3.0) < half(3.0) < 1
        assert half(3.0) == pytest.approx(full(3.0) ** 0.5)

    def test_hbm_controls_remove_their_share_of_domestic_output_only(self):
        today = datetime(2026, 10, 19)
        d = self._data()
        base = m_china_sources._cn_src_with_policy(today, data=d)
        hbm = m_china_sources._cn_src_with_policy(today, hbm_cut=m_pacing._PC_HBM_CUT, data=d)
        assert hbm["flow"]["2029"]["domestic"][0] == pytest.approx(
            (1 - m_pacing._PC_HBM_CUT) * base["flow"]["2029"]["domestic"][0])
        assert hbm["flow"]["2025"] == base["flow"]["2025"]
        for k in ("legal", "smuggled", "remote"):
            assert hbm["flow"]["2029"][k] == base["flow"]["2029"][k]

    def test_supply_cut_goes_year_by_year(self):
        """No levers, no cut; the DUVi bans' cut is small while China's
        HBM-limited output sits under the ceiling and grows after."""
        today = datetime(2026, 10, 19)
        none = m_china_sources._cn_src_supply_cut(today, today, {})
        assert none(0.5) == 0.0 and none(3.0) == 0.0
        path = m_china_sources._duv_cut_path(range(2027, 2031), True, 0.15,
                                m_china_sources._DUV_CN_OUTPUT_GROWTH, wafer=0.0,
                                wafer_now=0.0)
        assert path["2027"] < 0.02 < path["2030"]
        cut = m_china_sources._cn_src_supply_cut(today, today, dict(dom_cut_path=path))
        assert cut(0.5) < cut(3.5)
        # Smuggling from 2027: nothing removed in 2026.
        smug = m_china_sources._cn_src_supply_cut(
            today, today, dict(smug_cut=0.5, smug_start=datetime(2027, 1, 1)))
        assert smug(0.1) == 0.0 < smug(1.0)

    def test_slower_domestic_growth_shrinks_only_domestic(self):
        d = self._data()
        hi, lo = m_china_sources._cn_src_projection(d), m_china_sources._cn_src_projection(d, growth=1.3)
        assert lo["flow"]["2030"]["domestic"][0] < hi["flow"]["2030"]["domestic"][0]
        for k in ("legal", "smuggled", "remote"):
            assert lo["flow"]["2030"][k] == hi["flow"]["2030"][k]


class TestDcCnUsable:
    def test_china_accessible_reads_the_usable_share_of_johor(self):
        """The China-accessible group counts DayOne Nusajaya at the share
        Chinese labs could use as one run; a share of 1 gives the site."""
        series = m_datacenters._dc_series_for_metric(datasets.dc_all(), 'train_flop')
        name = "DayOne Nusajaya"
        full = m_datacenters._dc_country_steps(series, [name], 'site', {}, 1.0)
        med = m_datacenters._dc_country_steps(series, [name], 'site', {})
        assert full and med
        assert med[-1][1] == pytest.approx(
            m_datacenters._DC_CN_USABLE[name] * full[-1][1])
        other = "Bridge Data Centres MY06"
        assert (m_datacenters._dc_country_steps(series, [other], 'site', {})[-1][1]
                == m_datacenters._dc_country_steps(series, [other], 'site', {}, 1.0)[-1][1])


class TestDuvProduction:
    """The CTS lithography table and the ban ratio the Pacing lever reads."""

    def _data(self):
        return m_china_sources.load_duv_production(m_china_sources._duv_mtime())

    def test_transcription_matches_the_reports_own_2035_labels(self):
        """The figure's aria-labels state the 2035 values in prose; the
        table must reproduce them."""
        d = self._data()
        assert d["us"][-1] == (2035, 578, 1252, 5404)
        assert d["continue_ceiling"][-1][1:] == (365, 634, 1276)
        assert d["continue_push"][-1][1:] == (189, 354, 733)
        assert d["continue_trend"][-1][1:] == (52, 107, 235)
        assert d["banned_ceiling"][-1][1:] == (104, 182, 382)
        assert d["banned_push"][-1][1:] == (54, 103, 220)
        assert d["banned_trend"][-1][1:] == (16, 31, 67)

    def test_table_is_complete_and_ordered(self):
        d = self._data()
        assert set(d) == {"us"} | {f"{i}_{a}" for i in ("continue", "banned")
                                   for a, _ in m_china_sources._DUV_ALLOCS}
        for key, rows in d.items():
            assert [r[0] for r in rows] == list(range(2026, 2036)), key
            for y, lo, mid, hi in rows:
                assert lo <= mid <= hi, (key, y)
        # A ban never raises the ceiling, and bites only from 2027.
        for a, _ in m_china_sources._DUV_ALLOCS:
            c, b = d[f"continue_{a}"], d[f"banned_{a}"]
            assert c[0] == b[0]
            assert all(bb[2] <= cc[2] for cc, bb in zip(c, b))

    def test_import_ban_waits_for_output_to_reach_the_ceiling(self):
        """China's real output starts far under the banned ceiling, so at a
        slow rate (x1.6/yr) an import ban alone barely moves growth this
        decade and bites later; at CTS's rate, the default, it bites sooner."""
        t0 = datetime(2026, 10, 1)
        near = m_china_sources._duv_policy_cut(t0, datetime(2031, 12, 31), growth=1.6)
        far = m_china_sources._duv_policy_cut(t0, datetime(2035, 12, 31), growth=1.6)
        assert 0.0 <= near < 0.08
        assert far > near + 0.04
        assert m_china_sources._duv_policy_cut(t0, datetime(2031, 12, 31)) > near
        assert m_china_sources._duv_policy_cut(t0, t0) is None
        assert m_china_sources._duv_policy_cut(t0, datetime(2031, 12, 31),
                                  ban_imports=False) == 0.0

    def test_faster_output_growth_reaches_the_ceiling_sooner(self):
        """The import-ban cut is driven by how fast China's real output
        grows into the banned ceiling, so it rises with that rate."""
        t0, t1 = datetime(2026, 10, 1), datetime(2031, 12, 31)
        lo, hi = m_china_sources._DUV_CN_OUTPUT_GROWTH_RANGE
        cuts = [m_china_sources._duv_policy_cut(t0, t1, growth=g)
                for g in (lo, m_china_sources._DUV_CN_OUTPUT_GROWTH, hi)]
        assert cuts == sorted(cuts) and cuts[-1] > cuts[0] + 0.05

    def test_servicing_ban_waits_for_the_fleet_to_fall_to_hbm_output(self):
        """HBM-limited output loses nothing to a shrinking fleet until it
        falls below that output; then the cut rises with the decay rate."""
        t0 = datetime(2026, 10, 1)
        near = m_china_sources._duv_policy_cut(t0, datetime(2028, 12, 31),
                                  ban_imports=False, decay=0.15, wafer=0.0,
                                  wafer_now=0.0)
        assert near < 0.01
        t1 = datetime(2035, 12, 31)
        cuts = [m_china_sources._duv_policy_cut(t0, t1, ban_imports=False, decay=d,
                                   wafer=0.0, wafer_now=0.0)
                for d in (0.05, 0.15, 0.30)]
        assert cuts[0] < cuts[1] < cuts[2] <= 1.0 and cuts[1] > 0.05
        # Stacking the import ban on top never helps China.
        both = m_china_sources._duv_policy_cut(t0, datetime(2035, 12, 31), decay=0.15)
        svc = m_china_sources._duv_policy_cut(t0, datetime(2035, 12, 31),
                                 ban_imports=False, decay=0.15)
        assert both >= svc

    def test_wafer_bound_output_shrinks_with_the_fleet_at_once(self):
        """The wafer-bound share loses output from 2027, before the eroded
        ceiling reaches the HBM-limited rest; all of it bound gives the
        decay itself, and no servicing ban gives no cut."""
        g = 1.6
        path = {w: m_china_sources._duv_cut_path((2027, 2028), False, 0.15, g,
                                    wafer=w, wafer_now=w)
                for w in (0.0, 0.3, 1.0)}
        assert path[0.0]["2028"] < 0.01 < path[0.3]["2028"] < path[1.0]["2028"]
        # Fully wafer-bound: output falls 15%/yr against its own growth.
        assert path[1.0]["2028"] == pytest.approx(0.40, abs=0.05)
        assert m_china_sources._duv_cut_path((2028,), False, 0.0, 1.6, wafer=1.0) == {}

    def test_wafer_bound_share_rises_to_the_slider_by_its_year(self):
        """The share runs from today's to the slider's by _DUV_WAFER_BY and
        holds; a higher end share cuts more once the ramp is done."""
        now = m_china_sources._DUV_WAFER_SHARE_NOW
        assert m_china_sources._duv_wafer_share(m_china_sources._DUV_WAFER_FROM, 0.5) == now
        assert m_china_sources._duv_wafer_share(m_china_sources._DUV_WAFER_BY, 0.5) == 0.5
        assert m_china_sources._duv_wafer_share(2033.0, 0.5) == 0.5
        assert now < m_china_sources._duv_wafer_share(2027.5, 0.5) < 0.5
        g = 1.6
        flat = m_china_sources._duv_cut_path((2029,), False, 0.15, g, wafer=now)
        rise = m_china_sources._duv_cut_path((2029,), False, 0.15, g, wafer=0.5)
        assert rise["2029"] > flat["2029"] + 0.03

    def test_realized_start_is_the_stored_2026_flow(self):
        """The 2026 grid centres on CTS's Chinese-designed chips installed
        in 2026, the same 2026 flow the compute-by-source chart draws."""
        lv = sorted({a for a, _b in m_china_sources._duv_realized_grid()})
        mid = 10 ** lv[len(lv) // 2]
        dom = m_china_sources.load_china_compute_sources(m_china_sources._cn_src_mtime())
        assert mid * 1e6 == pytest.approx(
            dom["flow"]["2026"]["domestic"][0], rel=0.05)


class TestCcWorldShares:
    """The global compute distribution at the bottom of the CC tab."""

    _T = datetime(2026, 11, 10)

    def test_priors_are_a_coherent_set(self):
        """China is computed, so it has no prior; the regions outside it carry
        published shares (only their ratios are used) and growth rates."""
        assert list(m_world_compute._WC_LABELS) == ["US domestic", "China domestic", "SEA",
                                       "UAE", "Europe/UK", "Other"]
        labs = [lab for lab, *_ in m_world_compute._WC_REGIONS]
        assert m_world_compute._WC_CN not in labs
        assert set(labs) | {m_world_compute._WC_CN} == set(m_world_compute._WC_LABELS)
        for lab, mid, lo, hi in m_world_compute._WC_REGIONS:
            assert 0 < lo < mid < hi, lab
        for lab in m_world_compute._WC_LABELS:
            assert lab in m_world_compute._WC_NOTES and m_world_compute._WC_NOTES[lab], lab
        assert [lab for lab, *_ in m_world_compute._WC_GROWTH] == labs
        assert set(m_world_compute._WC_COMMON_LOAD) == set(labs)
        for lab, mid, lo, hi in m_world_compute._WC_GROWTH:
            assert 1.0 < lo < mid < hi, lab

    def test_regions_are_the_data_centers_tab_s(self):
        """Both sections bucket a country the same way, so a reader comparing
        the two charts is comparing like with like."""
        for country in ("United States", "United Kingdom", "Norway", "China",
                        "Malaysia", "United Arab Emirates", "Australia", ""):
            assert m_world_compute._wc_region_of(country) == m_datacenters._dc_region_of(country)

    def test_split_samples_recover_their_centrals_and_spreads(self):
        sh = m_world_compute._wc_sample_split(20000)
        tot = sum(m for _, m, _, _ in m_world_compute._WC_REGIONS)
        assert np.allclose(sum(sh.values()), 1.0)
        for lab, mid, lo, hi in m_world_compute._WC_REGIONS:
            med = 100 * float(np.percentile(sh[lab], 50))
            want = 100 * mid / tot
            # Renormalizing pulls the medians a little off the inputs.
            assert abs(med - want) < max(1.0, 0.1 * want), (lab, med)

    def test_each_cohort_retires_after_the_chip_life(self, monkeypatch):
        """Each year's chips leave the stock `_CHIP_LIFE_YEARS` later, on
        both sides: China's 2027 stock is the stored one less 2022's flow,
        and the world less China's domestic stock is the US-and-allied
        chips made by year-end less those made by five years before."""
        assert m_china_sources._CHIP_LIFE_YEARS == 5
        d = m_china_sources.load_china_compute_sources(m_china_sources._cn_src_mtime())
        st27 = m_china_sources._cn_src_projection(d)["stock"]["2027"]
        for k in ("domestic", "legal", "smuggled", "remote"):
            assert st27[k][0] == pytest.approx(
                d["stock"]["2027"][k][0] - d["flow"]["2022"][k][0]), k
        # Years whose cohort five back falls inside the identity's own span.
        ys = range(2029, 2031)
        t = [(datetime(y, 12, 31) - self._T).days / 365.25 for y in ys]

        def allied():
            w, _ = m_world_compute._wc_stocks(self._T, t, lag=0.0)
            st = m_china_sources._cn_src_projection(d)["stock"]
            return {y: float(w[i, 0]) - st[str(y)]["domestic"][0]
                    for i, y in enumerate(ys)}
        ret = allied()
        _patch_everywhere(monkeypatch, "_CHIP_LIFE_YEARS", 100)
        made = allied()
        tb = [(datetime(y - 5, 12, 31) - self._T).days / 365.25 for y in ys]
        w_back, _ = m_world_compute._wc_stocks(self._T, tb, lag=0.0)
        st = m_china_sources._cn_src_projection(d)["stock"]
        for i, y in enumerate(ys):
            dom = st[str(y - 5)]["domestic"][0]
            made_back = float(w_back[i, 0]) - dom
            assert ret[y] == pytest.approx(made[y] - made_back,
                                           rel=1e-6), y

    def test_world_is_china_plus_the_rest_and_shares_sum_to_100(self):
        """China's share is the mix's in-China stock over the world total;
        the others split the remainder, so every sample sums to 100."""
        years = [-1.0, 0.0, 1.0, 3.0]
        world, china = m_world_compute._wc_stocks(self._T, years)
        c = m_world_compute._wc_central_shares(self._T, years)
        assert np.allclose(sum(v for v in c.values()), 100.0)
        assert np.allclose(c[m_world_compute._WC_CN], 100 * china[:, 0] / world[:, 0])
        split = m_world_compute._wc_central_split(years)
        for lab, *_ in m_world_compute._WC_REGIONS:
            assert np.allclose(c[lab], (100 - c[m_world_compute._WC_CN]) * split[lab]), lab
        paths = m_world_compute._wc_share_paths(self._T, years, 4000)
        assert set(paths) == set(m_world_compute._WC_LABELS)
        for i in range(len(years)):
            assert np.allclose(sum(p[i] for p in paths.values()), 100.0)
        # Today's split outside China keeps the published ratios.
        us, eu = m_world_compute._WC_REGIONS[0], m_world_compute._WC_REGIONS[3]
        today = m_world_compute._wc_central_shares(self._T, [0.0])
        assert today[us[0]][0] / today[eu[0]][0] == pytest.approx(us[1] / eu[1])

    def test_china_in_china_is_the_mix_s_stock_at_each_year_end(self):
        st = m_china_sources._cn_src_with_policy(self._T)["stock"]
        for y in (2025, 2027, 2030):
            t = (datetime(y, 12, 31) - self._T).days / 365.25
            _w, cn = m_world_compute._wc_stocks(self._T, [t])
            want = sum(st[str(y)][k][0] for k in m_china_sources._CN_SRC_IN_CHINA)
            assert float(cn[0, 0]) == pytest.approx(want), y

    def test_the_band_draws_cts_scenarios_and_the_mix_s_ranges(
            self, monkeypatch):
        """CTS's low and high read as 10th and 90th, from 2027 widened to
        the forecasts' ratios to its central where those are wider (the low
        only, since CTS's 2027 high is above both forecasts); the
        mix's low and high domestic and smuggled stocks at their source's
        percentiles: 5th-95th for Epoch's years, 10th-90th from IFP's."""
        t = (datetime(2027, 12, 31) - self._T).days / 365.25
        us = {y: (lo, c, hi) for y, lo, c, hi
              in m_china_sources.load_duv_production(m_china_sources._duv_mtime())["us"]}
        # 2026 keeps CTS's range; 2027's low is AI-2027's, its high CTS's.
        assert m_world_compute._WC_US_WIDE_FROM == 2027
        c27 = us[2027][1]
        assert c27 * m_world_compute._WC_US_LOW_RATIO == pytest.approx(60)
        assert us[2027][0] > c27 * m_world_compute._WC_US_LOW_RATIO
        assert us[2027][2] > c27 * m_world_compute._WC_US_HIGH_RATIO
        us[2027] = (c27 * m_world_compute._WC_US_LOW_RATIO, c27, us[2027][2])
        # Chip life off, so the gap is the band's alone (the pre-2025
        # cohorts' backcast moves with the 2026 draw).
        _patch_everywhere(monkeypatch, "_CHIP_LIFE_YEARS", 100)
        w0, _ = m_world_compute._wc_stocks(self._T, [t], lag=0.0)
        lo, _ = m_world_compute._wc_stocks(self._T, [t], z_us=-1.2816, lag=0.0)
        hi, _ = m_world_compute._wc_stocks(self._T, [t], z_us=1.2816, lag=0.0)
        add = lambda w: (w[0, 0] - m_world_compute._WC_WORLD_END2025) / 1e6
        # Domestic adds are the same at every z_us, so the gap is the band's.
        assert add(w0) - add(lo) == pytest.approx(
            sum(us[y][1] - us[y][0] for y in (2026, 2027)), rel=1e-6)
        assert add(hi) - add(w0) == pytest.approx(
            sum(us[y][2] - us[y][1] for y in (2026, 2027)), rel=1e-6)
        st = m_china_sources._cn_src_with_policy(self._T)["stock"]["2027"]
        assert m_china_sources._cn_src_range_z(2025) == 1.6449
        q = m_china_sources._cn_src_range_z(2027)
        assert q == 1.2816
        _, c_hi = m_world_compute._wc_stocks(self._T, [t], z_dom=q, z_smug=q)
        assert float(c_hi[0, 0]) == pytest.approx(
            st["domestic"][2] + st["legal"][0] + st["smuggled"][2])

    def test_growth_shocks_are_shared_without_touching_the_marginals(self, monkeypatch):
        """A loading per region on one global shock. It must not change any
        region's own rate spread — only the joint — so every stated band
        stays as documented. Pinning "Other" to a fixed rate makes each
        sample's share growth relative to it that region's own rate."""
        assert all(0.0 <= x <= 1.0 for x in m_world_compute._WC_COMMON_LOAD.values())
        ref = "Other"
        rows = {lab: (mid, lo, hi) for lab, mid, lo, hi in m_world_compute._WC_GROWTH}
        g_ref = rows[ref][0]
        _patch_everywhere(monkeypatch, "_WC_GROWTH", tuple(
            (lab, g_ref, g_ref, g_ref) if lab == ref else (lab, *rows[lab])
            for lab in rows))

        def rates(common):
            p = m_world_compute._wc_split_paths([0.0, 1.0], 40000, common=common)
            rel = lambda lab: p[lab][1] / p[lab][0]
            return {lab: g_ref * rel(lab) / rel(ref)
                    for lab in rows if lab != ref}
        indep, shared = rates(0.0), rates(None)
        for lab, g in shared.items():
            _mid, lo, hi = rows[lab]
            for q in (10, 90):
                assert np.percentile(g, q) == pytest.approx(
                    np.percentile(indep[lab], q), rel=0.02), (lab, q)
            # The 10–90 width is the stated band's, centred on the median.
            assert np.percentile(g, 90) / np.percentile(g, 10) == \
                pytest.approx(hi / lo, rel=0.03), lab

    def test_sharing_the_shock_damps_the_share_bands(self):
        """The shared part cancels in the renormalization, so correlated
        rates give tighter shares than independent ones."""
        wide = m_world_compute._wc_split_paths([3.3], 20000, common=0.0)
        tight = m_world_compute._wc_split_paths([3.3], 20000)
        for lab in ("US domestic", "UAE"):
            w = np.percentile(wide[lab][0], 90) - np.percentile(wide[lab][0], 10)
            t = np.percentile(tight[lab][0], 90) - np.percentile(tight[lab][0], 10)
            assert t < w, lab
        # No region's band runs away from its small base.
        assert np.percentile(100 * tight["UAE"][0], 90) < 30

    def test_the_uae_share_holds_rather_than_compounding(self):
        """The UAE grows at Other's central rate (little more chip supply
        given Iran), so its central share stays under 2% through 2035."""
        rates = {lab: mid for lab, mid, _, _ in m_world_compute._WC_GROWTH}
        assert rates["UAE"] == rates["Other"]
        years = [(datetime(y, 12, 31) - self._T).days / 365.25
                 for y in range(2026, 2036)]
        uae = m_world_compute._wc_central_shares(self._T, years)["UAE"]
        assert float(np.max(uae)) < 2.0

    def test_a_low_us_split_is_a_slow_world_not_a_handover(self):
        """Most non-US capacity outside China is US firms on US-supplied
        chips, so a US slowdown drags Europe with it; drawn independently,
        Europe would pick up more of what the US loses."""
        def absorbed(paths):
            us = paths["US domestic"][0]
            m = us <= np.percentile(us, 10)
            gain = {l: paths[l][0][m].mean() - paths[l][0].mean()
                    for l in paths if l != "US domestic"}
            tot = sum(gain.values())
            return {l: g / tot for l, g in gain.items()}
        np.random.seed(0)
        indep = absorbed(m_world_compute._wc_split_paths([3.3], 40000, common=0.0))
        shared = absorbed(m_world_compute._wc_split_paths([3.3], 40000))
        # Seeded: at 40k draws the gap is ~0.07 with a spread of ~0.01.
        assert shared["Europe/UK"] < indep["Europe/UK"] - 0.03

    def test_the_correction_is_the_point_of_the_section(self):
        """The tracked sites alone say the US holds nearly everything; the
        published estimates give the US less and China more."""
        cat = m_world_compute._wc_catalogued_shares(datasets.dc_all(), datetime.now())
        assert abs(sum(cat.values()) - 100.0) < 1e-6
        c = m_world_compute._wc_central_shares(datetime.now(), [0.0])
        assert float(c["US domestic"][0]) < cat["US domestic"]
        assert float(c["China domestic"][0]) > cat["China domestic"]

    def test_the_us_holds_chip_imports_share_of_the_world_outside_china(self):
        """Today's central split gives the US 19.35M of the 24.77M H100e
        Epoch's chip imports explorer has arrived outside China."""
        c = m_world_compute._wc_central_shares(datetime(2026, 11, 14), [0.0])
        us = float(c["US domestic"][0])
        rest = 100 - float(c[m_world_compute._WC_CN][0])
        split = m_world_compute._wc_central_split([0.0])["US domestic"][0]
        assert split == pytest.approx(19.35 / (27.55 - 2.778), abs=1e-9)
        assert us / rest == pytest.approx(split)

    def test_china_share_is_near_epochs_chip_imports_reading(self):
        """Epoch's chip imports explorer is the check on China's share; a
        refresh that moves ours more than 2 points off it needs a look. The
        GPU-clusters sample is not a source."""
        d, share, _cn, _world = m_world_compute._WC_CHIP_IMPORTS_CHINA
        today = datetime(2026, 11, 14)
        ours = float(m_world_compute._wc_central_shares(
            today, [(d - today).days / 365.25])[m_world_compute._WC_CN][0])
        assert abs(ours - share) < 2.0, ours
        src = _app_source()
        assert "ai-supercomputers" not in src and "gpu-clusters" not in src


class TestCcCompanies:
    """*Compute by company* (`_cc_companies`): US labs from Epoch's chip
    users, China split three ways, each view adding to China's one total."""

    def _cn_total(self):
        stock = m_china_sources.load_china_compute_sources(m_china_sources._cn_src_mtime())["stock"]["2025"]
        return sum(v[0] for v in stock.values())

    @pytest.mark.parametrize("view", m_china._CC_CO_VIEWS)
    def test_every_view_adds_to_chinas_total(self, view):
        rows = m_china._cc_companies(view)
        cn = sum(r['total'] for r in rows if r['kind'] != 'lab')
        assert cn == pytest.approx(self._cn_total(), rel=1e-9)
        assert [r['total'] for r in rows] == sorted(
            (r['total'] for r in rows), reverse=True)
        labs = {r['name']: r['total'] for r in rows if r['kind'] == 'lab'}
        assert labs["OpenAI"] == 1743000 and len(labs) == 5

    def test_sourced_names_only_published_numbers(self):
        """ByteDance = The Substrate's rentals abroad plus its Epoch-catalogued
        site in China; the unnamed rest is what no source attributes."""
        rows = {r['name']: r for r in m_china._cc_companies("Published numbers only")}
        bd = rows["ByteDance"]
        assert bd['abroad'] == 611000
        sites = m_china._cc_cn_catalogue_sites(datasets.dc_all())
        assert bd['home'] == pytest.approx(sites["ByteDance"])
        assert "Huawei" in rows and rows["China Mobile"]['home'] == 93500
        assert rows[m_china._CC_CN_UNNAMED]['total'] > 0
        assert all(r['rng'] is None for r in rows.values() if r['kind'] != 'lab')

    def test_catalogue_sites_skip_abroad_and_unattributed(self):
        d = datetime
        dcs = [dict(company="A", country="China", attributed=True,
                    points=[dict(date=d(2025, 6, 1), h100=10.0),
                            dict(date=d(2026, 6, 1), h100=99.0)]),
               dict(company="B", country="Malaysia", attributed=True,
                    points=[dict(date=d(2025, 6, 1), h100=5.0)]),
               dict(company="C", country="China", attributed=False,
                    points=[dict(date=d(2025, 6, 1), h100=7.0)])]
        assert m_china._cc_cn_catalogue_sites(dcs) == {"A": 10.0}

    def test_estimate_splits_by_the_judged_shares(self):
        stock = m_china_sources.load_china_compute_sources(m_china_sources._cn_src_mtime())["stock"]["2025"]
        in_cn = sum(stock[k][0] for k in m_china_sources._CN_SRC_IN_CHINA)
        rows = {r['name']: r for r in m_china._cc_companies("Best guess by company")}
        for name, lo, mid, hi in m_china._CC_CN_CO_SHARES:
            r = rows[name]
            assert r['home'] == pytest.approx(mid * in_cn)
            assert r['rng'][0] <= r['total'] <= r['rng'][1]
        assert sum(m for _n, _l, m, _h in m_china._CC_CN_CO_SHARES) < 1
        # Remote access goes by the reported rentals: ByteDance's 611k of 662k.
        assert rows["ByteDance"]['abroad'] == pytest.approx(
            stock["remote"][0] * 611 / 662)

    def test_us_only_keeps_china_whole(self):
        rows = m_china._cc_companies("China as one country")
        assert [r['name'] for r in rows if r['kind'] != 'lab'] == [m_china._CC_CN_ALL]

    @pytest.mark.parametrize("view", m_china._CC_CO_VIEWS)
    def test_lead_reads_the_rows(self, view):
        text = m_china._cc_companies_lead(view, m_china._cc_companies(view))
        assert "OpenAI" in text and "M**" in text


class TestCcLargestSites:
    """`_cc_largest_sites`: a site counts in full for every listed user, else
    its operator, and for no one when Epoch records no party."""

    def test_shared_and_unattributed_sites(self):
        d = datetime
        pts = lambda h: [dict(date=d(2025, 6, 1), h100=h)]
        dcs = [dict(name="Shared", company="X", operator="Owner", attributed=True,
                    users=["A", "B"], country="US", points=pts(100.0)),
               dict(name="Own", company="A", operator="A", attributed=True,
                    users=[], country="US", points=pts(50.0)),
               dict(name="Landlord", company="QTS", operator="QTS",
                    attributed=False, users=[], country="US", points=pts(999.0)),
               dict(name="Later", company="C", operator="C", attributed=True,
                    users=[], country="CN",
                    points=[dict(date=d(2027, 1, 1), h100=500.0)])]
        big = m_china._cc_largest_sites(dcs, d(2025, 12, 31))
        assert big == {"A": (100.0, "Shared", "US"), "B": (100.0, "Shared", "US")}

    def test_every_company_in_the_chart_gets_a_row(self):
        today = datetime(2026, 11, 23)
        cos = m_china._cc_site_companies(today)
        names = [n for n, _u in cos]
        assert "OpenAI" in names and "Moonshot" in names
        assert "State telecoms" not in names
        big = m_china._cc_largest_sites(datasets.dc_all(), today)
        assert big["ByteDance"][2] == "Malaysia"   # its largest is abroad

    def test_caption_gap_never_credits_a_shared_site_to_one_lab(self):
        """The US side is the largest site a lab has to itself; Johor, with
        no recorded tenant, is quoted apart as the smaller-gap case."""
        us, cn, johor = m_china._cc_site_gap(datetime(2026, 11, 23))
        users = {dc['name']: dc.get('users') or [] for dc in datasets.dc_all()}
        assert len(users[us[1]]) <= 1
        assert cn[3] == "ByteDance"
        assert johor[1] in m_datacenters._DC_CN_ACCESS_ABROAD and not users[johor[1]]


class TestCcHeadline:
    """The China tab's headline cards (`_cc_headline`) read the functions
    the Data Centers and Pacing tabs read, and draw without moving numpy's
    generator."""

    def test_each_value_is_the_other_tabs_function(self):
        today = datetime(2026, 10, 23)
        np.random.seed(7)
        before = np.random.get_state()[1].copy()
        h = m_china._cc_headline(today, n=2000)
        assert (np.random.get_state()[1] == before).all()
        assert h["share"] == pytest.approx(float(
            m_world_compute._wc_central_shares(today, [0.0])[m_world_compute._WC_CN][0]), rel=1e-12)
        world, china = m_world_compute._wc_stocks(today, [0.0])
        assert h["share"] == pytest.approx(
            100 * float(china[0, 0] / world[0, 0]), rel=1e-12)
        assert h["total"] == pytest.approx(
            float(m_china._pc_cn_installed(today, {}, [0.0])[0]), rel=1e-12)
        assert h["ratio"] == pytest.approx(
            float(m_china._pc_us_installed(today, 0.0)) / h["total"], rel=1e-12)
        assert h["ratio_80"] == m_china._pc_lead_band_at(today, 0.0, n=2000)
        assert h["china_80"][0] < h["china"] < h["china_80"][1]
        assert h["total_80"][0] < h["total"] < h["total_80"][1]
        assert h["ratio_80"][0] < h["ratio"] < h["ratio_80"][1]
        lo, hi = np.percentile(h["share_draws"], [10, 90])
        assert lo < h["share"] < hi
        assert m_china._cc_headline(today, n=2000)["china_80"] == h["china_80"]

    def test_the_lead_band_is_the_pacing_cards_at_any_date(self, monkeypatch):
        """`_pc_compute_lead_band` is `_pc_lead_band_at` at the lead's date,
        so Pacing's card and China's headline share one range function."""
        today, when = datetime(2026, 10, 23), datetime(2031, 12, 31)
        _patch_everywhere(monkeypatch, "_pc_compute_lead",
                            lambda ci: (1.0, when, False))
        assert m_pacing._pc_compute_lead_band({"today": today, "mix": {}}, n=500) \
            == m_china._pc_lead_band_at(today, (when - today).days / 365.25,
                                   {}, n=500)


class TestDcMilestoneDates:
    """Hover milestones name a training run only for the train-OP metrics,
    and then the run length that metric assumes."""

    def test_no_run_without_a_train_metric(self):
        text = m_datacenters._dc_milestone_dates(datetime(2026, 3, 1))
        assert text == "DC online ~Mar 01, 2026"
        assert "Training done" not in text and "Model out" not in text

    def test_run_length_follows_the_metric(self):
        base = datetime(2026, 3, 1)
        two = m_datacenters._dc_milestone_dates(base, 0, d_datacenters._DAYS_2MO)
        six = m_datacenters._dc_milestone_dates(base, 0, d_datacenters._DAYS_6MO)
        assert "Training done (2mo run)" in two and "Training done (6mo run)" in six
        assert f"~{base + timedelta(days=d_datacenters._DAYS_2MO):%b %d, %Y}" in two
        assert f"~{base + timedelta(days=d_datacenters._DAYS_6MO):%b %d, %Y}" in six
        done = base + timedelta(days=d_datacenters._DAYS_6MO)
        lag = ship_lag._US_MODEL_LAG
        assert f"Model out ~{done + timedelta(days=lag):%b %d, %Y}" in six
        china = m_datacenters._dc_milestone_dates(base, 0, d_datacenters._DAYS_6MO, release_lag=35)
        assert f"Model out ~{done + timedelta(days=35):%b %d, %Y}" in china

    def test_shift_is_undone_before_expanding(self):
        base = datetime(2026, 3, 1)
        shifted = base + timedelta(days=d_datacenters._DAYS_6MO)
        assert m_datacenters._dc_milestone_dates(shifted, d_datacenters._DAYS_6MO, d_datacenters._DAYS_6MO) == \
            m_datacenters._dc_milestone_dates(base, 0, d_datacenters._DAYS_6MO)


class TestDcCtyPlanSlip:
    """Planned steps carry symmetric timing noise; the trend takes over at the
    plan horizon with the plan as a floor."""

    def _plan(self):
        # Doubling every 6 months, recorded to 2028-06.
        return [(datetime(2024, 1, 1) + timedelta(days=182 * i), 1e4 * 2 ** i, 'x')
                for i in range(10)]

    def test_plan_centres_the_band_and_spread_grows_with_lead(self):
        steps = self._plan()
        today = datetime(2026, 6, 1)
        grid = m_datacenters._dc_cty_month_grid(datetime(2026, 1, 1), datetime(2028, 6, 1))
        traj = m_datacenters._dc_cty_trajectories(steps, None, grid, 2000, today=today,
                                       slip_sigma=0.3)
        pts = [(s[0], s[1]) for s in steps]
        plan = lambda d: m_datacenters._dc_val_at(pts, d)
        for j, d in enumerate(grid):
            if d <= today:
                assert (traj[:, j] == plan(d)).all()
            else:
                # Timing noise is symmetric, so the plan sits inside the
                # 25–75% band, not on its edge. (Monotonicity biases the path
                # up a little; the doubling plan makes the value spread wide.)
                lo, hi = np.percentile(traj[:, j], [25, 75])
                assert lo <= plan(d) * 1.05 and plan(d) <= hi * 1.05, d
        near, far = grid.index(datetime(2026, 9, 1)), grid.index(datetime(2028, 3, 1))
        spread = lambda j: np.log10(np.percentile(traj[:, j], 90)
                                    / np.percentile(traj[:, j], 10))
        assert spread(far) > spread(near) > 0
        # Every path is non-decreasing.
        assert (np.diff(traj, axis=1) >= -1e-9).all()

    def test_no_slip_without_today(self):
        steps = self._plan()
        grid = m_datacenters._dc_cty_month_grid(datetime(2026, 1, 1), datetime(2028, 6, 1))
        traj = m_datacenters._dc_cty_trajectories(steps, None, grid, 20)
        pts = [(s[0], s[1]) for s in steps]
        assert all((traj[:, j] == m_datacenters._dc_val_at(pts, d)).all()
                   for j, d in enumerate(grid))

    def test_fit_anchors_at_the_plan_horizon_and_plan_floors_the_trend(self):
        steps = self._plan()
        t_end = datetime(2027, 1, 1)
        fit = m_datacenters._dc_cty_fit(steps, since=2024, t_end=t_end)
        pts = [(s[0], s[1]) for s in steps]
        assert fit['t0'] == t_end and fit['v0'] == m_datacenters._dc_val_at(pts, t_end)
        grid = m_datacenters._dc_cty_month_grid(datetime(2026, 1, 1), datetime(2029, 6, 1))
        slow = dict(fit, g=0.01, sigma_g=0.0, sigma_res=0.0)
        traj = m_datacenters._dc_cty_trajectories(steps, slow, grid, 400, today=datetime(2026, 6, 1),
                                       slip_sigma=0.0001)
        # A near-flat trend cannot pull the line under the catalogued plan
        # (up to the plan's own level uncertainty, which is symmetric)…
        j = grid.index(datetime(2028, 6, 1))
        plan = m_datacenters._dc_val_at(pts, grid[j])
        assert np.median(traj[:, j]) >= plan * 0.93
        lead_yr = (grid[j] - datetime(2026, 6, 1)).days / 365.25
        assert (traj[:, j] >= plan * 10 ** (-4 * m_datacenters._DC_CTY_PLAN_LEVEL_SIGMA * lead_yr)).all()
        # …and past the catalogue the trend alone carries on.
        assert (traj[:, -1] >= traj[:, j]).all()

    def test_plan_quality_reads_construction_status(self):
        today = datetime(2026, 1, 1)
        dcs = [{'name': 'a', 'points': [
            {'date': datetime(2025, 1, 1), 'status': 'Building 1 is operational.'},
            {'date': datetime(2027, 1, 1), 'status': 'Per the [filing](http://x).'},
            {'date': datetime(2027, 6, 1), 'status': 'Estimated by analogy.'},
        ]}]
        assert m_datacenters._dc_plan_quality(dcs, ['a'], today) == 0.5
        assert m_datacenters._dc_plan_quality(dcs, ['b'], today) is None
        assert m_datacenters._dc_plan_quality(dcs, ['a'], datetime(2028, 1, 1)) is None
        lo, hi = m_datacenters._DC_CTY_SLIP_SIGMA_Q['sourced'], m_datacenters._DC_CTY_SLIP_SIGMA_Q['estimate']
        assert m_datacenters._dc_cty_slip_sigma(1.0) == lo
        assert m_datacenters._dc_cty_slip_sigma(0.0) == hi == m_datacenters._dc_cty_slip_sigma(None)
        assert lo < m_datacenters._dc_cty_slip_sigma(0.5) < hi

    def test_live_catalogue_has_both_kinds_of_plan(self):
        """The heuristic has to split Epoch's future rows, or it is dead weight."""
        q = m_datacenters._dc_plan_quality(datasets.dc_all(), [dc['name'] for dc in datasets.dc_all()],
                                datetime.now())
        assert q is not None and 0.1 < q < 0.9


def test_multiply_fig_survives_a_runaway_pace():
    """An overflowed median pace draws a bounded bar and a short axis, not a crash."""
    keys = ("compute", "labor", "ai", "judgment", "difficulty")
    result = {"workflow_progress": {
        "years": np.array([0.0, 1.0]), "pace_2025_quantiles": np.full((2, 3), np.inf),
        "factor_medians": {k: np.array([0.0, 900.0]) for k in keys}}}
    fig, _, net = t_takeoff._tk_multiply_fig(result, 1.8, 1.0, "Jan 2028")
    assert np.isinf(net)
    assert np.isfinite(fig.data[0].y).all()
    assert len(fig.layout.yaxis.tickvals) < 20


class TestPacing:
    """The Pacing tab: threshold menu, crossing math, and the entity roster."""

    @pytest.mark.usefixtures("no_export_law")
    def test_compute_lead_reads_china_from_its_compute_mix(self):
        """China's installed compute is the compute mix's stock: its total at
        each year-end, log-linear between them per series, the mix's own
        extension past 2030, the remote stock dropped from a remote cut."""
        today = datetime(2026, 10, 23)
        st = m_china_sources._cn_src_with_policy(today)["stock"]
        ins = sum(st["2030"][k][0] for k in m_china_sources._CN_SRC_IN_CHINA)
        rem = st["2030"]["remote"][0]
        t30 = (datetime(2030, 12, 31) - today).days / 365.25
        t29 = (datetime(2029, 12, 31) - today).days / 365.25
        cn = m_china._pc_cn_installed
        assert cn(today, {}, t30) == pytest.approx(ins + rem)
        assert ins + rem == pytest.approx(110.6e6, rel=0.01)
        # Between year-ends each series is geometric; past 2030 it reads
        # the extended mix's year-ends.
        ins29 = sum(st["2029"][k][0] for k in m_china_sources._CN_SRC_IN_CHINA)
        rem29 = st["2029"]["remote"][0]
        mid = 0.5 * (t29 + t30)
        assert cn(today, {}, mid) == pytest.approx(
            (ins29 * ins) ** 0.5 + (rem29 * rem) ** 0.5)
        t31 = (datetime(2031, 12, 31) - today).days / 365.25
        assert cn(today, {}, t31) == pytest.approx(
            sum(r[0] for r in st["2031"].values()))
        # A remote cut drops the remote stock from its date, no sooner.
        cut = {"remote_cut": datetime(2029, 1, 1)}
        t_cut = (cut["remote_cut"] - today).days / 365.25
        assert cn(today, cut, t_cut - 0.01) == pytest.approx(
            cn(today, {}, t_cut - 0.01))
        assert cn(today, cut, t30) == pytest.approx(ins)

    def test_compute_lead_band_brackets_the_card_and_moves_no_draw(
            self, monkeypatch):
        """The lead's 80% range straddles the card's central ratio, repeats
        exactly, leaves numpy's generator where it was, and narrows to the
        ratio when every drawn input is held at its centre."""
        today = datetime(2026, 10, 23)
        when = datetime(2031, 12, 31)
        t = [(when - today).days / 365.25]
        r = float(m_china._pc_us_installed(today, t)[0]
                  / m_china._pc_cn_installed(today, {}, t)[0])
        _patch_everywhere(monkeypatch, "_pc_compute_lead",
                            lambda ci: (r, when, False))
        ci = {"today": today, "mix": {}}
        np.random.seed(7)
        before = np.random.get_state()[1].copy()
        lo, hi = m_pacing._pc_compute_lead_band(ci, n=2000)
        assert (np.random.get_state()[1] == before).all()
        assert lo < r < hi
        assert m_pacing._pc_compute_lead_band(ci, n=2000) == (lo, hi)
        # Inputs at their centres: the range collapses onto the card.
        monkeypatch.setattr(np.random, "normal",
                            lambda m, s, size: np.zeros(size))
        clo, chi = m_pacing._pc_compute_lead_band(ci, n=50)
        assert clo == pytest.approx(r, rel=1e-9)
        assert chi == pytest.approx(r, rel=1e-9)

    def test_compute_lead_moves_once_per_lever(self):
        """Every lever in the mix lowers China's installed compute, the
        growth sliders raise or lower it. A domestic cut leaves the US side
        alone; a smuggling or legal cut keeps those chips in the world outside
        China, so the US gains its share of them."""
        today = datetime(2026, 10, 23)
        t = (datetime(2030, 12, 31) - today).days / 365.25
        base = m_china._pc_cn_installed(today, {}, t)
        for m in (dict(smug_cut=0.5), dict(legal_cut=1.0),
                  dict(remote_cut=today), dict(dom_cut=0.3),
                  dict(hbm_cut=m_pacing._PC_HBM_CUT),
                  dict(dom_cut_path={"2028": 0.3, "2029": 0.3, "2030": 0.3}),
                  dict(smug_growth=0.0), dict(legal_growth=0.0)):
            assert m_china._pc_cn_installed(today, m, t) < base, m
        assert m_china._pc_cn_installed(today, dict(legal_growth=0.3), t) > base
        full = m_china._pc_cn_installed(today, dict(remote_cut=today), t)
        half = m_china._pc_cn_installed(
            today, dict(remote_cut=today, remote_share=0.5), t)
        assert half == pytest.approx(0.5 * (full + base))
        us = m_china._pc_us_installed(today, t)
        assert m_china._pc_us_installed(today, t, dict(dom_cut=0.3)) == \
            pytest.approx(us)
        for m in (dict(smug_cut=0.5), dict(legal_cut=1.0)):
            assert m_china._pc_us_installed(today, t, m) > us, m

    def test_race_bar_is_the_us_median_run_at_the_pause(self):
        caps = {m_datacenters._DC_CTY_US: (1e26, 3e26, 9e26),
                m_datacenters._DC_CTY_CN_ACCESS: (1e25, 2e25, 4e25)}
        assert m_pacing._pc_race_threshold(caps) == 3e26
        assert m_pacing._pc_race_threshold({m_datacenters._DC_CTY_CN_ACCESS: (1, 2, 3)}) == \
            m_pacing._PC_FALLBACK_THRESHOLD

    def test_a_cut_reads_back_the_pacing_plan_that_makes_its_path(self):
        """`_pc_cut_equivalent` recovers a plan from the path it produces: a
        US paced at 40% for 18 months from year 1, then freely, reads as
        (40, 18); with under three months after the start there is no fit."""
        years = np.arange(0, 8 + 1e-9, 1 / 12)
        base = {"years": years, "ultra": 400.0,
                "paths": np.tile(150 + 12 * years + years ** 2, (5, 1))}
        clock = m_pacing._pc_paced_clock(years, 1.0, 1.0, [(1.0, 2.5, 0.4)])
        cut = dict(base, paths=np.tile(150 + 12 * clock + clock ** 2, (5, 1)))
        assert m_pacing._pc_cut_equivalent(base, cut, 1.0) == (40, 18)
        assert m_pacing._pc_cut_equivalent(base, cut, 7.9) is None

    def test_a_cut_schedule_gives_each_use_its_own_path(self):
        """`_tk_cut_path` on a schedule: spans cutting every use alike are the
        plain cut's single path, overlapping spans multiply, compute moved
        into a use is a negative log, and a schedule of 100%s is no cut."""
        plain = m_takeoff._tk_cut_path((2.0, 1.0, 3.0), 5.0)
        _, same = m_takeoff._tk_cut_path(((1.0, 3.0, (0.5, 0.5, 0.5)),), 5.0)
        np.testing.assert_allclose(same, plain[1])
        assert m_takeoff._tk_cut_path(((1.0, None, (1.0, 1.0, 1.0)),), 5.0) is None
        sched = ((1.0, None, (0.5, 1.5, 1.0)), (2.0, 3.0, (0.5, 1.0, 1.0)))
        years, logs = m_takeoff._tk_cut_path(sched, 5.0)
        assert tuple(logs) == takeoff_model.COMPUTE_USES

        def at(use, t):
            return float(np.interp(t, years, logs[use]))
        assert [at("training", t) for t in (0.5, 1.5, 2.5, 4.0)] == pytest.approx(
            [0.0, np.log(2), np.log(4), np.log(2)])
        assert at("experiments", 2.5) == pytest.approx(-np.log(1.5))
        assert at("agents", 2.5) == 0.0
        assert m_takeoff._tk_cut_start(sched) == 1.0 == m_takeoff._tk_cut_start((2.0, 1.0, 3.0))

    def test_plan_phases_carry_pace_and_compute_into_the_schedule(self, monkeypatch):
        """A phase is a pacing window plus a compute span when it moves
        compute and an RSI ban when it has one (`_pc_plan_phases`,
        `_pc_cut_spans`, `_pc_cut_schedule`, `_pc_ban_rule`); a lone pacing
        phase with no end that starts the plan is the plan's pace
        (`_pc_pace_plan`); a phase reads only its kind's fields
        (`_pc_phase_effect`), an end past the last month reading as no end. A preset adds its phases to the end of the list
        up to the cap, a *Reallocate compute* phase opens keeping the total
        (`_pc_compute_total`), and *Clear plan* empties it."""
        state = {"pc_win_n": 2, "pc_win1_pace": 0, "pc_win1_start": 6, "pc_win1_end": 18,
                 "pc_win2_kind": "realloc", "pc_win2_pace": 0, "pc_win2_start": 18,
                 "pc_win2_end": 30, "pc_win2_train": 50, "pc_win2_exp": 150}
        monkeypatch.setattr(_fake_st, "session_state", state)
        today = datetime(2026, 1, 1)
        phases = m_pacing._pc_plan_phases(today)
        assert [p[2:] for p in phases] == [(0.0, (1.0, 1.0, 1.0), 0), (1.0, (0.5, 1.5, 1.0), 0)]
        assert m_pacing._pc_pace_plan(today) == (1.0, [phases[0][:3]])   # only its kind's fields count
        assert m_pacing._pc_cut_spans(today) == [(phases[1][0], phases[1][1], (0.5, 1.5, 1.0))]
        (span,) = m_pacing._pc_cut_schedule(today, today)
        assert span[0] == pytest.approx(1.5, abs=0.01) and span[1] == pytest.approx(2.5, abs=0.01)
        assert span[2] == (0.5, 1.5, 1.0)
        assert m_pacing._pc_ban_rule(today) is None
        state.update(pc_win1_ban=3, pc_win2_kind="ban", pc_win2_ban=2)
        assert m_pacing._pc_ban_rule(today) == (phases[1][0], phases[1][1], 2)
        state.update(pc_win2_kind="cut", pc_win2_cut=6)
        assert m_pacing._pc_cut_spans(today) == [(phases[1][0], phases[1][1], (1 / 6,) * 3)]
        # A cap on R&D's share of compute keeps cap / today's share of every use.
        state.update(pc_win2_kind="share", pc_win2_share=11.0, pc_win2_rdshare=66.0)
        (span,) = m_pacing._pc_cut_spans(today)
        assert span[:2] == phases[1][:2] and span[2] == pytest.approx((1 / 6,) * 3)
        state["pc_win2_share"] = 66.0
        assert m_pacing._pc_cut_spans(today) == []
        state.update(pc_win2_kind="ban", pc_win1_kind="ban")
        assert m_pacing._pc_ban_rule(today) == (phases[0][0], phases[1][1], 3)
        # A link's end past the last month on offer is "no end", not the default.
        state["pc_win2_end"] = m_pacing._PC_PAUSE_MO_MAX + 12
        assert m_pacing._pc_phase_effect(2)[1] == m_pacing._PC_PAUSE_MO_MAX
        assert m_pacing._pc_ban_rule(today)[1] is None
        state["pc_win2_end"] = 30
        # A ban on AI in AI R&D: one rule over its phases, at the strictest level.
        assert m_pacing._pc_ai_rule(today) is None
        state.update(pc_win1_kind="noai", pc_win1_ai=180, pc_win2_kind="noai", pc_win2_ai=160)
        assert m_pacing._pc_ai_rule(today) == (phases[0][0], phases[1][1], 160)
        # A deployment lag: one rule over its phases, at the longest lag.
        assert m_pacing._pc_lag_rule(today) is None
        state.update(pc_win2_kind="lag", pc_win2_lag=9.0)
        assert m_pacing._pc_lag_rule(today) == (phases[1][0], phases[1][1], 9.0)
        assert m_pacing._pc_ban_rule(today) is None
        state["pc_win2_kind"] = "noai"
        assert m_pacing._pc_ban_rule(today) is None and m_pacing._pc_cut_spans(today) == []
        state["pc_win2_ai"] = 0
        assert m_pacing._pc_ai_rule(today)[2] is None
        # A training freeze: a compute span with no shares, which the cut path
        # leaves out and the Takeoff rerun takes as one hold over its phases.
        state.update(pc_win1_kind="hold", pc_win2_kind="hold")
        assert [s[2] for s in m_pacing._pc_cut_spans(today)] == [m_takeoff._PC_HOLD] * 2
        sched = m_pacing._pc_cut_schedule(today, today)
        assert m_takeoff._tk_cut_path(sched, 5.0) is None
        assert m_takeoff._tk_cut_hold(sched) == (sched[0][0], sched[1][1])
        assert m_takeoff._tk_cut_hold((6.0, 1.0, None)) is None and m_takeoff._tk_cut_hold(None) is None
        assert m_pacing._pc_uses_label(m_takeoff._PC_HOLD) == "training compute frozen"
        # A compute freeze and a research pause: marker spans too, each its own
        # rule for the rerun and none a cut.
        state.update(pc_win1_kind="freeze", pc_win2_kind="research")
        assert [s[2] for s in m_pacing._pc_cut_spans(today)] == [
            m_takeoff._PC_FREEZE, m_takeoff._PC_RESEARCH]
        sched = m_pacing._pc_cut_schedule(today, today)
        assert m_takeoff._tk_cut_path(sched, 5.0) is None and m_takeoff._tk_cut_hold(sched) is None
        assert m_takeoff._tk_cut_hold(sched, m_takeoff._PC_FREEZE) == sched[0][:2]
        assert m_takeoff._tk_cut_hold(sched, m_takeoff._PC_RESEARCH) == sched[1][:2]
        assert m_pacing._pc_plan_levers(today, 1.0, None, None, None).lever == "plan"
        state["pc_win2_kind"] = "freeze"
        assert m_pacing._pc_plan_levers(today, 1.0, None, None, None).lever == "compute freeze"
        # A capability cap: one rule over its phases, at the lowest level,
        # and nothing else.
        assert m_pacing._pc_cap_rule(today) is None
        state.update(pc_win1_kind="cap", pc_win1_capeci=200, pc_win2_kind="cap", pc_win2_capeci=185)
        assert m_pacing._pc_cap_rule(today) == (phases[0][0], phases[1][1], 185, 0)
        state.update(pc_win1_lift=2, pc_win2_lift=1)       # the slowest lift
        assert m_pacing._pc_cap_rule(today)[3] == 1
        state.update(pc_win2_lift=0)
        assert m_pacing._pc_cap_rule(today)[3] == 2
        assert m_pacing._pc_ai_rule(today) is None and m_pacing._pc_cut_spans(today) == []
        assert m_pacing._pc_pace_plan(today) == (1.0, [])
        state.update(pc_win1_kind="pace", pc_win2_kind="ban")
        assert m_pacing._pc_uses_label((0.25, 0.5, 0.5)) == "training 25%, experiments 50%, AI researchers 50%"

        state.update(pc_win_n=1, pc_win1_end=m_pacing._PC_PAUSE_MO_MAX)
        assert m_pacing._pc_pace_plan(today) == (0.0, [])
        state["pc_win1_kind"] = "ban"
        assert m_pacing._pc_ban_rule(today)[1] is None and m_pacing._pc_pace_plan(today) == (1.0, [])
        state["pc_win_n"] = 0
        assert m_pacing._pc_cut_schedule(today, today) is None
        assert m_pacing._pc_uses_label((0.5, 0.5, 0.5)) == "R&D compute ÷2"
        assert [m_pacing._pc_uses_label((k,) * 3) for k in (0.17, 0.33, 0.67)] == [
            "R&D compute ÷6", "R&D compute ÷3", "R&D compute ÷1.5"]
        assert [m_pacing._pc_uses_label((1 / k,) * 3) for k in m_pacing._PC_CUT_OPTIONS[-2:]] == [
            "R&D compute ÷12", "R&D compute ÷30"]

        presets = m_pacing._pc_plan_presets(today)
        assert all(set(ph) == set(m_pacing._PC_PHASE_FIELDS)
                   for phases in presets.values() for ph in phases)
        # Every preset but *Clear plan* is a kind of pause, two years from now,
        # with its help; every kind of phase sits in one builder column.
        assert list(m_pacing._PC_PRESET_HELP) == [n for n in presets if n != "Clear plan"]
        for phases in presets.values():
            assert all(ph["start"] == 0 and ph["end"] == 24 for ph in phases)
        assert sorted(k for ks in m_pacing._PC_PHASE_GROUPS.values() for k in ks) == \
            sorted(m_pacing._PC_PHASE_KINDS)
        state.clear()
        m_pacing._pc_apply_preset(presets["All three, 2 years"])
        assert [state[f"pc_win{i}_kind"] for i in (1, 2, 3)] == ["freeze", "research", "noai"]
        assert m_pacing._pc_ai_rule(today)[2] is None
        m_pacing._pc_add_phase("realloc")      # training compute to experiments
        assert state["pc_win_n"] == 4 and state["pc_win4_kind"] == "realloc"
        assert m_pacing._pc_compute_total(m_pacing._pc_plan_phases(today)[3][3]) == pytest.approx(1.0, abs=0.005)
        m_pacing._pc_add_phase("research")     # a research pause opens for two years
        assert state["pc_win5_end"] - state["pc_win5_start"] == 24
        _patch_everywhere(monkeypatch, "_PC_WIN_MAX", 6)
        m_pacing._pc_apply_preset(presets["All three, 2 years"])   # only one row left
        assert state["pc_win_n"] == 6
        m_pacing._pc_apply_preset(presets["Clear plan"])
        assert state["pc_win_n"] == 0

    def test_a_buildup_freeze_holds_us_capacity_a_year_behind(self, monkeypatch):
        """`_pc_buildup_clock`: no freeze phase, no clock; a freeze holds the
        clock from its start to its end and runs it on after, as far behind
        as the freeze was long; `_pc_warp_traj` reads a path at that clock."""
        today = datetime(2026, 1, 1)
        state = {"pc_win_n": 1, "pc_win1_kind": "cut", "pc_win1_start": 12,
                 "pc_win1_end": 24}
        monkeypatch.setattr(_fake_st, "session_state", state)
        assert m_pacing._pc_buildup_clock(today) is None
        state["pc_win1_kind"] = "freeze"
        clk = m_pacing._pc_buildup_clock(today)
        assert clk(0.5) == pytest.approx(0.5)
        assert clk(1.5) == pytest.approx(1.0, abs=0.01)
        assert clk(3.0) == pytest.approx(2.0, abs=0.01)
        grid = [datetime(2026 + k // 12, k % 12 + 1, 1) for k in range(48)]
        traj = np.tile(np.arange(48, dtype=float), (2, 1))
        warped = m_pacing._pc_warp_traj(traj, grid, today, clk)
        assert warped[0, 6] == pytest.approx(6, abs=0.1)
        assert warped[0, 18] == pytest.approx(12, abs=0.2)
        assert warped[0, 40] == pytest.approx(28, abs=0.2)

    def test_a_cut_moves_coding_dates_to_the_same_capability(self):
        """`_tk_cut_onset`: a coding date after the cut's start moves by how
        much later the cut run trains the uncut run's ECI on that date (never
        earlier, never if the cut run does not get there); earlier and
        never-arriving dates stand."""
        years = np.arange(0, 6 + 1e-9, 1 / 12)

        def run(scale):
            return {"result": {"workflow_progress": {"years": years}},
                    "eci": {"model": np.tile(150 + 10 * scale * years, (5, 1))}}
        onset = np.array([0.5, 2.0, 3.5, np.inf, 9.0])
        out = m_takeoff._tk_cut_onset(onset, run(1.0), run(0.5), 1.0)
        np.testing.assert_allclose(out[:2], [0.5, 4.0], atol=1e-9)
        assert np.isinf(out[2]) and np.isinf(out[3]) and out[4] == 9.0
        np.testing.assert_allclose(m_takeoff._tk_cut_onset(onset, run(1.0), run(2.0), 1.0), onset)

    def test_an_rd_compute_cut_delays_every_us_milestone(self, monkeypatch):
        """Pacing's US under a cut (`_pc_takeoff_us(cut=...)`): a factor of 1
        is the uncut run, a lasting cut puts every milestone's median later,
        a cut that ends later by less, and coding dates move with it."""
        monkeypatch.setattr(_fake_st, "session_state", {})
        today = tr_dates._today()
        base = m_pacing_plan._pc_takeoff_us(today)
        assert m_takeoff._tk_cut_path((1.0, 0.5, None), 5.0) is None

        def delays(cut):
            tk = m_pacing_plan._pc_takeoff_us(today, cut)
            assert tk["run"] is not None and base["run"] is None
            out = []
            for k, v in base["when"].items():
                ok = np.isfinite(v) & (v > cut[1])
                with np.errstate(invalid="ignore"):
                    out.append(float(np.median((tk["when"][k] - v)[ok])))
            return out
        lasting, ended = delays((6.0, 0.5, None)), delays((6.0, 0.5, 1.0))
        assert all(d > 0.2 for d in lasting)
        assert all(0 <= e < d for e, d in zip(ended, lasting))

    def test_a_cut_run_stopped_early_is_the_full_run_so_far(self, monkeypatch):
        """`_tk_run_cut(years=...)`: the months the shortened run has are the
        full cut run's exactly (ECI paths, and every coding and RSI date
        inside them), and it stops on one of the full run's months."""
        monkeypatch.setattr(_fake_st, "session_state", {})
        run = m_takeoff_runs._tk_run_seeded(tr_dates._today().replace(hour=0, minute=0, second=0, microsecond=0))
        cut = (6.0, 0.5, None)
        full, short = m_takeoff_runs._tk_run_cut(run, cut), m_takeoff_runs._tk_run_cut(run, cut, 4.05)
        years = short["result"]["workflow_progress"]["years"]
        k = len(years)
        assert k < len(full["result"]["workflow_progress"]["years"]) and years[-1] >= 4.05
        np.testing.assert_array_equal(full["result"]["workflow_progress"]["years"][:k], years)
        for key in ("paths", "model"):
            np.testing.assert_array_equal(full["eci"][key][:, :k], short["eci"][key])
        np.testing.assert_array_equal(full["onset"], short["onset"])
        for a, b in ((full["result"]["coding_at"], short["result"]["coding_at"]),
                     (full["result"]["events"]["RSI"], short["result"]["events"]["RSI"])):
            inside = a <= years[-1]
            np.testing.assert_array_equal(a[inside], b[inside])
            assert not np.any(b[~inside] <= years[-1])

    def test_giveback_kept_moves_policy_delays_not_the_headline(self, monkeypatch):
        """Give-back kept below 1 in some scenarios (the default draws, or 0.2 in
        all): `_tk_run_cut` hands each policy run the no-policy run's difficulty
        stock (`_tk_giveback`), so a 3-month deployment lag delays
        ultraintelligence more, while the no-policy run's ECI paths are
        unchanged; 1 at every level hands none."""
        day = tr_dates._today().replace(hour=0, minute=0, second=0, microsecond=0)
        out = {}
        levels = {1.0: dict(tk_giveback_kept=1.0, tk_giveback_kept_b=1.0, tk_giveback_kept_c=1.0),
                  0.5: {},
                  0.2: dict(tk_giveback_kept=0.2, tk_giveback_weight_b=0.0,
                            tk_giveback_weight_c=0.0)}
        for kept, state in levels.items():
            monkeypatch.setattr(_fake_st, "session_state", dict(state))
            run = m_takeoff_runs._tk_run_seeded(day)
            assert (m_takeoff_runs._tk_giveback(run, 0.5) is None) == (kept == 1)
            lagged = m_takeoff_runs._tk_run_cut(run, None, lag=(0.5, 3.0, None))
            free, slow = run["eci"]["ultra"], lagged["eci"]["ultra"]
            ok = np.isfinite(free) & np.isfinite(slow) & (free > 0.5)
            out[kept] = (run["eci"]["paths"], float(np.median(slow[ok] - free[ok])))
        np.testing.assert_array_equal(out[1.0][0], out[0.2][0])
        np.testing.assert_array_equal(out[1.0][0], out[0.5][0])
        assert out[0.2][1] > out[0.5][1] >= out[1.0][1]
        assert out[0.2][1] > out[1.0][1] + 1 / 12

    def test_a_slowed_us_takes_china_breakthroughs_from_china_on_it(self, monkeypatch):
        """`_tk_run_cut`: the slowed US takes China's breakthroughs from China's
        takeoff on the slowed US, not on the free one, and under a research
        pause none lands inside it."""
        monkeypatch.setattr(_fake_st, "session_state", {})
        run = m_takeoff_runs._tk_run_seeded(tr_dates._today().replace(hour=0, minute=0, second=0, microsecond=0))
        assert run["inputs"].get("inbound") is not None
        cut = ((0.5, 2.5, m_takeoff._PC_RESEARCH),)
        slowed = m_takeoff_runs._tk_run_cut(run, cut)
        t, s = slowed["inputs"]["inbound"]
        t0, s0 = run["inputs"]["inbound"]
        assert not np.any((t >= 0.5) & (t < 2.5) & (s > 0))
        assert np.any((t0 >= 0.5) & (t0 < 2.5) & (s0 > 0))
        assert not np.array_equal(s, s0)
        # A plan with no research pause keeps the free run's arrivals.
        cut_only = m_takeoff_runs._tk_run_cut(run, ((0.5, 2.5, (0.5, 0.5, 0.5)),))
        assert cut_only["inputs"]["inbound"] is run["inputs"]["inbound"]

    def test_an_rsi_ban_delays_ultraintelligence_more_for_longer_reviews(self, monkeypatch):
        """Pacing's US under the RSI ban (`_pc_takeoff_us(review=...)`):
        ultraintelligence's median comes later, and later still with longer
        reviews; nothing comes sooner; stacked on a cut it is later than
        the cut alone. The 2-week option survives a URL as 0.5."""
        monkeypatch.setattr(_fake_st, "session_state", {})
        today = tr_dates._today()
        base = m_pacing_plan._pc_takeoff_us(today)

        def delay(cut=None, review=None, k="ultraintelligence"):
            tk = m_pacing_plan._pc_takeoff_us(today, cut, review=review)
            assert tk["run"] is not None
            v = base["when"][k]
            ok = np.isfinite(v) & (v > 0.5)
            with np.errstate(invalid="ignore"):
                return float(np.median((tk["when"][k] - v)[ok]))
        half, one, three = (delay(review=(0.5, m)) for m in (0.5, 1.0, 3.0))
        assert 0 <= half <= one and 0.05 < one < three
        assert all(delay(review=(0.5, 3.0), k=k) >= 0 for k in base["when"])
        assert delay((3.0, 0.5, None), (0.5, 3.0)) > delay((3.0, 0.5, None))
        from tracker.url_state import _coerce_url_value
        assert _coerce_url_value("0.5", m_pacing._PC_DEFAULTS["pc_win1_ban"]) == 0.5

    def test_a_capability_cap_holds_the_path_and_moves_milestones_past_it(self):
        """`_tk_cap`: from the start to the lift each draw's path and model
        stop at its start plus the gain (or where it stood, if higher), then
        rejoin the run's; a milestone the run had above the cap waits until
        the held path reaches that ECI, one below it or before the start
        stands; the uncapped model is kept for China. `_tk_merge_limits`
        spans both rules at the stricter level, and the lift is a training
        run and validation after the cap ends."""
        years = np.arange(0, 4, 1 / 12)
        paths = np.vstack([150 + 10 * years, 170 + 10 * years])
        result = {"workflow_progress": {"years": years},
                  "coding_at": np.array([0.5, 2.0]),
                  "events": {"RSI": np.array([np.inf, 1.8])}}
        eci = {"paths": paths, "model": paths - 1, "ultra_level": 190.0}
        res, out = m_takeoff._tk_cap(result, eci, 1.0, 15.0, 3.0)
        held = out["paths"]
        assert held[0, 12:36].max() == pytest.approx(165.0)     # 150 + 15
        assert held[1, 12:36].max() == pytest.approx(185.0)
        # A draw already past its cap at the start holds where it stood.
        assert m_takeoff._tk_cap(result, eci, 1.0, 5.0, 3.0)[1]["paths"][0, 12:36].max() == \
            pytest.approx(160.0)
        np.testing.assert_array_equal(held[:, 36:], paths[:, 36:])
        np.testing.assert_array_equal(held[:, :12], paths[:, :12])
        np.testing.assert_array_equal(out["model_uncapped"], paths - 1)
        assert res["coding_at"][0] == 0.5                       # before the cap
        assert res["coding_at"][1] == pytest.approx(3.0, abs=1 / 12)   # 190 waits for the lift
        assert res["events"]["RSI"][1] == pytest.approx(3.0, abs=1 / 12)
        assert np.isinf(res["events"]["RSI"][0])
        assert out["ultra"][1] == pytest.approx(3.0, abs=1 / 12) and np.isinf(out["ultra"][0])
        assert m_takeoff._tk_merge_limits(None, (1.0, 5.0, 3.0)) == (1.0, 5.0, 3.0)
        assert m_takeoff._tk_merge_limits((0.5, None, 2.0), (1.0, 5.0, 3.0)) == (0.5, None, 3.0)
        assert m_takeoff._tk_merge_limits((0.5, 8.0, None), (1.0, 5.0, 3.0)) == (0.5, 5.0, None)
        # A rising lift: from the lift the cap climbs at the rate, never past
        # the run's own path.
        rise = m_takeoff._tk_cap(result, eci, 1.0, 15.0, 3.0, rate=12.0)[1]["paths"]
        assert rise[1, 36] == pytest.approx(185.0) and rise[1, 42] == pytest.approx(191.0)
        assert np.all(rise <= paths + 1e-9) and np.all(np.diff(rise, axis=1) >= -1e-9)
        prm = {"training_months": 3, "validation_months": 1}
        assert m_takeoff._tk_cap_lift((0.0, 5.0, 2.0), prm) == pytest.approx(2 + 4 / 12)
        assert np.isinf(m_takeoff._tk_cap_lift((0.0, 5.0, None), prm))

    def test_a_capability_cap_holds_the_us_then_it_jumps(self, monkeypatch):
        """Pacing's US under a two-year cap (`_pc_takeoff_us(cap=...)`): the
        median path stays at the cap until the lift, then jumps past it;
        every milestone's median comes later, none sooner."""
        monkeypatch.setattr(_fake_st, "session_state", {})
        today = tr_dates._today()
        base = m_pacing_plan._pc_takeoff_us(today)
        tk = m_pacing_plan._pc_takeoff_us(today, cap=(0.0, 5.0, 2.0))
        years, m = tk["years"], np.median(tk["paths"], axis=0)
        level = np.median(base["paths"][:, 0]) + 5.0
        # The lift is training plus validation's internal share past the cap's end.
        assert m[(years > 0.5) & (years < 2.2)].max() <= level + 0.5
        assert m[years >= 3.0][0] > level + 30
        for k, v in base["when"].items():
            ok = np.isfinite(v) & (v > 0.05)
            with np.errstate(invalid="ignore"):
                d = np.where(np.isfinite(tk["when"][k]), tk["when"][k], 99)[ok] - v[ok]
            # The AI-limited rerun itself brings a few draws (under 1%) a
            # few months sooner, as Pacing's AI R&D ban alone does.
            assert np.median(d) > 0 and np.mean(d < -1 / 12) < 0.01, k

    def test_time_bought_reads_delay_per_scenario_and_the_even_odds_start(self):
        """`_pc_time_bought` takes each scenario's own delay (not the gap
        between the two medians), counts a milestone the plan's run never
        reaches as past the date, and leaves out scenarios with nothing to
        delay; `_pc_even_odds_start` reads the last start still at a half,
        between the starts given."""
        inf = np.inf
        base = np.array([1.0, 2.0, 3.0, inf])
        plan = np.array([1.5, 4.0, inf, inf])
        r = m_pacing._pc_time_bought(base, plan, 2.5)
        assert r["base"] == 2.5 and r["plan"] == inf
        assert r["bought"][1] == 2.0 and r["bought"][2] == inf
        assert r["p_base"] == 0.5 and r["p_plan"] == 0.75
        d = [datetime(2027, 1, 1), datetime(2027, 3, 1), datetime(2027, 5, 1)]
        when, edge = m_pacing._pc_even_odds_start(d, [0.7, 0.5, 0.3])
        assert edge is None and when == datetime(2027, 3, 1)
        when, _ = m_pacing._pc_even_odds_start(d, [0.7, 0.6, 0.4])
        assert when == datetime(2027, 3, 31, 12)
        assert m_pacing._pc_even_odds_start(d, [0.9, 0.8, 0.7]) == (None, "all")
        assert m_pacing._pc_even_odds_start(d, [0.4, 0.3, 0.2]) == (None, "none")

    def test_defaults_cover_reset_keys_and_url_tracking(self):
        """Every Pacing default is reset and URL-tracked, as are the RSI
        blend's weights and its not-yet conditioning. Phase dates are ints of
        months-from-today rather than a month label, so a bookmarked value
        can never go stale the way the cut-off sliders' options can."""
        assert set(m_pacing._PC_DEFAULTS) == set(m_pacing._PC_RESET_KEYS)
        assert m_pacing._PC_DEFAULTS["pc_run"] in m_pacing._PC_RUN_OPTIONS
        keys, defaults = url_state._all_tracked()
        for k, v in m_pacing._PC_DEFAULTS.items():
            assert k in keys and defaults[k] == v, k
        for slug, w in m_pacing._PC_RSI_WEIGHTS.items():
            assert defaults[m_pacing._PC_RSI_W_KEY + slug] == w, slug
        assert sum(m_pacing._PC_RSI_WEIGHTS.values()) == 110      # eleven research cards
        assert 0 <= defaults["pc_win1_start"] < m_pacing._PC_PAUSE_MO_MAX
        assert isinstance(defaults["pc_win1_start"], int)
        assert "rsi_notyet" in keys and defaults["rsi_notyet"] is False
        assert "rsi_notyet_ramp" in keys

    def test_world_stock_is_epochs_anchor_plus_every_chip_made_since(
            self, monkeypatch):
        """Chips made: the world at each year-end is Epoch's end-2025
        chip-sales total plus CTS's US-and-allied output and China's
        domestic output since, and Epoch's mid-2026 sales reading (31.7M)
        is a knot that splits CTS's 2026 total. Chips arrived: the same with
        everything but China's domestic stock read two months earlier,
        checked by Epoch's 27.55M (24.64-30.21M) arrived by mid-2026, a
        separate Epoch dataset. The check holds with retirements too (the
        first lines); the identity is read with the chip life off."""
        today = datetime(2026, 11, 10)
        yt = lambda d: (d - today).days / 365.25
        d26 = yt(m_world_compute._WC_WORLD_MID2026[0])
        made_ret, _ = m_world_compute._wc_stocks(today, [d26], lag=0.0)
        arr_ret, _ = m_world_compute._wc_stocks(today, [d26])
        assert float(made_ret[0, 0]) == pytest.approx(
            m_world_compute._WC_WORLD_MID2026[1], rel=0.01)
        assert (m_world_compute._WC_WORLD_ARRIVED_MID2026[2] < float(arr_ret[0, 0])
                < m_world_compute._WC_WORLD_ARRIVED_MID2026[3])
        _patch_everywhere(monkeypatch, "_CHIP_LIFE_YEARS", 100)
        ends = [yt(datetime(y, 12, 31)) for y in (2025, 2026, 2027)]
        world, _ = m_world_compute._wc_stocks(today, ends, lag=0.0)
        w = world[:, 0]
        assert w[0] == pytest.approx(m_world_compute._WC_WORLD_END2025)
        us = {y: c for y, _lo, c, _hi
              in m_china_sources.load_duv_production(m_china_sources._duv_mtime())["us"]}
        dom = m_china_sources._cn_src_with_policy(today)["stock"]
        for k, y in ((1, 2026), (2, 2027)):
            assert w[k] - w[k - 1] == pytest.approx(
                us[y] * 1e6 + dom[str(y)]["domestic"][0]
                - dom[str(y - 1)]["domestic"][0]), y
        d, mid, _lo, _hi = m_world_compute._WC_WORLD_MID2026
        mid26, _ = m_world_compute._wc_stocks(today, [yt(d)], lag=0.0)
        assert float(mid26[0, 0]) == pytest.approx(mid, rel=1e-3)
        d, _mid, lo, hi = m_world_compute._WC_WORLD_ARRIVED_MID2026
        arr, _ = m_world_compute._wc_stocks(today, [yt(d)])
        assert lo < float(arr[0, 0]) < hi
        assert float(arr[0, 0]) < float(mid26[0, 0])
        # The lag reads the US-and-allied part earlier; China's domestic
        # stock and China's in-China stock are as made.
        lag = m_world_compute._WC_ARRIVAL_LAG_YEARS
        t0, t1 = yt(datetime(2026, 12, 31)), yt(datetime(2027, 12, 31))
        _w0, c0 = m_world_compute._wc_stocks(today, [t1], lag=0.0)
        w1, c1 = m_world_compute._wc_stocks(today, [t1])
        assert float(c1[0, 0]) == pytest.approx(float(c0[0, 0]))
        w_ends, _ = m_world_compute._wc_stocks(today, [t0, t1], lag=0.0)
        a0, a1 = (float(w_ends[k, 0]) - dom[y]["domestic"][0]
                  for k, y in ((0, "2026"), (1, "2027")))
        a_back = a0 * (a1 / a0) ** ((t1 - lag - t0) / (t1 - t0))
        assert float(w1[0, 0]) == pytest.approx(
            a_back + dom["2027"]["domestic"][0])

    def test_compute_lead_is_the_us_over_china_from_one_world(self):
        """The US side is its central share of the world outside China, so
        the US plus China in China plus the other regions is the world, and
        cutting smuggling hands the chips to the world outside China."""
        today = datetime(2026, 11, 10)
        t = (datetime(2030, 12, 31) - today).days / 365.25
        world, china = m_world_compute._wc_stocks(today, [t])
        us = float(m_china._pc_us_installed(today, t))
        c = m_world_compute._wc_central_shares(today, [t])
        assert us == pytest.approx(
            float(world[0, 0]) * c[m_world_compute._WC_LABELS[0]][0] / 100)
        assert us < float(world[0, 0] - china[0, 0])
        cut = dict(smug_cut=0.5)
        assert float(m_china._pc_us_installed(today, t, cut)) > us
        w_cut, _ = m_world_compute._wc_stocks(today, [t], cut)
        assert float(w_cut[0, 0]) == pytest.approx(float(world[0, 0]))

    def test_spans_past_two_years_read_in_years(self):
        assert fmt._pc_span(11.6) == "11.6 mo"
        assert fmt._pc_span(15.5) == "15.5 mo"
        assert fmt._pc_span(-18, 0, sign=True) == "-18 mo"
        assert fmt._pc_span(-30, 0, sign=True) == "-2.5 yr"
        assert fmt._pc_span(5, 0, sign=True) == "+5 mo"

    def test_paced_clock_runs_the_us_at_its_pace_from_the_start(self):
        """Before the pacing date the US runs on its own clock; after it,
        `pace` years of progress a year: 0 freezes it, 1 changes nothing."""
        t = np.array([0.0, 1.0, 2.0, 3.0])
        assert list(m_pacing._pc_paced_clock(t, 1.0, 0.0)) == [0.0, 1.0, 1.0, 1.0]
        assert list(m_pacing._pc_paced_clock(t, 1.0, 1.0)) == list(t)
        assert list(m_pacing._pc_paced_clock(t, 1.0, 0.5)) == [0.0, 1.0, 1.5, 2.0]

    def test_pace_changes_list_each_new_pace_once(self):
        """The chart's rules: one per change in the effective pace, none
        where a window leaves the pace as it was."""
        d = [datetime(2027, m, 1) for m in range(1, 7)]
        assert m_pacing._pc_pace_changes(d[0], 1.0, []) == []
        assert m_pacing._pc_pace_changes(d[0], 0.5, [(d[1], d[3], 0.0)]) == [
            (d[0], 0.5), (d[1], 0.0), (d[3], 0.5)]
        assert m_pacing._pc_pace_changes(d[0], 0.0, [(d[2], d[4], 0.5)]) == [
            (d[0], 0.0), (d[2], 0.5), (d[4], 0.0)]
        assert m_pacing._pc_pace_changes(d[5], 1.0, [(d[1], d[2], 0.55),
                                               (d[2], d[3], 0.55)]) == [
            (d[1], 0.55), (d[3], 1.0)]

    def test_pace_rules_say_pause_or_how_many_times_slower(self):
        assert m_pacing._pc_pace_rule_label(0.0) == "pause"
        assert m_pacing._pc_pace_rule_label(1.0) == "no pacing"
        assert m_pacing._pc_pace_rule_label(0.5) == "2\u00d7 slower"
        assert m_pacing._pc_pace_rule_label(0.55) == "1.8\u00d7 slower"

    def test_pacing_windows_slow_the_us_then_return_it_to_normal(self):
        """A window runs the US at its own pace whatever the main lever says
        and hands it back after; where windows overlap, the slowest wins."""
        t = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        # A pause from 1 to 2, unpaced around it: one year lost for good.
        assert list(m_pacing._pc_paced_clock(t, 9.0, 1.0, [(1.0, 2.0, 0.0)])) == \
            [0.0, 1.0, 1.0, 2.0, 3.0]
        # Half pace from 1 to 3 under a 0.5 main lever from 2: 0.5 throughout.
        assert list(m_pacing._pc_paced_clock(t, 2.0, 0.5, [(1.0, 3.0, 0.5)])) == \
            [0.0, 1.0, 1.5, 2.0, 2.5]
        # A window restarts a paused US at half speed, then it pauses again.
        assert list(m_pacing._pc_paced_clock(t, 1.0, 0.0, [(2.0, 3.0, 0.5)])) == \
            [0.0, 1.0, 1.0, 1.5, 1.5]
        # Overlapping windows: the pause wins where the two meet.
        assert list(m_pacing._pc_paced_clock(
            t, 9.0, 1.0, [(1.0, 3.0, 0.5), (2.0, 3.0, 0.0)])) == \
            [0.0, 1.0, 1.5, 1.5, 2.5]

    def test_speedup_multiplies_chinas_rate_and_is_its_own_channel(self):
        """A 2x speed-up on a fixed bar halves the time to cross, and the
        extra growth lands in the `speedup` channel so the channels still sum
        to the path."""
        kw = dict(us_anchor=150.0, us_rate=0.0, a_partial=0.0, g_lo=0.0,
                  g_hi=0.0, algo_lo=10.0, algo_mid=10.0, algo_hi=10.0,
                  inno_lo=10.0, inno_hi=10.0, pace_lo=1.0, pace_hi=1.0,
                  n=50, horizon_yrs=5.0)
        np.random.seed(0)
        base, _, _ = m_china._cc_cn_crossing_sim(100.0, 120.0, **kw)
        chan = {}
        np.random.seed(0)
        fast, grid, traj = m_china._cc_cn_crossing_sim(
            100.0, 120.0, channels=chan, speedup=lambda e: np.full(50, 2.0),
            **kw)
        assert np.nanmedian(fast) == pytest.approx(np.nanmedian(base) / 2, rel=0.1)
        total = sum(chan[k] for k in m_china._CC_CHANNELS) + chan['speedup']
        assert total == pytest.approx(traj - 100.0)
        assert chan['speedup'][:, -1].min() > 0

    def test_less_compute_shrinks_only_the_speedup_channel(self):
        """`speedup_scale` multiplies the AI speed-up's extra growth and
        nothing else: at half, that channel halves."""
        kw = dict(us_anchor=150.0, us_rate=0.0, a_partial=0.0, g_lo=0.0,
                  g_hi=0.0, algo_lo=10.0, algo_mid=10.0, algo_hi=10.0,
                  inno_lo=10.0, inno_hi=10.0, pace_lo=1.0, pace_hi=1.0,
                  n=20, horizon_yrs=1.0)
        out = {}
        for scale in (None, lambda t: 0.5):
            chan = {}
            np.random.seed(0)
            m_china._cc_cn_crossing_sim(100.0, 200.0, channels=chan,
                                   speedup=lambda e: np.full(20, 2.0),
                                   speedup_scale=scale, **kw)
            out[scale is None] = chan
        full, half = out[True], out[False]
        # Within 10%: a slower path shifts the gap-driven channels a little.
        assert half['speedup'][:, -1] == pytest.approx(
            0.5 * full['speedup'][:, -1], rel=0.1)
        for k in m_china._CC_CHANNELS:
            assert half[k][:, -1] == pytest.approx(full[k][:, -1], rel=0.1)

    def test_comp_cut_comes_off_the_compute_term_only(self):
        kw = dict(us_anchor=150.0, us_rate=0.0, a_partial=10.0, g_lo=0.2,
                  g_hi=0.2, algo_lo=5.0, algo_mid=5.0, algo_hi=5.0,
                  inno_lo=5.0, inno_hi=5.0, pace_lo=1.0, pace_hi=1.0,
                  n=20, horizon_yrs=1.0)
        out = []
        for cut in (None, lambda t: 1.0):
            chan = {}
            np.random.seed(0)
            m_china._cc_cn_crossing_sim(100.0, 200.0, channels=chan, comp_cut=cut,
                                   **kw)
            out.append(chan)
        full, less = out
        assert less['compute'][:, -1] == pytest.approx(
            full['compute'][:, -1] - 1.0, abs=0.05)
        assert less['innovation'][:, -1] == pytest.approx(
            full['innovation'][:, -1])

    def test_full_tracking_gives_china_the_us_extra_in_eci_a_year(self):
        """With `speedup_follow` weight 1, China's extra growth is the US's
        AI-driven extra at that ECI, (s - 1) x the US trend rate, whatever
        China's own rate; at 0 it is (s - 1) x China's own rate."""
        kw = dict(us_anchor=150.0, us_rate=0.0, a_partial=0.0, g_lo=0.0,
                  g_hi=0.0, algo_lo=5.0, algo_mid=5.0, algo_hi=5.0,
                  inno_lo=5.0, inno_hi=5.0, pace_lo=1.0, pace_hi=1.0,
                  n=20, horizon_yrs=1.0, channels=None)
        for w, want in ((1.0, 5.0 + 20.0), (0.0, 5.0 * 2)):
            np.random.seed(0)
            _, grid, traj = m_china._cc_cn_crossing_sim(
                100.0, 1e9, speedup=lambda e: np.full(20, 2.0),
                speedup_follow=(w, 20.0), **kw)
            assert ((traj[:, -1] - 100.0) / grid[-1]).mean() == pytest.approx(want, rel=0.02)

    def test_cross_years_reads_a_moving_bar(self):
        """A 2-D target is a per-sample path: the crossing is where the
        gap to it closes, interpolated inside the step."""
        grid = np.arange(5.0)
        traj = np.array([[0.0, 2.0, 4.0, 6.0, 8.0]])
        bar = np.array([[3.0, 4.0, 5.0, 6.0, 7.0]])   # gap closes at 3.0
        assert m_pacing._pc_cross_years(traj, grid, bar)[0] == pytest.approx(3.0)
        assert np.isnan(m_pacing._pc_cross_years(traj, grid, bar + 10)[0])

    def test_add_months_gives_one_distinct_label_per_step(self):
        """The pause slider labels each position with its date, so the steps
        must be whole calendar months — distinct, ordered, and clamped into
        short months rather than spilling into the next one."""
        start = datetime(2026, 8, 24)
        got = [tr_dates._pc_add_months(start, m)
               for m in range(m_pacing._PC_PAUSE_MO_MAX + 1)]
        assert got[0] == start
        assert got == sorted(got)
        labels = [f"{d:%b %Y}" for d in got]
        assert len(set(labels)) == len(labels)
        assert labels[1] == "Sep 2026" and labels[18] == "Feb 2028"
        # Day clamped to the target month, never rolled forward.
        assert tr_dates._pc_add_months(datetime(2026, 1, 31), 1) == \
            datetime(2026, 2, 28)
        assert tr_dates._pc_add_months(datetime(2028, 1, 31), 1) == \
            datetime(2028, 2, 29)          # leap year

    def test_capacity_at_reads_the_race_projection(self):
        """The state-of-play capacity is the threshold race's own projection
        read at one date, not a second fit: bracketed, ordered, and never
        smaller later."""
        today = datetime(2026, 8, 1)
        rows = [r for r in self._rows(party='country')
                if r[0] in (m_datacenters._DC_CTY_US, m_datacenters._DC_CTY_CN_ACCESS)]
        assert len(rows) == 2
        early = m_pacing._pc_capacity_at(rows, datasets.dc_all(), today,
                                   datetime(2027, 6, 1), since=2024)
        late = m_pacing._pc_capacity_at(rows, datasets.dc_all(), today,
                                  datetime(2029, 6, 1), since=2024)
        for label, (lo, mid, hi) in early.items():
            assert lo <= mid <= hi
            assert mid < late[label][1]      # built capacity does not shrink
        assert early[m_datacenters._DC_CTY_US][1] > early[m_datacenters._DC_CTY_CN_ACCESS][1]
        # An entity with nothing recorded is omitted, not zeroed.
        assert m_pacing._pc_capacity_at([("X", 'country', [], ())], datasets.dc_all(),
                                  today, datetime(2028, 1, 1)) == {}

    def test_metr_eta_reproduces_the_metr_tab_defaults(self):
        """The METR cards are the METR tab's own milestone row, not a second
        model: same GPT-4o-broken segment, same DT and position priors."""
        fr = datasets.frontier_all()
        days = np.array([(m['date'] - fr[0]['date']).days
                         for m in fr[datasets.gpt4o_idx():]], dtype=float)
        slope = stats.fit_line(
            days, np.array([np.log2(m['p50_min'])
                            for m in fr[datasets.gpt4o_idx():]]))[1]
        dt = round(1.0 / slope)
        for _lab, key in m_pacing._PC_METR_LEVELS:
            early, med, late = m_pacing._pc_metr_eta(fr, key, n=20000)
            assert early < med < late
            # Median path: fitted position carried forward at the segment DT.
            fitted = 2 ** (np.mean(
                np.array([np.log2(m[key]) for m in fr[datasets.gpt4o_idx():]])
                - slope * days) + slope * days[-1]) / 60
            want = fr[-1]['date'] + timedelta(
                days=np.log2(m_pacing._PC_METR_TARGET_HRS / fitted) * dt)
            assert abs((med - want).days) < 45

    def test_metr_p80_crosses_the_bar_after_p50(self):
        """p80 is the more demanding bar, so it arrives later at every
        percentile."""
        p50 = m_pacing._pc_metr_eta(datasets.frontier_all(), 'p50_min', n=20000)
        p80 = m_pacing._pc_metr_eta(datasets.frontier_all(), 'p80_min', n=20000)
        assert all(b > a for a, b in zip(p50, p80))

    def test_rli_eta_reproduces_the_rli_tab_defaults(self):
        """The RLI 90% card is the RLI tab at its defaults: single OLS in
        logit space, odds-doubling time over [DT/2, DT*2], starting from the
        middle of `_rli_start_interval`."""
        fr = datasets.rli_frontier_all()
        days = np.array([(m['date'] - fr[0]['date']).days for m in fr],
                        dtype=float)
        logit = stats._logit(np.array([m['rli_score'] / 100 for m in fr]))
        slope = stats.fit_line(days, logit)[1]
        fitted = 0.5 * sum(d_rli._rli_start_interval(fr, slope))
        dt = round(np.log(2) / slope)
        prev = None
        # Bars stay above the frontier's newest score (Opus 5.6, 52.92%), else
        # the ETA collapses to today.
        for target in (60.0, 75.0, m_pacing._PC_RLI_TARGET_PCT):
            early, med, late = m_pacing._pc_rli_eta(fr, target, n=20000)
            assert early < med < late
            want = fr[-1]['date'] + timedelta(
                days=(stats._logit(target / 100) - fitted) / (np.log(2) / dt))
            assert abs((med - want).days) < 45
            # A higher bar is never reached earlier.
            assert prev is None or med > prev
            prev = med

    def test_rli_start_interval_holds_the_newest_record_and_backtests(self):
        """The RLI start's 80% interval (blended anchor plus release scatter)
        contains the newest measured score, and projecting each release since
        Feb 2026 from the frontier before it lands at least 6 of the last 8
        inside the projection's 80% band (the fitted-line start, +/-1 point,
        landed 5, three above its 90th percentile)."""
        fr = datasets.rli_frontier_all()

        def fit(hist):
            d = np.array([(m['date'] - hist[0]['date']).days for m in hist], dtype=float)
            return stats.fit_line(d, stats._logit(np.array([m['rli_score'] / 100 for m in hist])))[1]
        lo, hi = d_rli._rli_start_interval(fr, fit(fr))
        assert lo <= stats._logit(fr[-1]['rli_score'] / 100) <= hi
        rng = np.random.default_rng(5)
        inside = 0
        for i in range(len(fr) - 8, len(fr)):
            hist, nxt = fr[:i], fr[i]
            slope = fit(hist)
            dt = round(np.log(2) / slope)
            ps = np.log(2) / stats._lognormal_from_ci(float(round(max(5.0, dt / 2))),
                                                   float(round(dt * 2)), 20000)
            a, b = d_rli._rli_start_interval(hist, slope)
            start = rng.normal(0.5 * (a + b), (b - a) / (2 * 1.282), 20000)
            proj = start + ps * (nxt['date'] - hist[-1]['date']).days
            q10, q90 = np.quantile(proj, [0.1, 0.9])
            inside += q10 <= stats._logit(nxt['rli_score'] / 100) <= q90
        assert inside >= 6

    def test_report_lag_moves_only_the_release_dated_milestones(self):
        """METR/ECI/RLI are dated off released, benchmarked models; CoBench and
        the staff survey are internal and already on the run-finished clock."""
        days = np.full(20000, 500.0)
        lo, hi = m_pacing._pc_report_lag_days(70.0)
        assert (lo, hi) == (49.0, 91.0)
        shifted = m_pacing._pc_report_lag(days, True, "Training run finished", us_lag=70.0)
        assert (shifted <= 500 - lo).all() and (shifted >= 500 - hi).all()
        assert abs(shifted.mean() - (500 - (lo + hi) / 2)) < 1.0
        # Internal milestones never move, and nothing moves on the release clock.
        assert m_pacing._pc_report_lag(days, False, "Training run finished") is days
        assert m_pacing._pc_report_lag(days, True, m_pacing._PC_TIMING_RELEASE) is days
        assert m_pacing._PC_TIMING_RELEASE in m_datacenters._DC_TIMING_OPTIONS

    def test_rsi_blend_mixes_distributions_not_medians(self):
        """A mixture keeps each component's spread: shifting weight onto a
        later milestone moves the blend into its cluster, and the 80% band
        spans both components rather than collapsing to their mean."""
        origin = datetime(2026, 8, 24)
        comps = [("early", "early", origin, np.full(4000, 100.0)),
                 ("late", "late", origin, np.full(4000, 900.0))]
        _, med_early, _ = _pc_rsi_blend(
            comps, {"early": 80, "late": 20}, origin, n=8000)
        lo, med_late, hi = _pc_rsi_blend(
            comps, {"early": 20, "late": 80}, origin, n=8000)
        assert (med_early - origin).days == 100
        assert (med_late - origin).days == 900
        # p10 in one component, p90 in the other — not an average of medians.
        assert (lo - origin).days == 100 and (hi - origin).days == 900

    def test_rsi_blend_normalises_and_survives_all_zero(self):
        origin = datetime(2026, 8, 24)
        comps = [("a", "a", origin, np.full(2000, 100.0)),
                 ("b", "b", origin, np.full(2000, 300.0))]
        scaled = _pc_rsi_blend(comps, {"a": 300, "b": 100}, origin, n=6000)
        unscaled = _pc_rsi_blend(comps, {"a": 3, "b": 1}, origin, n=6000)
        assert scaled == unscaled            # only the ratio matters
        # All-zero weights on unknown slugs give no blend rather than
        # dividing by zero; on the real slugs they fall back to the defaults.
        assert _pc_rsi_blend(comps, {"a": 0, "b": 0}, origin, n=100) is None
        real = [(s, s, origin, np.full(500, 100.0)) for s in m_pacing._PC_RSI_WEIGHTS]
        assert _pc_rsi_blend(real, {s: 0 for s in m_pacing._PC_RSI_WEIGHTS},
                                origin, n=500) is not None

    def test_condition_on_today_truncates_and_reweights(self):
        """The reality check: samples dating a milestone before today are
        rejected (not clamped), the survival fraction is reported so the
        blend can down-weight the component, and a milestone with no future
        mass drops out entirely."""
        today = datetime(2026, 8, 24)
        early = today - timedelta(days=100)
        comps = [("half", "half", early, np.arange(1.0, 201.0)),
                 ("future", "future", today, np.full(50, 30.0)),
                 ("crossed", "crossed", early, np.full(50, 10.0))]
        out, surv = m_pacing._pc_condition_on_today(comps, today)
        assert surv == {"half": 0.5, "future": 1.0, "crossed": 0.0}
        by = {c[0]: c[3] for c in out}
        assert set(by) == {"half", "future"}
        assert len(by["half"]) == 100 and (by["half"] > 100).all()
        assert len(by["future"]) == 50
        # Mixed with weight x survival — mixture-level rejection — the dead
        # component contributes nothing even at full prior weight.
        w = {"half": 50, "future": 25, "crossed": 100}
        days = m_pacing._pc_rsi_blend_samples(
            out, {s: w[s] * surv[s] for s in w}, today, n=4000)
        assert days.min() > 0

    def test_condition_ramp_discounts_the_near_future(self):
        """The soft near-term likelihood: past mass still dies, mass beyond
        the window is untouched, and mass t days out survives w.p. t/N."""
        today = datetime(2026, 8, 24)
        comps = [("past", "past", today, np.full(400, -5.0)),
                 ("mid", "mid", today, np.full(4000, 15.0)),
                 ("far", "far", today, np.full(400, 60.0))]
        out, surv = m_pacing._pc_condition_on_today(comps, today, ramp_days=30.0)
        assert surv["past"] == 0.0
        assert surv["far"] == 1.0
        assert 0.4 < surv["mid"] < 0.6
        assert {c[0] for c in out} == {"mid", "far"}

    def test_unseen_keeps_that_share_of_the_past(self):
        """The soft reality check: each pre-today draw is kept w.p. `unseen`
        at its own date, and the ramp climbs on from there with no step."""
        today = datetime(2026, 8, 24)
        days = np.r_[np.full(3000, -40.0), np.linspace(1, 400, 7000)]
        np.random.seed(0)
        out, surv = m_pacing._pc_condition_on_today([("m", "m", today, days)], today,
                                              ramp_days=90.0, unseen=0.2)
        kept = out[0][3]
        assert np.sum(kept <= 0) / 3000 == pytest.approx(0.2, abs=0.02)
        assert (kept[kept <= 0] == -40.0).all()   # kept at their own dates
        near = np.sum((kept > 0) & (kept <= 9)) / np.sum((days > 0) & (days <= 9))
        assert near == pytest.approx(0.2, rel=0.5)
        np.random.seed(0)
        hard, _ = m_pacing._pc_condition_on_today([("m", "m", today, days)], today,
                                            ramp_days=90.0, unseen=0.0)
        assert (hard[0][3] > 0).all()     # 0 is the hard cut
        _, none = m_pacing._pc_condition_on_today([("m", "m", today, days)], today,
                                            ramp_days=90.0, unseen=1.0)
        assert none == {"m": 1.0}         # 1 is no update

    def test_unseen_is_one_likelihood_for_every_milestone(self):
        """The same `unseen` for every milestone, so the blend's share at
        today is an output: a milestone moving its mass before today (as one
        does on passing) raises it rather than being traded off."""
        today = datetime(2026, 8, 24)
        fwd = np.linspace(1, 400, 10000)
        early = np.r_[np.full(8000, -40.0), np.linspace(1, 400, 2000)]

        def today_share(comps):
            np.random.seed(0)
            out, surv = m_pacing._pc_condition_on_today(comps, today, ramp_days=30.0,
                                                  unseen=0.2)
            blend = m_pacing._pc_rsi_blend_samples(
                out, {c[0]: surv[c[0]] for c in out}, today, n=40000)
            return np.mean(blend <= 0)
        before = today_share([("a", "a", today, early), ("b", "b", today, fwd)])
        passed = today_share([("a", "a", today, early),
                              ("b", "b", today, np.full(10000, -10.0))])
        assert passed > before + 0.2

    def test_condition_setting_reads_the_checkbox_and_share(self):
        assert m_pacing._pc_condition_setting(False, 5.0) is False
        assert m_pacing._pc_condition_setting(True, 5.0) == 0.05
        assert m_pacing._pc_condition_setting(True, 0.0) == 0.0

    def test_dist_fig_respects_the_horizon(self):
        """The CDF axis runs to the *Project through* year end when given
        one (98th-percentile cap otherwise), and a median past the horizon
        is not annotated — the curve ending below 50% already says so."""
        origin = datetime(2026, 8, 24)
        days = np.linspace(1, 2000, 4000)
        args = (days, origin, origin + timedelta(days=200),
                origin + timedelta(days=1000), origin + timedelta(days=1800))
        horizon = datetime(2027, 12, 31)
        def median_marked(fig):
            return any(str((t.text or [""])[0]).startswith("median")
                       for t in fig.data if t.mode == "markers+text")
        capped = t_pacing._pc_rsi_dist_fig(*args, horizon=horizon)
        assert max(capped.data[0].x) <= horizon
        assert not median_marked(capped)
        free = t_pacing._pc_rsi_dist_fig(*args)
        assert max(free.data[0].x) > horizon
        assert median_marked(free)

    def test_rsi_subjective_penalty_calibration_and_ordering(self):
        days = np.arange(1.0, 10001.0)
        assert m_pacing._pc_rsi_atc_samples(days, 0) is days
        adjusted = m_pacing._pc_rsi_atc_samples(days, 50)
        stronger = m_pacing._pc_rsi_atc_samples(days, 90)
        assert np.mean(adjusted <= 1000) == pytest.approx(0.05, abs=0.0001)
        assert np.mean(stronger <= 1000) == pytest.approx(0.01, abs=0.0001)
        assert np.all(stronger >= adjusted)
        assert np.all(adjusted >= days)
        assert adjusted.max() <= days.max()
        assert len(adjusted) == len(days)
        tied = np.full(100, 42.0)
        assert np.array_equal(m_pacing._pc_rsi_atc_samples(tied, 50), tied)
        assert m_rsi_evidence._RSI_DEFAULTS["rsi_atc_penalty"] == 0
        assert "rsi_atc_penalty" in m_rsi_evidence._RSI_RESET_KEYS

    def test_rsi_penalty_comparison_curve(self):
        origin = datetime(2026, 9, 6)
        days = np.arange(1.0, 1001.0)
        adjusted = m_pacing._pc_rsi_atc_samples(days, 50)
        dates = [origin + timedelta(days=float(x))
                 for x in np.percentile(adjusted, [10, 50, 90])]
        fig = t_pacing._pc_rsi_dist_fig(adjusted, origin, *dates, model_days=days)
        # The curves carry hover text; the median and today markers don't.
        fig.data = [t for t in fig.data if t.hovertext is not None]
        assert len(fig.data) == 2
        assert np.all(np.array(fig.data[0].y) >= np.array(fig.data[1].y))
        assert "before subjective penalty" in fig.data[0].hovertext[0]

    def test_dist_fig_ghost_shows_the_removed_mass(self):
        """With `raw_days` the unconditioned blend draws as a ghost trace
        behind the main curve, nonzero where the reality check cut mass."""
        origin = datetime(2026, 8, 24)
        cond = np.linspace(1, 400, 2000)
        raw = np.concatenate([np.full(500, -50.0), np.linspace(1, 400, 1500)])
        fig = t_pacing._pc_rsi_dist_fig(cond, origin, origin + timedelta(days=40),
                                  origin + timedelta(days=200),
                                  origin + timedelta(days=360), raw_days=raw)
        fig.data = [t for t in fig.data if t.hovertext is not None]
        assert len(fig.data) == 2
        assert fig.data[0].y[0] > 10          # ghost carries the past mass
        assert fig.data[1].y[0] < fig.data[0].y[0]
        solo = t_pacing._pc_rsi_dist_fig(cond, origin, origin + timedelta(days=40),
                                   origin + timedelta(days=200),
                                   origin + timedelta(days=360))
        assert len([t for t in solo.data if t.hovertext is not None]) == 1

    def test_ramp_window_extends_on_the_release_clock(self):
        """Release dates trail run-finished by a report lag, so an active
        discount window grows by the lag's lower bound; a window turned off
        stays off."""
        assert m_pacing._pc_ramp_for(m_pacing._PC_TIMING_RELEASE, 90.0) == \
            90.0 + m_pacing._pc_report_lag_days()[0]
        assert m_pacing._pc_ramp_for("Training run finished", 90.0) == 90.0
        assert m_pacing._pc_ramp_for(m_pacing._PC_TIMING_RELEASE, 0.0) == 0.0

    def test_clock_note_splits_by_milestone_not_by_paragraph(self):
        """Which clock a card is on is a per-card fact, so it rides that
        card's hover: release-dated cards say they were pulled back,
        internal ones say they were not, and on the release clock the
        distinction is moot for both."""
        rel_dated = m_pacing._pc_clock_note(True, "Training run finished")
        internal = m_pacing._pc_clock_note(False, "Training run finished")
        assert "pulled back" in rel_dated and "training run finished" in rel_dated
        assert "internal" in internal.lower() and "pulled back" not in internal
        on_release = {m_pacing._pc_clock_note(r, m_pacing._PC_TIMING_RELEASE)
                      for r in (True, False)}
        assert len(on_release) == 1 and "releases" in on_release.pop()

    def test_rsi_eta_reproduces_the_rsi_tab_defaults(self):
        """The CoBench 85% card is the RSI tab at its defaults: single OLS in
        logit space, odds-doubling time over that tab's widened rate CI."""
        fr = datasets.rsi_frontier_all()
        base, intercept, slope = m_rsi_evidence._rsi_fit(fr)
        fitted = intercept + slope * (fr[-1]['date'] - base).days
        dt_lo, dt_hi = m_rsi_evidence._rsi_dt_ci(fr, np.log(2) / slope)
        dt = np.sqrt(dt_lo * dt_hi)           # lognormal CI's central value
        prev = None
        for target in (70.0, 80.0, d_rsi._RSI_SUBSTITUTION_BAR):
            early, med, late = m_pacing._pc_rsi_eta(fr, target, n=20000)
            assert early < med < late
            want = fr[-1]['date'] + timedelta(
                days=(stats._logit(target / 100) - fitted) / (np.log(2) / dt))
            assert abs((med - want).days) < 45
            # A higher bar is never reached earlier.
            assert prev is None or med > prev
            prev = med

    def test_each_card_hover_names_the_clock_its_dates_are_on(self):
        """The release_dated flag each card is registered with decides whether
        `_pc_report_lag` pulls it back, and the card's hover ends with the
        matching `_pc_clock_note`: internal evaluations already sit on the
        run-finished clock, while cards dated off shipped models (revenue
        included, since ARR is earned by them) are pulled back onto it."""
        today = datetime.now().replace(hour=0, minute=0, second=0,
                                       microsecond=0)
        _cap, _surv, _raw, notes = m_pacing._pc_milestone_components(
            "Training run finished", today, False, 0.0, 200, "test")
        assert set(notes) == set(m_pacing._PC_RSI_WEIGHTS) | set(m_pacing._PC_RSI_CARD_ONLY)
        internal = ("cobench_", "rdauto_", "al5_", "staff_", "code_",
                    "experiments_", "oai_horizon_", "oai_code_")
        released = ("metr_", "rli_", "nextstep_", "tasteval_")
        for slug, note in notes.items():
            if slug.startswith(internal):
                assert "internal evaluation" in note, slug
                assert "pulled back" not in note, slug
            else:
                assert slug.startswith(released), slug
                assert "pulled back" in note, slug

    def test_cutoff_slider_labels_round_trip(self):
        """The advanced cut-off sliders are month labels (URL- and
        reset-safe): first option is the constant default, every other
        option parses back to a first-of-month at or after today, and the
        list stops at the horizon."""
        today = datetime(2026, 8, 24)
        opts = m_pacing._pc_when_options(today)
        assert opts[0] == m_pacing._PC_WHEN_NOW == m_pacing._PC_DEFAULTS["pc_dist_when"]
        assert opts[0] == m_pacing._PC_DEFAULTS["pc_remote_when"]
        assert opts[1] == "Sep 2026" and opts[-1] == "Dec 2031"
        assert len(set(opts)) == len(opts)
        dates = [m_pacing._pc_when_date(o, today) for o in opts]
        assert dates[0] == today
        assert dates == sorted(dates)
        assert all(d.day == 1 and d > today for d in dates[1:])
        assert dates[-1] <= m_datacenters._PC_HORIZON
        # A stale bookmarked label never parses into a date the sliders
        # can't show; unknown text falls back to today rather than raising.
        assert m_pacing._pc_when_date("nonsense", today) == today
        assert m_pacing._pc_when_date(None, today) == today

    def test_level_scatter_is_its_own_channel(self):
        """With level noise on, the offset is recorded as `level`, so the
        channels still sum to the path exactly."""
        kw = dict(a_partial=8.0, g_lo=0.15, g_hi=0.30, algo_lo=11.0,
                  algo_mid=12.0, algo_hi=13.0, pace_lo=0.8, pace_hi=1.1,
                  n=120, inno_lo=8.0, inno_hi=10.0, us_anchor=165.0,
                  us_rate=25.0, pure_lo=3.0, pure_hi=4.0, t_pause=0.5,
                  level_sd=2.0, level_ramp_yrs=0.2)
        chan = {}
        _, grid, traj = m_china._cc_cn_crossing_sim(150.0, 160.0, channels=chan, **kw)
        assert set(chan) == set(m_china._CC_CHANNELS) | {'level'}
        total = sum(chan[k] for k in chan)
        assert np.allclose(total, traj - 150.0)
        assert np.allclose(chan['level'][:, 0], 0.0)

    def test_channels_account_for_the_whole_climb(self):
        """The four channel cumulatives are an exact decomposition of the
        path — that identity is what makes the breakdown's shares real
        rather than a second, looser model."""
        kw = dict(a_partial=8.0, g_lo=0.15, g_hi=0.30, algo_lo=11.0,
                  algo_mid=12.0, algo_hi=13.0, pace_lo=0.8, pace_hi=1.1,
                  n=120, inno_lo=8.0, inno_hi=10.0, us_anchor=165.0,
                  us_rate=25.0, pure_lo=3.0, pure_hi=4.0, t_pause=0.5)
        chan = {}
        _, grid, traj = m_china._cc_cn_crossing_sim(
            150.0, 160.0, channels=chan, **kw)
        assert set(chan) == set(m_china._CC_CHANNELS)
        total = sum(chan[k] for k in m_china._CC_CHANNELS)
        assert np.allclose(total, traj - 150.0)
        assert all((np.diff(chan[k], axis=1) >= -1e-9).all()
                   for k in m_china._CC_CHANNELS)
        # Cutting a channel zeroes its column and nothing else's.
        chan2 = {}
        m_china._cc_cn_crossing_sim(150.0, 160.0, channels=chan2,
                               t_dist_stop=0.0, **kw)
        assert chan2['distillation'][:, -1].max() < 1e-9
        assert chan2['innovation'][:, -1].min() > 0
        # Omitting the dict costs nothing and changes no result.
        assert m_china._cc_cn_crossing_sim(150.0, 160.0, **kw)[2].shape == \
            traj.shape

    def test_comp_shadow_prices_access_to_compute_abroad(self):
        """comp_shadow adds a domestic-only compute column by capping each
        sample's own pace; the remainder is what access abroad bought. A cap
        above the band never binds, so the two coincide exactly and the row
        reads zero — which is what makes 'cut remote access' collapse it."""
        kw = dict(a_partial=8.0, g_lo=0.15, g_hi=0.30, algo_lo=11.0,
                  algo_mid=12.0, algo_hi=13.0, pace_lo=0.8, pace_hi=1.1,
                  n=120, inno_lo=8.0, inno_hi=10.0, us_anchor=165.0,
                  us_rate=25.0)
        loose, tight, setback = {}, {}, {}
        m_china._cc_cn_crossing_sim(150.0, 160.0, channels=loose,
                               comp_shadow=(8.0 * 0.40, None), **kw)
        _, _, traj = m_china._cc_cn_crossing_sim(
            150.0, 160.0, channels=tight,
            comp_shadow=(8.0 * 0.16, None), **kw)
        m_china._cc_cn_crossing_sim(150.0, 160.0, channels=setback,
                               comp_shadow=(8.0 * 0.40, (0.0, 1.0)), **kw)
        assert np.allclose(loose['compute_domestic'], loose['compute'])
        assert (tight['compute'][:, -1] - tight['compute_domestic'][:, -1]
                > 0).mean() > 0.9      # the band barely reaches this cap
        # A dead window on the shadow alone also prices the level setback.
        assert (setback['compute'][:, -1]
                > setback['compute_domestic'][:, -1]).all()
        # The shadow never exceeds the term it shadows, and never disturbs
        # the four-channel identity.
        for ch in (loose, tight, setback):
            assert (ch['compute_domestic'] <= ch['compute'] + 1e-9).all()
        assert np.allclose(sum(tight[k] for k in m_china._CC_CHANNELS),
                           traj - 150.0)

    def test_at_years_reads_a_cumulative_at_the_crossing(self):
        """_pc_at_years interpolates inside the step, like the crossing
        itself, and passes NaN through for samples that never cross."""
        grid = np.arange(5) * 0.25
        cum = np.array([[0.0, 1.0, 2.0, 3.0, 4.0],
                        [0.0, 2.0, 4.0, 6.0, 8.0]])
        got = m_pacing._pc_at_years(cum, grid, np.array([0.375, np.nan]))
        assert got[0] == pytest.approx(1.5)
        assert np.isnan(got[1])
        # Clamped at both ends rather than wrapping.
        edges = m_pacing._pc_at_years(cum, grid, np.array([0.0, 99.0]))
        assert edges[0] == pytest.approx(0.0)
        assert edges[1] == pytest.approx(8.0)   # sample 1's own last step

    def test_cross_years_reproduces_the_sims_own_crossings(self):
        """_pc_cross_years re-reads sampled paths against a second bar; on
        the bar the sim itself used it must return the sim's answer, else
        the run-length comparison isn't paired."""
        kw = dict(a_partial=8.0, g_lo=0.15, g_hi=0.30, algo_lo=11.0,
                  algo_mid=12.0, algo_hi=13.0, pace_lo=0.8, pace_hi=1.1,
                  n=200, inno_lo=8.0, inno_hi=10.0,
                  us_anchor=165.0, us_rate=25.0)
        years, grid, traj = m_china._cc_cn_crossing_sim(150.0, 160.0, **kw)
        again = m_pacing._pc_cross_years(traj, grid, 160.0)
        assert np.array_equal(np.isnan(years), np.isnan(again))
        assert np.allclose(years[~np.isnan(years)], again[~np.isnan(again)])
        # A lower bar is reached no later, per sample; a per-sample bar
        # works the same as the scalar it broadcasts from.
        lower = m_pacing._pc_cross_years(traj, grid, 155.0)
        assert np.all(lower[~np.isnan(lower)] <=
                      np.nan_to_num(again, nan=np.inf)[~np.isnan(lower)])
        vec = m_pacing._pc_cross_years(traj, grid, np.full(200, 160.0))
        assert np.allclose(np.nan_to_num(vec, nan=-1),
                           np.nan_to_num(again, nan=-1))
        # Never reached inside the grid → NaN, not a spurious crossing.
        assert np.isnan(m_pacing._pc_cross_years(traj, grid, 1e6)).all()

    def test_plan_crossing_is_first_step_at_or_above(self):
        steps = [(datetime(2025, 1, 1), 5e26, "Site A"),
                 (datetime(2026, 1, 1), 2e27, "Cluster B (2 sites)"),
                 (datetime(2027, 1, 1), 8e27, "Cluster B (3 sites)")]
        assert m_pacing._pc_plan_crossing(steps, 1e27) == \
            (datetime(2026, 1, 1), "Cluster B (2 sites)")
        assert m_pacing._pc_plan_crossing(steps, 2e27) == \
            (datetime(2026, 1, 1), "Cluster B (2 sites)")
        assert m_pacing._pc_plan_crossing(steps, 1e29) == (None, None)
        # Bare (date, value) steps still work, with no facility.
        assert m_pacing._pc_plan_crossing([(datetime(2025, 1, 1), 5e26)], 1e26) == \
            (datetime(2025, 1, 1), None)

    def test_entity_steps_carry_the_facility(self):
        by = {l: s for l, _, s, _ in self._rows()}
        d, via = m_pacing._pc_plan_crossing(by['Anthropic'], 1e27)
        assert d is not None and via
        by = {l: s for l, _, s, _ in self._rows(party='country')}
        d, via = m_pacing._pc_plan_crossing(by[m_datacenters._DC_CTY_US], 1e27)
        assert d is not None and via

    def test_company_projection_borrows_the_us_reference_pace(self):
        """Company rosters have no US row, so the borrowed pace comes from
        ref_steps; without it a short-history company has no fit and its
        paths end in NaN, with it they extrapolate past its last step."""
        rows = self._rows()
        today = datetime(2026, 8, 1)
        plan_end = today + timedelta(days=m_datacenters._DC_CTY_PLAN_HORIZON_DAYS)
        short = [l for l, _, s, _ in rows
                 if s and m_datacenters._dc_cty_fit(s, since=2024, t_end=plan_end) is None]
        assert short
        grid, traj = m_datacenters._pc_projection(rows, datasets.dc_all(), today, since=2024,
                                       ref_steps=self._us_ref_steps())
        _, bare = m_datacenters._pc_projection(rows, datasets.dc_all(), today, since=2024)
        steps = {l: s for l, _, s, _ in rows}
        for label in short:
            assert traj[label].shape == (config.N_SAMPLES, len(grid))
            assert np.isnan(bare[label][:, -1]).all(), label
            end = traj[label][:, -1]
            assert not np.isnan(end).any(), label
            assert np.median(end) > steps[label][-1][1], label

    def test_crossing_idx_sentinel_and_nan(self):
        traj = np.array([[np.nan, 1.0, 5.0, 5.0],     # crosses at 2
                         [1.0, 1.0, 1.0, 1.0],        # never → sentinel 4
                         [6.0, 6.0, 6.0, 6.0]])       # crosses at 0
        assert list(m_pacing._pc_crossing_idx(traj, 5.0)) == [2.0, 4.0, 0.0]

    def test_crossing_idx_monotone_in_threshold(self):
        """Per sample the crossing index never moves earlier as the bar
        rises — which is what makes every percentile of it monotone too."""
        rng = np.random.default_rng(0)
        traj = np.fmax.accumulate(rng.random((200, 30)), axis=1)
        prev = np.zeros(200)
        for t in (0.2, 0.5, 0.8, 1.1):
            idx = m_pacing._pc_crossing_idx(traj, t)
            assert (idx >= prev).all()
            prev = idx

    def test_idx_date_maps_percentiles_and_nones_past_grid(self):
        grid = [datetime(2026, m, 1) for m in range(1, 5)]
        idx = np.array([0.0, 1.0, 4.0, 4.0])
        assert m_pacing._pc_idx_date(idx, grid, 25) == datetime(2026, 2, 1)
        assert m_pacing._pc_idx_date(idx, grid, 90) is None

    # ── Live-data roster and projection ──

    def _rows(self, today=datetime(2026, 8, 1), party='tenant'):
        series_all = m_datacenters._dc_series_for_metric(datasets.dc_all(), 'train_flop_6mo',
                                              cap_date=None)
        hidden = m_datacenters._dc_hidden_companies(datasets.dc_all(), now=today)
        shown = {n: s for n, s in series_all.items()
                 if s['company'] not in hidden}
        cluster_of = m_datacenters._dc_network_site_clusters('fabric')
        country_of = {dc['name']: m_datacenters._dc_site_country(dc) for dc in datasets.dc_all()}
        return m_pacing._pc_entity_rows(
            shown, series_all, country_of, cluster_of,
            unattributed=m_datacenters._dc_unattributed_companies(datasets.dc_all()),
            party=party)

    def _us_ref_steps(self):
        series_all = m_datacenters._dc_series_for_metric(datasets.dc_all(), 'train_flop_6mo',
                                              cap_date=None)
        country_of = {dc['name']: m_datacenters._dc_site_country(dc) for dc in datasets.dc_all()}
        cluster_of = m_datacenters._dc_network_site_clusters('fabric')
        names = m_datacenters._dc_country_groups(series_all, country_of,
                                      'abroad').get(m_datacenters._DC_CTY_US, [])
        return m_datacenters._dc_country_steps(series_all, names, 'company', cluster_of)

    def test_rosters_are_one_kind_per_party(self):
        """Tenant/operator rosters are companies only; the 'country' party
        races countries instead, with China differentiated into accessible
        and domestic-only."""
        company_rows = self._rows()
        assert all(k == 'company' for _, k, _, _ in company_rows)
        labels = [l for l, *_ in company_rows]
        for country in (m_datacenters._DC_CTY_US, m_datacenters._DC_CTY_CN_ACCESS,
                        m_datacenters._DC_CTY_CN_DOMESTIC):
            assert country not in labels
        unattr = m_datacenters._dc_unattributed_companies(datasets.dc_all())
        for l, k, _, _ in company_rows:
            if l.endswith('†'):
                assert l[:-2].rstrip() in unattr, l
        country_rows = self._rows(party='country')
        assert all(k == 'country' for _, k, _, _ in country_rows)
        clabels = [l for l, *_ in country_rows]
        for want in (m_datacenters._DC_CTY_US, m_datacenters._DC_CTY_CN_ACCESS,
                     m_datacenters._DC_CTY_CN_DOMESTIC):
            assert want in clabels, want
        assert m_datacenters._DC_CTY_CN not in clabels, \
            "the plain-China group must be split into accessible/domestic"

    def test_projection_grid_runs_to_the_horizon(self):
        rows = self._rows(party='country')
        today = datetime(2026, 8, 1)
        grid, traj = m_datacenters._pc_projection(rows, datasets.dc_all(), today, since=2024)
        assert grid[0] == datetime(2026, 8, 1)
        assert grid[-1] == m_datacenters._PC_HORIZON
        us = traj[m_datacenters._DC_CTY_US]
        assert us.shape == (config.N_SAMPLES, len(grid))
        # The US has recorded capacity today, so no sample starts NaN, and
        # a bar below today's capacity is crossed immediately in every sample.
        assert not np.isnan(us[:, 0]).any()
        idx = m_pacing._pc_crossing_idx(us, 1e27)
        assert (idx == 0).all()

    @staticmethod
    def _shared_site(users=('Synthetic A', 'Synthetic B'), owner='Synthetic Owner'):
        """The biggest live site, ten times over, listed under several users
        and owned by someone else, so the shared-tenancy checks never depend on
        which sites Epoch happens to list as shared."""
        big = max(datasets.dc_all(), key=lambda dc: max(
            (p.get('train_flop_6mo') or 0) for p in dc['points']))
        return dict(big, name='Synthetic shared site', company=users[0],
                    tenant=users[0], operator=owner, users=list(users),
                    attributed=True,
                    points=[{k: (v * 10 if isinstance(v, float) else v)
                             for k, v in p.items()} for p in big['points']])

    def test_party_attribution_carried_by_loader(self):
        """Every site carries both attributions; 'tenant' is exactly the
        loader's company label (first-listed user, else the operator), and
        'operator' is the building's recorded owner."""
        by = {dc['name']: dc for dc in datasets.dc_all()}
        assert all(dc['tenant'] == dc['company'] for dc in datasets.dc_all())
        for dc in datasets.dc_all():
            want = dc['users'][0] if dc['users'] else dc['operator']
            assert dc['tenant'] == want, dc['name']
        owned = 0
        for r in csv.DictReader(open(os.path.join(
                _APP_DIR, "data_centers.csv"))):
            name = (r.get('Name') or '').strip()
            owner = d_datacenters._dc_clean_owner(r.get('Owner', ''))
            if name in by and owner:
                assert by[name]['operator'] == \
                    d_datacenters._DC_COMPANY_ALIASES.get(owner, owner), name
                owned += 1
        assert owned
        assert set(m_datacenters._DC_PARTY_OPTIONS.values()) == {'tenant', 'operator'}
        assert set(m_pacing._PC_PARTY_OPTIONS.values()) == \
            {'tenant', 'operator', 'country'}

    def test_with_party_sets_the_membership_list(self):
        """Tenant view: `company` stays the primary label but `companies` is
        every listed user, so a shared site counts under each tenant.
        Operator view: both collapse to the owner."""
        dcs = datasets.dc_all() + [self._shared_site()]
        tview = {v['name']: v for v in m_datacenters._dc_with_party(dcs, 'tenant')}
        for dc in dcs:
            v = tview[dc['name']]
            assert v['company'] == dc['company']
            assert v['companies'] == (dc['users'] or [dc['tenant']])
            assert v['points'] is dc['points']
        assert tview['Synthetic shared site']['companies'] == \
            ['Synthetic A', 'Synthetic B']
        oview = {v['name']: v for v in m_datacenters._dc_with_party(dcs, 'operator')}
        for dc in dcs:
            v = oview[dc['name']]
            assert v['company'] == dc['operator']
            assert v['companies'] == [dc['operator']]
        assert oview['Synthetic shared site']['companies'] == ['Synthetic Owner']

    def test_shared_site_counts_under_every_tenant(self):
        """The point of the membership list: every listed user of a shared
        site carries it in its per-company series — while the raw (viewless)
        site list keeps single membership for the CC tab."""
        dcs = datasets.dc_all() + [self._shared_site()]
        view = m_datacenters._dc_with_party(dcs, 'tenant')
        series = m_datacenters._dc_series_for_metric(view, 'train_flop_6mo',
                                          cap_date=None)
        per_co = m_datacenters._dc_company_networked_series(
            series, m_datacenters._dc_network_site_clusters('fabric'))
        shared = [dc for dc in dcs if len(dc['users']) > 1]
        assert any(dc['name'] == 'Synthetic shared site' for dc in shared)
        for dc in shared:
            peak = max(x for _, x in series[dc['name']]['pts'])
            for co in dc['users']:
                assert co in per_co, (dc['name'], co)
                assert max(t[1] for t in per_co[co]) >= peak * (1 - 1e-9), \
                    (dc['name'], co)
        raw = m_datacenters._dc_series_for_metric(dcs, 'train_flop_6mo', cap_date=None)
        for dc in shared:
            assert raw[dc['name']]['companies'] == [dc['company']], dc['name']

    def test_pool_menu_is_the_dc_tabs_and_nests(self):
        """The Pacing tab's pooling selector reuses _DC_NETWORK_OPTIONS, and a wider
        basis never shrinks an entity's final capacity."""
        assert m_pacing._PC_DEFAULTS["pc_pool"] in m_datacenters._DC_NETWORK_OPTIONS
        assert m_datacenters._DC_NETWORK_OPTIONS[m_pacing._PC_DEFAULTS["pc_pool"]] == 'fabric'
        series_all = m_datacenters._dc_series_for_metric(datasets.dc_all(), 'train_flop_6mo',
                                              cap_date=None)
        country_of = {dc['name']: m_datacenters._dc_site_country(dc) for dc in datasets.dc_all()}
        prev = {}
        for basis in ('none', 'proximity', 'fabric', 'plausible', 'all'):
            cluster_of = ({} if basis == 'none' else None if basis == 'all'
                          else m_datacenters._dc_network_site_clusters(basis))
            rows = m_pacing._pc_entity_rows(series_all, series_all, country_of,
                                      cluster_of)
            finals = {l: s[-1][1] for l, _, s, _ in rows}
            for l, v in prev.items():
                assert finals.get(l, 0) >= v * (1 - 1e-9), (basis, l)
            prev = finals



class TestAnchorSlug:
    """`?to=` is the app's section deep link; the slug is inlined into an
    injected script, so its shape is whitelisted rather than escaped."""

    def test_accepts_a_streamlit_heading_anchor(self):
        assert (url_state._anchor_slug("per-company-does-the-buildout-predict-release-timing")
                == "per-company-does-the-buildout-predict-release-timing")

    def test_normalizes_a_pasted_fragment(self):
        assert url_state._anchor_slug(" #Buildout-By-Country-US-vs-China ") == \
            "buildout-by-country-us-vs-china"

    def test_rejects_anything_that_could_close_the_script_tag(self):
        for raw in ("</script><img src=x onerror=alert(1)>", 'a"b', "a b",
                    "a<b", "a/b", "-lead", "", "x" * 200):
            assert url_state._anchor_slug(raw) == "", raw


class TestRevenueGrowthSlows:
    """`_rev_fit_and_project(half_life=...)`: the fan starts at the last
    report and its growth halves every sampled half-life."""

    _DATES = [datetime(2025, 1, 1) + timedelta(days=91 * i) for i in range(6)]
    _VALS = [2.0 ** i for i in range(6)]          # one doubling a quarter

    def _median_at(self, half_life, years):
        np.random.seed(0)
        end = self._DATES[-1] + timedelta(days=round(365.25 * years))
        out = t_revenue._rev_fit_and_project(self._DATES, self._VALS, 6, end, n_samples=4000,
                                      dt_lo_override=91, dt_hi_override=91.0001,
                                      half_life=half_life)
        return out, np.median(np.log2(out[7][:, -1]))

    def test_constant_half_life_levels_off_at_rate_times_tau(self):
        """Doublings a year D = 365.25 / 91; with a fixed one-year half-life
        the median gains D * tau * (1 - exp(-t / tau)) doublings."""
        d, tau = 365.25 / 91, 1 / np.log(2)
        for years in (1, 3, 10):
            _, med = self._median_at((1.0, 1.0001), years)
            expect = 5 + d * tau * -np.expm1(-years / tau)
            assert med == pytest.approx(expect, abs=0.05)

    def test_starts_at_the_last_report_and_no_half_life_is_constant(self):
        out, med = self._median_at(None, 1)
        assert np.median(out[7][:, 0]) == pytest.approx(self._VALS[-1], rel=0.05)
        assert med == pytest.approx(5 + 365.25 / 91, abs=0.05)

    def test_the_fan_starts_tight_and_widens(self):
        """The start stays near the last report; the default doubling-time
        range is `_REV_DT_SPREAD` times the fitted one."""
        np.random.seed(0)
        end = self._DATES[-1] + timedelta(days=365)
        _, pcts, dt, lo, hi, *_ = t_revenue._rev_fit_and_project(
            self._DATES, self._VALS, 6, end, n_samples=4000, half_life=t_revenue._REV_HALF_LIFE)
        assert (lo / dt, hi / dt) == pytest.approx(t_revenue._REV_DT_SPREAD)
        width = np.log2(pcts[90] / pcts[10])
        assert width[0] == pytest.approx(2 * 1.2816 * t_revenue._REV_START_SD, rel=0.1)
        assert width[-1] > 4 * width[0]

    def test_default_window_spans_the_last_year(self):
        dates = [datetime(2026, 1, 1) + timedelta(days=30 * i) for i in range(20)]
        n = t_revenue._rev_year_n(dates)
        assert dates[-1] - dates[-n] > timedelta(days=365)
        assert dates[-1] - dates[-n + 1] <= timedelta(days=365)
        assert t_revenue._rev_year_n(dates[:4]) == 4      # a short series fits all it has
        assert t_revenue._rev_year_n(dates, dates[-5]) == 5

    def test_anthropic_fits_from_after_it_passed_openai(self):
        """Its catch-up growth (12x a year over the last year) is left out:
        from the report after it passed OpenAI it fits near OpenAI's pace."""
        oai = d_revenue._parse_revenue(d_revenue._OPENAI_REVENUE)
        ant = d_revenue._parse_revenue(d_revenue._ANTHROPIC_REVENUE)
        since = t_revenue._rev_caught_up(*oai, *ant)
        first = next(d for d, v in zip(*ant) if v > t_revenue._rev_value_at(*oai, d))
        assert since == min(d for d in ant[0] if d > first)
        rates = {}
        for name, (d, v), s in (("oai", oai, None), ("ant", ant, since)):
            n = t_revenue._rev_year_n(d, s)
            days = np.array([(x - d[0]).days for x in d[-n:]], dtype=float)
            rates[name] = np.exp(stats.fit_line(days, np.log(v[-n:]))[1] * 365.25)
        assert abs(np.log(rates["ant"] / rates["oai"])) < np.log(1.5)


class TestRevenueCombined:
    """The optional OpenAI + Anthropic sum line."""

    def _series(self):
        od, ov = d_revenue._parse_revenue(d_revenue._OPENAI_REVENUE)
        ad, av = d_revenue._parse_revenue(d_revenue._ANTHROPIC_REVENUE)
        return od, ov, ad, av

    def test_shared_dates_are_the_plain_sum(self):
        od, ov, ad, av = self._series()
        cd, cv = t_revenue._rev_combined_series(od, ov, ad, av)
        shared = set(od) & set(ad)
        assert shared
        for d, v in zip(cd, cv):
            if d in shared:
                assert v == pytest.approx(ov[od.index(d)] + av[ad.index(d)])

    def test_dates_are_the_union_from_the_later_start(self):
        od, ov, ad, av = self._series()
        cd, _ = t_revenue._rev_combined_series(od, ov, ad, av)
        assert cd == sorted(d for d in set(od) | set(ad) if d >= max(od[0], ad[0]))

    def test_a_one_sided_date_still_carries_the_other_side(self):
        od, ov, ad, av = self._series()
        cd, cv = t_revenue._rev_combined_series(od, ov, ad, av)
        for d, v in zip(cd, cv):
            assert v >= max(t_revenue._rev_value_at(od, ov, d), t_revenue._rev_value_at(ad, av, d))

    def test_past_a_series_last_report_it_is_held_flat(self):
        """Without `rates`: past one side's last report the sum moves only
        with the side still reporting."""
        a_d = [datetime(2025, 1, 1), datetime(2025, 2, 1)]
        b_d = [datetime(2025, 1, 1), datetime(2025, 3, 1)]
        cd, cv = t_revenue._rev_combined_series(a_d, [1.0, 2.0], b_d, [1.0, 4.0])
        assert cd == [datetime(2025, 1, 1), datetime(2025, 2, 1), datetime(2025, 3, 1)]
        assert cv[-1] == pytest.approx(2.0 + 4.0)

    def test_the_combined_line_carries_the_earlier_reporter_forward(self):
        """Past its last report a lab grows at its fitted pace in the fitted
        sum; every date both labs cover is unchanged."""
        month = [datetime(2025, 1, 1) + timedelta(days=30 * i) for i in range(6)]
        a = (month[:5], [2.0 ** i for i in range(5)])     # doubles every 30 days
        b = (month, [10.0] * 6)
        flat = t_revenue._rev_combined_series(*a, *b)[1]
        dates, vals = t_revenue._rev_combined_carried(a, b)
        assert dates == month and vals[:5] == pytest.approx(flat[:5])
        assert flat[-1] == pytest.approx(26.0) and vals[-1] == pytest.approx(42.0)

    def test_interpolation_is_log_linear(self):
        dates = [datetime(2025, 1, 1), datetime(2025, 1, 3)]
        assert t_revenue._rev_value_at(dates, [1.0, 4.0], datetime(2025, 1, 2)) == \
            pytest.approx(2.0)



class TestRevenueChina:
    """The Chinese-lab ARR series: one unit, sourced, in date order."""

    def test_every_point_is_dated_sourced_and_classed(self):
        for lab, spec in d_revenue._CN_REVENUE.items():
            dates, vals = d_revenue._parse_revenue([(d, v) for d, v, _, _ in spec["points"]])
            assert dates == sorted(dates), lab
            assert all(v > 0 for v in vals), lab
            for _, _, basis, note in spec["points"]:
                assert basis in t_revenue._CN_REV_BASIS_LABEL, lab
                assert note, lab
            assert spec["scope"] and spec["comparable"], lab

    def test_series_sit_below_both_us_labs(self):
        """A value in RMB or millions rather than US$ billions would sit
        orders of magnitude off; every Chinese point is under OpenAI and
        Anthropic on its date."""
        for spec in d_revenue._CN_REVENUE.values():
            for d, v, _, _ in spec["points"]:
                dt = datetime.strptime(d, "%Y-%m-%d")
                for ref in (d_revenue._OPENAI_REVENUE, d_revenue._ANTHROPIC_REVENUE):
                    assert v < t_revenue._rev_value_at(*d_revenue._parse_revenue(ref), dt)

    def test_private_labs_are_press_only(self):
        """Moonshot and DeepSeek have disclosed nothing; a point marked
        company-stated for either needs a source that says so."""
        for lab in ("Moonshot (Kimi)", "DeepSeek"):
            assert {b for _, _, b, _ in d_revenue._CN_REVENUE[lab]["points"]} == {"press"}

    def test_summary_row_per_lab(self, monkeypatch):
        """One row per lab: its latest point, and the doubling time between
        its first and latest point (a dash when it did not grow)."""
        _patch_everywhere(monkeypatch, "_CN_REVENUE", {
            "Grower": {"scope": "API", "comparable": "No", "points": [
                ("2026-01-01", 1.0, "press", "a"),
                ("2026-04-11", 4.0, "company", "b")]},
            "Flat": {"scope": "MaaS", "comparable": "No", "points": [
                ("2026-01-01", 2.0, "press", "c"),
                ("2026-03-01", 2.0, "press", "d")]}})
        grower, flat = t_revenue._cn_rev_rows()
        assert grower["Lab"] == "Grower" and flat["Lab"] == "Flat"
        assert grower["Doubling time"] == "50 days"     # 100 days, two doublings
        assert grower["Latest ARR"] == t_revenue._fmt_revenue(4.0)
        assert grower["As of"] == "Apr 2026"
        assert grower["Basis"] == t_revenue._CN_REV_BASIS_LABEL["company"]
        assert flat["Doubling time"] == "\u2014"


class TestRevenueUsChina:
    """US labs' summed ARR against the Chinese labs' sum."""

    def _cmp(self):
        us = [("OpenAI", *d_revenue._parse_revenue(d_revenue._OPENAI_REVENUE)),
              ("Anthropic", *d_revenue._parse_revenue(d_revenue._ANTHROPIC_REVENUE))]
        return us, t_revenue._rev_us_china(us, t_revenue._cn_rev_series())

    def test_two_series_sum_matches_the_combined_line(self):
        us, cmp = self._cmp()
        assert cmp["us"] == t_revenue._rev_combined_series(us[0][1], us[0][2],
                                                    us[1][1], us[1][2])

    def test_china_total_starts_when_every_lab_reports(self):
        _, cmp = self._cmp()
        firsts = [d[0] for _, d, _ in t_revenue._cn_rev_series()]
        assert cmp["start"] == max(firsts)
        assert cmp["cn_now"] == pytest.approx(sum(
            t_revenue._rev_value_at(d, v, cmp["as_of"]) for _, d, v in t_revenue._cn_rev_series()))

    def test_the_us_stood_at_chinas_total_on_the_lag_date(self):
        _, cmp = self._cmp()
        us_d, us_v = cmp["us"]
        assert cmp["us_reached"] < cmp["start"]
        assert t_revenue._rev_value_at(us_d, us_v, cmp["us_reached"]) == \
            pytest.approx(cmp["cn_now"], rel=0.01)     # dates read to the day

    def test_nowcast_continues_the_last_interval_and_matches_inside(self):
        d = [datetime(2025, 1, 1), datetime(2025, 1, 11)]
        assert t_revenue._rev_value_nowcast(d, [1.0, 2.0], datetime(2025, 1, 21)) == \
            pytest.approx(4.0)
        assert t_revenue._rev_value_nowcast(d, [1.0, 2.0], datetime(2025, 1, 6)) == \
            t_revenue._rev_value_at(d, [1.0, 2.0], datetime(2025, 1, 6))

    def test_ratio_path_matches_the_cards_and_top_n_drops_the_tail(self):
        us, cmp = self._cmp()
        cn = t_revenue._cn_rev_series()
        grid, ratio = t_revenue._rev_ratio_path(us, cn, cmp["start"], cmp["as_of"])
        assert grid[0] == cmp["start"] and grid[-1] == cmp["as_of"]
        assert ratio[0] == pytest.approx(cmp["ratio_start"])
        assert ratio[-1] == pytest.approx(cmp["ratio_now"])
        _, top = t_revenue._rev_ratio_path(us, cn, cmp["start"], cmp["as_of"], top_n=2)
        assert all(t > r for t, r in zip(top, ratio))

    def test_first_reach_edges(self):
        d = [datetime(2025, 1, 1), datetime(2025, 1, 3)]
        assert t_revenue._rev_first_reach(d, [1.0, 4.0], 2.0) == datetime(2025, 1, 2)
        assert t_revenue._rev_first_reach(d, [1.0, 4.0], 0.5) == d[0]
        assert t_revenue._rev_first_reach(d, [1.0, 4.0], 8.0) is None


class TestMilestoneCardLayout:
    """Eleven cards have to stay legible: at most four per row, and the
    rows balanced rather than filled greedily."""

    def test_no_row_is_wider_than_the_cap(self):
        for n in range(1, 25):
            assert max(m_pacing._pc_card_rows(n)) <= m_pacing._PC_CARDS_PER_ROW, n

    def test_rows_are_balanced_and_account_for_every_card(self):
        for n in range(1, 25):
            sizes = m_pacing._pc_card_rows(n)
            assert sum(sizes) == n, n
            # Balanced: no row carries two more cards than another.
            assert max(sizes) - min(sizes) <= 1, (n, sizes)

    def test_the_live_card_count_lays_out_four_three_three_three(self):
        """The shape the RSI tab actually renders today. If a milestone is
        added or dropped, retarget this deliberately."""
        assert len(m_pacing._PC_RSI_WEIGHTS) + len(m_pacing._PC_RSI_CARD_ONLY) == 13
        assert m_pacing._pc_card_rows(13) == [4, 3, 3, 3]


class TestTakeoffUltraThreshold:
    """`_tk_ultra_eci` reads `tk_ultra_eci`, falling back to 250 when it is
    unset, malformed or outside the input's range (a stale URL on Pacing,
    where the Takeoff widget never clamps it)."""

    def test_reads_the_setting_and_falls_back_to_the_default(self):
        state = _fake_st.session_state
        try:
            state.pop("tk_ultra_eci", None)
            assert m_takeoff._tk_ultra_eci() == 250.0
            state["tk_ultra_eci"] = 340
            assert m_takeoff._tk_ultra_eci() == 340.0
            for bad in (90.0, 10_000.0, float("nan"), "abc"):
                state["tk_ultra_eci"] = bad
                assert m_takeoff._tk_ultra_eci() == 250.0, bad
        finally:
            state.pop("tk_ultra_eci", None)

    def test_explainer_counts_jumps_and_names_a_non_default_setting(self):
        text = m_takeoff._tk_ultra_explainer(250.0)
        assert "about 255" in text and "This view uses" not in text
        assert "This view uses ECI 341, about 4.0 such jumps" in m_takeoff._tk_ultra_explainer(341.0)


class TestTakeoffComputeSplit:
    """`_tk_compute_split_fig` stacks the median budget times the median split:
    today's split at the start, the top edge the median budget."""

    def test_parts_start_at_todays_split_and_stack_to_the_median_total(self):
        years = np.linspace(0, 2, 5)
        compute_log = np.outer([0.5, 1.0, 1.5], years)
        agent = np.full((3, 5), 0.2)
        agent[:, -1] = 0.1
        result = {"params": {"training_share": 40},
                  "workflow_progress": {"years": years, "compute_log": compute_log,
                                        "agent_share": agent}}
        fig = t_takeoff._tk_compute_split_fig(result, datetime(2026, 11, 2))
        y = {t.name: np.asarray(t.y) for t in fig.data}
        np.testing.assert_allclose([y["Training"][0], y["Experiments"][0],
                                    y["Running AI researchers"][0]], [0.4, 0.4, 0.2])
        total = np.exp(np.median(compute_log, axis=0))
        np.testing.assert_allclose(
            y["Training"] + y["Experiments"] + y["Running AI researchers"], total)
        assert y["Experiments"][-1] / total[-1] == pytest.approx(0.5)
        assert {t.stackgroup for t in fig.data} == {"parts"}


class TestTakeoffWorkforce:
    def test_workforce_worth_follows_the_models_own_slope(self):
        """A copy's worth grows as effective training compute to the draw's own
        `speed_slope`; algorithms add copies only through `ai_copies`."""
        zero, cap = np.zeros((2, 2)), np.log([[1.0, 100.0], [1.0, 100.0]])
        result = {"params": {"ai_copies": 0.0}, "draws": {"speed_slope": np.array([0.5, 1.0])},
                  "events": {"RSI": np.array([np.inf, np.inf])},
                  "outcomes": {"Today": {"human_mean": np.array([0.5, 0.5])}},
                  "workflow_progress": {"years": np.array([0.0, 1.0]), "compute_log": zero,
                                        "capability_log": cap, "software_realized_log": cap}}
        people, ais, fte = m_takeoff._tk_workforce(result, humans=1000, copies0=1000)
        np.testing.assert_allclose(ais, 1000)
        np.testing.assert_allclose(fte - people, [[1000, 10_000], [1000, 100_000]])
        result["params"]["ai_copies"] = 1.0
        np.testing.assert_allclose(m_takeoff._tk_workforce(result, copies0=1000)[1][:, 1], 100_000)


class TestTakeoffYearlyProgress:
    """Years of 2025-level ECI progress per calendar year: ECI gained over the
    points the frontier gained in 2025, +inf once a draw has run away; last
    year measured, this year measured to today then projected."""

    def test_measured_partly_measured_and_projected_years(self):
        today = datetime(2026, 10, 13)
        years = np.arange(0, 6, 1 / 12)
        ppy = 15.0
        frontier = [{"date": datetime(2024, 12, 1), "eci_score": 140.0},
                    {"date": datetime(2025, 12, 1), "eci_score": 152.0},
                    {"date": datetime(2026, 9, 1), "eci_score": 165.0}]
        paths = np.vstack([165 + ppy * years, 165 + 2 * ppy * years, 165 + ppy * years])
        result = {"workflow_progress": {"years": years},
                  "stopped_at": np.array([np.inf, np.inf, 2.5])}
        eci = {"paths": paths, "ppy": ppy, "frontier": frontier, "now": 165.0}
        rows = m_takeoff._tk_yearly_progress(result, eci, today, 2035)
        assert [(y, k) for y, _, k in rows][:3] == [
            (2025, "measured"), (2026, "partly"), (2027, "projected")]
        assert rows[-1][0] == 2031                       # the grid ends Sep 2032
        unit = 12.0                                      # 140 -> 152 over 2025
        np.testing.assert_allclose(rows[0][1], 1.0)      # 2025 is the unit
        # 2026: 152 -> 165 measured, then the rest of the year projected.
        rest = (datetime(2027, 1, 1) - today).days / 365.25
        assert rows[1][1][0] == pytest.approx((13 + ppy * rest) / unit, rel=1e-3)
        for year, made, kind in rows[2:]:
            # A calendar year is 365 or 366 days.
            assert made[0] == pytest.approx(ppy / unit, rel=0.003)
            assert made[1] == pytest.approx(2 * ppy / unit, rel=0.003)
        stopped = {y: v[2] for y, v, _ in rows}
        assert np.isfinite(stopped[2028]) and np.isinf(stopped[2029])

    def test_a_grid_ending_on_dec_31_keeps_that_year(self):
        """Clipped at Dec 31 2030 from Nov 1, the grid ends a day before Jan 1
        2031; the 2030 bar stays."""
        today = datetime(2026, 11, 1)
        end = (datetime(2030, 12, 31) - today).total_seconds() / (365.25 * 86400)
        years = np.r_[np.arange(0, end, 1 / 12), end]
        frontier = [{"date": datetime(2024, 12, 1), "eci_score": 140.0},
                    {"date": datetime(2025, 12, 1), "eci_score": 152.0}]
        eci = {"paths": np.vstack([152 + 15 * years]), "ppy": 15.0,
               "frontier": frontier, "now": 152.0}
        result = {"workflow_progress": {"years": years}, "stopped_at": np.array([np.inf])}
        rows = m_takeoff._tk_yearly_progress(result, eci, today, 2030)
        assert rows[-1][0] == 2030


class TestTakeoffFirstBurst:
    """The first 12 months gaining at least a multiple of 2025's ECI gain:
    where they begin, per draw, and a runaway counting from its stop."""

    def test_the_first_stretch_reaching_each_multiple(self):
        years = np.arange(0, 6, 1 / 12)
        frontier = [{"date": datetime(2024, 12, 1), "eci_score": 140.0},
                    {"date": datetime(2025, 12, 1), "eci_score": 152.0}]
        # 12 points a year (1x) until year 2, then 30 a year (2.5x).
        speedup = 152 + 12 * years + 18 * np.maximum(years - 2, 0)
        paths = np.vstack([152 + 12 * years, speedup, 152 + 12 * years])
        result = {"workflow_progress": {"years": years},
                  "stopped_at": np.array([np.inf, np.inf, 3.0])}
        eci = {"paths": paths, "ppy": 15.0, "frontier": frontier, "now": 152.0}
        starts, last = m_takeoff._tk_first_burst(result, eci, (2, 3))
        assert last == pytest.approx(5 - 1 / 12)
        assert np.isinf(starts[2][0]) and np.isinf(starts[3][0])
        # 2x once 12 + 18 * (t + 1 - 2) >= 24, so t >= 5/3; 3x never.
        assert starts[2][1] == pytest.approx(5 / 3)
        assert np.isinf(starts[3][1])
        # The runaway's stretch ending at its stop is the first to reach any multiple.
        assert starts[2][2] == pytest.approx(2.0) and starts[3][2] == pytest.approx(2.0)


class TestTakeoffEciRates:
    """ECI reading: compute at the Compute/capabilities tab's frontier-grade
    exchange rate, algorithms at whatever fits the frontier's climb."""

    def test_the_reading_reproduces_the_frontiers_climb(self):
        import takeoff_model as tk
        hist = m_takeoff._tk_hist_compute_rate()
        _, _, ppy, _ = m_takeoff._tk_eci_scale(tk.DEFAULTS, hist)
        software = np.log(2) * 12 / tk.DEFAULTS["software_months"]
        r = m_takeoff._tk_eci_rates(tk.DEFAULTS, hist)
        assert r["compute"] * hist + r["software"] * software == pytest.approx(ppy)
        assert r["algo_ppy"] == pytest.approx(r["software"] * software)

    def test_today_is_the_trained_frontier_a_ship_lag_past_the_release(self):
        """The paths start at the best trained model: the latest release plus
        the US trained-to-release lag of the fitted climb."""
        import takeoff_model as tk
        frontier, released, ppy, _ = m_takeoff._tk_eci_scale(tk.DEFAULTS)
        _, trained, _, _ = m_takeoff._tk_eci_scale(tk.DEFAULTS, lead_years=70 / 365.25)
        assert released == frontier[-1]['eci_score']
        assert trained - released == pytest.approx(ppy * 70 / 365.25)

    def test_compute_rate_is_the_frontier_grade_exchange_rate(self):
        import takeoff_model as tk
        rows = d_eci.load_eci_compute(mtime=d_eci._eci_mtime())
        full = d_eci.load_eci_frontier(mtime=d_eci._eci_mtime(), full_window=True)
        fit = (m_china._cc_frontier_grade_algo(rows, full, margin=3.0)
               or m_china._cc_frontier_grade_algo(rows, full))
        r = m_takeoff._tk_eci_rates(tk.DEFAULTS, m_takeoff._tk_hist_compute_rate())
        assert r["compute"] * np.log(10) == pytest.approx(fit["a_partial"])
        # Algorithms earn more ECI per 10x than compute: the split's whole point.
        assert r["software"] > r["compute"]
        # The leftover algorithm rate sits near the tab's own fixed-compute fits.
        lo, hi = sorted((r["fg_b_time"], r["pooled_b_time"]))
        assert lo - 2 <= r["algo_ppy"] <= hi + 2


    def test_the_2024_25_pace_line_leaves_the_end_2025_frontier(self):
        """Section 3's dotted line: the 2024-25 average pace continued from
        the best model trained by the end of 2025."""
        import takeoff_model as tk
        rows = [{"date": datetime(2025, 3, 1), "eci_score": 140.0},
                {"date": datetime(2025, 11, 1), "eci_score": 150.0},
                {"date": datetime(2026, 2, 1), "eci_score": 160.0}]
        end = datetime(2028, 1, 1)
        x, y, name = t_takeoff._tk_eci_base_line({"trained": rows, "frontier": []}, end)
        ppy = m_takeoff._tk_eci_scale(tk.DEFAULTS)[2]
        assert x == [datetime(2026, 1, 1), end] and y[0] == 150.0
        assert y[1] == pytest.approx(150.0 + ppy * (end - x[0]).days / 365.25)
        assert f"{ppy:.1f}/yr" in name
        assert t_takeoff._tk_eci_base_line({"trained": rows[2:], "frontier": []}, end) is None


class TestTakeoffDateChart:
    def test_the_date_chart_draws_on_the_years_last_day(self):
        """On Dec 31, *Project through* this year ends the calendar chart
        before now: it keeps one bin instead of raising."""
        from tracker.tabs import takeoff as t_takeoff
        today = datetime(2026, 12, 31, 6)
        rsi, ultra = np.array([0.5, 1.5, np.inf]), np.array([1.0, 2.0, np.inf])
        fig = t_takeoff._tk_dist_fig(rsi, ultra, np.array([0.5, 0.5, np.inf]), today,
                                     datetime(2026, 12, 31), datetime(2031, 12, 31))
        assert all(len(tr.x) == len(tr.y) >= 1 for tr in fig.data)


class TestTakeoffEciToday:
    """`tk_eci_today` sets today's software pace: modeled ECI growth today
    equals it, at the fitted line's ECI per unit of efficiency."""

    def test_the_fitted_rate_leaves_software_alone(self):
        import takeoff_model as tk
        hist = m_takeoff._tk_hist_compute_rate()
        ppy = m_takeoff._tk_eci_scale(tk.DEFAULTS, hist)[2]
        assert m_takeoff._tk_eci_today_pace(tk.DEFAULTS, hist, ppy) == pytest.approx(1.0)

    @pytest.mark.parametrize("eci_today", [20.0, 24.0, 32.0])
    def test_sped_up_software_reproduces_todays_growth(self, eci_today):
        import takeoff_model as tk
        hist = m_takeoff._tk_hist_compute_rate()
        pace = m_takeoff._tk_eci_today_pace(tk.DEFAULTS, hist, eci_today)
        assert pace > 1
        sped = dict(tk.DEFAULTS, software_months=tk.DEFAULTS["software_months"] / pace)
        r = m_takeoff._tk_eci_rates(sped, hist, ppy=eci_today)
        software = np.log(2) * 12 / sped["software_months"]
        assert r["compute"] * hist + r["software"] * software == pytest.approx(eci_today)
        # ECI per unit of efficiency is the fitted line's, not stretched.
        assert r["software"] == pytest.approx(m_takeoff._tk_eci_rates(tk.DEFAULTS, hist)["software"])

    def test_flat_compute_reads_history_from_the_data_centers(self, monkeypatch):
        """With the data-center projection off, the flat rate is the
        projection only: today's ECI split and software pace stay the Data
        Centers fit's, so less compute growth never brings ultraintelligence
        sooner."""
        day = tr_dates._today().replace(hour=0, minute=0, second=0, microsecond=0)
        runs = {}
        for g in (1.0, 2.0):
            monkeypatch.setattr(_fake_st, "session_state",
                                {"tk_dc_compute": False, "tk_compute_growth": g})
            run_state.memo("tk_run").clear()
            runs[g] = m_takeoff_runs._tk_run_seeded(day)
            assert runs[g]["result"]["hist_compute"] == pytest.approx(m_takeoff._tk_hist_compute_rate())
        assert runs[1.0]["software_pace"] == pytest.approx(runs[2.0]["software_pace"])
        assert runs[1.0]["result"]["eci_rates"] == runs[2.0]["result"]["eci_rates"]
        ultra = {g: np.median(np.where(np.isfinite(r["eci"]["ultra"]), r["eci"]["ultra"], 1e9))
                 for g, r in runs.items()}
        assert ultra[1.0] > ultra[2.0]

    def test_breakthroughs_add_to_todays_measured_pace(self, monkeypatch):
        """Today's measured pace is the smooth part (its window holds no
        jump), so `jump_share` of expected progress comes on top: the software
        rate is the measured one over 1 - share, while today's pace shown
        stays the measured one."""
        day = tr_dates._today().replace(hour=0, minute=0, second=0, microsecond=0)
        runs = {}
        for share in (0.0, 25.0):
            monkeypatch.setattr(_fake_st, "session_state", {"tk_jump_share": share})
            run_state.memo("tk_run").clear()
            runs[share] = m_takeoff_runs._tk_run_seeded(day)
        months = {k: r["params"]["software_months"] for k, r in runs.items()}
        assert months[25.0] == pytest.approx(months[0.0] * 0.75)
        assert runs[25.0]["pace_today"] == runs[0.0]["pace_today"]

    def test_compute_alone_above_the_setting_has_no_pace(self):
        import takeoff_model as tk
        assert m_takeoff._tk_eci_today_pace(tk.DEFAULTS, m_takeoff._tk_hist_compute_rate(), 0.5) is None

    def test_default_is_the_smoothed_frontier_climb_and_pace_is_derived(self):
        """Today's ECI growth defaults to the smoothed climb of Anthropic's
        frontier on Epoch's scale at the latest model; there is no separate
        pace setting to disagree with it, and the 2024-25 average is 1x."""
        dates, vals = m_rsi_evidence._metr_pace_series()
        [(slope, _se)] = m_rsi_evidence._metr_local_slope(dates, vals, [dates[-1]])
        assert m_takeoff._TK_DEFAULTS["tk_eci_today"] == round(2 * slope) / 2
        assert "tk_pace_today" not in m_takeoff._TK_DEFAULTS
        import takeoff_model as tk
        hist = m_takeoff._tk_hist_compute_rate()
        base = m_takeoff._tk_eci_scale(tk.DEFAULTS)[2]
        assert m_takeoff._tk_eci_today_pace(tk.DEFAULTS, hist, base) == pytest.approx(1.0)

    def test_evidence_settings_follow_todays_eci_growth(self):
        """The startup defaults are the evidence read at the default ECI growth,
        and a faster growth reads a bigger capability yardstick."""
        base = m_takeoff._tk_evidence_settings(m_takeoff._TK_ECI_TODAY)
        assert all(m_takeoff._TK_DEFAULTS[k] == v for k, v in base.items())
        faster = m_takeoff._tk_evidence_settings(m_takeoff._TK_ECI_TODAY + 6)
        assert faster["tk_cal_capability"] > base["tk_cal_capability"]
        assert faster["tk_coding_slope"] < base["tk_coding_slope"]

    def test_the_baseline_doubling_rereads_the_evidence(self):
        """A slower baseline software doubling shrinks the yardstick, raising
        every elasticity read against it, and the math section follows it."""
        st = _fake_st.session_state
        saved = dict(st)
        try:
            st.clear()
            st["tk_software_months"] = 14.0
            m_takeoff._tk_reread_evidence()
            base = m_takeoff._tk_evidence_settings(m_takeoff._TK_ECI_TODAY)
            assert st["tk_cal_capability"] < base["tk_cal_capability"]
            assert st["tk_coding_slope"] > base["tk_coding_slope"]
            assert st["tk_cal_compute"] == base["tk_cal_compute"]
            import takeoff_model as tk
            c = m_takeoff._tk_evidence_chain(dict(tk.DEFAULTS, taste_slope=st["tk_taste_slope"],
                                           coding_slope=st["tk_coding_slope"]))
            assert c["sw_base_months"] == 14.0
            assert "the default is Epoch's published" in m_takeoff._tk_evidence_math(c)
            assert round(c["compute"] * round(c["software"], 2), 2) == c["cap"]
        finally:
            st.clear()
            st.update(saved)

    def test_local_slope_recovers_a_straight_line(self):
        from datetime import timedelta
        d0 = datetime(2025, 1, 1)
        dates = [d0 + timedelta(days=30 * k) for k in range(20)]
        vals = [100 + 20 * (d - d0).days / 365.25 for d in dates]
        for slope, se in m_rsi_evidence._metr_local_slope(dates, vals, dates[::5]):
            assert slope == pytest.approx(20, abs=1e-6) and se < 1e-6


class TestTakeoffEciFloor:
    def test_the_floor_ends_when_the_first_model_ships(self):
        """The floor covers the wait for the first trained model, no longer:
        at most the default training plus validation, plus a couple of months
        of slack."""
        d = takeoff_model.DEFAULTS
        ship = (d["training_months"] + d["validation_months"]) / 12
        assert ship <= m_takeoff._TK_ECI_FLOOR_YEARS <= ship + 2 / 12

    def test_the_eci_floor_follows_research_pace(self):
        """Flat pace: the floor is today's trend. Rising pace: the floor's growth
        rises with it, but only after the training-and-validation lag."""
        years = np.linspace(0, 2, 101)
        flat = m_takeoff._tk_eci_floor(170.0, 22.0, years, np.ones_like(years), 1 / 3, 3.0)
        assert np.allclose(flat, 170.0 + 22.0 * years)
        pace = 1 + years                      # doubling over the first year
        up = m_takeoff._tk_eci_floor(170.0, 22.0, years, pace, 1 / 3, 3.0)
        before = years <= 1 / 3
        assert np.allclose(up[before], flat[before])
        rate = np.diff(up) / np.diff(years)
        # A year after the lag the floor climbs ~3 + 19 x 2 points a year.
        i = np.searchsorted(years, 1 + 1 / 3)
        assert rate[i] == pytest.approx(3 + 19 * 2, rel=0.05)

    def test_the_eci_floor_stops_for_a_pause(self):
        """Inside a research pause the floor climbs at compute's share only, and
        inside a compute freeze at algorithms' share only, each a training lag
        late; a paused run's pace keeps rising while its stock is held, so the
        floor must not read it there."""
        years = np.linspace(0, 3, 301)
        pace = 1 + 5 * years
        args = (170.0, 22.0, years, pace, 0.25, 3.0)
        free = m_takeoff._tk_eci_floor(*args)
        rate = lambda path: np.diff(path) / np.diff(years)
        paused = rate(m_takeoff._tk_eci_floor(*args, holds=((0.0, 2.0), None)))
        frozen = rate(m_takeoff._tk_eci_floor(*args, holds=(None, (0.0, 2.0))))
        lag, inside, after = years[1:] <= 0.24, (years[1:] > 0.27) & (years[1:] < 2.24), years[1:] > 2.27
        assert np.allclose(paused[lag], rate(free)[lag])
        assert np.allclose(paused[inside], 3.0)
        assert np.allclose(paused[after], rate(free)[after])
        assert np.allclose(frozen[inside], rate(free)[inside] - 3.0)
        # With no usable pace the floor runs at today's trend, still held.
        blind = rate(m_takeoff._tk_eci_floor(170.0, 22.0, years, np.zeros(3), 0.25, 3.0,
                                             holds=((0.0, 2.0), None)))
        assert np.allclose(blind[inside], 3.0) and np.allclose(blind[after], 22.0)


class TestTkStartDraws:
    """The US start is a range like China's: per scenario, the higher of the
    internal model (with its projection scatter) and the release anchor plus
    the lag, both carried to today."""

    def test_the_start_is_a_seeded_range_around_the_quoted_median(self):
        today = datetime(2026, 11, 9)
        a, internal = m_takeoff._tk_start_draws(24.5, 20_000, 0, today)
        b, _ = m_takeoff._tk_start_draws(24.5, 20_000, 0, today)
        np.testing.assert_array_equal(a, b)
        assert np.median(a) == pytest.approx(m_takeoff._tk_trained_now(24.5, today))
        assert np.quantile(a, 0.9) - np.quantile(a, 0.1) > 1.0
        # Neither candidate is a constant floor: both set some scenarios.
        assert 0.0 < internal.mean() < 1.0

    def test_no_draw_starts_below_the_release_anchor_plus_the_lag(self):
        today = datetime(2026, 11, 9)
        starts, _ = m_takeoff._tk_start_draws(24.5, 5_000, 3, today)
        fr = m_china._cc_country_frontier(d_eci.load_eci_frontier(mtime=d_eci._eci_mtime()),
                                     'United States of America')
        d, mid, half, _n = m_china._cc_frontier_anchor(fr)
        lowest = mid - half + 24.5 * (max((today - d).days, 0) + ship_lag._ship_lag("us")) / 365.25
        assert starts.min() >= lowest - 1e-9


class TestOpenAIPerplexity:
    """OpenAI's base-model log-perplexity (`openai_perplexity.csv`), the
    Takeoff evidence section that draws it."""

    def test_digitized_values_match_the_posts_text(self):
        """Calibration guards: the chart's values agree with the three the post
        prints (~0.99, ~0.91, ~0.76), one internal model sits below the newest
        public one, and every Epoch match exists."""
        rows = {r['model']: r for r in m_rsi_evidence.load_openai_perplexity()}
        assert rows['GPT-3.5']['ppl'] == pytest.approx(0.99, abs=0.005)
        assert rows['GPT-4']['ppl'] == pytest.approx(0.91, abs=0.005)
        assert rows['GPT-6.2 Astra']['ppl'] == pytest.approx(0.76, abs=0.005)
        assert rows['GPT-6.2 Astra']['milestone'] == "Solved a Millennium Prize math problem"
        (internal,) = [r for r in rows.values() if r['kind'] == 'internal']
        assert internal['ppl'] < rows['GPT-6.2 Astra']['ppl']
        eci = {m['version'] for m in d_eci._eci_rows_by_version()}
        assert all(r['epoch_model'] in eci for r in rows.values() if r['epoch_model'])

    def test_the_piecewise_fit_reaches_the_window_in_2027(self):
        """`_loss_piecewise` finds OpenAI's three eras, the last falling about
        0.15 a year; `_ppl_window_dates` runs it into the window in 2027, the
        internal model (already ahead) sooner than the public line;
        `_ppl_eci_rate` puts the window near ECI 180-182."""
        rows = m_rsi_evidence.load_openai_perplexity()
        fit = m_rsi_evidence._loss_piecewise(rows, 'ppl')
        assert len(fit['slopes']) == 3 and len(fit['knots']) == 4
        assert fit['slopes'][-1] == pytest.approx(-0.146, abs=0.02)
        assert abs(fit['knots'][2][0] - datetime(2026, 1, 15)).days < 70
        w = m_rsi_evidence._ppl_window_dates(rows)
        assert all(d.year == 2027 for d in w['public'] + w['internal'])
        assert w['internal'][0] < w['public'][0] and w['public'][0] < w['public'][1]
        per, (p0, e0) = m_rsi_evidence._ppl_eci_rate(rows)
        assert e0 + (p0 - 0.70) * per == pytest.approx(180, abs=2)
        assert m_rsi_evidence._ppl_window_dates([r for r in rows if r['kind'] == 'public'])['internal'] is None
        assert m_rsi_evidence._loss_piecewise(rows[:3], 'ppl') is None
        straight = [{'date': datetime(2024 + k, 1, 1), 'ppl': 1 - 0.1 * k + 0.001 * (-1) ** k,
                     'kind': 'public'} for k in range(8)]
        assert len(m_rsi_evidence._loss_piecewise(straight, 'ppl')['slopes']) == 1

    def test_the_section_summary_reads_the_lowest_value(self):
        line = m_rsi_evidence._rsi_evidence_summary("perplexity")
        assert "**0.732**" in line and "internal model" in line and "0.68–0.70" in line
        assert "Anthropic **0.225** (Model 7, Nov 2026), on a different scale" in line

    def test_both_charts_draw_their_fit_and_openai_names_every_model(self, monkeypatch):
        """Each chart carries its piecewise fit, OpenAI's labels every model,
        and orange is Anthropic's alone."""
        from tracker.tabs import takeoff_evidence as te
        figs = []
        monkeypatch.setattr(te, '_fig_memo', lambda build: figs.append(build()) or figs[-1])
        te._render_rsi_perplexity(2032)
        assert len(figs) == 2
        assert all('Piecewise linear fit' in [t.name for t in f.data] for f in figs)
        texts = {a.text for a in figs[0].layout.annotations}
        assert {r['model'] for r in m_rsi_evidence.load_openai_perplexity()} <= texts
        assert not any(c in figs[0].to_json() for c in ('#E8871E', '#D97757'))


class TestAnthropicLoss:
    """Anthropic's base-model loss (`anthropic_pretraining_loss.csv`), drawn
    in the perplexity section beside OpenAI's, and the ECI-per-loss fits."""

    def test_digitized_values_match_the_posts_text(self):
        """Kaplan's text prints OpenAI's 4o/o1 ~0.904, o3 0.902 and GPT-4.5
        ~0.876, calls the three Sonnets near-identical, and puts its most
        capable internal model lowest."""
        opn = {r['model']: r['ppl'] for r in m_rsi_evidence.load_openai_perplexity()}
        assert [opn[m] for m in ('GPT-4o / o1', 'GPT-4.1 / o3', 'GPT-4.5')] == pytest.approx(
            [0.904, 0.902, 0.876], abs=0.0006)
        rows = m_rsi_evidence.load_anthropic_loss()
        by = {r['model']: r for r in rows}
        sonnets = [by[f'Claude 3.{v} Sonnet']['loss'] for v in (5, 6, 7)]
        assert max(sonnets) - min(sonnets) < 0.001
        assert min(rows, key=lambda r: r['loss'])['kind'] == 'internal'
        assert by['Claude Fable 5.2']['loss'] == 0.2367
        eci = {m['version'] for m in d_eci._eci_rows_by_version()}
        assert all(r['epoch_model'] in eci for r in rows if r['epoch_model'])

    def test_2026_rates_put_the_internal_model_near_eci_181(self):
        """Since Dec 2025, 1.5 ECI points per 1% drop in Anthropic's loss and
        1.1 in OpenAI's; Anthropic's newest internal model runs to ECI ~181."""
        since = m_rsi_evidence._PPL_TREND_FROM
        rows = m_rsi_evidence.load_anthropic_loss()
        a = m_rsi_evidence._loss_eci_fit(rows, 'loss', since)
        o = m_rsi_evidence._loss_eci_fit(m_rsi_evidence.load_openai_perplexity(), 'ppl', since)
        assert a['per_pct'] == pytest.approx(1.5, abs=0.1) and a['r'] < -0.9
        assert o['per_pct'] == pytest.approx(1.1, abs=0.1)
        newest = min(rows, key=lambda r: r['loss'])
        assert m_rsi_evidence._loss_eci_at(a, newest['loss']) == pytest.approx(181, abs=1.5)
        assert m_rsi_evidence._loss_eci_fit(rows, 'loss', datetime(2030, 1, 1)) is None


class TestLabRace:
    """Anthropic vs OpenAI on Epoch's ECI (`_race_frontiers`, `_race_leads`):
    leads are measured months until the other lab's frontier reached them."""

    def test_frontiers_and_the_openai_internal_estimate(self):
        f = m_rsi_evidence._race_frontiers()
        assert [n for _, _, n in f['openai']][-2:] == ['GPT-6.3 Astra', 'GPT-Ada']
        assert not any('Pro' in n or 'pro' in n for _, _, n in f['openai'])
        assert [n for _, _, n in f['openai_pro']][-1] == 'GPT-5.5 Pro'
        assert f['anthropic_pro'] == []
        assert [n for _, _, n in f['anthropic']][-2:] == \
            ['Claude Fable 5.2', 'Claude Opus 5.6']
        assert f['anthropic_internal'][0][1] == pytest.approx(159.33, abs=0.1)
        assert f['anthropic_internal'][-1][1] == pytest.approx(180.57, abs=0.1)
        # The Nov model's bar: its AECI 187.7 less the gaps of Opus 5 to Opus 5.6
        # (6.2 to 8.8), joined with the sd band (to 182.03).
        assert f['anthropic_internal'][-1][3:] == pytest.approx((178.88, 182.03), abs=0.1)
        _, eci, half = f['openai_loss']
        assert eci == pytest.approx(176.46, abs=0.1) and half == pytest.approx(1.45, abs=0.1)
        # OpenAI's own index puts its newest internal model inside the loss estimate's interval.
        assert abs(f['openai_internal'][-1][1] - eci) < half
        assert all(lo <= e <= hi for _, e, _, lo, hi in f['openai_internal'])

    def test_leads_are_measured_months_to_match(self):
        """Fable 5 (Jun 9) held until GPT-6 Astra (Sep 3): 2.8 months; a score
        the other lab already had is no lead; Fable 5.2's ended with GPT-6.3 Astra
        (Dec 11)."""
        f = m_rsi_evidence._race_frontiers()
        a, o = f['anthropic'], f['openai']
        leads = {r[2]: r for r in m_rsi_evidence._race_leads(a, o, datetime(2025, 1, 1))}
        assert leads['Claude Fable 5'][3] == pytest.approx(2.8, abs=0.05)
        assert 'Claude Opus 4.1' not in leads             # o3 was already higher
        assert leads['Claude Fable 5.2'][3] == pytest.approx(1.05, abs=0.05)
        assert not leads['Claude Fable 5.2'][4]           # matched
        o_leads = {r[2]: r[3] for r in m_rsi_evidence._race_leads(o, a, datetime(2025, 1, 1))}
        assert o_leads['GPT-6 Astra'] == pytest.approx(2.2, abs=0.05)
        assert m_rsi_evidence._race_records([(datetime(2026, 1, 1), 1.0, 'x')], []) == [
            (datetime(2026, 1, 1), 1.0, 'x', None)]

    def test_the_section_summary_names_the_leader(self):
        line = m_rsi_evidence._rsi_evidence_summary("labrace")
        assert line.startswith("Latest **OpenAI** ahead") and "GPT-Ada 177.7" in line
        assert "GPT-Ada" in line and "(est. from OECI)" not in line
        assert "internal, estimated" in line and "OpenAI ~177" in line


class TestIndexMap:
    """ECI, OECI and AECI mapped to each other (`tracker/models/index_map.py`)."""

    def test_the_oeci_file_is_one_version_and_agrees_with_the_others(self):
        """34 public models at v1.3.1, within 0.1 of v1.3's; every Claude has an AECI."""
        rows = d_aeci.load_openai_oeci_public()
        assert len(rows) == 34
        by = {r['model']: r['oeci'] for r in rows}
        assert all(abs(by[r['model']] - r['oeci']) < 0.11 for r in d_aeci.load_openai_oeci())
        versions = {m['version'] for m in d_eci._eci_rows_by_version()}
        assert {r['model'] for r in rows if not r['epoch_model']} == {'GPT-5.5 Instant'}
        assert {r['epoch_model'] for r in rows if r['epoch_model']} <= versions
        aeci = {r['epoch_model'] for r in d_aeci.load_anthropic_aeci()}
        assert {r['model'] for r in rows if r['lab'] == 'Anthropic'} <= aeci

    def test_each_labs_index_favors_its_own_models(self):
        """The section's lead sentence, outside the 80% interval on all three pairings."""
        models = m_index._idx_models()
        ao, ae, oe = (m_index._idx_fit(models, *p) for p in m_index._IDX_PAIRS)
        assert ao['n'] == {'Anthropic': 9, 'OpenAI': 8}
        assert ao['offset'] > ao['offset_half']
        assert ae['offset'] > ae['offset_half']
        assert -oe['offset'] > oe['offset_half']

    def test_the_direct_route_agrees_with_going_through_epoch(self):
        """The caption's claim: the routes differ by less than either misses."""
        r = np.array([row[1:] for row in m_index._idx_routes(m_index._idx_models())])
        assert len(r) == 17
        miss = [np.sqrt(np.mean((r[:, i] - r[:, 0]) ** 2)) for i in (1, 2)]
        assert np.mean(np.abs(r[:, 1] - r[:, 2])) < min(miss) < 2

    def test_best_models_keep_measured_scores(self):
        a, o = m_index._idx_best(m_index._idx_models())
        assert (a['model'], a['aeci']) == ('Model 7', (187.7, None))
        assert (o['model'], o['oeci'], o['eci']) == ('GPT-Ada', (176.9, None), (177.67, None))
        assert a['eci'][1] and a['oeci'][1] and o['aeci'][1]


class TestRsiBench:
    """Scale's RSI Bench (`_RSIBENCH_RAW`), the Takeoff evidence section that
    draws it against ECI."""

    def test_every_model_joins_epoch_and_the_board_reads_as_printed(self):
        rows = {r['name']: r for r in d_rsi.load_rsibench()}
        assert len(rows) == 9 and 'Kimi K3' not in rows   # generic-agent rows left out
        assert rows['GPT-6.2 Astra']['score'] == 29.7
        assert rows['GPT-6 Astra']['score'] == 24.9

    def test_the_cross_model_fit_reaches_90_near_eci_199(self):
        """The logit fit over the 9 puts 90 near ECI 199 and 50 near 179; from
        ECI 180 at 23.5 a year, 90 comes in 2027 and 50 is already passed."""
        rows = d_rsi.load_rsibench()
        fit = m_rsi_evidence._rsibench_eci_fit(rows)
        assert m_rsi_evidence._rsibench_eci_at(fit, 90) == pytest.approx(198.8, abs=0.5)
        assert m_rsi_evidence._rsibench_eci_at(fit, 50) == pytest.approx(179.4, abs=0.5)
        start = (datetime(2026, 12, 3), 180.0)
        early, mid, late = m_rsi_evidence._rsibench_eta(rows, 23.5, start)
        assert early < mid < late and mid.year == 2027
        assert m_rsi_evidence._rsibench_eta(rows, 23.5, start, 50.0)[1] == start[0]

    def test_the_section_summary_reads_the_top_score(self):
        line = m_rsi_evidence._rsi_evidence_summary("rsibench")
        assert "**29.7**" in line and "GPT-6.2 Astra" in line and "bar 90" in line


class TestMetrAeci:
    """METR's AECI points, pixel-digitized: the refit must reproduce the slopes
    and the Model 4 value METR prints."""

    def test_model_4_reads_as_printed(self):
        m4 = [r for r in d_aeci.load_metr_aeci() if r['model'] == 'Model 4']
        assert {r['chart'] for r in m4} == {'anthropic', 'all_developers'}
        assert all(abs(r['aeci'] - 178.6) < 0.3 for r in m4)

    @pytest.mark.parametrize("chart, pre, post, ratio", [
        ("anthropic", 15, 29, 1.9), ("all_developers", 17, 24, 1.4)])
    def test_refit_reproduces_metrs_printed_slopes(self, chart, pre, post, ratio):
        rows = [r for r in d_aeci.load_metr_aeci()
                if r['chart'] == chart and r['kind'] != 'not_frontier']
        fit = m_rsi_evidence._metr_hinge([r['date'] for r in rows], [r['aeci'] for r in rows])
        assert fit['pre'] == pytest.approx(pre, abs=0.6)
        assert fit['post'] == pytest.approx(post, abs=0.6)
        assert fit['ratio'] == pytest.approx(ratio, abs=0.05)
        assert fit['ratio_lo'] < fit['ratio'] < fit['ratio_hi']

    def test_training_finish_dates_precede_availability_and_barely_move_the_fit(self):
        """A snapshot can't be used before it exists: each estimated end of
        training (and its window) is on or before METR's availability date, and
        refitting on those dates moves 1.90x by under 0.05x."""
        rows = [r for r in d_aeci.load_metr_aeci() if r['chart'] == 'anthropic']
        assert all(r['produced_lo'] <= r['produced'] <= r['produced_hi'] <= r['date']
                   for r in rows)
        fitted = [r for r in rows if r['kind'] != 'not_frontier']
        by_avail = m_rsi_evidence._metr_hinge([r['date'] for r in fitted], [r['aeci'] for r in fitted])
        by_made = m_rsi_evidence._metr_hinge([r['produced'] for r in fitted], [r['aeci'] for r in fitted])
        assert abs(by_made['ratio'] - by_avail['ratio']) < 0.05

    def test_metr_finish_dates_use_the_same_lead(self):
        """The CSV's central dates are availability less `_AECI_FINISH_LEAD`, held in
        their windows, so changing the constant alone cannot split the two."""
        for r in d_aeci.load_metr_aeci():
            if r['chart'] == 'anthropic':
                want = r['date'] - m_eci._AECI_FINISH_LEAD
                assert r['produced'] == min(max(want, r['produced_lo']), r['produced_hi'])

    def test_every_matched_model_is_in_epochs_file(self):
        versions = {m['version'] for m in d_eci._eci_rows_by_version()}
        named = {r['epoch_model'] for r in d_aeci.load_metr_aeci() if r['epoch_model']}
        assert named <= versions

    def test_offsets_count_each_model_once(self):
        offsets = m_eci._metr_offsets()
        assert len({o['model'] for o in offsets}) == len(offsets) >= 20
        # Before 2026 the two indexes agree within a few points.
        assert all(abs(o['offset']) < 3.5 for o in offsets
                   if o['date'] < datetime(2026, 1, 1) and o['model'] != 'Gemini 3 Flash Preview')

    def test_epoch_scale_keeps_scored_models_and_projects_the_rest(self):
        eci = {m['version']: m['eci'] for m in d_eci._eci_rows_by_version()}
        rows = d_aeci.load_metr_aeci()
        icpt, slope, sd = m_eci._metr_gap_trend(rows)
        assert slope > 0 and sd > 0      # Claude's gap grows, with scatter
        for r, p in zip([r for r in rows if r['chart'] == 'anthropic'], m_eci._metr_on_eci(rows)):
            if r['epoch_model'] in eci:
                assert not p['projected'] and p['eci'] == eci[r['epoch_model']]
            else:
                assert p['projected'] and p['eci'] < r['aeci']
        m4 = next(p for p in m_eci._metr_on_eci(rows) if p['model'] == 'Model 4')
        assert 170 < m4['eci'] < 177


class TestInternalRangesAndDates:
    """The internal models' range bars and the system-card training dates."""

    def test_openai_internal_deployment_sets_the_finish(self):
        """Each public OpenAI model Epoch scores finishes a lead before its internal
        deployment, which is never after its release."""
        fin, rel = m_eci._eci_training_finish(), {m['version']: m['date'] for m in d_eci._eci_rows_by_version()}
        rows = d_aeci.load_openai_internal_dates()
        assert len(rows) == 20
        assert [r['model'] for r in rows if not r['epoch_model']] == ['GPT-5.5 Instant']
        for r in rows:
            if r['epoch_model']:
                assert fin[r['epoch_model']] == r['date'] - m_eci._AECI_FINISH_LEAD
                assert r['date'] <= rel[r['epoch_model']]

    def test_use_to_release_reads_published_dates_only(self):
        days = {lab: {r['epoch_model']: r['days_use'] for r in m_eci._rl_release_rows()
                      if r['lab'] == lab}
                for lab in ("OpenAI", "Anthropic")}
        assert (days["OpenAI"]["GPT-5.6 Sol"], days["OpenAI"]["GPT-Ada"]) == (36, 29)
        assert (days["Anthropic"]["Claude Fable 5.2"], days["Anthropic"]["Claude Opus 5.6"]) == (62, 45)

    def test_internal_ranges_hold_their_points(self):
        fin = m_eci._eci_training_finish()
        ranges = m_eci._eci_internal_ranges(trained=True)
        for m in m_eci._eci_internal_models():
            r = ranges[m['display_name']]
            assert r['eci'][0] <= m['eci_score'] <= r['eci'][1]
            assert r['date'][0] <= fin[m['display_name']] <= r['date'][1]
        assert all(r['date'] is None for r in m_eci._eci_internal_ranges(trained=False).values())


class TestOpenAIOeci:
    """OpenAI's OECI (`openai_oeci.csv`) puts a model Epoch has not scored on
    Epoch's ECI at the newest jointly scored model's gap (`_oeci_estimates`)."""

    def test_an_unscored_model_enters_at_the_newest_gap(self, monkeypatch):
        """GPT-Ada as if Epoch had not scored it: its OECI plus GPT-6.3 Astra's gap."""
        rows = [dict(r, epoch_model=None if r['model'] == 'GPT-Ada' else r['epoch_model'])
                for r in d_aeci.load_openai_oeci()]
        monkeypatch.setattr(d_eci, 'load_openai_oeci', lambda: rows)
        est, = d_eci._oeci_estimates([{'version': 'GPT-6.2 Astra', 'eci_score': 171.0},
                                      {'version': 'GPT-6.3 Astra', 'eci_score': 175.0}])
        assert est['version'] == 'GPT-Ada' and est['estimated']
        assert est['eci_score'] == pytest.approx(176.9 + (175.0 - 174.6), abs=0.01)
        assert est['display_name'].endswith("(est. from OECI)")

    def test_a_model_epoch_scores_is_never_estimated(self):
        """Epoch scores every OECI row, so the frontier carries no OECI estimate."""
        fr = d_eci.load_eci_frontier(mtime=d_eci._eci_mtime())
        versions = {m['version'] for m in d_eci._eci_rows_by_version()}
        assert {r['epoch_model'] for r in d_aeci.load_openai_oeci()} <= versions
        assert not any(m['display_name'].endswith(d_eci._OECI_EST) for m in fr)

    def test_the_file_holds_one_version_of_the_index(self):
        """v1.3's printed values; v1.2 had GPT-6.3 Astra at 171.8."""
        oeci = {r['model']: r['oeci'] for r in d_aeci.load_openai_oeci()}
        assert (oeci['GPT-Ada'], oeci['GPT-6.3 Astra'], oeci['GPT-6.2 Sol']) == (176.9, 174.6, 169.9)


class TestOpenAIOeciInternal:
    """OpenAI's seven internal models (`openai_oeci_internal.csv`) on Epoch's scale."""

    def test_the_file_reproduces_openais_printed_gain(self):
        """The post prints +22.3 from Jan to Dec 1 2026: GPT-Ada's 176.9 over
        GPT-5.2's 154.6; no internal model tops GPT-Ada."""
        rows = d_aeci.load_openai_oeci_internal()
        assert len(rows) == 7 and max(r['oeci'] for r in rows) == 176.3 < 176.9

    def test_each_takes_the_newest_shared_gap_and_joins_the_trained_frontier(self):
        on = {r['model']: r for r in m_eci._oeci_internal_on_eci()}
        eci = {m['version']: m['eci'] for m in d_eci._eci_rows_by_version()}
        assert on['Gacrux']['eci'] == pytest.approx(176.3 - (167.7 - eci['GPT-6.1 Sol']))
        assert 0.2 < on['Gacrux']['sd'] < 1
        names = [r['name'] for r in m_eci._tk_trained_frontier()]
        assert {'Capella', 'Electra', 'Gacrux'} <= set(names) and 'Fomalhaut' not in names


class TestAeciEstimates:
    """A shipped internal model Epoch has not scored joins the released frontier
    at its AECI less the newest scored Claude's gap (`_aeci_estimates`)."""

    VALID = [{'version': 'Claude Fable 5.2', 'eci_score': 172.0}]

    def test_a_shipped_model_enters_as_an_estimate_until_epoch_scores_it(self):
        """Opus 5.6 against an Epoch file that lacks it; the live file scores it."""
        assert not any(m['display_name'].endswith(d_eci._AECI_EST)
                       for m in d_eci.load_eci_frontier(mtime=d_eci._eci_mtime()))
        est, = d_eci._aeci_estimates(self.VALID)
        assert est['version'] == 'Claude Opus 5.6' and est['estimated']
        assert est['display_name'].endswith("(est. from AECI)")
        assert est['date'] == datetime(2026, 12, 21)
        assert est['eci_score'] == pytest.approx(183.59 - (179.4 - 172.0))
        scored = self.VALID + [{'version': 'Claude Opus 5.6', 'eci_score': 175.0}]
        assert d_eci._aeci_estimates(scored) == []

    def test_an_estimate_never_feeds_the_gap_fits(self):
        """The fits read Epoch's file, not the frontier with estimates in it."""
        assert not any('est.' in m['version'] for m in d_eci._eci_rows_by_version())

    def test_a_shipped_model_is_no_internal_point_but_keeps_its_first_use_date(self):
        """Opus 5.6 is the papers' Model 6: one point, under its public name at
        Epoch's score, on the trained frontier from its first internal use."""
        assert not {'Model 6', 'Claude Opus 5.6'} & {
            p['model'] for p in m_eci._metr_on_eci()}
        eci = {m['version']: m for m in d_eci._eci_rows_by_version()}
        rec, = [r for r in m_eci._tk_trained_frontier() if r['name'] == 'Claude Opus 5.6']
        assert rec['date'] == datetime(2026, 11, 6) < eci['Claude Opus 5.6']['date']
        assert rec['eci_score'] == eci['Claude Opus 5.6']['eci']

    def test_held_releases_count_from_their_own_evidence(self):
        held = {r['epoch_model']: r for r in m_eci._rl_release_rows()}
        assert [(held[k]['days_use'], held[k]['days']) for k in
                ('Claude Opus 5.6', 'Claude Fable 5.2')] == [(45, 52), (62, 69)]


class TestAnthropicAeci:
    """Anthropic's own AECI chart (Kaplan, Dec 2026): exact values, matched
    names, and its newer internal models joining METR's on Epoch's scale."""

    def test_values_the_post_prints_in_its_text(self):
        aeci = {r['model']: r['aeci'] for r in d_aeci.load_anthropic_aeci()}
        assert (aeci['Claude 3.5 Sonnet'], aeci['GPT-4o'], aeci['o1'], aeci['o3']) == \
            (130.0, 127.3, 142.5, 148.8)

    def test_every_matched_model_exists(self):
        rows = d_aeci.load_anthropic_aeci()
        versions = {m['version'] for m in d_eci._eci_rows_by_version()}
        metr = {r['model'] for r in d_aeci.load_metr_aeci()}
        assert {r['epoch_model'] for r in rows if r['epoch_model']} <= versions
        assert {r['metr_model'] for r in rows if r['metr_model']} <= metr

    def test_shared_internal_model_lands_at_the_same_eci_from_either_chart(self):
        """Model 4 projected from METR's chart and from Anthropic's agree."""
        eci = {m['version']: m['eci'] for m in d_eci._eci_rows_by_version()}
        rows = d_aeci.load_anthropic_aeci()
        f52 = next(r for r in rows if r['epoch_model'] == 'Claude Fable 5.2')
        sep = next(r for r in rows if r['metr_model'] == 'Model 4')
        m4 = next(p for p in m_eci._metr_on_eci() if p['model'] == 'Model 4')
        assert sep['aeci'] - (f52['aeci'] - eci['Claude Fable 5.2']) == \
            pytest.approx(m4['eci'], abs=0.3)

    def test_newer_internal_model_joins_the_trained_frontier_but_not_metrs_fits(self):
        later = [p for p in m_eci._metr_on_eci() if p['model'] == 'Model 7']
        assert len(later) == 1 and later[0]['projected'] and 178 < later[0]['eci'] < 182
        assert m_eci._tk_trained_frontier()[-1]['name'] == 'Model 7'
        assert 'Model 7 (internal)' in m_eci._eci_training_finish()
        assert all(p['model'] != 'Model 7'
                   for p in m_eci._metr_on_eci(d_aeci.load_metr_aeci()))

    def test_the_working_papers_internal_models_join_in_order(self):
        """Models 5 and 7 (Jones et al. 2026, the same 4 December scores) reach
        `_metr_on_eci` after METR's Model 4, each on the gap of the newest Claude
        Epoch scores at its date: Fable 5.2's, then Opus 5.6's. Model 5 sits under
        Model 4, so only 7 sets a trained-frontier record."""
        aeci = {r['model']: (r['date'], r['aeci']) for r in d_aeci.load_anthropic_aeci()}
        assert [aeci[k][1] for k in ('Model 5', 'Claude Opus 5.6', 'Model 7')] == \
            [179.99, 183.59, 187.7]
        assert aeci['Model 5'][0] < aeci['Claude Opus 5.6'][0] < aeci['Model 7'][0]
        on = {p['model']: p for p in m_eci._metr_on_eci()}
        assert on['Model 5']['eci'] < on['Model 4']['eci'] < on['Model 7']['eci']
        eci = {m['version']: m['eci'] for m in d_eci._eci_rows_by_version()}
        for k, anchor in (('Model 5', 'Claude Fable 5.2'), ('Model 7', 'Claude Opus 5.6')):
            assert aeci[k][1] - on[k]['eci'] == pytest.approx(aeci[anchor][1] - eci[anchor])
        names = [r['name'] for r in m_eci._tk_trained_frontier()]
        # OpenAI's Gacrux (Nov 9) takes the record between them.
        assert names[-3:] == ['Claude Opus 5.6', 'Gacrux', 'Model 7'] and 'Model 5' not in names
        # The early snapshots METR also has stay METR's: no second point per model.
        assert sum(p['model'] == 'Model 2 Early' for p in m_eci._metr_on_eci()) == 1


class TestTakeoffHumanSpeedup:
    """Hours per stage and automation level: the activity priors as they
    stand, AL5 at 0; no speed-up setting rescales them."""

    def test_hours_are_the_priors_as_they_stand(self):
        hours = m_takeoff._TK_AL_HUMAN_HOURS
        for stage, prior in zip(hours, m_takeoff._TK_AL_STAGE_HOURS_PRIOR):
            np.testing.assert_allclose(stage[:5], prior[:5])
            assert stage[0] == pytest.approx(1.0) and stage[-1] == 0.0
            # No level takes more human time than the one below.
            assert all(a >= b for a, b in zip(stage, stage[1:]))
        assert "_TK_HUMAN_ACCELERATION" not in dict(_app_names())
        assert "tk_human_accel" not in m_takeoff._TK_DEFAULTS

    def test_people_keep_directing_until_al5(self):
        """At AL4 AI works from a person's high-level prompt and the person
        decides what ships, so direction keeps most of its hours there, and
        more of them than any other stage at every level short of AL5."""
        direction, experiments, verification = m_takeoff._TK_AL_HUMAN_HOURS
        assert direction[4] > 0.5
        assert all(d >= max(e, v) for d, e, v in
                   zip(direction[:5], experiments[:5], verification[:5]))
        starts = m_takeoff._tk_human_calibration()
        assert starts["tk_human_direction"] == max(
            starts[f"tk_human_{k}"] for k in takeoff_model.WORKFLOW_KEYS)

    def test_stages_are_their_activities(self):
        """The model's stage weights are its activities' unassisted hours, and
        each stage's prior is its activities' hours over that weight."""
        acts = m_takeoff._TK_ACTIVITIES
        assert sum(h[0] for _n, _k, h in acts) == pytest.approx(1.0)
        for key, weight, prior in zip(takeoff_model.WORKFLOW_KEYS, takeoff_model.WORKFLOW_WEIGHTS,
                                      m_takeoff._TK_AL_STAGE_HOURS_PRIOR):
            rows = np.array([h for _n, k, h in acts if k == key])
            assert rows[:, 0].sum() == pytest.approx(weight)
            np.testing.assert_allclose(rows.sum(axis=0) / weight, prior)

    def test_al3_moves_time_from_writing_code_to_directing_ai(self):
        """At AL3 people write no code and spend more time directing and
        reviewing AI's than at any other level."""
        hours = {n: h for n, _k, h in m_takeoff._TK_ACTIVITIES}
        assert hours["Writing code"][3] == 0.0
        directing = hours["Directing and reviewing AI's work"]
        assert directing[0] == 0.0 and max(directing) == directing[3]

    def test_activity_readout_sums_to_the_model_and_ends_with_al5(self):
        """The activities sum to the stages' hours (so to today's human
        share); writing code is gone before direction falls, and people's time
        falls toward zero only once AL5 arrives."""
        hours, years, shares = m_takeoff._tk_activity_path()
        stage = np.array(m_takeoff._TK_AL_HUMAN_HOURS)
        np.testing.assert_allclose(np.array(hours).sum(axis=0),
                                   takeoff_model.WORKFLOW_WEIGHTS @ stage, atol=1e-12)
        total = shares.sum(axis=0)
        assert total[0] == pytest.approx(
            m_takeoff._tk_ladder_human_share(m_takeoff._tk_ladder_start_row()), abs=0.005)
        assert (np.diff(total) <= 1e-12).all() and total[-1] < 0.01
        names = [a[0] for a in m_takeoff._TK_ACTIVITIES]
        direction = shares[names.index("High-level direction")]
        assert shares[names.index("Writing code")][0] < 0.01 < direction[0]

    def test_each_stage_follows_its_own_ladder_curve(self):
        """Direction's curve holds its hours through AL4's climb and drops as
        AL5 arrives; experiments, handed over at AL4, fall sooner."""
        t, overall, stages = m_takeoff._tk_ladder_curves(m_takeoff._TK_AL_HUMAN_HOURS, 50, 42)
        rel = [c / c[:, :1] for c in stages]
        assert overall.shape == stages[0].shape == (50, len(t))
        j = np.searchsorted(t, 1.0)
        assert (rel[0][:, j] > rel[1][:, j]).all()


class TestStaffAl5Check:
    """The AL5 card's hover dates the AL4-to-AL5 gap Anthropic's staff survey
    implies, read through the same ladder and hours the Takeoff tab uses."""

    def test_each_implied_gap_reproduces_the_staff_share(self):
        check = m_takeoff._tk_staff_al5_check()
        start = m_takeoff._tk_ladder_start_row()['date']      # where the curve starts
        for label, staff, gap, _date in check["survey"]:
            assert isinstance(gap, float)
            when = dict((lbl, d) for lbl, d, _s in m_takeoff._TK_STAFF_SURVEY_AI_SHARE)[label]
            t, share = m_takeoff._tk_ladder_curve(lag_days=np.array([gap]))
            years = (datetime.strptime(when, '%Y-%m-%d') - start).days / 365.25
            assert 1 - np.interp(years, t, share[0]) == pytest.approx(staff / 100, abs=0.005)

    def test_a_later_share_needs_a_longer_gap_and_the_card_says_so(self):
        gaps = [g for _l, _s, g, _d in m_takeoff._tk_staff_al5_check()["survey"]]
        assert gaps == sorted(gaps)
        assert "Cross-check: Anthropic Staff" in m_takeoff._tk_staff_al5_note()


class TestTakeoffDirectionCurve:
    """Research direction's human-hours curve averages the dates two sources
    give, the automation index's ladder and the next-step study."""

    def test_the_blend_crosses_any_bar_between_its_sources(self):
        t = np.linspace(0, 10, 241)
        a = np.vstack([np.exp(-t / 1.0), np.where(t < 2, 1.0, 0.01)])
        b = np.vstack([np.exp(-t / 3.0), np.exp(-t / 0.5)])
        blend = m_takeoff._tk_blend_in_time(t, a, b, 0.5)
        cross = lambda row, lvl: float(np.interp(-lvl, -row / row[0], t))
        for i in range(2):
            for lvl in (0.5, 0.1, 0.05):
                ca, cb, cm = cross(a[i], lvl), cross(b[i], lvl), cross(blend[i], lvl)
                assert min(ca, cb) - 0.05 <= cm <= max(ca, cb) + 0.05
                assert cm == pytest.approx((ca + cb) / 2, abs=0.06)

    def test_nextstep_curve_reaches_zero_at_the_studys_ceiling(self):
        t, curves = m_takeoff._tk_nextstep_curves(200, 42)
        assert curves.shape == (200, len(t))
        assert np.allclose(curves[:, 0], 1.0)
        assert (np.diff(curves, axis=1) <= 1e-12).all()
        assert (curves[:, -1] < 1e-3).mean() > 0.95      # the slowest draws may not get there


class TestTakeoffRsiCalibration:
    """Takeoff defaults read off RSI data rather than set by hand."""

    def test_stage_starts_match_the_ladders_trend_today(self):
        rows = d_rsi.load_rsi_automation()
        starts = m_takeoff._tk_ladder_stage_starts(rows)
        keys = [f"tk_human_{k}" for k in takeoff_model.WORKFLOW_KEYS]
        mean = np.array([starts[k] for k in keys]) @ takeoff_model.WORKFLOW_WEIGHTS
        assert mean == pytest.approx(
            100 * m_takeoff._tk_ladder_human_share(m_takeoff._tk_ladder_start_row()), abs=0.1)

    def test_the_start_is_the_index_trend_carried_to_today(self):
        """The model starts where the index's trend stands today, not at its
        last reading, and exactly where the projected curve starts."""
        last = d_rsi.load_rsi_automation()[-1]['date']
        now, then = m_takeoff._tk_ladder_start_row(), m_takeoff._tk_ladder_start_row(last)
        assert now['date'] == max(m_takeoff._today(), last) and then['date'] == last
        for hours, at_now, at_then in zip(m_takeoff._TK_AL_HUMAN_HOURS,
                                          m_takeoff._tk_stage_shares(now),
                                          m_takeoff._tk_stage_shares(then)):
            assert at_now == pytest.approx(m_takeoff._tk_ladder_curve(hours)[1][0], abs=1e-6)
            assert at_now <= at_then
        # A date before the reading is held at it.
        assert m_takeoff._tk_ladder_start_row(datetime(2020, 1, 1)) == then

    def test_ladder_human_share_falls_as_automation_climbs(self):
        shares = [m_takeoff._tk_ladder_human_share(r) for r in d_rsi.load_rsi_automation()]
        assert shares == sorted(shares, reverse=True)
        assert 0 < shares[-1] < shares[0] <= 1

    def test_taste_default_is_the_next_step_fit(self):
        args = (datasets.rsi_dir_frontier_all(), d_rsi.load_rsi_experiments())
        cap = m_takeoff._TK_DEFAULTS["tk_cal_capability"]
        taste = m_takeoff._tk_nextstep_taste(*args, cap, 0.6)
        assert taste > 0
        # Faster capability growth means each unit of it buys less judgment.
        assert m_takeoff._tk_nextstep_taste(*args, 2 * cap, 0.6) < taste

    def test_tasteval_regimes_bracket_the_next_step_fit(self):
        """TasteVal's multiplier per ECI point, read at today's ECI climb:
        the pre-break regime sits near the next-step fit, the post-break one
        well above it, and a faster ECI climb per year reads as more judgment
        per year."""
        ev = d_rsi.load_rsi_experiments()
        cap = m_takeoff._TK_DEFAULTS["tk_cal_capability"]
        before, after = m_takeoff._tk_tasteval_taste(ev, cap, 0.6)
        nextstep = m_takeoff._tk_nextstep_taste(datasets.rsi_dir_frontier_all(), ev, cap, 0.6)
        assert 0 < before < nextstep * 1.5 and after > 2 * nextstep
        assert m_takeoff._tk_tasteval_taste(ev, cap, 0.6, eci_ppy=m_takeoff._TK_ECI_TODAY + 5)[1] > after

    def test_taste_default_is_the_geometric_mean_of_three_readings(self):
        ev = d_rsi.load_rsi_experiments()
        cap = m_takeoff._TK_DEFAULTS["tk_cal_capability"]
        tr = m_takeoff._TK_DEFAULTS["tk_transfer"] / 100
        reads = (m_takeoff._tk_nextstep_taste(datasets.rsi_dir_frontier_all(), ev, cap, tr),
                 *m_takeoff._tk_tasteval_taste(ev, cap, tr))
        assert m_takeoff._TK_DEFAULTS["tk_taste_slope"] == pytest.approx(
            np.exp(np.mean(np.log(reads))), abs=0.006)
        assert min(reads) < m_takeoff._TK_DEFAULTS["tk_taste_slope"] < max(reads)

    def test_halving_times_match_the_ladders_decline(self):
        rows = d_rsi.load_rsi_automation()
        floor = takeoff_model.DEFAULTS["human_floor"]
        halves = m_takeoff._tk_ladder_stage_halvings(rows, floor)
        keys = [f"tk_half_{k}" for k in takeoff_model.WORKFLOW_KEYS]
        mean = np.array([halves[k] for k in keys]) @ takeoff_model.WORKFLOW_WEIGHTS
        months = np.array([(r['date'] - rows[0]['date']).days / 30.44 for r in rows])
        share = np.array([100 * m_takeoff._tk_ladder_human_share(r) for r in rows])
        _icpt, slope = stats.fit_line(months, np.log(share - floor))
        assert mean == pytest.approx(-np.log(2) / slope, abs=0.1)

    def test_coding_default_is_the_survey_fit(self):
        args = (d_rsi.load_rsi_survey(), d_rsi.load_rsi_experiments())
        d = m_takeoff._TK_DEFAULTS
        cap = d["tk_cal_capability"]
        coding = m_takeoff._tk_survey_coding(*args, cap)
        assert coding > 0
        assert m_takeoff._tk_survey_coding(*args, 2 * cap) < coding
        assert d["tk_coding_slope"] == m_takeoff._tk_coding_fit(
            d["tk_human_uplift"], cap, d["tk_cal_compute"], d["tk_software_months"])

    def test_coding_fit_follows_uplift(self):
        """At uplift 1 the fit is the survey's growth net of copies over
        capability's, exactly; a lower uplift gives a higher slope; and at the
        fitted slope the window's coding labor multiple, averaged over the
        uplift draws, reproduces what the uplift-1 slope gives."""
        tk = takeoff_model
        d = m_takeoff._TK_DEFAULTS
        cap, comp, months = d["tk_cal_capability"], d["tk_cal_compute"], d["tk_software_months"]
        ex, rows = d_rsi.load_rsi_experiments(), d_rsi.load_rsi_automation()
        years = (ex[-1]['date'] - ex[0]['date']).days / 365.25
        model = m_takeoff._TK_MODEL_DEFAULTS      # what `_tk_coding_fit` reads
        copies = m_takeoff._tk_copies_yearly(rows, dict(model, software_months=months))
        growth = np.exp(m_rsi_evidence._rsi_survey_fit(d_rsi.load_rsi_survey())[2] * 365.25) / copies
        e1 = float(np.log(growth) / np.log(cap ** (1 / years)))
        fit = lambda u: m_takeoff._tk_coding_fit(u, cap, comp, months)
        # Falls slowly by the day: today's human share is on the index's trend.
        assert fit(1.0) == round(e1, 2) and 0.7 < e1 < 0.95
        assert fit(1 - 1e-9) == fit(1.0)
        assert fit(0.5) > fit(0.75) > fit(0.85) > fit(1.0)
        T = d["tk_transfer"] / 100
        amdahl = m_takeoff._tk_window_amdahl(
            rows, ex, model["ai_speed"], m_takeoff._tk_window_speedup(model, cap, comp),
            m_takeoff._TK_AL_HUMAN_HOURS)
        draws = m_takeoff._tk_uplift_draws(0.5)
        part = lambda e: np.mean(tk.coding_labor(cap, e, T, draws, amdahl)
                                 / tk.coding_labor(cap, 0.0, T, draws, amdahl))
        target = 1 - T + T * cap ** e1
        assert part(fit(0.5) - 0.005) < target < part(fit(0.5) + 0.005)
        assert m_takeoff._tk_survey_coding(d_rsi.load_rsi_survey(), ex, cap, copies,
                                    np.array([0.0]), amdahl, T) == m_takeoff._TK_CODING_FIT_MAX

    def test_judgment_reads_the_square_root_of_the_win_odds(self, monkeypatch):
        """Judgment grows as the next-step win odds raised to
        `_TK_ODDS_TO_JUDGMENT` (0.5), so the elasticity is the one a quantity
        growing at the square root of the odds' yearly growth would have —
        and setting the exponent to 1 reads the odds as productivity."""
        assert m_takeoff._TK_ODDS_TO_JUDGMENT == 0.5
        ev = d_rsi.load_rsi_experiments()
        args = (datasets.rsi_dir_frontier_all(), ev, 3.0, 0.6)
        odds_growth = np.exp(m_rsi_evidence._rsi_dir_fit(datasets.rsi_dir_frontier_all())[2] * 365.25)
        assert odds_growth > 1
        fallback = takeoff_model.DEFAULTS["taste_slope"]
        half = m_takeoff._tk_nextstep_taste(*args)
        assert half == m_takeoff._tk_elasticity(np.sqrt(odds_growth), ev, 3.0, 0.6,
                                         fallback)
        _patch_everywhere(monkeypatch, "_TK_ODDS_TO_JUDGMENT", 1.0)
        full = m_takeoff._tk_nextstep_taste(*args)
        assert full == m_takeoff._tk_elasticity(odds_growth, ev, 3.0, 0.6, fallback)
        assert full > half

    def test_experiment_fit_credits_measured_automation_first(self):
        """The automation index's falling human share explains part of the
        experiment growth, leaving less to judgment."""
        ev = d_rsi.load_rsi_experiments()
        g = ev[-1]['mult'] / ev[0]['mult']
        aut = m_takeoff._tk_automation_growth(d_rsi.load_rsi_automation(), ev, 30.0)
        assert aut > 1
        kw = dict(transfer=0.6, coding_slope=0.85, parallel=0.5, substitution=-0.5)
        with_aut = takeoff_model.calibrate_feedback(g, 1.95, 3.38, automation_growth=aut, **kw)
        without = takeoff_model.calibrate_feedback(g, 1.95, 3.38, **kw)
        assert with_aut["quality_slope"] < without["quality_slope"]


def test_coding_dates_pair_with_direction_without_changing_their_distribution():
    """Reassigning the RSI tab's dates keeps them exactly, and puts late dates
    on scenarios slow to hand direction over as strongly as the correlation
    says; among those never ready, on the slowest capability."""
    rng = np.random.default_rng(1)
    onset = np.r_[rng.uniform(0, 3, 1999), np.inf]
    ready = np.r_[rng.uniform(0, 4, 1800), np.full(200, np.inf)]
    capability = rng.standard_normal(2000)
    rank = lambda x: np.argsort(np.argsort(x))
    for corr, lo, hi in ((0.0, -0.1, 0.1), (0.7, 0.55, 0.75), (1.0, 0.999, 1.0)):
        paired = m_takeoff._tk_pair_onset(onset, ready, capability, corr)
        np.testing.assert_array_equal(np.sort(paired), np.sort(onset))
        assert lo <= np.corrcoef(rank(paired), rank(ready))[0, 1] <= hi, corr
    paired = m_takeoff._tk_pair_onset(onset, ready, capability, 1.0)
    never = ~np.isfinite(ready)
    assert np.corrcoef(rank(paired[never]), rank(capability[never]))[0, 1] < -0.999


def test_takeoff_durations_read_in_the_coarsest_fitting_unit():
    end = datetime(2040, 12, 31)
    span = lambda y: m_takeoff._tk_span(y, end)
    assert span(3 / 365.25) == "3 d"
    assert span(-5 / 52) == "-5 wk"
    assert span(0.5) == "6 mo"
    assert span(1.83) == "22 mo"
    assert span(2.5) == "2.5 yr"
    assert span(np.inf) == "not by 2040"


def test_takeoff_card_dates_round_to_the_nearest_month():
    """Jul 29 reads Aug, matching `_tk_in_time`'s rounded months."""
    today = datetime(2026, 11, 10)
    date = lambda d: m_takeoff._tk_date((d - today).days / 365.25, today)
    assert date(datetime(2027, 7, 29)) == "Aug 2027"
    assert date(datetime(2027, 7, 15)) == "Jul 2027"
    assert date(datetime(2027, 12, 20)) == "Jan 2028"
    assert m_takeoff._tk_date(np.inf, today) == "Beyond horizon"

class TestPcPassed:
    """A card whose own series already reached its bar reads "Passed", its
    blend draws on that date, weighed by the reality check."""

    def test_staff_and_code_are_passed_and_dated_by_their_first_reading(self):
        passed = m_pacing._pc_passed()
        staff = f"staff_{m_rsi_evidence._PC_RSI_SURVEY_TARGET_X:.0f}x"
        code = f"code_{d_rsi._RSI_CODE_TARGET:.0f}x"
        assert set(passed) >= {staff, code}
        assert passed[code][0] == min(r['date'] for r in d_rsi.load_rsi_code()
                                      if r['mult'] >= d_rsi._RSI_CODE_TARGET)
        first = min(r['date'] for r in d_rsi.load_rsi_survey()
                    if r['uplift'] >= m_rsi_evidence._PC_RSI_SURVEY_TARGET_X)
        assert passed[staff][0] == first
        # Bars no series has reached stay forecasts, OpenAI's code among them.
        assert f"oai_{code}" not in passed
        assert f"rdauto_{d_rsi._RSI_AUTO_TARGET:.0f}" not in passed

    def test_passed_cards_are_crossings_the_check_weighs(self):
        """Zero weight under the hard cut; under a soft one a passed card keeps
        weight, every kept draw on its passed date, and survives less than any
        forecast card, having put all its mass before today."""
        today = datetime(2026, 11, 6)
        passed = m_pacing._pc_passed()
        _cap, hard, _raw, _notes = m_pacing._pc_milestone_components(
            m_rsi_evidence._RSI_DEFAULTS['rsi_timing'], today, True, 0.0, 400, 'k', 1)
        assert all(hard[slug] == 0.0 for slug in passed)
        cap, soft, raw, _notes = m_pacing._pc_milestone_components(
            m_rsi_evidence._RSI_DEFAULTS['rsi_timing'], today, 0.2, 0.0, 400, 'k', 1)
        by = {c[0]: c for c in cap}
        for slug in passed:
            assert soft[slug] > 0
            _, _, a, d = by[slug]
            assert (d == (passed[slug][0] - a).days).all()
            # Survival is q itself: all its mass is before today.
            assert soft[slug] < min(v for k, v in soft.items()
                                    if k not in passed and k in m_pacing._PC_RSI_WEIGHTS)


class TestTkPaceComparison:
    """Each row's *Points a year* is "numerator vs denominator" of its Ratio."""

    def test_points_column_divides_to_the_ratio(self):
        t = m_takeoff._tk_pace_comparison(m_takeoff._TK_ECI_TODAY)
        for pts, ratio in zip(t["Points a year"], t["Ratio"]):
            num, den = (float(x) for x in pts.split(" vs "))
            # Both points print to one decimal, the ratio from unrounded values.
            q = num / den
            slack = q * (0.05 / num + 0.05 / den) + 0.005
            assert q == pytest.approx(float(ratio.rstrip("×")), abs=slack)

    def test_compute_comes_off_both_numerator_and_denominator(self):
        pts = [tuple(float(x) for x in p.split(" vs "))
               for p in m_takeoff._tk_pace_comparison(m_takeoff._TK_ECI_TODAY)["Points a year"]]
        off = pts[1][0] - pts[2][0]
        assert off > 0 and pts[1][1] - pts[2][1] == pytest.approx(off, abs=0.11)
        assert pts[3][1] == pts[2][1]


class TestTastevalPredictFan:
    def test_median_is_the_papers_curve_and_the_band_brackets_it(self):
        ds = [datetime(2027, 6, 1), datetime(2030, 10, 15)]
        fan = d_rsi._tasteval_predict_fan(ds)
        np.testing.assert_allclose(fan[50], d_rsi._tasteval_predict_mase(ds), atol=1e-6)
        assert (fan[10] < fan[50]).all() and (fan[50] < fan[90]).all()


class TestFanFollowsTrend:
    """The survey, code and direction fans' medians continue their trend lines."""

    def test_start_is_the_fit_and_its_band_reaches_the_reading(self):
        c, sd = d_rsi._fan_start_on_trend(1.0, 2.0, 0.1)
        assert c == 1.0 and c + 1.2816 * sd >= 2.0

    def test_doubling_time_median_is_the_fit(self):
        np.random.seed(0)
        assert np.median(stats._lognormal_around(314.0, 113.0, 1126.0, 20000)) == \
            pytest.approx(314.0, rel=0.03)

    def test_direction_start_is_on_the_fit(self):
        fr = datasets.rsi_dir_frontier_all()
        base, icpt, slope = m_rsi_evidence._rsi_dir_fit(fr)
        c, _ = m_rsi_evidence._rsi_dir_start(fr)
        assert c == pytest.approx(icpt + slope * (fr[-1]['date'] - base).days)


class TestTheme:
    def test_the_app_is_locked_to_the_light_theme(self):
        """Charts are drawn white-on-dark-ink, so the app offers no dark mode:
        `[theme]` with base light and no per-mode section, which is what turns
        Streamlit's appearance toggle off."""
        import tomllib
        from pathlib import Path
        cfg = tomllib.loads(
            (Path(_APP_DIR) / ".streamlit" / "config.toml").read_text())
        assert cfg["theme"]["base"] == "light"
        assert "dark" not in cfg["theme"] and "light" not in cfg["theme"]


class TestEvidenceMathCoding:
    def _chain(self):
        import takeoff_model as tk
        params = dict(tk.DEFAULTS)
        params["coding_slope"] = m_takeoff._TK_DEFAULTS["tk_coding_slope"]
        return m_takeoff._tk_evidence_chain(params)

    def test_coding_step_shows_the_level_its_growth_and_the_amdahl_parts(self):
        """Step 6 says the survey's ×g a year is growth in the speedup, not the
        speedup; spells out the copies term by Amdahl; and its elasticity is
        the one the run uses at the defaults."""
        c = self._chain()
        assert c["cp_after"] / c["cp_before"] == pytest.approx(c["copies_y"])
        assert c["coding_ev"] == pytest.approx(c["coding"], abs=0.005)
        assert c["coding_e1"] < c["coding_ev"]     # uplift below 1 needs a higher slope
        assert c["copies_fit"] < c["copies_y"]
        md = m_takeoff._tk_evidence_math(c)
        assert "is the growth, not the speedup" in md
        assert f"= {c['coding_e1']:.2f}$$" in md and f"$$e = {c['coding_ev']:.2f}$$" in md
        assert f"= {c['cp_before']:.3f}" in md and f"= {c['cp_after']:.3f}" in md
        assert "set in the sidebar" not in md

    def test_every_input_is_derived_or_named_as_a_prior(self):
        """No magic numbers: compute's ECI share is shown as OOM a year times
        points per OOM, the baseline as the fitted climb less it, the
        judgment blend and CES as equations, and every hand-set prior by its
        sidebar name."""
        c = self._chain()
        assert c["hist_oom"] * c["per_oom"] == pytest.approx(c["c_pts"])
        assert c["base_ppy"] - c["c_pts"] == pytest.approx(c["a_pts"])
        assert c["judgment_mean"] == pytest.approx(c["judgment_set"], abs=0.005)
        md = m_takeoff._tk_evidence_math(c)
        assert f"{c['hist_oom']:.3f} \\text{{ OOM a year}} \\times {c['per_oom']:.2f}" in md
        assert f"{c['base_ppy']:.2f} − {c['c_pts']:.2f} = {c['a_pts']:.2f}" in md
        assert "a published figure: Epoch's estimate" in md
        for prior in ("Baseline software doubling time", "Extra AI research output that "
                      "transfers", "Parallelization exponent", "AI speed on automated work",
                      "Labor–compute substitutability", "More AI researchers as algorithms "
                      "improve", "Weight on empirical feedback estimate"):
            assert prior in md, prior
        assert "c['" not in md and "{T:" not in md  # no un-interpolated f-string

    def test_the_labor_todays_pace_implies_runs_step_7_backwards(self):
        """Step 8's labor, put back through the research mean with experiment
        compute at 1, gives today's pace; its raw speedup undoes transfer;
        Cobb-Douglas has its own closed form; past labor's cap there is none."""
        c = self._chain()
        L, rho, par = c["labor_need"], c["substitution"], c["parallel"]
        assert ((L ** (par * rho) + 1) / 2) ** (1 / rho) == pytest.approx(c["pace"])
        assert 1 - c["T"] + c["T"] * c["raw_need"] == pytest.approx(L)
        assert f"= {L:.1f}" in m_takeoff._tk_evidence_math(c)
        assert m_takeoff._tk_pace_labor(1.54, 0.5, 0.0, 0.6)[0] == pytest.approx(1.54 ** 4)
        assert m_takeoff._tk_pace_labor(40.0, 0.5, -0.2, 0.6) == (None, None)

    def test_step_8_sets_openai_survey_beside_the_implied_speedup(self):
        """Step 8 quotes both labs' reports and says where the implied raw
        speedup falls between them."""
        c = self._chain()
        text = m_takeoff._tk_evidence_math(c)
        assert f"~{m_takeoff._OPENAI_SURVEY_X:g}×" in text
        between = m_takeoff._OPENAI_SURVEY_X <= c["raw_need"] <= c["survey_now"]
        assert ("sits between the two labs' reports" in text) == between
        assert ("falls outside both labs' reports" in text) == (not between)

    def test_time_table_sets_openai_beside_its_activities(self):
        """Every mapped activity names a published category; the rest get a
        dash; the cell carries the category's midpoint and 95% interval."""
        names = [a[0] for a in m_takeoff._TK_ACTIVITIES]
        assert set(m_takeoff._OPENAI_ONET_FOR_ACTIVITY) <= set(names)
        assert set(m_takeoff._OPENAI_ONET_FOR_ACTIVITY.values()) == set(m_takeoff._OPENAI_ONET_SUCCESS)
        assert m_takeoff._openai_onet_cell("Writing code") == "Build: 44% (40\u201348%)"
        assert m_takeoff._openai_onet_cell("Review, verification and merging") == "\u2014"

    def test_the_yardstick_multiplies_out_as_shown(self):
        """Step 2's algorithms factor is its own formula to the shown digits,
        and compute times it is the window's effective compute."""
        c = self._chain()
        shown = 2 ** (c["years"] * 12 / c["sw_months"])
        assert round(c["software"], 2) == round(shown, 2)
        assert round(c["compute"] * round(c["software"], 2), 2) == c["cap"]

    def test_staff_and_returns_are_separate_boxes(self):
        """Staff growth feeds human researchers only; returns r feeds harder ideas."""
        c = self._chain()
        dot = m_takeoff._tk_flow_dot({"chain": c, "taste_set": 1.0, "taste_used": 1.0,
                               "coding": c["coding"], "pace_today": c["pace"],
                               "cal_weight": 50.0, "compute_source": "x",
                               "compute_growth": 2.0, "hiring": 30.0, "returns": 1.0})
        assert "pn -> fh" in dot and "pr -> fd" in dot
        assert "pn -> fd" not in dot


class TestChinaTakeoff:
    """Section 5's inputs: China's level today and what it calibrates to."""

    def _cal(self):
        cal = m_takeoff_china._cn_tk_calibration(d_eci._eci_mtime(), m_china_sources._cn_src_mtime())
        assert cal is not None
        return cal

    def test_chinas_level_is_the_scored_anchor_carried_to_today(self):
        """China starts from its scored frontier's anchor alone: within its
        spread, carried to today on the measured slope plus the internal lead,
        so a longer lead starts it higher."""
        cal, today = self._cal(), datetime(2026, 11, 8)
        d, mid, half, name = cal["anchor"]
        obs = cal["ch"]["obs"]
        lvl, slope, src = m_takeoff_china._cn_tk_levels(cal, 300, 42, today, 21.0)
        assert set(src) == {name}
        assert np.all(slope == obs)
        carry = obs * ((today - d).days + 21.0) / 365.25
        assert lvl.min() >= mid - half + carry - 1e-9
        assert lvl.max() <= mid + half + carry + 1e-9
        longer, _s, _src = m_takeoff_china._cn_tk_levels(cal, 300, 42, today, 60.0)
        assert np.all(longer > lvl)

    def test_a_higher_slope_lifts_every_copying_channel_in_proportion(self):
        """Extra slope over the measured is shared by own research,
        distillation and the leak at their measured rates, so the share that
        dries up in a US pause is unchanged; the measured slope lifts none."""
        ch = self._cal()["ch"]
        copied = ch["innovation"] + ch["diffusion"] + ch["distillation"]
        k = m_takeoff_china._cn_tk_lift(ch, np.array([ch["obs"], ch["obs"] + 4.0]))
        assert k[0] == pytest.approx(1.0)
        assert copied * (k[1] - 1.0) == pytest.approx(4.0)
        assert ch["distillation"] * (k[1] - 1.0) > 0.5

    def test_experiments_run_on_the_whole_installed_compute(self):
        """China's experiment compute grows with its total installed stock:
        decelerating from the latest stored year to the projection."""
        cal = self._cal()
        assert 0 < cal["exp_fwd"] < cal["exp_hist"]

    def test_settings_have_defaults_and_parse(self):
        keys = [k for k in m_takeoff._TK_DEFAULTS if k.startswith("tk_cn_")]
        assert len(keys) == 6
        cfg = m_takeoff_china._cn_tk_settings()
        assert cfg["compute"] in m_takeoff_china._CN_TK_COMPUTE_OPTIONS
        assert cfg["leak"] == cfg["jump_leak"] == 1.0 and cfg["theft"] == 0.0
        assert cfg["distill"] == 0.75
        assert cfg["jump_lag"] == 0.5


class TestFracWords:
    """Shares said in words are the nearest everyday fraction, not typed text."""

    def test_nearest_fraction(self):
        assert fmt._frac_words(0.34) == "a third"
        assert fmt._frac_words(0.38) == "two-fifths"
        assert fmt._frac_words(0.52) == "a half"
        assert fmt._frac_words(0.66) == "two-thirds"


def test_concurrent_seeded_blocks_keep_their_streams():
    """Two sessions' seeded blocks in two threads at once each draw exactly their
    own seed's stream (numpy's generator is global), and leave it as found."""
    import threading
    import time

    def expected(seed):
        return np.random.RandomState(seed).random_sample(5)
    got, before = {}, np.random.get_state()[1].copy()

    def run(seed):
        with stats._seeded_rng(seed):
            draws = []
            for _ in range(5):
                draws.append(np.random.random_sample())
                time.sleep(0.01)     # without the lock the other thread draws here
            got[seed] = np.array(draws)
    threads = [threading.Thread(target=run, args=(s,)) for s in (1, 2)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    for seed in (1, 2):
        np.testing.assert_array_equal(got[seed], expected(seed))
    np.testing.assert_array_equal(np.random.get_state()[1], before)


# Builds the TestFigMemo charts ran: a global, since a closed-over list
# would be part of the key.
_MEMO_CALLS = []


class TestCodeChangeClearsCaches:
    """A push rerun in the same process drops every process-wide cache, since a
    cache_data key misses changes in the functions the cached one calls."""

    def _run(self, monkeypatch, seen, digest):
        cleared = []
        monkeypatch.setattr(_fake_st, "cache_data",
                            types.SimpleNamespace(clear=lambda: cleared.append(1)),
                            raising=False)
        memo = {"fig": 1}
        tr_app._drop_caches_if_code_changed(digest, seen, memo)
        return cleared, memo

    def test_first_run_and_same_code_keep_the_caches(self, monkeypatch):
        seen = types.SimpleNamespace()
        assert self._run(monkeypatch, seen, "a") == ([], {"fig": 1})
        assert self._run(monkeypatch, seen, "a") == ([], {"fig": 1})

    def test_changed_code_clears_both(self, monkeypatch):
        seen = types.SimpleNamespace(digest="old")
        assert self._run(monkeypatch, seen, "new") == ([1], {})
        assert seen.digest == "new"


class TestFigMemo:
    """`_fig_memo` builds a figure once per input and replays its draws."""

    def setup_method(self):
        fig_memo._FIG_MEMO.clear()
        _MEMO_CALLS.clear()

    def test_a_hit_returns_the_figure_and_leaves_the_stream_as_a_miss_does(self):
        def chart(level):
            def _build():
                _MEMO_CALLS.append(level)
                return {"y": level + np.random.normal(size=3)}
            return fig_memo._fig_memo(_build)
        np.random.seed(5)
        first = chart(1.0)
        after_miss = np.random.random_sample()
        np.random.seed(5)
        again = chart(1.0)
        after_hit = np.random.random_sample()
        assert again is first and _MEMO_CALLS == [1.0]
        assert after_hit == after_miss

    def test_any_change_in_input_today_or_stream_rebuilds(self):
        def chart(level):
            def _build():
                _MEMO_CALLS.append(level)
                return {"y": level}
            return fig_memo._fig_memo(_build)
        np.random.seed(5)
        chart(1.0)
        chart(2.0)                       # a closed-over value
        np.random.seed(6)
        chart(1.0)                       # numpy's global state
        _fake_st.session_state[today_forward._TODAY_FWD_KEY] = True
        try:
            np.random.seed(5)
            chart(1.0)                   # the today-forward toggle
        finally:
            _fake_st.session_state.pop(today_forward._TODAY_FWD_KEY)
        assert _MEMO_CALLS == [1.0, 2.0, 1.0, 1.0]

    def test_a_nested_helper_is_keyed_by_its_own_inputs(self):
        def chart(scale):
            def helper(v):
                return v * scale
            def _build():
                return {"y": helper(1.0)}
            return fig_memo._fig_memo(_build)
        assert chart(2.0)["y"] == 2.0 and chart(3.0)["y"] == 3.0

    def test_an_unhashable_input_builds_every_time(self):
        lock = __import__("threading").Lock()
        def _build():
            _MEMO_CALLS.append(lock)
            return {}
        fig_memo._fig_memo(_build)
        fig_memo._fig_memo(_build)
        assert len(_MEMO_CALLS) == 2

    def test_no_builder_reaches_unkeyed_session_state(self):
        """Every `_build` handed to `_fig_memo`, and every helper it calls,
        reads session state only by a key in `_FIG_MEMO_STATE` (or the
        today-forward toggle, also keyed)."""
        import ast
        from pathlib import Path
        tree = _app_tree()
        defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        keyed = set(fig_memo._FIG_MEMO_STATE) | {today_forward._TODAY_FWD_KEY}

        def key_of(node, fn):
            if isinstance(node, ast.Constant):
                return node.value
            if isinstance(node, ast.Name):           # a local, else a constant
                local = next((a.value for a in ast.walk(defs[fn]) if isinstance(a, ast.Assign)
                              and any(isinstance(t, ast.Name) and t.id == node.id
                                      for t in a.targets)), None)
                return key_of(local, fn) if local is not None else dict(_app_names()).get(node.id)
            if isinstance(node, ast.JoinedStr):      # f"{country}_ship_lag": both
                tail = "".join(v.value for v in node.values if isinstance(v, ast.Constant))
                both = {"us" + tail, "cn" + tail}
                return "us" + tail if both <= keyed else None

        def unkeyed(fn, seen):
            if fn in seen or fn not in defs:
                return None
            seen.add(fn)
            for n in ast.walk(defs[fn]):
                if isinstance(n, ast.Attribute) and n.attr in ("session_state", "query_params"):
                    parent = next((p for p in ast.walk(defs[fn])
                                   for c in ast.iter_child_nodes(p) if c is n), None)
                    call = next((p for p in ast.walk(defs[fn]) if isinstance(p, ast.Call)
                                 and p.func is parent), None)
                    if not (n.attr == "session_state" and isinstance(parent, ast.Attribute)
                            and parent.attr == "get" and call is not None
                            and key_of(call.args[0], fn) in keyed):
                        return [fn, n.lineno]
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                    trail = unkeyed(n.func.id, seen)
                    if trail:
                        return [fn] + trail
            return None
        builders = [n for n in ast.walk(tree)
                    if isinstance(n, ast.FunctionDef) and n.name == "_build"]
        assert len(builders) >= 11
        for b in builders:
            defs["_build"] = b
            assert unkeyed("_build", set()) is None, f"line {b.lineno}: {unkeyed('_build', set())}"

    def test_no_builder_reads_data(self):
        """No `_build`, nor any helper it calls, reads a data file or this run's
        datasets: the memo lives on `takeoff_model` and outlives a data push, so
        data is read before the builder, where the key sees it."""
        import ast
        tree = _app_tree()
        defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}

        def reads(fn, seen):
            if fn in seen or fn not in defs:
                return None
            seen.add(fn)
            for n in ast.walk(defs[fn]):
                if isinstance(n, ast.Name) and n.id in ("datasets", "run_state"):
                    return [fn, n.id]
                if isinstance(n, ast.Call):
                    f = n.func
                    name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", None)
                    if name and (name.startswith("load_") or name in ("data_path", "open")):
                        return [fn, name]
                    trail = reads(name, seen) if name else None
                    if trail:
                        return [fn] + trail
            return None
        builders = [n for n in ast.walk(tree)
                    if isinstance(n, ast.FunctionDef) and n.name == "_build"]
        assert len(builders) >= 11
        for b in builders:
            defs["_build"] = b
            assert reads("_build", set()) is None, f"line {b.lineno}: {reads('_build', set())}"


class TestTakeoffInbound:
    def test_each_us_scenario_takes_its_china_twins_new_ideas_late(self):
        """`_tk_inbound`: a paired US row takes its twin's jumps, an unpaired
        row its neighbour's below, the lag later, at the share of the
        part not shared with the US (1 - jump_corr)."""
        times = np.array([[0.2, np.inf], [1.0, 2.0]])
        sizes = np.array([[2.3, 4.6], [3.0, 2.5]])
        cn = {"jumps": (times, sizes), "rows": np.array([0, 2])}
        t, s = m_takeoff._tk_inbound(cn, 4, {"jump_corr": 0.3}, 0.5, lag=0.25)
        np.testing.assert_allclose(t, times[[0, 0, 1, 1]] + 0.25)
        np.testing.assert_allclose(s, [[2.3 * 0.35, 0], [2.3 * 0.35, 0],
                                       [3.0 * 0.35, 2.5 * 0.35], [3.0 * 0.35, 2.5 * 0.35]])

    def test_a_research_pause_holds_china_breakthroughs_until_it_ends(self):
        """`_tk_inbound(pause=...)`: a breakthrough due before the pause starts
        or found after it ends keeps its lag; the ones found before the end
        and due after the start land over the lag after the end, in the
        order found (never, for good)."""
        times = np.array([[0.1, 0.4, 1.0, 2.5]])
        cn = {"jumps": (times, np.ones_like(times)), "rows": np.array([0])}
        t, _ = m_takeoff._tk_inbound(cn, 1, {"jump_corr": 0.0}, 1.0, lag=0.25,
                                     pause=(0.5, 2.0))
        np.testing.assert_allclose(t, [[0.35, 2.0, 2.0 + 0.25 / 3, 2.75]])
        t, _ = m_takeoff._tk_inbound(cn, 1, {"jump_corr": 0.0}, 1.0, lag=0.25,
                                     pause=(0.5, None))
        assert t[0, 0] == 0.35 and np.all(np.isinf(t[0, 1:]))


class TestInferenceTier:
    """OpenAI's Pro models are a released model with more inference compute:
    paces and acceleration leave them out, Gemini's main-tier Pro stays."""

    def test_only_openais_pro_models_count(self):
        tier = m_eci._eci_is_inference_tier
        assert tier({'version': 'GPT-5.2 Pro', 'organization': 'OpenAI'})
        assert tier({'version': 'o3-pro', 'organization': 'OpenAI'})
        assert not tier({'version': 'GPT-5.2', 'organization': 'OpenAI'})
        assert not tier({'version': 'Gemini 3 Pro', 'organization': 'Google DeepMind'})
        assert not tier({'version': 'Kimi K3.1 Pro', 'organization': 'Moonshot'})

    def test_the_pace_frontier_drops_them_and_lowers_the_baseline(self):
        names = {m['version'] for m in m_eci._eci_pace_frontier("US best")}
        assert not any(m_eci._eci_is_inference_tier(m)
                       for m in m_eci._eci_pace_models("US best"))
        assert "GPT-5.2" in names and "GPT-5.2 Pro" not in names
        assert "GPT-5.2 Pro" not in {r['name'] for r in m_eci._tk_trained_frontier()}


class TestLabAccel:
    """Lab Acceleration: each lab's latest model against its earlier trend."""

    def test_series_start_at_the_first_near_frontier_model(self):
        """Google's Gemma 7B, 22 points behind in Feb 2024, is catch-up, not pace."""
        google = m_lab_accel._la_series("Google")
        assert google[0]['name'].startswith("Gemini 1.5 Pro")
        assert not any("Gemma" in m['name'] for m in google)

    def test_anthropic_and_openai_are_outside_their_ranges(self):
        """GPT-6.3 Astra and GPT-Ada (Dec 2026) took OpenAI past its range."""
        rows = {r['lab']: r['trend'] for r in m_lab_accel._la_rows()}
        a = rows['Anthropic']
        for r in (a, rows['OpenAI']):
            assert r['outside'] and r['months'] > r['months_hi'] > 0
        assert a['new_rate'] == pytest.approx(a['rate'] + a['gap'], abs=1e-9)
        assert a['rate_lo'] < a['rate'] < a['rate_hi']
        assert not rows['Google']['outside']

    def test_openai_trend_leaves_out_pro_models(self):
        openai = m_lab_accel._la_series("OpenAI")
        assert not any(n['name'].endswith(" Pro") or n['name'].endswith("-pro")
                       for n in openai)

    def test_internal_series_reaches_the_newest_internal_model(self):
        s = m_lab_accel._la_anthropic_internal()
        assert s[-1]['internal'] and "Model 7" in s[-1]['name']
        assert m_lab_accel._la_pace(s)['ratio'] > m_lab_accel._la_pace(
            m_lab_accel._la_series("Anthropic"))['ratio']

    def test_at_release_only_labs_with_their_own_dates_move(self):
        """Anthropic's and OpenAI's models have their own training-finish dates;
        every other model's is release less one lag, so its lab's gap is the
        same at release."""
        tr = {r['lab']: r['trend'] for r in m_lab_accel._la_rows()}
        rel = {r['lab']: r['trend'] for r in m_lab_accel._la_rows(trained=False)}
        for lab in ("Google", "DeepSeek"):
            assert rel[lab]['months'] == pytest.approx(tr[lab]['months'], abs=0.05)
        for lab in ("Anthropic", "OpenAI"):
            assert rel[lab]['months'] < tr[lab]['months']
