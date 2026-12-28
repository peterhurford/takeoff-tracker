"""
Integration tests for visualize_projection.py using Streamlit's AppTest.

These run the actual Streamlit app in a headless runtime, catching issues
that unit tests with a fake Streamlit module cannot (e.g., type mismatches
in number_input, missing session state keys, widget rendering errors).

Run: pytest test_integration.py -v
"""

import numpy as np
import pytest
from datetime import date, datetime, timedelta
import base64
import json
import re
from itertools import combinations
from unittest.mock import patch
from tracker.config import N_SAMPLES
from tracker.dates import _pc_add_months
from tracker.fmt import _pc_span
from tracker.tab_names import _SLUG_FOR_TAB
from tracker.data.eci import load_eci_frontier
from tracker.models.eci import _ECI_COMPANIES, _ECI_FRONTIER_LABEL
from tracker.models.pacing import _PC_PAUSE_MO_MAX, _pc_pause_default_mo
from tracker import captions
from tracker import datasets
from tracker import dates as tr_dates
from tracker import fmt
from tracker import tab_names
from tracker import widgets
from tracker.data import datacenters as d_datacenters
from tracker.data import eci as d_eci
from tracker.data import revenue as d_revenue
from tracker.data import rsi as d_rsi
from tracker.models import china as m_china
from tracker.models import china_sources as m_china_sources
from tracker.models import datacenters as m_datacenters
from tracker.models import eci as m_eci
from tracker.models import pacing as m_pacing
from tracker.models import rsi_evidence as m_rsi_evidence
from tracker.models import takeoff as m_takeoff
from tracker.models import takeoff_china as m_takeoff_china
from tracker.models import world_compute as m_world_compute
from tracker.tabs import eci as t_eci
from tracker.tabs import metr as t_metr
from tracker.tabs import revenue as t_revenue
from tracker.tabs import rli as t_rli
from streamlit.testing.v1 import AppTest

SCRIPT = "visualize_projection.py"
# A hang guard, not a speed test: a Takeoff rerun runs the US and China's
# takeoff models, and the suite runs on every core at once.
TIMEOUT = 60


def _qp(at, key):
    """A query param's values as a list: AppTest returned a list before
    Streamlit 1.66 and returns a bare string from it."""
    v = at.query_params[key]
    return v if isinstance(v, list) else [v]


def _fresh_app():
    """Create a fresh AppTest instance."""
    return AppTest.from_file(SCRIPT, default_timeout=TIMEOUT)


def _assert_no_error(at, context):
    """Assert the app ran without exceptions."""
    excs = list(at.exception)
    assert not excs, f"{context}: {excs[0]}"


def _has_widget(at, widget_type, key):
    """Check if a widget with the given key exists (rendered on the page)."""
    try:
        getattr(at, widget_type)(key=key)
        return True
    except (KeyError, IndexError):
        return False


def vp_fit_ppy():
    """The public US-best ECI line's fitted points a year, Takeoff's rate
    before `tk_eci_today` set it."""
    import takeoff_model
    return m_takeoff._tk_eci_scale(takeoff_model.DEFAULTS)[2]


def vp_pace_today():
    """Today's research pace, by the model's definition, at the default
    `tk_eci_today`, as `_tk_run` rounds it."""
    import takeoff_model
    return round(m_takeoff._tk_eci_today_pace(takeoff_model.DEFAULTS, m_takeoff._tk_hist_compute_rate(),
                                       m_takeoff._TK_ECI_TODAY), 2)


def _rsi_cdf_index(at):
    """Position of the RSI projection's CDF, the evidence half's last chart."""
    import json
    specs = [json.loads(el.proto.spec) for el in at.get("plotly_chart")]
    return next(i for i, sp in enumerate(specs)
                if ((sp["layout"].get("yaxis") or {}).get("title") or {}).get("text")
                == "Chance crossed by then")


def _evidence_end_index(at):
    """Position of METR's AECI chart, the evidence half's last chart."""
    import json
    specs = [json.loads(el.proto.spec) for el in at.get("plotly_chart")]
    return next(i for i, sp in enumerate(specs)
                if ((sp["layout"].get("yaxis") or {}).get("title") or {}).get("text")
                == "Capabilities index (AECI or ECI)")


def _tk_charts(at):
    """The takeoff model's own charts, after the RSI evidence above them."""
    return at.get("plotly_chart")[_evidence_end_index(at) + 1:]


def _span_mo(text):
    """Months from a Pacing span, which reads "8.3 mo" or "1.3 yr"."""
    v = float(re.search(r"[\d.]+", str(text)).group(0))
    return v * 12 if "yr" in str(text) else v


def _switch_tab(at, tab_name):
    """Switch to a tab and run."""
    [r for r in at.radio if r.label == "Tab"][0].set_value(tab_name).run()
    _assert_no_error(at, f"switch to {tab_name}")


def _plan(at, run=True, **fields):
    """Set the Pacing plan to one phase: `fields` over the current phase 1,
    else over a phase at no pacing from `_pc_pause_default_mo()` with no
    end (as a preset adds it), its kind the one whose setting `fields`
    names. Runs unless `run` is False."""
    ss = at.session_state
    kind = next((k for k, fs in (("pace", ("pace",)), ("cut", ("cut",)), ("share", ("share",)),
                                 ("realloc", m_pacing._PC_USES), ("ban", ("ban",)),
                                 ("lag", ("lag",)))
                 if any(f in fields for f in fs)), None)
    if kind:
        fields["kind"] = kind
    if "pc_win_n" in ss and ss["pc_win_n"]:
        ph = {f: ss[f"pc_win1_{f}"] for f in m_pacing._PC_PHASE_FIELDS}
    else:
        ph = dict(kind="pace", pace=100, cut=2, share=25.0, rdshare=66.0,
                  start=m_pacing._pc_pause_default_mo(),
                  end=m_pacing._PC_PAUSE_MO_MAX, ban=1, ai=0, capeci=185, lift=0, lag=6.0,
                  **{u: 100 for u in m_pacing._PC_USES})
    ph.update(fields)
    ss["pc_win_n"] = 1
    for f, v in ph.items():
        ss[f"pc_win1_{f}"] = v
    return at.run() if run else at


def _phases(at, *phases):
    """Set the Pacing plan to `phases`, each a `m_pacing._pc_phase` dict,
    and run."""
    ss = at.session_state
    ss["pc_win_n"] = len(phases)
    for i, ph in enumerate(phases, 1):
        for f, v in ph.items():
            ss[f"pc_win{i}_{f}"] = v
    return at.run()


# A shared link to the Pacing pause preset: one phase at 0% with no end.
_PAUSE_URL = {"pc_win_n": "1", "pc_win1_pace": "0",
              "pc_win1_end": str(_PC_PAUSE_MO_MAX)}


def _pause_mo(at):
    """The pacing month: phase 1's start (the tests set one phase), 0 with none."""
    ss = at.session_state
    return ss["pc_win1_start"] if "pc_win_n" in ss and ss["pc_win_n"] else 0


# ===========================================================================
# Non-default projection bases render without error
# ===========================================================================

class TestNonDefaultProjectionBases:
    """Switching to a non-default projection basis or entity renders OK.
    Default bases are covered by TestDefaultValues; Piecewise → Linear by
    TestModeSwitchingBehavior."""

    @pytest.mark.parametrize("tab,kind,key,value", [
        ("ECI", "radio", "eci_proj_basis", "Superexponential"),
        # [US best, China best]: project China against the US trend.
        ("ECI", "selectbox", "eci_entity_b", "China best"),
        # A non-default primary entity with no comparison renders alone.
        ("ECI", "selectbox", "eci_entity_a", "DeepSeek"),
        ("Remote Labor Index", "radio", "rli_proj_basis",
         "Superexponential (logit)"),
        ("Employment", "radio", "emp_proj_basis", "Piecewise linear (logit)"),
        ("Employment", "radio", "emp_proj_basis", "Superexponential (logit)"),
    ])
    def test_renders(self, tab, kind, key, value):
        at = _fresh_app()
        at.run()
        _switch_tab(at, tab)
        getattr(at, kind)(key=key).set_value(value).run()
        _assert_no_error(at, f"{tab} / {key}={value}")


class TestAsOfRederivesCi:
    """The CI inputs' defaults are fitted at the *Project as of* vantage point,
    so switching it in a session gives what a fresh session there gives."""

    @pytest.mark.parametrize("tab,key", [
        ("metr", "_proj_as_of"), ("eci", "_eci_proj_as_of"), ("rli", "_rli_proj_as_of"),
        ("revenue", "rev_proj_as_of")])
    def test_switch_matches_fresh_session(self, tab, key):
        def snapshot(at):
            nums = {w.key: w.value for kind in ("number_input", "slider")
                    for w in at.sidebar.get(kind)}
            return nums, [(m.label, m.value) for m in at.metric][:3]

        at = _fresh_app()
        at.query_params["tab"] = tab
        at.run()
        opts = at.selectbox(key=key).options
        target = opts[len(opts) // 2]
        at.selectbox(key=key).set_value(target).run()
        _assert_no_error(at, f"{tab} / as of {target}")
        fresh = _fresh_app()
        fresh.query_params["tab"] = tab
        fresh.session_state[key] = target
        if tab == "eci":  # else ECI's first run clears the vantage point as a new entity
            fresh.session_state["_eci_data_key"] = at.session_state["_eci_data_key"]
        fresh.run()
        assert snapshot(at) == snapshot(fresh)


class TestMetrPostGpt4o:
    """*GPT-4o+ only* fits from GPT-4o, so *Project as of* offers no earlier
    model while it is on, and an earlier one already chosen falls back to the
    latest."""

    def _app(self):
        at = _fresh_app()
        at.query_params["tab"] = "metr"
        at.run()
        return at

    def test_linear_defaults_fit_the_gpt4o_window(self):
        """The doubling-time CI defaults come from the window the trend is fit
        to, and re-derive when *GPT-4o+ only* flips."""
        def expected(start):
            fr = datasets.frontier_all()[start:]
            base = datasets.frontier_all()[0]['date']
            days = np.array([(m['date'] - base).days for m in fr], dtype=float)
            vals = np.array([np.log2(m['p50_min']) for m in fr])
            dt = round(1.0 / np.polyfit(days, vals, 1)[0])
            return max(10, int(round(dt / 2))), int(round(dt * 2))

        def shown(at):
            return (at.number_input(key="custom_dt_lo").value,
                    at.number_input(key="custom_dt_hi").value)
        at = _fresh_app()
        at.query_params["tab"] = "metr"
        at.query_params["metr_proj_basis"] = "Linear"
        at.run()
        _assert_no_error(at, "METR / Linear")
        assert shown(at) == expected(datasets.gpt4o_idx())
        at.toggle(key="post_gpt4o").set_value(False).run()
        assert shown(at) == expected(0)

    def test_as_of_options_start_at_gpt4o(self):
        at = self._app()
        at.toggle(key="post_gpt4o").set_value(True).run()
        _assert_no_error(at, "METR / GPT-4o+ only")
        opts = at.selectbox(key="_proj_as_of").options
        assert opts[0] == datasets.frontier_names()[datasets.gpt4o_idx()]

    def test_an_earlier_as_of_then_gpt4o_only_renders(self):
        at = self._app()
        at.toggle(key="post_gpt4o").set_value(False).run()
        at.selectbox(key="_proj_as_of").set_value(datasets.frontier_names()[1]).run()
        at.toggle(key="post_gpt4o").set_value(True).run()
        _assert_no_error(at, "METR / early as-of, GPT-4o+ only")
        assert at.selectbox(key="_proj_as_of").value == datasets.frontier_names()[-1]

    def test_default_view_ends_eight_months_past_today(self):
        """The default end year's chart stops `_VIEW_MONTHS_AHEAD` months out
        with the y-axis under the 90% band's top; another *Project through*
        year shows it whole."""
        import json

        def layout(at):
            return json.loads(at.get("plotly_chart")[0].proto.spec)["layout"]
        at = self._app()
        year = t_metr._METR_DEFAULTS["metr_end_year"]
        lay = layout(at)
        cut = widgets._default_view_end(year, year, datetime(year, 12, 31), datetime(2000, 1, 1))
        assert cut.day == 1 and 210 < (cut - datetime.now()).days < 250
        assert lay["xaxis"]["range"][1].startswith(cut.strftime("%Y-%m-%d"))
        spec = json.loads(at.get("plotly_chart")[0].proto.spec)
        fan_top = max(max(tr["y"]) for tr in spec["data"]
                      if tr.get("fill") or tr.get("name") == "90% CI")
        assert lay["yaxis"]["range"][1] < fan_top
        other = [y for y in at.radio(key="metr_end_year").options if int(y) != year][-1]
        at.radio(key="metr_end_year").set_value(type(year)(other)).run()
        assert layout(at)["xaxis"]["range"][1] > f"{other}-12-31"


# ===========================================================================
# Mode switching: Linear vs Piecewise produce different widgets and output
# ===========================================================================

class TestDefaultTab:
    """With no ?tab= the app opens on Takeoff (`_DEFAULT_TAB`) and keeps the URL
    bare; ECI, no longer the default, gets ?tab=eci."""

    def test_bare_url_opens_on_takeoff(self):
        at = _fresh_app().run()
        _assert_no_error(at, "bare URL")
        assert [r for r in at.radio if r.label == "Tab"][0].value == "Takeoff"
        # Nothing at all: the multiplication slider's computed start stays out too.
        assert not list(at.query_params.keys())

    def test_moving_the_multiplication_slider_writes_it(self):
        at = _fresh_app().run()
        at.select_slider(key="tk_mult_at").set_value("Today").run()
        _assert_no_error(at, "tk_mult_at=Today")
        assert _qp(at, "tk_mult_at") == ["Today"]

    def test_the_multiplication_slider_reruns_only_its_fragment(self):
        """The multiplication block is the tab's one fragment, so its slider
        reruns that block alone, and the slider still writes the URL
        (`test_moving_the_multiplication_slider_writes_it`). AppTest reruns the
        whole script, so the speed itself is checked in a browser."""
        at = _fresh_app().run()
        assert len(at._fragment_storage._fragments) == 1
        at.select_slider(key="tk_mult_at").set_value("Today").run()
        _assert_no_error(at, "tk_mult_at=Today")
        assert len(at._fragment_storage._fragments) == 1

    def test_eci_gets_its_slug_in_the_url(self):
        at = _fresh_app().run()
        _switch_tab(at, "ECI")
        assert _qp(at, "tab") == ["eci"]

    def test_a_first_load_of_another_tab_clears_its_loading_pill(self):
        """A deep link to any other tab leaves no loading bar behind, on the
        first run (the pill) or the next (no bar at all)."""
        for slug in ("china", "thresholds"):
            at = _fresh_app()
            at.query_params["tab"] = slug
            at.run()
            _assert_no_error(at, f"first load ?tab={slug}")
            assert not at.get("progress"), slug
            assert at.session_state["_vp_booted"]
            at.run()
            assert not at.get("progress"), slug


def _in_order(node):
    """Every element under `node` in render order, containers before their contents."""
    kids = getattr(node, "children", None)
    if isinstance(kids, dict) and kids:
        if node.type == "expander":
            yield node
        for k in sorted(kids):
            yield from _in_order(kids[k])
    else:
        yield node


class TestTabTopOrder:
    """Every tab but Takeoff and Pacing (whose orders are deliberate, see their
    docs/ records) opens on its label, a lead that asks the tab's question, its
    headline cards, the main chart, then any *How to read this* notes."""

    _CARDS = {"ECI", "Remote Labor Index", "METR Horizon", "Employment", "China",
              "Release Lag", "Lab Acceleration"}

    @pytest.mark.parametrize("tab", [t for t in _SLUG_FOR_TAB
                                     if t not in ("Takeoff", "Pacing")])
    def test_title_lead_cards_chart_then_notes(self, tab):
        at = _fresh_app()
        at.query_params["tab"] = _SLUG_FOR_TAB[tab]
        at.run()
        _assert_no_error(at, tab)
        els = list(_in_order(at.main))
        types = [e.type for e in els]
        h = types.index("header")
        assert els[h].value == tab_names._TAB_LABEL.get(tab, tab)
        lead = els[h + 2]
        assert lead.type == "markdown" and lead.value.startswith("**")
        assert "?" in lead.value.split("**")[1]
        chart = types.index("plotly_chart")
        if tab in self._CARDS:
            assert h < types.index("metric") < chart
        how = [i for i, e in enumerate(els)
               if e.type == "expander" and e.label == "How to read this"]
        assert all(i > chart for i in how)

    # A caveat or legend each tab must show without a click: (tab, phrase).
    _VISIBLE = [("Revenue", "how fast growth slows is a judgment"),
                ("Employment", "incomplete, not final"),
                ("Frontier Thresholds", "not equivalent risk levels"),
                ("Data Centers", "Scope: AI labs")]

    @pytest.mark.parametrize("tab,phrase", _VISIBLE)
    def test_warnings_and_legends_stay_out_of_the_expander(self, tab, phrase):
        """*How to read this* is collapsed, so it holds method notes only."""
        at = _fresh_app()
        at.query_params["tab"] = _SLUG_FOR_TAB[tab]
        at.run()
        _assert_no_error(at, tab)
        texts = lambda block: [str(e.value) for e in
                               list(block.warning) + list(block.caption)
                               + list(block.markdown)]
        assert any(phrase in t for t in texts(at.main))
        for ex in at.main.expander:
            assert not list(ex.warning), ex.label
            if ex.label == "How to read this":
                assert not any(phrase in t for t in texts(ex))

    @pytest.mark.parametrize("tab", list(_SLUG_FOR_TAB))
    def test_data_through_sits_under_the_title(self, tab):
        """Every tab's title carries a *Data through* line computed from its
        loaded data; with several sources it is the oldest of their newest
        dates, each source's own date in its footnote."""
        at = _fresh_app()
        at.query_params["tab"] = _SLUG_FOR_TAB[tab]
        at.run()
        _assert_no_error(at, tab)
        els = list(_in_order(at.main))
        h = [e.type for e in els].index("header")
        line = els[h + 1]
        assert line.type == "caption" and line.value.startswith("Data through ")
        if tab == "ECI":
            assert line.value == "Data through " + tr_dates._fmt_day(
                captions._newest(m["date"] for m in datasets.eci_all()))
        if tab == "Revenue":
            newest = [captions._newest(d_revenue._parse_revenue(t)[0])
                      for t in (d_revenue._OPENAI_REVENUE, d_revenue._ANTHROPIC_REVENUE)]
            assert tr_dates._fmt_day(min(newest)) in line.value
            assert all(f"{n}, " in line.value for n in ("OpenAI", "Anthropic", "Chinese labs"))


class TestConsistentFormats:
    """Cards, tables and captions share one duration format (months below 24,
    then years), print multipliers with "×", and print a zero interval bound
    as "<1 d"."""

    def test_the_formatters(self):
        assert fmt._pc_span(15.5) == "15.5 mo"
        assert fmt._pc_span(30) == "2.5 yr"
        assert fmt._pc_span(23.96, 0) == "2.0 yr"
        end = datetime(2030, 1, 1)
        assert m_takeoff._tk_span_bound(0.0, end) == "<1 d"
        assert m_takeoff._tk_span_bound(0.0, end) != m_takeoff._tk_span(0.0, end)

    @pytest.mark.parametrize("tab", list(_SLUG_FOR_TAB))
    def test_no_long_months_and_no_x_multipliers(self, tab):
        import re
        at = _fresh_app()
        at.query_params["tab"] = _SLUG_FOR_TAB[tab]
        at.run()
        _assert_no_error(at, tab)
        texts = [str(m.label) for m in at.metric] + [str(m.value) for m in at.metric]
        texts += [c.value for c in at.caption]
        for t in at.table:
            df = t.value
            texts += [str(c) for c in df.columns]
            texts += [str(v) for v in df.to_numpy().ravel()]
        for s in texts:
            for n in re.findall(r"(\d+(?:\.\d+)?) mo\b", s):
                assert float(n) < 24, f"{tab}: {s!r} should read in years"
            assert not re.search(r"\b\d+(?:\.\d+)?x\b", s), f"{tab}: {s!r} wants ×"
            assert not re.search(r"[(–-] ?0 d\b", s), f"{tab}: {s!r} wants <1 d"

    def test_revenue_chart_has_no_blank_top_margin(self):
        at = _fresh_app()
        at.query_params["tab"] = "revenue"
        at.run()
        _assert_no_error(at, "Revenue")
        spec = json.loads(at.get("plotly_chart")[0].proto.spec)
        assert spec["layout"]["margin"]["t"] <= 50


class TestLabAccelTab:
    def test_it_opens_from_more_and_dates_each_lab_against_its_trend(self):
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Lab Acceleration")
        _assert_no_error(at, "Lab Acceleration")
        assert _qp(at, "tab") == ["labs"]
        labels = [str(m.label) for m in at.metric]
        assert "Furthest ahead of trend" in labels
        trend = next(t.value for t in at.table if "Gap, months" in t.value.columns)
        assert {"Anthropic", "OpenAI", "Google"} <= set(trend["Lab"])
        pace = next(t.value for t in at.table if "Now ÷ US average" in t.value.columns)
        assert "Anthropic, internal models included" in set(pace["Lab"])
        from tracker.captions import _heading_anchor
        race = f"?tab=takeoff&to={_heading_anchor('Anthropic vs OpenAI on ECI')}"
        assert any(race in m.value for m in at.markdown)


class TestReleaseLagTab:
    def test_it_shows_both_labs_leads_and_waits(self):
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Release Lag")
        _assert_no_error(at, "Release Lag")
        labels = [str(m.label) for m in at.metric]
        assert {"Lead over any US release", "Anthropic's lead over its own",
                "OpenAI's lead over its own"} <= set(labels)
        inner = next(t.value for t in at.table if "Internal model" in t.value.columns)
        rows = inner.set_index("Internal model")
        assert {"Gacrux", "Model 7"} <= set(rows.index)
        assert rows.loc["Model 3", "Matched on"] == "Lab's statement"
        assert rows.loc["Gacrux", "Matched on"] == "Score"
        assert rows.loc["Gacrux", "Maps to (ECI)"].startswith("GPT-Ada (")
        waits = next(t.value for t in at.table if "Release" in t.value.columns)
        assert set(waits["Lab"]) == {"OpenAI", "Anthropic"}
        row = waits[waits["Release"] == "Claude Fable 5.2 (internally Model 3 Early)"].iloc[0]
        assert int(row["Days, training to release (est.)"]) == 75
        assert _qp(at, "tab") == ["releaselag"]
        for view, own, other in (("OpenAI", "Gacrux", "Model 7"), ("Anthropic", "Model 7", "Gacrux")):
            at.radio(key="rl_view").set_value(view).run()
            _assert_no_error(at, f"Release Lag / {view}")
            for chart in at.get("plotly_chart")[:2]:     # the mapping, then the frontiers
                assert own in chart.proto.spec and other not in chart.proto.spec

    def test_frontiers_chart_carries_its_gap_hover(self):
        """The trained and released lines ride on the chart for the gap bars
        (`_render_gap_hover`): the trained line never below the released."""
        import json
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Release Lag")
        g = next(json.loads(c.proto.spec)["layout"]["meta"]["vpGap"]
                 for c in at.get("plotly_chart") if "vpGap" in c.proto.spec)
        assert len(g["top"]) > 10 and len(g["bottom"]) > 10
        for x, y in g["bottom"]:
            above = [ty for tx, ty in g["top"] if tx <= x]
            assert above and max(above) >= y - 1e-6


@pytest.mark.parametrize("tab", ["ECI", "METR Horizon", "Remote Labor Index", "Employment", "Revenue"])
def test_projection_charts_hover_one_dot_or_line(tab):
    """A projection chart hovers the dot or line under the pointer, and no
    trend line's hover marker is as small as a model's, which would hide it."""
    at = _fresh_app()
    at.run()
    _switch_tab(at, tab)
    spec = next(sp for sp in (json.loads(c.proto.spec) for c in at.get("plotly_chart"))
                if sp["layout"].get("height") == (600 if tab == "Revenue" else 650))
    assert spec["layout"]["hovermode"] == "closest"
    size = lambda mode: [d["marker"]["size"] for d in spec["data"]
                         if d.get("hoverinfo") != "skip" and d.get("mode", "").startswith(mode)]
    if tab != "Employment":   # its one line has no models on it
        assert min(size("lines+markers")) > max(size("markers"))


class TestEciTab:
    """The ECI tab carries the old ECI Company Gap tab: a leaderboard, the
    projection, then the subject's months behind the reference."""

    def test_internal_models_toggle_adds_both_labs_internal_models(self):
        """On by default: Anthropic's and OpenAI's internal models join US best's
        frontier, and only while the ECI tab renders."""
        at = _fresh_app()
        at.run()
        _switch_tab(at, "ECI")
        names = lambda: " ".join(str(c.proto.spec) for c in at.get("plotly_chart"))
        assert at.toggle(key="eci_internal").value is True
        assert at.toggle(key="eci_internal").label == "Known internal models"
        assert "Model 4 (internal)" in names() and "Gacrux (internal)" in names()
        assert "eci_internal" not in at.query_params
        at.toggle(key="eci_internal").set_value(False).run()
        _assert_no_error(at, "ECI / internal off")
        assert "Model 4 (internal)" not in names() and "Gacrux" not in names()
        assert at.query_params.get("eci_internal") in ("0", ["0"])
        assert not at.session_state[m_eci._ECI_INTERNAL_ON]
        assert all(not m.get('internal') for m in m_eci._eci_entity_models("US best"))

    def test_internal_models_carry_range_bars(self):
        """Each internal model on the frontier draws its ECI range and, dated at
        training finish, its date window; released ones only say Epoch's."""
        at = _fresh_app()
        at.run()
        _switch_tab(at, "ECI")
        chart = lambda: json.loads(at.get("plotly_chart")[0].proto.spec)["data"]
        date_bars = lambda: sum(t.get("meta") == "vpDateBar" for t in chart())
        barred = [t for t in chart() if "error_y" in t]
        assert len(barred) > 5 and date_bars() == len(barred)
        assert not any("Epoch's range" in str(t.get("hovertext")) for t in barred)
        assert any("Epoch's range" in str(t.get("hovertext")) for t in chart())
        at.toggle(key="eci_trained").set_value(False).run()
        _assert_no_error(at, "ECI / at release")
        assert not date_bars() and any("error_y" in t for t in chart())
        at.toggle(key="eci_internal").set_value(False).run()
        assert not any("error_y" in t for t in chart())

    def test_metr_toggle_puts_horizons_on_the_trend_hover(self):
        """*ECI→METR projections* adds METR p50/p80 to the trend and
        projection lines' hover, not only the model dots."""
        at = _fresh_app()
        at.run()
        _switch_tab(at, "ECI")

        def trend_hovers():
            return [str(t) for el in at.get("plotly_chart")
                    for d in json.loads(el.proto.spec)["data"]
                    for t in (d.get("hovertext") or []) if "Trend:" in str(t)]
        assert trend_hovers()
        assert not any("METR p50" in t for t in trend_hovers())
        at.toggle(key="eci_eci_metr_proj").set_value(True).run()
        _assert_no_error(at, "ECI / METR projections on")
        assert all("METR p50" in t and "METR p80" in t for t in trend_hovers())

    def test_an_identical_frontier_draws_one_entity_not_a_flat_gap(self):
        at = _fresh_app()
        at.run()
        _switch_tab(at, "ECI")
        at.selectbox(key="eci_entity_b").set_value("Frontier (any lab)").run()
        _assert_no_error(at, "ECI / Frontier")
        assert "same frontier" in at.info[0].body
        assert not [h for h in at.get("subheader") if "months behind" in h.body]

    def test_a_new_entity_takes_its_own_rate_ci(self):
        at = _fresh_app()
        at.run()
        _switch_tab(at, "ECI")
        at.selectbox(key="eci_entity_b").set_value("China best").run()
        at.radio(key="eci_proj_basis").set_value("Linear").run()
        _assert_no_error(at, "ECI / China best")
        got = (at.number_input(key="eci_custom_ppy_lo").value,
               at.number_input(key="eci_custom_ppy_hi").value)
        assert got == m_eci._eci_yearly_gain_range(m_eci._eci_entity_data("China best")[1])

    def test_entity_is_always_the_one_ahead(self):
        # Picking a leader under Compare to, or deep-linking one as ?b=, swaps
        # it into Entity.
        at = _fresh_app()
        at.run()
        _switch_tab(at, "ECI")
        at.selectbox(key="eci_entity_a").set_value("China best").run()
        at.selectbox(key="eci_entity_b").set_value("US best").run()
        _assert_no_error(at, "ECI / China vs US")
        assert (at.selectbox(key="eci_entity_a").value,
                at.selectbox(key="eci_entity_b").value) == ("US best", "China best")
        assert any("Swapped" in c.body for c in at.caption)
        assert at.query_params.get("b") in ("china", ["china"])
        at = _fresh_app()
        at.query_params.update(tab="eci", a="china", b="us")
        at.run()
        _assert_no_error(at, "ECI / ?a=china&b=us")
        assert (at.selectbox(key="eci_entity_a").value,
                at.selectbox(key="eci_entity_b").value) == ("US best", "China best")

    def test_a_shared_link_keeps_its_rate_ci(self):
        # The per-entity CI reset fires on a change of frontier, not its first sight.
        at = _fresh_app()
        at.query_params.update(tab="eci", b="china", eci_custom_ppy_lo="13.0",
                               eci_custom_ppy_hi="24.5")
        at.run()
        _assert_no_error(at, "ECI / shared CI")
        assert (at.number_input(key="eci_custom_ppy_lo").value,
                at.number_input(key="eci_custom_ppy_hi").value) == (13.0, 24.5)

    @pytest.mark.parametrize("basis, fit", [
        ("Piecewise linear", "Segment 2"), ("Linear", "OLS trend")])
    def test_projection_carries_the_trend_on_without_a_kink(self, basis, fit):
        at = _fresh_app()
        at.run()
        _switch_tab(at, "ECI")
        at.radio(key="eci_proj_basis").set_value(basis).run()
        _assert_no_error(at, f"ECI / {basis}")
        spec = json.loads(at.get("plotly_chart")[0].proto.spec)

        def slope(prefix):
            t = next(t for t in spec["data"] if t.get("name", "").startswith(prefix))
            x = [datetime.fromisoformat(v[:19]) for v in (t["x"][0], t["x"][-1])]
            return (t["y"][-1] - t["y"][0]) / (x[1] - x[0]).days
        assert slope("Projection") == pytest.approx(slope(fit), rel=1e-3)

    def test_a_model_is_named_once_and_close_edge_labels_stack(self):
        at = _fresh_app()
        at.run()
        _switch_tab(at, "ECI")
        # The two labs whose bests sit closest, so the pair stacks whatever
        # the latest pull's scores, among labs with a frontier to project.
        fr = {lab: [m["eci_score"] for m in load_eci_frontier(
                  orgs=tuple(spec["orgs"])) if m["is_frontier"]]
              for lab, spec in _ECI_COMPANIES.items()}
        best = {lab: max(s) for lab, s in fr.items() if len(s) >= 2}
        # The subject's label shows only when the reference leads it.
        a, b = sorted(min(combinations(best, 2),
                          key=lambda p: abs(best[p[0]] - best[p[1]])),
                      key=best.get, reverse=True)
        at.selectbox(key="eci_entity_a").set_value(a).run()
        at.selectbox(key="eci_entity_b").set_value(b).run()
        _assert_no_error(at, f"ECI / {a} vs {b}")
        spec = json.loads(at.get("plotly_chart")[0].proto.spec)
        names = [t["text"][0] for t in spec["data"]
                 if "text" in t.get("mode", "") and t.get("text")]
        assert len(names) == len(set(names)), names
        edge = [an["text"] for an in spec["layout"]["annotations"]
                if an.get("xref") == "paper" and an.get("x") == 1.0]
        assert [e for e in edge if f"{a} best" in e and f"{b} best" in e], edge
        # The frontier against the lab holding it shares that lab's best.
        top = max(best, key=best.get)
        at.selectbox(key="eci_entity_a").set_value(_ECI_FRONTIER_LABEL).run()
        at.selectbox(key="eci_entity_b").set_value(top).run()
        spec = json.loads(at.get("plotly_chart")[0].proto.spec)
        names = [t["text"][0] for t in spec["data"]
                 if "text" in t.get("mode", "") and t.get("text")]
        assert len(names) == len(set(names)), names

    def test_compare_to_drives_the_months_behind_chart(self):
        at = _fresh_app()
        at.run()
        _switch_tab(at, "ECI")
        assert not [h for h in at.get("subheader") if "months behind" in h.body]
        at.selectbox(key="eci_entity_b").set_value("China best").run()
        _assert_no_error(at, "ECI / China best")
        assert "China best: months behind US best" in [h.body for h in at.get("subheader")]
        # The projection's paths carry the chart forward from today.
        spec = json.loads(at.get("plotly_chart")[-1].proto.spec)
        assert "Projected median" in [t.get("name") for t in spec["data"]]

    def test_the_headline_gap_is_where_the_chart_crosses_today(self):
        # The headline once converted ECI points at the trend rate (10.0mo)
        # while the chart measured calendar time (~8mo).
        at = _fresh_app()
        at.run()
        _switch_tab(at, "ECI")
        at.toggle(key="eci_internal").set_value(True).run()
        at.selectbox(key="eci_entity_b").set_value("China best").run()
        _assert_no_error(at, "ECI / China best / internal")
        [head] = [m.value for m in at.markdown if m.value.startswith("Best model:")]
        months = float(re.search(r"now \*\*([\d.]+)mo behind", head).group(1))
        spec = json.loads(at.get("plotly_chart")[-1].proto.spec)
        [med] = [t for t in spec["data"] if t.get("name") == "Projected median"]
        y = med["y"]
        y0 = (np.frombuffer(base64.b64decode(y["bdata"]), dtype=y["dtype"])[0]
              if isinstance(y, dict) else y[0])
        assert y0 == pytest.approx(months, abs=0.06)

    def test_piecewise_fits_the_reference_from_the_same_breakpoint(self):
        # Each side's line breaks at its own default; the reference's last
        # segment sets the months-behind rate.
        at = _fresh_app()
        at.run()
        _switch_tab(at, "ECI")
        at.selectbox(key="eci_entity_b").set_value("China best").run()
        at.radio(key="eci_proj_basis").set_value("Piecewise linear").run()
        _assert_no_error(at, "ECI / China best / piecewise")
        traces = json.loads(at.get("plotly_chart")[0].proto.spec)["data"]
        by = lambda pre: [t for t in traces if (t.get("name") or "").startswith(pre)]
        to, since, seg2 = by("US trend to "), by("US trend since "), by("Segment 2")
        assert len(to) == len(since) == len(seg2) == 1, [t.get("name") for t in traces]
        # The US line splits at its own break (Mythos Preview (internal)), not China's.
        assert to[0]["x"][-1] == since[0]["x"][0] != seg2[0]["x"][0]
        assert any("trend since" in c.body for c in at.get("caption")
                   if "takes one off per" in c.body)


class TestModeSwitchingBehavior:
    """Verify that switching projection basis actually changes the UI —
    not just that it doesn't crash."""

    @pytest.mark.parametrize("tab,basis_key,seg_key,piecewise,linear", [
        ("METR Horizon", "metr_proj_basis", "piecewise_n_seg",
         "Piecewise linear", "Linear"),
        ("ECI", "eci_proj_basis", "eci_piecewise_n_seg",
         "Piecewise linear", "Linear"),
        ("Remote Labor Index", "rli_proj_basis", "rli_piecewise_n_seg",
         "Piecewise linear (logit)", "Linear (logit)"),
    ])
    def test_piecewise_to_linear_clears_segments(self, tab, basis_key, seg_key,
                                                 piecewise, linear):
        """Piecewise draws a 2-segment radio; switching back to Linear removes
        both the radio and its session state."""
        at = _fresh_app()
        at.run()
        if tab:
            _switch_tab(at, tab)
        at.radio(key=basis_key).set_value(piecewise).run()
        _assert_no_error(at, f"{basis_key} / {piecewise}")
        assert at.radio(key=seg_key).value == 2
        at.radio(key=basis_key).set_value(linear).run()
        _assert_no_error(at, f"{basis_key} Piecewise→Linear")
        assert not _has_widget(at, "radio", seg_key), \
            "Segments radio should disappear after switching to Linear"
        assert seg_key not in at.session_state

    def test_metr_linear_to_piecewise_gets_segments(self):
        """Switching Linear → Piecewise should create the segments radio."""
        at = _fresh_app()
        at.query_params["tab"] = "metr"
        at.run()
        # Switch to Linear first
        at.radio(key="metr_proj_basis").set_value("Linear").run()
        assert not _has_widget(at, "radio", "piecewise_n_seg")
        # Switch back to Piecewise
        at.radio(key="metr_proj_basis").set_value("Piecewise linear").run()
        _assert_no_error(at, "METR Linear→Piecewise")
        assert _has_widget(at, "radio", "piecewise_n_seg"), \
            "Segments radio should appear after switching to Piecewise"
        assert at.radio(key="piecewise_n_seg").value == 2

    def test_metr_superexp_has_no_segments_or_dt_keys(self):
        """Superexponential should not have linear/piecewise widgets."""
        at = _fresh_app()
        at.query_params["tab"] = "metr"
        at.run()
        at.radio(key="metr_proj_basis").set_value("Superexponential").run()
        _assert_no_error(at, "METR / Superexponential")
        assert not _has_widget(at, "radio", "piecewise_n_seg")
        assert not _has_widget(at, "number_input", "custom_dt_lo"), \
            "Superexp should not have linear DT CI widget"
        assert _has_widget(at, "number_input", "superexp_dt_ci_lo"), \
            "Superexp should have its own DT CI widget"


# ===========================================================================
# (a) Default widget values are data-driven, not hardcoded
# ===========================================================================

class TestDefaultValues:
    """Verify that widget defaults are computed from data (not hardcoded)
    and that toggle/radio defaults are correct."""

    def test_metr_piecewise_defaults(self):
        """METR piecewise-linear CI defaults + toggles + segment count."""
        at = _fresh_app()
        at.query_params["tab"] = "metr"
        at.run()
        _assert_no_error(at, "METR default")
        # DT CI values should be positive with ~4x spread (lo=dt/2, hi=dt*2)
        dt_lo = at.number_input(key="custom_dt_lo").value
        dt_hi = at.number_input(key="custom_dt_hi").value
        assert dt_lo > 0 and dt_hi > dt_lo
        assert 3.0 <= dt_hi / dt_lo <= 5.0, \
            f"Unexpected CI spread: lo={dt_lo}, hi={dt_hi}"
        # Segment default is 2 for piecewise
        assert at.radio(key="piecewise_n_seg").value == 2
        # Toggle defaults
        assert at.toggle(key="milestones").value is True
        assert at.toggle(key="labels").value is True
        assert at.toggle(key="p80").value is False
        assert at.toggle(key="log_scale").value is True

    def test_metr_superexp_defaults(self):
        """METR superexp CI defaults should be data-driven."""
        at = _fresh_app()
        at.query_params["tab"] = "metr"
        at.run()
        proj = at.radio(key="metr_proj_basis")
        proj.set_value("Superexponential").run()
        _assert_no_error(at, "METR / Superexponential")
        dt_lo = at.number_input(key="superexp_dt_ci_lo").value
        dt_hi = at.number_input(key="superexp_dt_ci_hi").value
        assert dt_lo > 0 and dt_hi > dt_lo
        assert 3.0 <= dt_hi / dt_lo <= 5.0

    def test_eci_defaults_to_a_two_segment_piecewise_fit(self):
        """Like METR: two segments, the rate CI half to twice the last segment's fit."""
        at = _fresh_app()
        at.run()
        _switch_tab(at, "ECI")
        assert at.radio(key="eci_proj_basis").value == "Piecewise linear"
        assert at.radio(key="eci_piecewise_n_seg").value == 2
        assert at.selectbox(key="eci_bp1_select").value == "Mythos Preview (internal)"
        # Internal models off: the next named release.
        at.toggle(key="eci_internal").set_value(False).run()
        assert at.selectbox(key="eci_bp1_select").value == "Claude Fable 5"
        at.toggle(key="eci_internal").set_value(True).run()
        # A single lab takes its own best split, not the US-wide name.
        at.selectbox(key="eci_entity_a").set_value("Anthropic").run()
        fr = [m for m in m_eci._eci_entity_models("Anthropic", internal=True, trained=True)
              if m['is_frontier']]
        best = fr[m_eci._eci_default_break_idx(fr, named=None)]['display_name']
        assert at.selectbox(key="eci_bp1_select").value == best
        assert best not in m_eci._ECI_DEFAULT_BREAK
        lo = at.number_input(key="eci_custom_ppy_lo").value
        hi = at.number_input(key="eci_custom_ppy_hi").value
        assert hi == pytest.approx(4 * lo, rel=0.05)

    def test_eci_linear_defaults(self):
        """ECI linear PPY CI defaults + toggles."""
        at = _fresh_app()
        at.run()
        _switch_tab(at, "ECI")
        at.radio(key="eci_proj_basis").set_value("Linear").run()
        ppy_lo = at.number_input(key="eci_custom_ppy_lo").value
        ppy_hi = at.number_input(key="eci_custom_ppy_hi").value
        assert ppy_lo > 0 and ppy_hi > ppy_lo
        # The record's slowest and fastest year, not half to twice the fit.
        assert (ppy_lo, ppy_hi) == m_eci._eci_yearly_gain_range(
            [m for m in m_eci._eci_entity_models("US best", internal=True, trained=True)
             if m['is_frontier']])
        assert at.toggle(key="eci_milestones").value is True
        assert at.toggle(key="eci_labels").value is True
        assert not _has_widget(at, "radio", "eci_piecewise_n_seg"), \
            "ECI Linear default should not have Segments radio"

    def test_rli_linear_defaults(self):
        """RLI linear DT CI defaults + toggles."""
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Remote Labor Index")
        dt_lo = at.number_input(key="rli_custom_dt_lo").value
        dt_hi = at.number_input(key="rli_custom_dt_hi").value
        assert dt_lo > 0 and dt_hi > dt_lo
        assert 3.0 <= dt_hi / dt_lo <= 5.0
        assert at.toggle(key="rli_milestones").value is True
        assert at.toggle(key="rli_labels").value is True
        assert not _has_widget(at, "radio", "rli_piecewise_n_seg"), \
            "RLI Linear default should not have Segments radio"


# ===========================================================================
# (b) Widget changes propagate to dependent values / don't crash
# ===========================================================================

class TestWidgetPropagation:
    """Changing upstream controls should update downstream defaults
    and render without errors."""

    def test_metr_segment_change_updates_ci(self):
        """Switching METR from 2-segment to 1-segment should change CI
        defaults (full OLS vs last-segment OLS). With *GPT-4o+ only* on, the
        default break at GPT-4o makes the two windows one, so it is off here."""
        at = _fresh_app()
        at.query_params["tab"] = "metr"
        at.query_params["post_gpt4o"] = "0"
        at.run()
        dt_lo_2seg = at.number_input(key="custom_dt_lo").value
        # Switch to 1 segment (uses full OLS, not last-segment)
        at.radio(key="piecewise_n_seg").set_value(1).run()
        _assert_no_error(at, "1-segment")
        dt_lo_1seg = at.number_input(key="custom_dt_lo").value
        assert dt_lo_1seg != dt_lo_2seg, \
            f"CI didn't change when switching segments: {dt_lo_2seg} → {dt_lo_1seg}"

    def test_eci_segment_change_updates_ci(self):
        """Changing the ECI segment count re-derives the +Pts/Yr CI from the new
        last segment."""
        at = _fresh_app()
        at.run()
        _switch_tab(at, "ECI")
        ci_1seg = (at.number_input(key="eci_custom_ppy_lo").value,
                   at.number_input(key="eci_custom_ppy_hi").value)
        at.radio(key="eci_proj_basis").set_value("Piecewise linear").run()
        at.radio(key="eci_piecewise_n_seg").set_value(2).run()
        _assert_no_error(at, "ECI 2-segment")
        # 3, not 2: the CI is the last segment's slope halved and doubled, rounded
        # to the widget's 1dp, and the frontier is now near-log-linear over the whole
        # window -- splitting it at the default midpoint leaves the slope unmoved
        # (a 2026-09 Epoch pull put both at 7.9-31.6). The third segment is short
        # enough to still separate. Retarget the segment count if a later pull
        # collapses this one too; don't drop the inequality.
        at.radio(key="eci_piecewise_n_seg").set_value(3).run()
        _assert_no_error(at, "ECI 3-segment")
        ci_3seg = (at.number_input(key="eci_custom_ppy_lo").value,
                   at.number_input(key="eci_custom_ppy_hi").value)
        assert ci_3seg != ci_1seg, \
            f"ECI CI didn't change: {ci_1seg} → {ci_3seg}"

# ===========================================================================
# (c) Reset restores all defaults
# ===========================================================================

class TestReset:
    """Reset button should restore all widget values to their
    data-driven defaults."""

    def test_metr_linear_reset(self):
        """METR linear: reset restores CI values and toggles."""
        at = _fresh_app()
        at.query_params["tab"] = "metr"
        at.run()
        # Record defaults
        dt_lo_default = at.number_input(key="custom_dt_lo").value
        dt_hi_default = at.number_input(key="custom_dt_hi").value
        # Modify to non-defaults
        at.number_input(key="custom_dt_lo").set_value(10).run()
        at.number_input(key="custom_dt_hi").set_value(999).run()
        at.toggle(key="milestones").set_value(False).run()
        at.toggle(key="log_scale").set_value(False).run()
        at.toggle(key="p80").set_value(True).run()
        _assert_no_error(at, "after modifications")
        # Verify they actually changed
        assert at.number_input(key="custom_dt_lo").value == 10
        assert at.toggle(key="milestones").value is False
        assert at.toggle(key="p80").value is True
        # Click reset
        at.button(key="reset_linear").click().run()
        _assert_no_error(at, "after reset")
        # All should be back to defaults
        assert at.number_input(key="custom_dt_lo").value == dt_lo_default, \
            f"DT lo not reset: {at.number_input(key='custom_dt_lo').value} != {dt_lo_default}"
        assert at.number_input(key="custom_dt_hi").value == dt_hi_default, \
            f"DT hi not reset: {at.number_input(key='custom_dt_hi').value} != {dt_hi_default}"
        assert at.toggle(key="milestones").value is True, "milestones not reset"
        assert at.toggle(key="log_scale").value is True, "log_scale not reset"
        assert at.toggle(key="p80").value is False, "p80 not reset"

    def test_metr_superexp_reset(self):
        """METR superexp reset reverts to default projection basis
        (Piecewise linear) with correct piecewise CI defaults."""
        at = _fresh_app()
        at.query_params["tab"] = "metr"
        at.run()
        # Record default piecewise CI values
        pw_dt_lo_default = at.number_input(key="custom_dt_lo").value
        pw_dt_hi_default = at.number_input(key="custom_dt_hi").value
        # Switch to superexp and modify something
        proj = at.radio(key="metr_proj_basis")
        proj.set_value("Superexponential").run()
        at.number_input(key="superexp_dt_ci_lo").set_value(10).run()
        # Reset (clears ALL metr keys including proj basis → reverts to Piecewise)
        at.button(key="reset_superexp").click().run()
        _assert_no_error(at, "after superexp reset")
        # After reset, should be back on Piecewise linear with correct defaults
        assert at.radio(key="metr_proj_basis").value == "Piecewise linear", \
            f"Projection basis not reset: {at.radio(key='metr_proj_basis').value}"
        assert at.radio(key="piecewise_n_seg").value == 2, \
            f"Segments not reset to 2: {at.radio(key='piecewise_n_seg').value}"
        assert at.number_input(key="custom_dt_lo").value == pw_dt_lo_default
        assert at.number_input(key="custom_dt_hi").value == pw_dt_hi_default

    def test_eci_linear_reset(self):
        """ECI linear: reset restores CI and toggles."""
        at = _fresh_app()
        at.run()
        _switch_tab(at, "ECI")
        ppy_lo_default = at.number_input(key="eci_custom_ppy_lo").value
        ppy_hi_default = at.number_input(key="eci_custom_ppy_hi").value
        # Modify
        at.number_input(key="eci_custom_ppy_lo").set_value(1.0).run()
        at.number_input(key="eci_custom_ppy_hi").set_value(99.0).run()
        at.toggle(key="eci_milestones").set_value(False).run()
        # Reset
        at.button(key="reset_eci_linear").click().run()
        _assert_no_error(at, "after ECI reset")
        assert at.number_input(key="eci_custom_ppy_lo").value == ppy_lo_default, \
            f"ECI PPY lo not reset: {at.number_input(key='eci_custom_ppy_lo').value} != {ppy_lo_default}"
        assert at.number_input(key="eci_custom_ppy_hi").value == ppy_hi_default
        assert at.toggle(key="eci_milestones").value is True

    def test_rli_linear_reset(self):
        """RLI linear: reset restores CI values."""
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Remote Labor Index")
        dt_lo_default = at.number_input(key="rli_custom_dt_lo").value
        dt_hi_default = at.number_input(key="rli_custom_dt_hi").value
        # Modify
        at.number_input(key="rli_custom_dt_lo").set_value(5.0).run()
        at.number_input(key="rli_custom_dt_hi").set_value(999.0).run()
        # Reset
        at.button(key="reset_rli_linear").click().run()
        _assert_no_error(at, "after RLI reset")
        assert at.number_input(key="rli_custom_dt_lo").value == dt_lo_default, \
            f"RLI DT lo not reset: {at.number_input(key='rli_custom_dt_lo').value} != {dt_lo_default}"
        assert at.number_input(key="rli_custom_dt_hi").value == dt_hi_default


# ===========================================================================
# Employment tab tests
# ===========================================================================

def _emp_app():
    """Create a fresh app switched to the Employment tab."""
    at = _fresh_app()
    at.run()
    _switch_tab(at, "Employment")
    return at


class TestRliMilestones:
    def test_a_measured_milestone_reads_as_reached(self):
        """The start draws below the newest record (`_rli_start_interval`), but
        the frontier is a running max: a milestone the record already passed
        reads 100% at every date and arrives at the record's date."""
        at = _fresh_app()
        at.query_params["tab"] = "rli"
        at.run()
        _assert_no_error(at, "RLI tab")
        record = datasets.rli_frontier_all()[-1]
        tables = [t.value for t in at.table]
        probs = next(pd_ for pd_ in tables if "Milestone" in pd_.columns
                     and "Median" not in pd_.columns)
        arrive = next(pd_ for pd_ in tables if "Median" in pd_.columns)
        for i, row in probs.iterrows():
            pct = float(row["Milestone"].split()[1].rstrip("%"))
            if pct <= record['rli_score']:
                assert all(v == "100%" for v in list(row)[1:]), row
                assert arrive.iloc[i]["Median"] == record['date'].strftime('%b %Y')

    def test_milestones_are_the_next_round_levels(self):
        """The milestone lines lie ahead of the record, at most four of them."""
        at = _fresh_app()
        at.query_params["tab"] = "rli"
        at.run()
        _assert_no_error(at, "RLI tab")
        record = datasets.rli_frontier_all()[-1]['rli_score']
        probs = next(t.value for t in at.table if "Median" not in t.value.columns)
        pcts = [float(m.split()[1].rstrip("%")) for m in probs["Milestone"]]
        ahead = [v for v in t_rli._RLI_MILESTONE_LEVELS if v > record]
        assert pcts == ahead[:4] and min(pcts) > record


class TestRliExplains:
    def test_title_lead_and_error_name_the_control(self):
        at = _fresh_app()
        at.query_params["tab"] = "rli"
        at.run()
        _assert_no_error(at, "rli")
        assert "Remote Labor Index" in [h.value for h in at.header]
        assert any(m.value.startswith("**How much paid remote work can AI already do?**")
                   for m in at.markdown)
        at.number_input(key="rli_custom_dt_lo").set_value(1000.0)
        at.number_input(key="rli_custom_dt_hi").set_value(100.0)
        at.run()
        assert [e.value for e in at.error] == ["Odds 2× time CI low must be ≤ CI high."]


class TestNormalTrendLegend:
    @pytest.mark.parametrize("tab,p", [("metr", ""), ("rli", "rli_")])
    def test_legend_reads_the_sampled_median(self, tab, p):
        """A Normal doubling time over 50-400d has median ~225d, not the
        geometric centre 141d."""
        at = _fresh_app()
        at.query_params["tab"] = tab
        at.run()
        at.radio(key=f"{p}custom_dt_dist").set_value("Normal")
        at.number_input(key=f"{p}custom_dt_lo").set_value(50.0)
        at.number_input(key=f"{p}custom_dt_hi").set_value(400.0)
        at.run()
        _assert_no_error(at, tab)
        traces = json.loads(at.get("plotly_chart")[0].proto.spec)["data"]
        name = next(t["name"] for t in traces if t.get("name", "").startswith("Projection"))
        dt = float(re.search(r"(\d+)d", name).group(1))
        assert 200 <= dt <= 250, name


class TestRliProjectionLine:
    @pytest.mark.parametrize("basis", [None, "Superexponential (logit)"])
    def test_line_runs_inside_the_fan(self, basis):
        """The blue line is the fan's median, so it starts at the record (the
        fan's floor) and stays inside the 50% band, rather than at the OLS fit."""
        at = _fresh_app()
        at.query_params["tab"] = "rli"
        if basis:
            at.session_state["rli_proj_basis"] = basis
        at.run()
        _assert_no_error(at, "RLI tab")
        traces = json.loads(at.get("plotly_chart")[0].proto.spec)["data"]
        line = next(t for t in traces if t.get("name", "").startswith("Projection"))
        band = next(t for t in traces if t.get("name") == "50% CI")
        n = len(line["y"])
        hi, lo = band["y"][:n], band["y"][n:][::-1]
        assert line["y"][0] == pytest.approx(datasets.rli_frontier_all()[-1]["rli_score"])
        for i in range(0, n, max(n // 20, 1)):
            assert lo[i] - 1e-9 <= line["y"][i] <= hi[i] + 1e-9, i


class TestArrivalIgnoresTheWindow:
    @pytest.mark.parametrize("tab,key", [("revenue", "rev_end_year"),
                                         ("employment", "emp_end_year")])
    def test_medians_do_not_move_with_project_through(self, tab, key):
        """Arrival percentiles run over every sample, a non-crosser counting
        as past the window, so a median inside both windows is the same."""
        def medians(at):
            return {(i, r["Milestone"]): r["Median"]
                    for i, el in enumerate(at.table) if "Median" in el.value.columns
                    for _, r in el.value.iterrows()}
        at = _fresh_app()
        at.query_params["tab"] = tab
        at.run()
        _assert_no_error(at, tab)
        opts = at.radio(key=key).options
        at.radio(key=key).set_value(opts[-1]).run()
        wide = medians(at)
        at.radio(key=key).set_value(opts[1]).run()
        short = medians(at)
        both = [k for k in short if short[k] != "Beyond range" and wide.get(k) not in
                (None, "Beyond range")]
        assert both
        assert {k: short[k] for k in both} == {k: wide[k] for k in both}


class TestMetrExplains:
    def test_title_lead_axis_and_card_help(self):
        """The tab opens on its label and a lead; the x axis is named; every
        card says what a work-day is; the knobs say what they set."""
        at = _fresh_app()
        at.query_params["tab"] = "metr"
        at.run()
        _assert_no_error(at, "metr")
        assert "METR Horizon" in [h.value for h in at.header]
        assert any(m.value.startswith("**How long a task can AI finish on its own?**")
                   for m in at.markdown)
        fig = json.loads(at.get("plotly_chart")[0].proto.spec)
        assert fig["layout"]["xaxis"]["title"]["text"] == "Model release date"
        assert all("1 week = 40 h" in m.help for m in at.metric)
        for key in ("post_gpt4o", "p80"):
            assert at.toggle(key=key).help
        names = {m["name"] for m in datasets.metr_all()}
        assert not [n for n in names if n not in fmt._NAMES]

    def test_cards_cap_past_the_benchmarks_scale(self):
        assert t_metr._metr_card_hrs(150 * 2000) == ">100 work-years"
        assert t_metr._metr_card_hrs(17.4) == "17h24m"


class TestEciExplains:
    def test_title_lead_and_milestones_ahead_of_the_record(self):
        """The tab opens on its label and a lead; the US-best milestones are
        the next round scores above the record, none already passed."""
        at = _fresh_app()
        at.query_params["tab"] = "eci"
        at.run()
        _assert_no_error(at, "eci")
        assert "Epoch ECI" in [h.value for h in at.header]
        assert any(m.value.startswith("**How capable is the best AI model, on one scale?**")
                   for m in at.markdown)
        record = float(at.metric[0].value)
        probs = next(t.value for t in at.table if "Median" not in t.value.columns)
        scores = [float(ms.split()[-1]) for ms in probs["Milestone"]]
        step = m_eci._ECI_MILESTONE_STEP
        assert scores[0] > record >= scores[0] - step
        assert len(scores) == 4 and all(b - a == step for a, b in zip(scores, scores[1:]))

    def test_default_view_ends_eight_months_past_today(self):
        """As METR's: x stops `_VIEW_MONTHS_AHEAD` months out, and the y-axis
        sits under the 90% band's top."""
        import json
        at = _fresh_app()
        at.query_params["tab"] = "eci"
        at.run()
        spec = json.loads(at.get("plotly_chart")[0].proto.spec)
        year = m_eci._eci_tab_defaults("eci")["eci_end_year"]
        cut = widgets._default_view_end(year, year, datetime(year, 12, 31), datetime(2000, 1, 1))
        assert spec["layout"]["xaxis"]["range"][1].startswith(cut.strftime("%Y-%m-%d"))
        fan_top = max(max(tr["y"]) for tr in spec["data"] if tr.get("fill"))
        assert spec["layout"]["yaxis"]["range"][1] < fan_top

    def test_no_empty_milestone_tables(self):
        """An entity with no milestone lines shows no milestone expander."""
        at = _fresh_app()
        at.query_params["tab"] = "eci"
        at.query_params["a"] = "china"
        at.run()
        _assert_no_error(at, "eci")
        assert "Milestone details" not in [e.label for e in at.expander]
        assert not at.table

    def test_training_finish_help_says_what_the_us_lag_rests_on(self):
        """The toggle's help splits the US lag into METR's measured part and
        the assumed ~14 days, and names GPT-5.5 as a check on it."""
        at = _fresh_app()
        at.query_params["tab"] = "eci"
        at.run()
        _assert_no_error(at, "eci")
        help_ = at.toggle(key="eci_trained").help
        assert "assumed ~14" in help_ and "GPT-5.5" in help_
        assert "Fable 5.2's lead" in help_

    def test_superexp_legend_says_days_per_point(self):
        at = _fresh_app()
        at.query_params["tab"] = "eci"
        at.run()
        at.radio(key="eci_proj_basis").set_value("Superexponential").run()
        _assert_no_error(at, "eci")
        names = [t.get("name", "") for c in at.get("plotly_chart")
                 for t in json.loads(c.proto.spec)["data"]]
        assert any("days per point" in n for n in names)
        assert not any("DPP=" in n for n in names)


class TestMeasuredCard:
    @pytest.mark.parametrize("tab", ["metr", "eci", "rli"])
    def test_measured_card_shows_no_ci(self, tab):
        """The first card is the newest record, so it carries no trend CI."""
        at = _fresh_app()
        at.query_params["tab"] = tab
        at.run()
        _assert_no_error(at, tab)
        caps = [c.value for c in at.caption]
        first_ci = next(i for i, c in enumerate(caps) if c.startswith("80% CI"))
        assert caps[first_ci - 1] == "measured"

    def test_eci_measured_milestone_reads_as_reached(self):
        """A milestone at or below the record reads 100% at every date and
        arrives at the record's date (RLI: `TestRliMilestones`). The entity
        is always the leader and US-best milestones start above the record,
        so the views offer none today: every row is either ahead of the
        projected side's record or reads as reached."""
        for params, subject in (({}, "US best"), ({"a": "us", "b": "china"}, "China best")):
            at = _fresh_app()
            at.query_params["tab"] = "eci"
            for k, v in params.items():
                at.query_params[k] = v
            at.run()
            _assert_no_error(at, "eci")
            record = max(m['eci_score'] for m in m_eci._eci_entity_data(subject)[1])
            tables = [t.value for t in at.table]
            probs = next(t for t in tables
                         if "Milestone" in t.columns and "Median" not in t.columns)
            arrive = next(t for t in tables if "Median" in t.columns)
            assert len(probs)
            for i, row in probs.iterrows():
                if float(row["Milestone"].split()[-1]) <= record:
                    assert all(v == "100%" for v in list(row)[1:]), row
                    assert arrive.iloc[i]["80% CI"].split(" – ")[0] == arrive.iloc[i]["Median"]


class TestEmploymentDefaults:
    """Employment default values are reasonable and data-driven."""

    def test_emp_ci_defaults_are_data_driven(self):
        at = _emp_app()
        dt_lo = at.number_input(key="emp_custom_dt_lo").value
        dt_hi = at.number_input(key="emp_custom_dt_hi").value
        assert dt_lo > 0 and dt_hi > dt_lo, \
            f"DT CI should be positive with lo < hi: lo={dt_lo}, hi={dt_hi}"
        assert 3.0 <= dt_hi / dt_lo <= 5.0, \
            f"Unexpected CI spread: lo={dt_lo}, hi={dt_hi}"

    def test_superexp_start_inputs_say_they_set_only_the_width(self):
        """The superexponential start is drawn around the fitted curve, as on
        the RLI tab, so its inputs are labelled a spread whose help says so,
        and stay below 100% (logit)."""
        at = _emp_app()
        at.radio(key="emp_proj_basis").set_value("Superexponential (logit)").run()
        _assert_no_error(at, "Employment / superexponential")
        for side in ("lo", "hi"):
            ni = at.number_input(key=f"emp_superexp_pos_{side}")
            assert ni.label.startswith("Start spread")
            assert "centered on the fitted trend" in ni.help
            assert ni.max == 99.9

    def test_starting_rli_level_is_the_rli_tabs(self):
        """The linear start is the RLI tab's: the same 80% interval
        (`_rli_start_interval`) as its default, drawn by the same
        `_rli_start_draws`, and the inputs say so."""
        at = _fresh_app()
        at.query_params["tab"] = "rli"
        at.run()
        _assert_no_error(at, "RLI tab")
        rli = [at.number_input(key=f"rli_custom_pos_{s}").value
               for s in ("lo", "hi")]
        _switch_tab(at, "Employment")
        emp = [at.number_input(key=f"emp_custom_pos_{s}") for s in ("lo", "hi")]
        assert [ni.value for ni in emp] == rli
        for ni in emp:
            assert ni.label.startswith("Start CI")
            assert "as the RLI tab" in ni.help
            assert ni.max == 99.9

    def test_cards_are_dated_after_today(self):
        """Projection cards come from today: no past June card repeating
        today's value, and the year-end cards are named by their year."""
        at = _emp_app()
        labels = [m.label for m in at.metric]
        y = datetime.now().year
        assert labels[0] == "Today"
        assert f"End of {y + 1}" in labels
        if datetime.now() > datetime(y, 6, 30):
            assert f"End of Jun {y}" not in labels

    def test_today_card_and_errors_say_what_they_are(self):
        """Today's card says its excess over the base rate is the model's
        implied displacement; a reversed odds-doubling CI is named as such;
        percent sliders say percent."""
        at = _emp_app()
        today = next(m for m in at.metric if m.label == "Today")
        base = at.slider(key="emp_base_unemployment").value
        val = float(str(today.value).rstrip("%"))
        assert f"On a {base:.1f}% base rate" in today.proto.help
        assert f"about {val - base:.1f} points" in today.proto.help
        assert "implied displacement" in today.proto.help
        assert at.slider(key="emp_rli_coverage").proto.help.startswith("Percent")
        at.number_input(key="emp_custom_dt_lo").set_value(1500.0)
        at.number_input(key="emp_custom_dt_hi").set_value(100.0).run()
        assert any("Odds 2× time CI low" in str(e.value) for e in at.error)


class TestEmploymentSliderChanges:
    """The economic model renders at the ends of its sliders, in both
    display modes."""

    @pytest.mark.parametrize("mode,key,value", [
        (None, "emp_rli_coverage", 0.0),
        (None, "emp_rli_coverage", 10.0),
        (None, "emp_rli_coverage", 100.0),
        (None, "emp_jevons_recovery", 0.0),
        (None, "emp_adoption_lag", 0.0),
        (None, "emp_adoption_lag", 1460.0),
        (None, "emp_base_unemployment", 12.0),
        ("Jobs Lost Above Baseline", "emp_rli_coverage", 10.0),
    ])
    def test_renders_at_edge(self, mode, key, value):
        at = _emp_app()
        if mode:
            at.radio(key="emp_display_mode").set_value(mode).run()
        at.slider(key=key).set_value(value).run()
        _assert_no_error(at, f"Employment / {mode} / {key}={value}")


class TestCiLowAboveHigh:
    """A CI input pair with low above high stops the tab with an error naming
    the pair, rather than raising inside the sampler."""

    @pytest.mark.parametrize("tab,lo_key,hi_key,lo,hi", [
        ("employment", "emp_jevons_lo", "emp_jevons_hi", 60.0, 20.0),
        ("employment", "emp_lag_lo", "emp_lag_hi", 900.0, 300.0),
        ("employment", "emp_base_unemp_lo", "emp_base_unemp_hi", 8.0, 3.0),
        ("revenue", "oai_dt_lo", "oai_dt_hi", 400.0, 200.0),
        ("revenue", "ant_dt_lo", "ant_dt_hi", 400.0, 200.0),
    ])
    def test_errors_not_raises(self, tab, lo_key, hi_key, lo, hi):
        at = _fresh_app()
        at.query_params["tab"] = tab
        at.run()
        at.number_input(key=hi_key).set_value(hi).run()
        at.number_input(key=lo_key).set_value(lo).run()
        _assert_no_error(at, f"{tab} / {lo_key} > {hi_key}")
        assert any("CI low must be" in e.value for e in at.error)


class TestEmploymentDisplayModes:
    """Jobs Lost mode renders and toggles correctly."""

    def test_emp_jobs_lost_mode_renders(self):
        at = _emp_app()
        at.radio(key="emp_display_mode").set_value("Jobs Lost Above Baseline").run()
        _assert_no_error(at, "Jobs Lost mode")
        # Labor force input should appear in Jobs Lost mode
        assert _has_widget(at, "number_input", "emp_labor_force"), \
            "Labor force input should appear in Jobs Lost mode"

    def test_emp_unemployment_mode_no_labor_force(self):
        at = _emp_app()
        assert not _has_widget(at, "number_input", "emp_labor_force"), \
            "Labor force input should not appear in Unemployment Rate mode"


class TestEmploymentReset:
    """Reset button restores employment defaults."""

    def test_emp_reset_restores_sliders(self):
        at = _emp_app()
        # Modify sliders
        at.slider(key="emp_rli_coverage").set_value(20.0).run()
        at.slider(key="emp_jevons_recovery").set_value(80.0).run()
        assert at.slider(key="emp_rli_coverage").value == 20.0
        # Reset
        at.button(key="reset_emp_all").click().run()
        _assert_no_error(at, "after emp reset")
        assert at.slider(key="emp_rli_coverage").value == 70.0, \
            "RLI coverage not reset"
        assert at.slider(key="emp_jevons_recovery").value == 30.0, \
            "Jevons not reset"

    def test_emp_reset_restores_ci(self):
        at = _emp_app()
        dt_lo_default = at.number_input(key="emp_custom_dt_lo").value
        # Modify
        at.number_input(key="emp_custom_dt_lo").set_value(10.0).run()
        assert at.number_input(key="emp_custom_dt_lo").value == 10.0
        # Reset
        at.button(key="reset_emp_linear").click().run()
        _assert_no_error(at, "after emp CI reset")
        assert at.number_input(key="emp_custom_dt_lo").value == dt_lo_default, \
            "emp DT lo not reset"


# ===========================================================================
# Data Centers tab
# ===========================================================================

class TestDataCenters:
    """The Data Centers tab renders and responds to its controls."""

    def _dc_app(self):
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Data Centers")
        return at

    def test_renders(self):
        at = self._dc_app()
        _assert_no_error(at, "Data Centers default")
        # Headers for both requested views are present.
        text = " ".join(str(m.value) for m in at.markdown) + \
            " ".join(str(h.value) for h in at.subheader)
        assert "Current largest single data center by company" in text
        assert "Largest single data center by company over time" in text

    @pytest.mark.parametrize("party", ["Tenant (who trains there)",
                                       "Operator (who owns the building)"])
    def test_snapshot_draws_only_companies_with_capacity_today(self, party):
        """A company with nothing online today gets no (invisible) bar."""
        at = self._dc_app()
        at.radio(key="dc_party").set_value(party).run()
        _assert_no_error(at, f"Data Centers / {party}")
        snap = next(json.loads(c.proto.spec) for c in at.get("plotly_chart")
                    if json.loads(c.proto.spec)["data"][0].get("type") == "bar"
                    and json.loads(c.proto.spec)["data"][0].get("orientation") == "h")
        assert snap["data"][0]["x"] and min(snap["data"][0]["x"]) > 0

    def test_every_networking_option_renders(self):
        """Each pooling level draws, and the caption follows the selection —
        it describes the curated groups only where the level uses them."""
        at = self._dc_app()
        labels = list(at.selectbox(key="dc_pool_n").options)
        assert labels[0] == "Nearby + announced fabric", "default moved"
        assert "Nearby + plausible fabric" in labels
        for label in labels:
            at = self._dc_app()
            at.selectbox(key="dc_pool_n").set_value(label).run()
            _assert_no_error(at, f"Data Centers / {label}")
            text = " ".join(str(c.value) for c in at.caption)
            assert ("By proximity" in text) == label.startswith("Nearby"), label
            assert ("By announced fabric" in text) == ("fabric" in label), label
            assert ("plausible fabric" in text) == label.startswith("Nearby + plausible"), \
                label
            if label.startswith("Nearby + plausible"):
                # The speculative regions are named, so the reader can see what
                # is being assumed rather than just a bigger number.
                assert "Mid-South" in text and "Texas & Oklahoma" in text

    @pytest.mark.parametrize("metric,timing,methodology,units", [
        ("2mo train log OP", None, "Methodology: *2mo train log OP*", False),
        ("6mo train log OP", "Model release",
         "Methodology: *6mo train log OP*", False),
        # Time-to-train captions are in time units, never a bare run count.
        ("Capacity (time to GPT-5)", None, "Methodology: time to train one", True),
        ("Capacity (time to Mythos)", None, "Methodology: time to train one", True),
    ])
    def test_metric_methodology_caption(self, metric, timing, methodology, units):
        """Each derived metric renders and its methodology caption names it."""
        at = self._dc_app()
        at.selectbox(key="dc_metric").set_value(metric).run()
        if timing:
            at.selectbox(key="dc_timing").set_value(timing).run()
        _assert_no_error(at, f"Data Centers / {metric} / {timing}")
        text = " ".join(str(m.value) for m in at.markdown) + \
            " ".join(str(c.value) for c in at.caption)
        assert methodology in text
        if units:
            assert any(u in text for u in ("hour", "day", "week", "month"))

    def test_release_dates_follow_each_countrys_lag(self):
        """On *Model release* the lag settings appear, and a Chinese site's
        model comes out on China's lag while a US one waits the US's."""
        at = self._dc_app()
        assert not [n for n in at.number_input if n.key == "us_ship_lag"]
        at.selectbox(key="dc_metric").set_value("2mo train log OP").run()
        at.selectbox(key="dc_timing").set_value("Model release").run()
        _assert_no_error(at, "Data Centers / model release")
        assert at.number_input(key="cn_ship_lag").value == 21
        hovers = " ".join(str(t) for el in at.get("plotly_chart")
                          for d in json.loads(el.proto.spec)["data"]
                          for t in (d.get("hovertext") or []))
        assert "Model out" in hovers
        at.number_input(key="us_ship_lag").set_value(140).run()
        _assert_no_error(at, "Data Centers / 140-day US lag")

    def test_projection_range_change(self):
        at = self._dc_app()
        at.radio(key="dc_end_year").set_value(2029).run()
        _assert_no_error(at, "Data Centers / project through 2029")
        at.radio(key="dc_start_year").set_value(2023).run()
        _assert_no_error(at, "Data Centers / start 2023")

    def test_reset(self):
        at = self._dc_app()
        at.selectbox(key="dc_metric").set_value("Capital cost ($B)").run()
        at.radio(key="dc_end_year").set_value(2029).run()
        at.button(key="dc_reset").click().run()
        _assert_no_error(at, "after dc reset")
        assert at.selectbox(key="dc_metric").value == "Compute (H100-equiv)"
        assert at.radio(key="dc_end_year").value == 2027


# ===========================================================================
# Revenue tab
# ===========================================================================

def _rev_trace_names(at):
    import json
    spec = json.loads(at.get("plotly_chart")[0].proto.spec)
    return {t.get("name") or "" for t in spec["data"]}


class TestRevenueDefaults:
    """Revenue "Fit to last N points" sliders default to the last year of
    reports, Anthropic's and the sum's from when it caught up with OpenAI
    (`_rev_year_n`, `_rev_caught_up`)."""

    def _rev_app(self):
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Revenue")
        return at

    def test_fit_to_last_n_defaults_to_the_last_year(self):
        at = self._rev_app()
        oai = d_revenue._parse_revenue(d_revenue._OPENAI_REVENUE)
        ant = d_revenue._parse_revenue(d_revenue._ANTHROPIC_REVENUE)
        since = t_revenue._rev_caught_up(*oai, *ant)
        assert at.slider(key="oai_n_recent").value == t_revenue._rev_year_n(oai[0])
        assert at.slider(key="ant_n_recent").value == t_revenue._rev_year_n(ant[0], since)
        assert at.number_input(key="rev_hl_lo").value == t_revenue._REV_HALF_LIFE[0]
        assert at.number_input(key="rev_hl_hi").value == t_revenue._REV_HALF_LIFE[1]

    def test_moving_the_fit_window_refits_that_labs_doubling_time(self):
        """The fan runs on the doubling-time inputs, so they follow *Fit to last
        N points*; a typed value holds until it moves, and the other lab's stay."""
        at = self._rev_app()
        def dts(lab):
            return [at.number_input(key=f"{lab}_dt_{end}").value for end in ("lo", "hi")]
        oai, ant = dts("oai"), dts("ant")
        at.number_input(key="ant_dt_lo").set_value(100.0).run()
        assert dts("ant") == [100.0, ant[1]]
        n = 5
        assert at.slider(key="oai_n_recent").value != n
        at.slider(key="oai_n_recent").set_value(n).run()
        _assert_no_error(at, "Revenue / fit window")
        dates, vals = d_revenue._parse_revenue(d_revenue._OPENAI_REVENUE)
        days = np.array([(d - dates[0]).days for d in dates[-n:]], dtype=float)
        dt = 1 / np.polyfit(days, np.log2(vals[-n:]), 1)[0]
        assert dts("oai") == [round(dt * m) for m in t_revenue._REV_DT_SPREAD] != oai
        assert dts("ant") == [100.0, ant[1]]

    def test_combined_line_is_off_until_toggled(self):
        """Off by default; on, it adds a fitted sum series with its own
        controls and leaves the two company series in place."""
        at = self._rev_app()
        assert at.toggle(key="rev_combined").value is False
        names = _rev_trace_names(at)
        assert not any(t_revenue._REV_COMBINED_NAME in n for n in names)

        at.toggle(key="rev_combined").set_value(True).run()
        _assert_no_error(at, "Revenue / combined line")
        names = _rev_trace_names(at)
        assert any((n or "").startswith(t_revenue._REV_COMBINED_NAME + " trend") for n in names)
        assert "OpenAI" in names and "Anthropic" in names
        cd, _ = t_revenue._rev_combined_series(*d_revenue._parse_revenue(d_revenue._OPENAI_REVENUE),
                                        *d_revenue._parse_revenue(d_revenue._ANTHROPIC_REVENUE))
        since = t_revenue._rev_caught_up(*d_revenue._parse_revenue(d_revenue._OPENAI_REVENUE),
                                  *d_revenue._parse_revenue(d_revenue._ANTHROPIC_REVENUE))
        assert at.slider(key="comb_n_recent").value == t_revenue._rev_year_n(cd, since)

    @pytest.mark.parametrize("as_of", ["Dec 2025", None])
    def test_milestones_floor_at_each_series_record_by_as_of(self, as_of):
        """Each company's milestone table starts at the first milestone above
        its own record by *Project as of*, so a backtest still predicts the
        ones reached later and one company's lead never hides the other's."""
        at = self._rev_app()
        if as_of:
            sb = at.selectbox(key="rev_proj_as_of")
            sb.set_value(next(o for o in sb.options if o.startswith(as_of))).run()
            _assert_no_error(at, "Revenue / backtest")
        tables = [el.value for el in at.table if "Milestone" in el.value.columns]
        cut = datetime.strptime(as_of, "%b %Y") if as_of else None
        for raw, tbl in zip([d_revenue._OPENAI_REVENUE, d_revenue._ANTHROPIC_REVENUE], tables):
            dates, vals = d_revenue._parse_revenue(raw)
            rec = max(v for d, v in zip(dates, vals)
                      if cut is None or (d.year, d.month) <= (cut.year, cut.month))
            first = next(lbl for v, lbl in t_revenue._REV_MILESTONES if v > rec)
            assert tbl["Milestone"].iloc[0] == first


    def test_chinese_labs_chart_renders_every_lab(self):
        import json
        at = self._rev_app()
        charts = at.get("plotly_chart")
        assert len(charts) == 4
        names = {t.get("name") for t in json.loads(charts[1].proto.spec)["data"]}
        assert set(d_revenue._CN_REVENUE) <= names
        assert len(at.dataframe[-1].value) == len(d_revenue._CN_REVENUE)

    def test_us_vs_china_closes_the_tab(self):
        import json
        at = self._rev_app()
        assert at.subheader[-1].value == "US vs China"
        charts = at.get("plotly_chart")
        names = [t.get("name") for t in json.loads(charts[-2].proto.spec)["data"]]
        assert "OpenAI + Anthropic" in names and "Chinese labs" in names
        ratio = [t.get("name") for t in json.loads(charts[-1].proto.spec)["data"]]
        assert len(ratio) == 2 and all(n.startswith("Top 2 vs top 2") for n in ratio)
        assert [m.label for m in at.metric][-4:] == [
            "US labs' ARR", "Chinese labs' ARR", "US ÷ China", "China's lag"]

    def test_sources_and_tables_say_what_they_are(self):
        """The caption names OpenAI's tracker source and Anthropic's
        disclosures; doubling periods carry full dates and growth in percent;
        a milestone median already past reads as the trend's, not a report."""
        at = self._rev_app()
        caps = " ".join(str(c.value) for c in at.caption)
        assert "TickerTrends" in caps and "company-disclosed" in caps
        doubling = [t.value for t in at.table if "Doubling Time" in t.value.columns]
        assert doubling
        for t in doubling:
            assert all(re.fullmatch(r"\+\d+%", g) for g in t["Growth"]), list(t["Growth"])
            assert all(re.search(r"[A-Z][a-z]{2} \d{2}, \d{4} → ", p) for p in t["Period"])
        now = datetime.now()
        for t in (t.value for t in at.table if "Milestone" in t.value.columns):
            for med in t["Median"]:
                try:
                    m = datetime.strptime(med.split(" (")[0], "%b %Y")
                except ValueError:
                    continue
                if (m.year, m.month) < (now.year, now.month):
                    assert med.endswith("(implied by trend, not yet reported)"), med


# ===========================================================================
# Compute vs Capabilities tab
# ===========================================================================

class TestDataCentersComputeEci:
    """Compute ⟷ ECI and ECI Forecasts, at the bottom of the Data Centers tab."""

    def test_renders_the_exchange_rate_and_forecast(self):
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Data Centers")
        text = (" ".join(str(m.value) for m in at.markdown) +
                " ".join(str(h.value) for h in at.subheader)).lower()
        for s in ("exchange rate", "two engines", "eci forecasts",
                  "time to reach the same eci"):
            assert s in text, s
        labels = " ".join(str(m.label) for m in at.metric)
        for s in ("End 2029", "Physical compute", "Algorithmic efficiency",
                  "Compute's share of ECI growth"):
            assert s in labels, s
        md = " ".join(str(m.value) for m in at.markdown)
        assert "2mo-capacity" in md
        # A longer chart range extends the forecast past 2029.
        at.radio(key="dc_end_year").set_value(2031).run()
        _assert_no_error(at, "Data Centers / through 2031")
        assert "End 2031" in " ".join(str(m.label) for m in at.metric)

    def test_not_on_the_china_tab(self):
        at = _fresh_app()
        at.run()
        _switch_tab(at, "China")
        heads = [str(h.value) for h in at.subheader]
        assert "Compute ⟷ ECI" not in heads and "ECI Forecasts" not in heads
        assert "China" in [str(h.value) for h in at.header]

class TestComputeVsCapabilities:
    """The China tab (was Compute/capabilities/diffusion)."""

    def _cc_app(self):
        at = _fresh_app()
        at.run()
        _switch_tab(at, "China")
        return at

    def test_us_capacity_end_is_dated_by_its_own_point(self):
        """The capacity hover's "~X by YYYY" names the last catalogued
        buildout point's year inside the window, not the horizon year."""
        at = self._cc_app()
        dcs = d_datacenters.load_data_centers()
        for yr in (2029, 2031):
            at.radio(key="cc_end_year").set_value(yr).run()
            _assert_no_error(at, f"China / through {yr}")
            text = " ".join(str(c.value) for c in at.caption)
            val, by = re.search(r"megaclusters \(Stargate, Hyperion…\) to "
                                r"~([\d.]+) by (\d{4})", text).groups()
            horizon = datetime(yr, 12, 31)
            last = [p for p in m_china._cc_trainflop_frontier(dcs, horizon, with_names=True)
                    if p[0] <= horizon][-1]
            assert int(by) == last[0].year
            assert val == f"{np.log10(last[1]):.1f}"

    def test_renders_every_section(self):
        """US vs. China ends with the takeoff chart and the breakdown of
        China's gain by source, measured then projected."""
        at = self._cc_app()
        text = (" ".join(str(m.value) for m in at.markdown) +
                " ".join(str(h.value) for h in at.subheader)).lower()
        for s in ("us vs. china", "the frontiers under the takeoff",
                  "what drives china's frontier"):
            assert s in text, s
        caps = " ".join(str(c.value) for c in at.caption)
        assert "distilling US models carries" in caps and "an attribution" in caps
        assert "papers and open code" in caps and "with theft off" in caps
        assert "if the chips from abroad stopped today" in text
        tab = next(t.value for t in at.table if "If China loses" in t.value.columns)
        assert len(tab) == 2 and any(c.startswith("ECI lost by end-") for c in tab.columns)

    def test_frontier_chart_runs_the_takeoff_and_the_breakdown_its_sources(self):
        """The frontier chart is Takeoff's section-5 chart, and the breakdown
        draws a measured bar and projected ones, with copying and every chip
        channel among its segments."""
        at = self._cc_app()
        figs = [json.loads(el.proto.spec) for el in at.get("plotly_chart")]
        names = [d.get("name", "") for f in figs for d in f["data"]]
        assert "China: projected (median)" in names
        assert "US: projected (median)" in names
        drv = next(f for f in figs
                   if any(d.get("name") == "Own research" for d in f["data"]))
        bars = {d["name"]: d["y"] for d in drv["data"]}
        for n in ("Compute: smuggled", "Compute: remote access abroad",
                  "Distillation of US models", "US methods diffusing"):
            assert n in bars, n
        periods = bars["Own research"]
        assert any("measured" in p for p in periods)
        assert any("takeoff" in p for p in periods)

    def test_dc_derivation_is_stated(self):
        """The tab says where its compute inputs come from: the
        US-vs-China cross-check caption names the Data Centers tab, and the
        China band is quoted
        against the catalogued paces rather than asserted in a vacuum."""
        at = self._cc_app()
        caps = " ".join(str(c.value) for c in at.caption).lower()
        assert "data centers tab" in caps
        assert "cross-check" in caps
        assert "china-accessible" in caps

    def test_run_length_toggle(self):
        """Switching to the 6-month window (the Pacing tab's options,
        verbatim) renders clean and relabels the capacity captions with the
        chosen window."""
        at = self._cc_app()
        at.selectbox(key="cc_run").set_value("6-month run").run()
        _assert_no_error(at, "Compute vs Capabilities / 6-month run")
        caps = " ".join(str(c.value) for c in at.caption)
        assert "6-month run" in caps

    def test_project_through_horizon(self):
        """The Projection range expander's 'Project through' year moves the
        end-year gap metric, at both ends of the offered range."""
        at = self._cc_app()
        at.radio(key="cc_end_year").set_value(2031).run()
        _assert_no_error(at, "Compute vs Capabilities / through 2031")
        labels = " ".join(str(m.label) for m in at.metric)
        assert "ECI gap end-2031" in labels
        at.radio(key="cc_end_year").set_value(2027).run()
        _assert_no_error(at, "Compute vs Capabilities / through 2027")
        labels = " ".join(str(m.label) for m in at.metric)
        assert "ECI gap end-2027" in labels and "ECI gap end-2029" not in labels

    def test_reset(self):
        at = self._cc_app()
        at.radio(key="cc_end_year").set_value(2031).run()
        _assert_no_error(at, "Compute vs Capabilities / through 2031")
        at.button(key="cc_reset").click().run()
        _assert_no_error(at, "after cc reset")
        assert at.radio(key="cc_end_year").value == 2029


class TestCcExplains:
    """The China tab states its question, defines its units, and its prose
    reads the numbers it describes."""

    def _app(self):
        at = _fresh_app()
        at.query_params["tab"] = "china"
        at.run()
        _assert_no_error(at, "China")
        return at

    def test_lead_and_glossary(self):
        at = self._app()
        assert at.header[0].value == "China"
        assert m_china._CC_LEAD in [m.value for m in at.markdown]
        caps = " ".join(str(c.value) for c in at.caption)
        for term in ("H100-equivalents", "Capabilities Index",
                     "a factor of 10", "+1 is ten times more compute"):
            assert term in caps, term
        assert "deep-ultraviolet" in " ".join(str(m.value) for m in at.markdown)

    def test_headline_cards_are_the_other_tabs_numbers(self):
        """At defaults the share card prints Data Centers' China headline,
        median and 80% range, and the remote-access and lead cards Pacing's
        today cell in the installed-compute row."""
        cards = {m.label: m for m in self._app().metric}
        share = cards["China's share of world AI compute"]
        total = cards["With remote access abroad"]
        lead = cards["US compute lead"]
        dc = _fresh_app()
        dc.query_params["tab"] = "datacenters"
        dc.run()
        _assert_no_error(dc, "Data Centers")
        head = next(m.value for m in dc.markdown if "in mainland China" in m.value)
        med, rng = re.search(r"\*\*(\d+)% \(([^)]+)\) in mainland China",
                             head).groups()
        assert share.value == f"{med}%"
        assert share.proto.delta == f"{rng} (80%)"
        pc = _fresh_app()
        pc.query_params["tab"] = "pacing"
        pc.run()
        _assert_no_error(pc, "Pacing")
        row = next(t.value.iloc[-1] for t in pc.table
                   if t.value.iloc[-1, 0].startswith("Installed compute"))
        cn, ratio = re.search(r"vs ([\d,]+)M H100e → US ([\d.,]+×)",
                              row.iloc[1]).groups()
        assert lead.value == ratio
        assert round(float(total.value.split("M")[0])) == int(cn.replace(",", ""))

    def test_gap_cards_today_in_months_end_year_from_the_takeoff(self):
        """Today's gap converts points to months at the US's climb; the
        end-year gap is the takeoff's, in points with its 80% range."""
        at = self._app()
        cards = {m.label: m for m in at.metric}
        today = cards["ECI gap today"]
        rate = float(re.search(r"climb, ([\d.]+) ECI a year", today.proto.help).group(1))
        pts = float(re.search(r"([\d.]+) pts", today.value).group(1))
        months = float(re.search(r"~(-?\d+) mo", today.proto.delta).group(1))
        assert abs(months - pts / rate * 12) <= 0.6 + 12 / rate
        end = next(m for k, m in cards.items() if k.startswith("ECI gap end-"))
        assert end.label.endswith("(takeoff)")
        assert "(80%)" in end.proto.delta and "Takeoff tab" in end.proto.help

    def test_prose_reads_the_live_fits(self):
        at = self._app()
        text = " ".join(str(m.value) for m in at.markdown)
        caps = " ".join(str(c.value) for c in at.caption)
        assert "Chart-A" not in caps and "widens only slowly" not in caps
        assert re.search(r"the gap (keeps widening|narrows|holds roughly steady)", caps)
        assert "about half or about twice" not in text
        assert "the share could be anywhere from about" in text

    def test_cts_2026_point_is_an_estimate(self):
        at = self._app()
        names = [t.get("name") for c in at.get("plotly_chart")
                 for t in json.loads(c.proto.spec)["data"]]
        assert "China estimate, 2026 (CTS)" in names
        assert "China actual, 2026 (CTS)" not in names


class TestCcDuvCeilingTab:
    """The CTS lithography ceiling, the China tab's last evidence section,
    just before the comparisons with the US."""

    _HEAD = "Lithography ceiling on China's chip output"

    def test_renders_before_us_vs_china_and_says_it_is_a_ceiling(self):
        at = _fresh_app()
        at.run()
        _switch_tab(at, "China")
        _assert_no_error(at, "CC / DUV ceiling")
        assert [str(h.value) for h in at.subheader][-3:] == [
            self._HEAD, "China's installed compute beside the US's", "US vs. China"]
        text = " ".join(str(m.value) for m in at.markdown)
        assert "not a forecast" in text
        caps = " ".join(str(c.value) for c in at.caption)
        assert "techstatecraft.org/duv" in caps


class TestCcComputeSourcesTab:
    """The China tab's sections in order: who holds the compute, China's
    compute by source, the lithography ceiling, China beside the US, then US
    vs. China."""

    _ORDER = ["Compute by company (end of 2025)", "Where China's compute comes from",
              TestCcDuvCeilingTab._HEAD, "China's installed compute beside the US's",
              "US vs. China"]

    def test_renders_in_order_and_cites_epoch(self):
        at = _fresh_app()
        at.run()
        _switch_tab(at, "China")
        _assert_no_error(at, "CC / compute sources")
        heads = [str(h.value) for h in at.subheader]
        assert [h for h in heads if h in self._ORDER] == self._ORDER
        assert heads[0] == self._ORDER[0]
        caps = " ".join(str(c.value) for c in at.caption)
        assert "epoch.ai/publications/chip-smuggling" in caps
        assert "Faded bars are projections" in caps
        names = [d.get("name", "") for el in at.get("plotly_chart")
                 for d in json.loads(el.proto.spec)["data"]]
        assert "United States" in names and "China: Smuggled" in names
        assert "is the US's multiple" in caps
        self._labels_sit_on_their_bars(at, "linear")
        at.toggle(key="cc_vsus_log").set_value(True).run()
        _assert_no_error(at, "CC / vs US log")
        self._labels_sit_on_their_bars(at, "log")

    def test_company_views_switch_the_bars(self):
        """*Compute by company* opens on the sourced view and each view
        draws its own China rows (`TestCcCompanies`)."""
        at = _fresh_app()
        at.query_params["tab"] = "china"
        at.run()
        _assert_no_error(at, "China")

        def names():
            spec = json.loads(at.get("plotly_chart")[0].proto.spec)
            return {y for d in spec["data"] for y in (d.get("y") or [])}
        assert m_china._CC_CN_UNNAMED in names()
        at.radio(key="cc_co_view").set_value("Best guess by company").run()
        _assert_no_error(at, "China / estimate")
        assert "DeepSeek" in names() and m_china._CC_CN_UNNAMED not in names()
        at.radio(key="cc_co_view").set_value("China as one country").run()
        _assert_no_error(at, "China / US only")
        assert m_china._CC_CN_ALL in names()
        assert any(m_china._CC_SITE_HEAD in str(m.value) for m in at.markdown)

    @staticmethod
    def _labels_sit_on_their_bars(at, axis):
        """test_the_labels_sit_on_their_bars_on_either_axis: each US multiple
        sits at its bar's top, in log10 units on a log axis."""
        spec = next(json.loads(el.proto.spec) for el in at.get("plotly_chart")
                    if any(d.get("name") == "United States"
                           for d in json.loads(el.proto.spec)["data"]))
        assert spec["layout"]["yaxis"].get("type", "linear") == axis
        us = next(d for d in spec["data"] if d.get("name") == "United States")
        tops = dict(zip(us["x"], us["y"]))
        marks = [a for a in spec["layout"]["annotations"]
                 if str(a.get("text", "")).endswith("\u00d7")]
        assert len(marks) == len(tops)
        for a in marks:
            want = tops[a["x"]]
            assert a["y"] == pytest.approx(np.log10(want) if axis == "log" else want)


    def test_the_legend_keys_channels_and_bases_apart(self):
        """Each by-source chart's legend shows every channel plain and two
        grey keys for the bases; the data bars, which carry the per-year
        fade and hatch, stay out of it."""
        at = _fresh_app()
        at.query_params["tab"] = "china"
        at.run()
        _assert_no_error(at, "China")
        charts = [json.loads(c.proto.spec) for c in at.get("plotly_chart")]
        charts = [c for c in charts if (c["layout"].get("yaxis", {}).get(
            "title", {}).get("text") == "Share of H100e")]
        assert len(charts) == 2
        labels = [lab for _k, lab, _c in m_china_sources._CN_SOURCES]
        for c in charts:
            shown = [d for d in c["data"] if d.get("showlegend") is not False]
            assert [d["name"] for d in shown] == labels + [
                "Projected (CTS)", "Our estimate (hatched)"]
            for d in shown[:len(labels)]:
                m = d["marker"]
                assert not (m.get("pattern") or {}).get("shape")
                assert m.get("opacity", 1) == 1
                assert d["y"] == [0.0]
            assert shown[-1]["marker"]["pattern"]["shape"] == "/"
            assert shown[-2]["marker"]["opacity"] < 1
            data = [d for d in c["data"] if d.get("showlegend") is False]
            assert {d["legendgroup"] for d in data} == {
                k for k, _l, _c in m_china_sources._CN_SOURCES}


class TestRsiTab:
    """CoBench score vs release date, plus the fitted trend."""

    def _rsi_app(self):
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Takeoff")
        return at

    def test_the_sections_chart_and_the_cards_date(self):
        """Every bar is dated once, on its milestone card. The per-section
        ETA pairs and projected-value rows those cards duplicated are gone;
        that each card still reproduces its own section's fit is pinned
        unit-side, by each section's test_eta_reproduces_the_section_defaults."""
        at = self._rsi_app()
        labels = [str(m.label) for m in at.metric]
        assert [l for l in labels
                if "median" in l.lower()] == ["Blended median"]
        assert not [l for l in labels if "EOY" in l or "Projected" in l]
        assert not [m for m in at.markdown if "When does" in str(m.value)]

    def test_every_chart_marks_today(self):
        """Every RSI chart on a calendar x-axis carries the dashed "Today"
        divider the other tabs' projection charts have — without it the fan's
        start reads as the last data point."""
        import json
        at = self._rsi_app()
        # The OECI-AECI map has no calendar axis. The blend's CDF is
        # excluded by its y-axis title: it draws no divider. Calendar charts are
        # the ones whose explicit x range is a pair of date strings.
        charts = [json.loads(el.proto.spec)["layout"]
                  for el in at.get("plotly_chart")[:_evidence_end_index(at) + 1]]
        def _calendar(L):
            x = L.get("xaxis") or {}
            rng = x.get("range") or []
            return (len(rng) == 2 and all(isinstance(v, str) for v in rng)
                    and L["yaxis"]["title"]["text"] != "Chance crossed by then")
        series = [L for L in charts if _calendar(L)]
        assert series and len(series) == len(charts) - 2
        for L in series:
            notes = [a for a in L.get("annotations", [])
                     if a.get("text") == "Today"]
            assert len(notes) == 1, L["yaxis"]["title"]
            assert any(sh.get("line", {}).get("dash") == "dash"
                       and sh.get("x0") == sh.get("x1")
                       for sh in L.get("shapes", []))

    def test_code_chart_draws_openai_beside_anthropic(self):
        """The code chart carries OpenAI's line as its own legend entry next to
        Anthropic's fitted trend, and the caption says which line is whose."""
        import json
        at = self._rsi_app()
        fig = next(sp for sp in (json.loads(el.proto.spec) for el in at.get("plotly_chart"))
                   if ((sp["layout"].get("yaxis") or {}).get("title") or {}).get("text")
                   == "Code per active contributor (× own pre-2025 average)")
        names = [t.get("name") or "" for t in fig["data"]]
        oai = next(t for t in fig["data"] if t.get("name") == "OpenAI, lines changed")
        assert oai["y"][-1] == 7.15
        assert oai["line"]["color"] == "#4F8DFD"  # orange is Anthropic's
        assert any(n.startswith("Anthropic fitted trend") for n in names)
        assert any("The blue line is OpenAI's" in str(c.value) for c in at.caption)

    def test_experiment_velocity_chart_and_blend(self):
        import json
        at = self._rsi_app()
        assert "Experiment velocity at OpenAI" in [str(h.value) for h in at.subheader]
        label = "OpenAI experiment velocity reaches 10×"
        assert label in [str(m.label) for m in at.metric]
        table = next(x.value for x in at.table if "Milestone" in x.value.columns)
        row = table[table["Milestone"] == label]
        assert len(row) == 1
        figures = [json.loads(el.proto.spec) for el in at.get("plotly_chart")]
        fig = next(f for f in figures if any(t.get('name') == 'OpenAI observations'
                                             for t in f['data']))
        assert any(s.get('y0') == s.get('y1') == 10 for s in fig['layout']['shapes'])
        # Today's diamond is the trend's own value, not Takeoff's set pace.
        [diamond] = [t for t in fig['data'] if t.get('mode') == 'markers+text']
        assert diamond['text'][0].startswith("today ") and diamond['text'][0].endswith(": trend")
        assert "Takeoff" not in diamond['text'][0]

    def test_rd_automation_section_and_blend_row(self):
        """The index's own section, card and weighted row — and the fitted
        markers carry the figure's published 90% intervals as error bars."""
        import json
        at = self._rsi_app()
        assert "R&D automation index" in [str(h.value) for h in at.subheader]
        label = "Claude leads 90% of Anthropic R&D"
        assert label in [str(m.label) for m in at.metric]
        t = next(x.value for x in at.table if "Milestone" in x.value.columns)
        row = t[t["Milestone"] == label]
        assert len(row) == 1
        figures = [json.loads(el.proto.spec) for el in at.get("plotly_chart")]
        fig = next(f for f in figures
                   if any(t.get("error_y") for t in f["data"]))
        obs = next(t for t in fig["data"] if t.get("error_y"))
        assert len(obs["x"]) == len(obs["error_y"]["array"])
        assert any(s.get("y0") == s.get("y1") == 90 for s in fig["layout"]["shapes"])
        # The rungs below AL4 ride the same chart as measured context.
        names = {t.get("name") for t in fig["data"]}
        assert d_rsi._RSI_AUTO_LABELS["al2"] in names
        assert d_rsi._RSI_AUTO_LABELS["al3"] in names

    def test_al5_rides_the_one_automation_chart(self):
        """AL5 has no section of its own: its fan, its flat-zero measurements
        and AL4's all share the single R&D automation chart, under one bar."""
        import json
        at = self._rsi_app()
        assert "Full autonomy (AL5)" not in [str(h.value) for h in at.subheader]
        label = f"AL5: {d_rsi._RSI_AL5_TARGET:.0f}% of R&D fully autonomous"
        assert label in [str(m.label) for m in at.metric]
        t = next(x.value for x in at.table if "Milestone" in x.value.columns)
        # A card on the tab, but outside the RSI projection.
        assert not (t["Milestone"] == label).any()
        figures = [json.loads(el.proto.spec) for el in at.get("plotly_chart")]
        fig = next(f for f in figures if any(
            "AL5 measured" in (tr.get("name") or "") for tr in f["data"]))
        # ... the same figure that carries the AL4 error bars and both fans.
        assert any(tr.get("error_y") for tr in fig["data"])
        names = [tr.get("name") or "" for tr in fig["data"]]
        assert any("AL5 median" in n for n in names)
        assert any("AL4+ median" in n for n in names)
        zeros = next(tr for tr in fig["data"]
                     if "AL5 measured" in (tr.get("name") or ""))
        assert set(zeros["y"]) == {0.0}
        # One bar, shared: two crossings of the same level, not two thresholds.
        bars = [s for s in fig["layout"]["shapes"]
                if s.get("y0") == s.get("y1") == d_rsi._RSI_AL5_TARGET]
        assert len(bars) == 1

    def test_the_limited_claude_note_is_on_both_research_benchmarks(self):
        """Fable 5.2 is trained to be limited at LLM research: TasteVal's and
        RSI Bench's opening lines both say so, with the footnote."""
        lines = [str(m.value) for m in self._rsi_app().markdown
                 if "Claude Fable 5.2 is" in str(m.value)]
        assert len(lines) == 2
        assert any("eight AI R&D tasks" in l for l in lines)
        assert any("45 short LLM research tasks" in l for l in lines)
        assert all("internal research models have no such limit" in l for l in lines)

    def test_tasteval_section_charts_without_dating(self):
        """TasteVal: the multiplier against the 1× expert line, run on as a fan
        from the post-break fit with today's diamond, then the paper's
        prediction curve against its card's bar, and no row in the
        automated-coder projection."""
        import json
        at = self._rsi_app()
        subs = [str(h.value) for h in at.subheader]
        assert subs.index("Research direction") + 1 == subs.index(
            "Research taste (TasteVal)")
        figures = [json.loads(el.proto.spec) for el in at.get("plotly_chart")]
        mult = next(f for f in figures if any(
            t.get("name") == "Frontier models (fitted)" for t in f["data"]))
        assert mult["layout"]["yaxis"]["type"] == "log"
        assert any(s.get("y0") == s.get("y1") == 1.0 for s in mult["layout"]["shapes"])
        names = {t.get("name") for t in mult["data"]}
        assert {"80% CI", "Median projection"} <= names
        assert ("Estimated from ECI (not scored)" in names) == bool(
            d_rsi._tasteval_eci_estimate(d_rsi.load_tasteval()))
        assert any(str(t.get("text", [""])[0]).startswith("today (est.)")
                   for t in mult["data"] if t.get("mode") == "markers+text")
        pred = next(f for f in figures if any(
            t.get("name") == "The fit" for t in f["data"]))
        bar = d_rsi._TASTEVAL_PREDICT_BASELINE - d_rsi._TASTEVAL_PREDICT_TARGET / 100 * (
            d_rsi._TASTEVAL_PREDICT_BASELINE - d_rsi._TASTEVAL_PREDICT_FLOOR)
        assert any(abs(s.get("y0", 0) - bar) < 1e-9 for s in pred["layout"]["shapes"])
        held = next(t for t in pred["data"]
                    if t.get("name") == "Scored after the paper")
        assert len(held["y"]) == len(d_rsi._TASTEVAL_PREDICT_HELDOUT)
        t = next(x.value for x in at.table if "Milestone" in x.value.columns)
        assert not t["Milestone"].str.contains("TasteVal").any()

    def test_the_rsi_tab_has_one_automation_chart(self):
        """The ladder diagnostic and the standalone AL5 chart were folded in;
        if a third reappears the tab is drifting back apart."""
        import json
        at = self._rsi_app()
        figures = [json.loads(el.proto.spec) for el in at.get("plotly_chart")]
        auto = [f for f in figures if any(
            "AL" in (tr.get("name") or "") for tr in f["data"])]
        assert len(auto) == 1

    def test_every_milestone_card_carries_its_caveats_on_hover(self):
        """Caveats ride the card they belong to rather than piling into one
        caption nobody reads: every card has a hover naming its fit and its
        clock, and the caption under them stays short."""
        at = self._rsi_app()
        helps = {str(m.label): (m.proto.help or "") for m in at.metric}
        t = next(x.value for x in at.table if "Milestone" in x.value.columns)
        milestones = list(t["Milestone"])
        assert len(milestones) == 11
        for lab in milestones:
            assert lab in helps, lab
            h = helps[lab]
            # Fitted cards name the tab defaults they reproduce; AL5 is no
            # fit of its own and names the AL4 fit it shifts.
            assert "defaults" in h or "fit" in h, lab
            assert "clock" in h or "releases" in h, lab
        cap = next(str(c.value) for c in at.caption if "hover a card" in str(c.value))
        assert len(cap) < 300
        # p50 and p80 differ: same fit, different reliability bar.
        assert helps["METR p50 horizon reaches 174h"] != \
            helps["METR p80 horizon reaches 174h"]

    def test_footnotes_anchor_to_their_phrase(self):
        """Footnotes hang off the words they qualify, not off markers parked
        at the end of the line: across every tab, no note falls back to a
        trailing `?`."""
        total = 0
        for tab, slug in _SLUG_FOR_TAB.items():
            at = _fresh_app()
            at.query_params["tab"] = slug
            at.run()
            _assert_no_error(at, f"footnotes / {tab}")
            assert at.session_state["_active_tab"] == tab
            for el in list(at.caption) + list(at.markdown):
                v = str(el.value)
                total += v.count('class="vp-fn-a')
                stray = re.findall(r'<span class="vp-fn(?: vp-fn-r)?">([^<]*)<',
                                   v)
                assert not stray, (tab, stray)
        assert total > 50            # the sweep is app-wide, not one tab

    def test_notyet_conditioning_toggle(self):
        """Default off: the blend table shows plain weights; toggling on adds
        the reality check's prior → effective reading, and off removes it."""
        at = self._rsi_app()
        assert at.checkbox(key="rsi_notyet").value is False
        t = next(x.value for x in at.table if "Milestone" in x.value.columns)
        assert not any("→" in w for w in t["Weight"])
        at.checkbox(key="rsi_notyet").set_value(True).run()
        _assert_no_error(at, "RSI / conditioning on")
        t = next(x.value for x in at.table if "Milestone" in x.value.columns)
        assert all("→" in w for w in t["Weight"])
        at.number_input(key="rsi_notyet_ramp").set_value(0.0).run()
        _assert_no_error(at, "RSI / ramp off")
        at.checkbox(key="rsi_notyet").set_value(False).run()
        _assert_no_error(at, "RSI / conditioning off")
        t = next(x.value for x in at.table if "Milestone" in x.value.columns)
        assert not any("→" in w for w in t["Weight"])

    def test_subjective_penalty_slider(self):
        at = self._rsi_app()
        assert at.slider(key="rsi_atc_penalty").value == 0
        at.slider(key="rsi_atc_penalty").set_value(50).run()
        _assert_no_error(at, "RSI / subjective penalty")
        assert any("becomes 5%" in c.value for c in at.caption)
        at.checkbox(key="rsi_notyet").set_value(True).run()
        _assert_no_error(at, "RSI / penalty with conditioning")
        assert at.slider(key="rsi_atc_penalty").value == 50
        at.slider(key="rsi_atc_penalty").set_value(0).run()
        _assert_no_error(at, "RSI / penalty off")
        assert not any("becomes 5%" in c.value for c in at.caption)

    def test_horizon_selector(self):
        """The tab's one *Project through* year sets the evidence charts' reach
        too, capped where their daily fans would outgrow memory."""
        at = self._rsi_app()
        assert at.number_input(key="tk_end_year").value == 2030

        def _al5_end(at):
            [trace] = [t for el in at.get("plotly_chart")
                       for t in json.loads(el.proto.spec)["data"]
                       if t.get("name") == "AL5 median (assumed lag)"]
            return max(trace["x"])[:4]

        assert _al5_end(at) == "2030"
        at.number_input(key="tk_end_year").set_value(2035).run()
        _assert_no_error(at, "Takeoff / project through 2035")
        assert _al5_end(at) == str(m_rsi_evidence._RSI_MAX_END_YEAR)


class TestTakeoffTab:
    def _app(self):
        at = _fresh_app()
        at.query_params["tab"] = "takeoff"
        at.run()
        _assert_no_error(at, "Takeoff / deep link")
        return at

    def test_evidence_sections_fold_under_their_headings(self):
        """Each evidence section is a visible heading over one collapsed line
        naming its latest reading; the chart sits inside."""
        at = self._app()
        folds = [e for e in at.expander if e.label.endswith("*chart and details*")]
        assert len(folds) == 11
        assert all(e.label.startswith("Latest **") for e in folds)
        assert all(e.get("plotly_chart") for e in folds)
        heads = [h.value for h in at.subheader]
        for head in ("CoBench", "Research direction", "METR's acceleration assessment"):
            assert head in heads

    def test_metr_chart_carries_the_internal_models_after_metrs(self):
        """Models newer than METR's assessment (Anthropic's own AECI chart) sit on
        METR's chart as their AECI and projected ECI, apart from METR's fit."""
        at = self._app()
        spec = next(json.loads(c.proto.spec) for c in at.get("plotly_chart")
                    if any((d.get("name") or "").startswith("Fit by end of training")
                           for d in json.loads(c.proto.spec)["data"]))
        later = {d["name"]: d for d in spec["data"] if (d.get("name") or "").startswith("Later internal")}
        assert set(later) == {"Later internal (Anthropic's chart): ECI, projected",
                              "Later internal: Anthropic's own AECI"}
        for d in later.values():
            assert [t.split(" (internal)")[0] for t in d["hovertext"]] == ["Model 5", "Model 7"]


    def test_jump_bar_targets_every_heading(self):
        """Every jump-bar link names a heading the tab draws, under the id
        Streamlit gives it."""
        from tracker.captions import _heading_anchor
        from tracker.models.takeoff import _TK_JUMP_ROWS
        at = self._app()
        heads = {h.value for h in at.header} | {h.value for h in at.subheader}
        targets = [head for _, links in _TK_JUMP_ROWS for head, _ in links]
        assert set(targets) <= heads, set(targets) - heads
        bar = next(m.value for m in at.markdown if "**Evidence:**" in m.value)
        for head in targets:
            assert f"to={_heading_anchor(head)})" in bar
        # Ids as Streamlit's frontend builds them, read off the live page.
        assert _heading_anchor("R&D automation index") == "r-and-d-automation-index"
        assert _heading_anchor("CoBench") == "co-bench"
        assert _heading_anchor("METR's acceleration assessment") == \
            "metrs-acceleration-assessment"

    def test_single_futures_draw_three_paths_inside_the_chart(self):
        """Off by default; on, the Projected ECI chart gains three thin single
        scenarios spanning the median's dates, distinct, each hover naming its
        RSI percentile."""
        def eci_chart(at):
            return next(s for s in (json.loads(c.proto.spec) for c in _tk_charts(at))
                        if any(d.get("name") == "Projected ECI" for d in s["data"]))

        at = self._app()
        assert not any(d.get("name") == "Single futures" for d in eci_chart(at)["data"])
        at.checkbox(key="tk_single_futures").check().run()
        _assert_no_error(at, "Takeoff / single futures")
        spec = eci_chart(at)
        [median] = [d for d in spec["data"] if d.get("name") == "Projected ECI"]
        futures = [d for d in spec["data"] if d.get("name") == "Single futures"]
        assert len(futures) == 3
        assert [f["hovertemplate"].split("th-")[0] for f in futures] == ["10", "50", "90"]
        assert len({json.dumps(f["y"]) for f in futures}) == 3
        for f in futures:
            assert f["x"] == median["x"]
            assert median["x"][0] <= f["x"][0] and f["x"][-1] <= median["x"][-1]

    def test_default_render_and_stable_rerun(self):
        at = self._app()
        assert at.session_state["_active_tab"] == "Takeoff"
        assert any(h.value == "Takeoff" for h in at.header)
        # RSI evidence, capability pace, net pace, pace factors, their multiplication,
        # compute, people, ECI, yearly progress, the distributions, China's takeoff and its pace.
        assert len(_tk_charts(at)) == 18
        # The evidence first, then the takeoff model.
        # The takeoff model's loop and cards lead, then the evidence, then the
        # model's charts.
        assert [h.value for h in at.header] == ["Takeoff", "The evidence",
                                                "Inside the takeoff model"]
        subs = [s.value for s in at.subheader]
        assert subs.index("CoBench") < subs.index("Automated coder projection")
        # The workforce is an expander under section 2, not a heading.
        assert subs[subs.index("Automated coder projection") + 1:][:6] == [
            "METR's acceleration assessment",
            "What the evidence feeds in", "1. Research speeds up", "2. People step out of the loop",
            "3. What it does to capability (ECI)", "4. When it happens, and how fast"]
        # China's takeoff closes the model, after section 4.
        assert subs.index("5. China's takeoff") == subs.index("4. When it happens, and how fast") + 1
        folded = {e.label for e in at.expander}
        for label in ("Milestone weights and dates", "Set your own weights",
                      "Why this isn't METR's ~2×", "What moves the pace", "Compute",
                      "Anthropic's research workforce",
                      "How fast ECI climbs, and 2025-level progress each year"):
            assert label in folded, label
        assert any(l.startswith("The multiplication at ") for l in folded)
        import json
        dist = json.loads(_tk_charts(at)[15].proto.spec)
        # Density and cumulative share for RSI, ultraintelligence and the gap.
        assert len(dist["data"]) == 6
        import base64
        ys = lambda y: (np.frombuffer(base64.b64decode(y["bdata"]), dtype=y["dtype"])
                        if isinstance(y, dict) else np.asarray(y, dtype=float))
        cdfs = [ys(d["y"]) for d in dist["data"] if d.get("yaxis") in ("y3", "y4")]
        assert len(cdfs) == 3
        assert all(((0 <= y) & (y <= 100)).all() and (np.diff(y) >= -1e-9).all() for y in cdfs)
        assert at.number_input(key="tk_end_year").value == 2030
        evidence = json.loads(_tk_charts(at)[0].proto.spec)
        titles = " ".join(a["text"] for a in evidence["layout"]["annotations"])
        for name in ("Next-step + TasteVal", "Staff speedup", "Experiments/researcher"):
            assert name in titles
        yearly = json.loads(_tk_charts(at)[14].proto.spec)
        # Last year measured, this year partly, then each year to the sidebar's.
        assert yearly["data"][0]["x"] == list(range(datetime.now().year - 1, 2031))
        assert yearly["layout"]["yaxis"]["title"]["text"] == "Years of 2025-level ECI progress"
        compute = json.loads(_tk_charts(at)[6].proto.spec)
        assert {"Compute in the model", "Middle 80% of scenarios"} <= {
            d.get("name") for d in compute["data"]}
        assert compute["layout"]["yaxis"]["type"] == "log"
        assert {"Coding automated", "RSI", "Ultraintelligence"} <= {
            a.get("text") for a in compute["layout"]["annotations"]}
        eci = json.loads(_tk_charts(at)[12].proto.spec)
        [projected] = [d for d in eci["data"] if d.get("name") == "Projected ECI"]
        # The axis ends on the sidebar's year end; the line runs a month past it.
        assert eci["layout"]["xaxis"]["range"][1].startswith("2030-12-31")
        assert projected["x"][-1] > "2030-12-31"
        import base64

        def _ys(trace):
            y = trace["y"]
            return (np.frombuffer(base64.b64decode(y["bdata"]), dtype=y["dtype"])
                    if isinstance(y, dict) else np.asarray(y, dtype=float))

        traces = {d.get("name"): d for d in eci["data"]}
        for name in ("Projected ECI", "Projected ECI: 10th percentile"):
            assert np.all(np.diff(_ys(traces[name])) >= -1e-9), name   # no step down
        # Monthly grid: today plus the floor's months.
        floored = slice(0, int(round(m_takeoff._TK_ECI_FLOOR_YEARS * 12)) + 1)
        # The floor holds per scenario from its own start (`_tk_start_draws`),
        # and the trend is drawn from the median start: so the 10th percentile
        # clears it less the start spread's own 10th percentile.
        starts = m_takeoff._tk_start_draws(m_takeoff._TK_ECI_TODAY, 20_000, 0)[0]
        low = float(np.quantile(starts, 0.1) - np.median(starts))
        assert np.all(_ys(traces["Projected ECI: 10th percentile"])[floored]
                      >= _ys(traces["Today's trend continued"])[floored] + low - 0.3)
        capability = json.loads(_tk_charts(at)[4].proto.spec)
        assert "Pace from capability" in {d.get("name") for d in capability["data"]}
        pace = json.loads(_tk_charts(at)[5].proto.spec)
        assert {"Modeled research pace", "If AI stopped improving today"} <= {
            d.get("name") for d in pace["data"]}
        # Today's pace is set, not inherited from the experiment proxy.
        [modeled] = [d for d in pace["data"] if d.get("name") == "Modeled research pace"]
        y0 = modeled["y"]
        if isinstance(y0, dict):          # plotly's packed binary arrays
            import base64
            y0 = np.frombuffer(base64.b64decode(y0["bdata"]), dtype=y0["dtype"])
        assert float(y0[0]) == pytest.approx(
            vp_pace_today(), rel=0.05)
        # Draws run to the horizon, so there is no held-pace tail to label.
        assert not any("hold their last pace" in a.get("text", "")
                   for a in pace["layout"]["annotations"])
        factors = json.loads(_tk_charts(at)[2].proto.spec)
        assert [d["name"] for d in factors["data"]] == [
            "Human researchers", "AI capabilities", "Compute", "Research judgment", "Harder ideas (divides)",
            "Net research pace"]
        # Today's pace times each factor, then the net pace's own median.
        mult = json.loads(_tk_charts(at)[3].proto.spec)
        assert mult["data"][0]["x"][:6] == [
            "Today's pace", "Compute", "Human researchers", "AI capabilities",
            "Research judgment", "Harder ideas"]
        assert mult["data"][0]["x"][-1].startswith("Net pace")
        assert mult["data"][0]["text"][0] == f'{vp_pace_today():g}\u00d7'
        # The experiment panel runs on to today's pace, marked.
        assert any(d.get("mode") == "markers+text" and "today" in d["text"][0]
                   for d in evidence["data"])
        [flow] = at.get("graphviz_chart")
        assert "Research judgment" in flow.proto.spec and "Today's pace" in flow.proto.spec
        parts = json.loads(_tk_charts(at)[7].proto.spec)
        assert [d["name"] for d in parts["data"]] == [
            "Training", "Experiments", "Running AI researchers"]
        assert {d.get("stackgroup") for d in parts["data"]} == {"parts"}
        split = json.loads(_tk_charts(at)[8].proto.spec)
        assert [d["name"] for d in split["data"]] == [
            "Training", "Running AI researchers", "Experiments"]
        people = json.loads(_tk_charts(at)[9].proto.spec)
        workforce = json.loads(_tk_charts(at)[11].proto.spec)
        assert {"AI researchers", "Human researchers", "Total (humans + AI), FTE"} <= {
            d.get("name") for d in workforce["data"] if d.get("showlegend") is not False}
        # One legend entry per concept: no name shows twice.
        shown = [d.get("name") for d in workforce["data"]
                 if d.get("showlegend") is not False and d.get("mode") == "lines"
                 and (d.get("line") or {}).get("width", 0) > 0]
        assert len(shown) == len(set(shown))
        # Three stages (band edges + median each), each stage's past and its
        # no-data stretch with a band apiece, two legend keys, the measured index history, then
        # today's diamond on research direction.
        assert len(people["data"]) == 25
        assert people["data"][-2]["name"] == "Measured: R&D automation index (all stages)"
        assert people["data"][-1]["name"] == "Today"
        lines = {d["name"]: d for d in people["data"] if d.get("x")}
        for stage, key in (("Research direction", "direction"),
                           ("Experiment design and interpretation", "experiments"),
                           ("Verification and integration", "verification")):
            past, gap = lines[f"{stage}: past estimate"], lines[f"{stage}: no data yet"]
            # The past stops at the last reading; the gap joins it to the projection.
            assert past["x"] == people["data"][-2]["x"]
            assert gap["x"][0] == past["x"][-1]
            assert gap["y"][0] == pytest.approx(past["y"][-1])
            # On trend, not held flat: read off the run's setting, since the drawn
            # start is a median of spread draws (~3 points of noise at test samples).
            assert at.session_state[f"tk_human_{key}"] < gap["y"][0] - 1
            assert gap["x"][-1][:10] == lines[stage]["x"][0][:10]
            assert gap["line"]["dash"] == "dot" and "dash" not in past["line"]
        heads = [a["text"] for a in people["layout"]["annotations"]]
        for era in ("<b>Past</b><br>measured", "<b>Past</b><br>no data",
                    "<b>Future</b><br>projected"):
            assert era in heads
        assert any(h.startswith("<b>Today</b>") for h in heads)
        assert [s["y0"] for s in people["layout"]["shapes"]
                if s.get("yref") == "y"] == [5]
        before = [(m.label, m.value) for m in at.metric]
        at.run()
        assert [(m.label, m.value) for m in at.metric] == before
        labels = [m.label for m in at.metric]
        labels = labels[labels.index("Full coding automation"):]
        assert labels[:6] == ["Full coding automation",
                              "RSI: AI directs research",
                              "Ultraintelligence: ECI 250",
                              "Coding automation \u2192 RSI",
                              "RSI \u2192 ultraintelligence",
                              "Progress in RSI's first year"]
        cis = [c.value for c in at.caption if c.value.startswith("80% CI: ")]
        assert len(cis) >= 5
        assert len([c for c in at.caption if c.value.startswith("90% CI: ")]) == 6
        assert not at.warning
        # The loading bars (the app's first-run one and Takeoff's) stay until
        # the page is drawn, then go; later reruns skip the first-run bar.
        assert not at.get("progress")
        assert at.session_state["_vp_booted"]

    def test_ultraintelligence_threshold_moves_the_card_chart_and_explainer(self):
        """`tk_ultra_eci` relabels the card, lifts the
        chart's view with it, never brings ultraintelligence sooner, and shows
        in the explainer; the default leaves the card at ECI 250."""
        at = self._app()

        def ultra(at):
            card = next(m for m in at.metric if m.label.startswith("Ultraintelligence: ECI"))
            eci = next(json.loads(c.proto.spec) for c in _tk_charts(at)
                       if any(d.get("name") == "Projected ECI"
                              for d in json.loads(c.proto.spec)["data"]))
            return card, eci
        card, eci = ultra(at)
        assert card.label == "Ultraintelligence: ECI 250"
        assert eci["layout"]["yaxis"]["range"][1] == 300
        explainer = next(e for e in at.expander if "ultraintelligence" in e.label)
        assert "I. J. Good" in explainer.markdown[0].value
        default_when = datetime.strptime(card.value, "%b %Y")
        at.number_input(key="tk_ultra_eci").set_value(300.0).run()
        _assert_no_error(at, "Takeoff / ultraintelligence at ECI 300")
        card, eci = ultra(at)
        assert card.label == "Ultraintelligence: ECI 300"
        assert eci["layout"]["yaxis"]["range"][1] == 350
        try:
            assert datetime.strptime(card.value, "%b %Y") >= default_when
        except ValueError:
            assert card.value.startswith(("After", "after", "Beyond", "\u2014")), card.value
        explainer = next(e for e in at.expander if "ultraintelligence" in e.label)
        assert "This view uses ECI 300" in explainer.markdown[0].value

    def test_takeoff_refreshes_an_old_imported_model(self, monkeypatch):
        import takeoff_model as tk

        def old_simulator(*args, **kwargs):
            raise AssertionError("The stale imported simulator must be refreshed")

        monkeypatch.setattr(tk, "SOURCE_DIGEST", "older-model-without-workflow-progress")
        monkeypatch.setattr(tk, "simulate", old_simulator)
        at = self._app()
        assert tk.simulate is not old_simulator
        assert len(_tk_charts(at)) == 18

    def test_present_day_feedback_and_evidence_calibration(self, monkeypatch):
        import takeoff_model as tk
        captured = []
        original = tk.simulate

        def capture(params, **kwargs):
            result = original(params, **kwargs)
            if kwargs.get("follower") is None:     # the US run, not China's
                captured.append(result)
            return result

        monkeypatch.setattr(tk, "simulate", capture)
        at = self._app()
        at.number_input(key="tk_seed").set_value(81219).run()
        r = captured[-1]
        # Default 0: a count of experiments cannot see better-chosen ones.
        assert at.number_input(key="tk_cal_weight").value == 0
        assert r["params"]["taste_slope"] == at.number_input(key="tk_taste_slope").value
        at.number_input(key="tk_cal_weight").set_value(50.0).run()
        assert captured[-1]["params"]["taste_slope"] != at.number_input(key="tk_taste_slope").value
        at.number_input(key="tk_cal_weight").set_value(100.0)
        at.number_input(key="tk_cal_validated").set_value(1.0).run()
        assert captured[-1]["params"]["taste_slope"] == 0
        _assert_no_error(at, "Takeoff / measured progress calibration")
        at.button(key="tk_fit_verification").click().run()
        assert "positive matched-project hours" in at.session_state["_tk_fit_message"]
        at.number_input(key="tk_measure_baseline").set_value(10.0)
        at.number_input(key="tk_measure_before").set_value(5.0)
        at.number_input(key="tk_measure_now").set_value(2.5).run()
        at.button(key="tk_fit_verification").click().run()
        assert at.number_input(key="tk_human_verification").value == 25.0
        # One halving over the evidence window: faster than the index's default.
        assert (at.number_input(key="tk_half_verification").value
                < m_takeoff._TK_DEFAULTS["tk_half_verification"])
        _assert_no_error(at, "Takeoff / matched intervention hours")
        fresh = _fresh_app()
        fresh.query_params.update(dict(at.query_params))
        fresh.run()
        assert fresh.number_input(key="tk_cal_validated").value == 1.0
        assert fresh.number_input(key="tk_human_verification").value == 25.0

    def test_human_uplift_is_a_setting_both_runs_read(self, monkeypatch):
        """`tk_human_uplift` defaults to 0.75, its help gives the drawn 90% range at
        the current value, the US and China runs both get it, and it survives a
        shared URL and goes back on reset."""
        import takeoff_model as tk
        seen = []
        original = tk.simulate

        def capture(params, **kwargs):
            seen.append((kwargs.get("follower") is not None, params["human_uplift"]))
            return original(params, **kwargs)

        monkeypatch.setattr(tk, "simulate", capture)
        at = self._app()
        box = at.number_input(key="tk_human_uplift")
        assert box.value == 0.75 and box.min == 0.0 and box.max == 1.0
        lo, hi = m_takeoff._tk_uplift_band(0.75)
        assert (round(lo, 2), round(hi, 2)) == (0.35, 0.94)
        assert "between 0.35 and 0.94" in box.help
        assert "human_uplift_spread" in m_takeoff._TK_NOT_WIDGETS
        assert not [n for n in at.number_input if n.key == "tk_human_uplift_spread"]
        seen.clear()
        box.set_value(0.8).run()
        _assert_no_error(at, "Takeoff / human uplift 0.8")
        assert {follower for follower, _ in seen} == {False, True}
        assert all(u == 0.8 for _, u in seen)
        assert _qp(at, "tk_human_uplift") == ["0.8"]
        assert "between 0.41 and 0.96" in at.number_input(key="tk_human_uplift").help
        fresh = _fresh_app()
        fresh.query_params.update(dict(at.query_params))
        fresh.run()
        assert fresh.number_input(key="tk_human_uplift").value == 0.8
        at.button(key="tk_reset").click().run()
        assert at.number_input(key="tk_human_uplift").value == 0.75

    def test_coding_slope_follows_human_uplift(self):
        """Moving the uplift re-fits the coding elasticity, which a link then
        leaves out; a fresh session from that link shows the same fit; a
        hand-set slope stays through an uplift change and goes into the link."""
        d = m_takeoff._TK_DEFAULTS
        fit = lambda u: m_takeoff._tk_coding_fit(u, d["tk_cal_capability"], d["tk_cal_compute"],
                                          d["tk_software_months"])
        at = self._app()
        assert at.number_input(key="tk_coding_slope").value == fit(0.75) == d["tk_coding_slope"]
        at.number_input(key="tk_human_uplift").set_value(0.25).run()
        _assert_no_error(at, "Takeoff / uplift 0.25")
        box = at.number_input(key="tk_coding_slope")
        assert box.value == fit(0.25) > 2.0 and box.max >= box.value
        assert "tk_coding_slope" not in at.query_params
        fresh = _fresh_app()
        fresh.query_params.update(dict(at.query_params))
        fresh.run()
        assert fresh.number_input(key="tk_coding_slope").value == fit(0.25)
        at.number_input(key="tk_coding_slope").set_value(1.2).run()
        at.number_input(key="tk_human_uplift").set_value(0.5).run()
        assert at.number_input(key="tk_coding_slope").value == 1.2
        assert _qp(at, "tk_coding_slope") == ["1.2"]

    @staticmethod
    def _al5_card(at):
        """(median, 80% CI caption) of the Capabilities Milestones AL5 card."""
        want = None
        for e in _in_order(at._tree):
            if e.type == "metric" and e.label.startswith("AL5:"):
                want = e.value
            elif want and e.type == "caption" and e.value.startswith("80% CI"):
                return want, e.value
        raise AssertionError("no AL5 card")

    def test_the_al5_card_follows_the_simulation(self):
        """The AL5 card is an output of the run: never after RSI, moved by the
        run's settings and not by the chart's own lag box."""
        at = self._app()
        def dates(at):
            rsi = next(m.value for m in at.metric if m.label.startswith("RSI: AI directs"))
            return (datetime.strptime(self._al5_card(at)[0], "%b %Y"),
                    datetime.strptime(rsi, "%b %Y"))
        al5, rsi = dates(at)
        assert al5 <= rsi
        card = self._al5_card(at)
        at.number_input(key="rsi_al5_lag_mo").set_value(24.0).run()
        _assert_no_error(at, "Takeoff / AL5 lag 24 months")
        assert self._al5_card(at) == card
        at.checkbox(key="tk_rsi_autopilot").set_value(False).run()
        _assert_no_error(at, "Takeoff / autopilot off")
        assert dates(at)[0] >= al5

    def test_grounded_thresholds_and_workflow_floor(self):
        """A human-work floor above the RSI bar rules RSI out, and reset restores it."""
        at = self._app()
        assert at.number_input(key="tk_full_human").value == 5.0
        assert any("2. People step out of the loop" in s.value for s in at.subheader)
        rsi_label = "RSI: AI directs research"
        median = next(m.value for m in at.metric if m.label == rsi_label)
        assert median != "Beyond horizon"
        # The line under the RSI definition gives the card's median as months from now.
        odds = next(m.value for m in at.markdown if m.value.startswith("The model below gives"))
        assert re.search(r"a 10% chance that RSI is technically possible within "
                         r"(\S+ (months?|years)|a month)", odds)
        card = datetime.strptime(median, "%b %Y")
        card_months = 12 * (card.year - date.today().year) + card.month - date.today().month
        said = re.search(r"a 50% chance within (\d+) months", odds)
        assert said and abs(int(said.group(1)) - card_months) <= 1
        assert m_takeoff._TK_ODDS_CAVEAT in [c.value for c in at.caption]
        at.number_input(key="tk_human_floor").set_value(6.0).run()
        _assert_no_error(at, "Takeoff / persistent human bottleneck")
        assert next(m.value for m in at.metric if m.label == rsi_label) == "Beyond horizon"
        odds = next(m.value for m in at.markdown if m.value.startswith("The model below gives"))
        assert "Beyond horizon" not in odds and "less than a 50% chance by" in odds
        assert not any(m.label == "ECI when RSI arrives" for m in at.metric)
        assert _qp(at, "tk_human_floor") == ["6.0"]
        # The bar's own help says why: it names the floor it now sits under, and
        # it cannot be set to 0, which no halving ever reaches.
        bar = at.number_input(key="tk_full_human")
        assert "(now 6%)" in bar.help and bar.min == 1.0
        at.button(key="tk_reset").click().run()
        assert at.number_input(key="tk_human_floor").value == 0.0

    def test_human_share_table_reads_the_priors_as_they_stand(self):
        """Section 2's table is the index's mix times the per-level hours, with
        no speed-up input; on one trend for all work each stage's last cell is its
        starting share, and with work split by type a line gives the starts."""
        at = self._app()
        starts = [at.number_input(key="tk_human_" + k).value for k in m_takeoff.takeoff.WORKFLOW_KEYS]
        line = next(c.value for c in at.caption if "the model starts from" in str(c.value))
        assert all(f"{v:.0f}% for " in line for v in starts)
        assert not [n for n in at.number_input if n.key == "tk_human_accel"]
        table = next(df.value for df in at.dataframe
                     if "All stages, weighted" in df.value.columns)
        share = m_takeoff._tk_ladder_human_share(m_takeoff._tk_ladder_start_row())
        assert table["All stages, weighted"].iloc[-1] == f"{100 * share:.1f}%"
        one = m_takeoff._tk_stage_starts(m_takeoff._TK_TREND_SAME, 0.5)
        assert table.iloc[-1, 2] == f"{one['tk_human_direction']:.1f}%"
        activities = next(df.value for df in at.dataframe
                          if "Share of people's time today" in df.value.columns)
        assert list(activities["Activity"]) == [a[0] for a in m_takeoff._TK_ACTIVITIES]
        assert any("however fast AI is" in str(c.value) for c in at.caption)
        assert activities["OpenAI: agents finish unaided"].iloc[3].startswith("Build: ")

    @pytest.mark.parametrize("bad,fix,message", [
        # A floor above a stage's starting share is inconsistent.
        ((("tk_human_experiments", 5.0), ("tk_human_floor", 10.0)),
         ("tk_human_experiments", 30.0), "starting human work"),
        ((("tk_training_share", 70),), ("tk_experiment_share", 20), "Reserve positive compute"),
    ])
    def test_invalid_input_is_recoverable(self, bad, fix, message):
        """An inconsistent setting shows the model's error, not a crash, and
        correcting a second setting clears it."""
        at = self._app()
        for key, value in bad:
            at.number_input(key=key).set_value(value)
        at.run()
        _assert_no_error(at, f"Takeoff / invalid {bad[-1][0]}")
        assert any(message in e.value for e in at.error)
        at.number_input(key=fix[0]).set_value(fix[1]).run()
        _assert_no_error(at, f"Takeoff / corrected {fix[0]}")
        assert not at.error

    @pytest.mark.parametrize("condition,timing", [
        ("1", "Training run finished"), ("0", "Model release")])
    def test_coding_automation_inherits_the_exact_final_rsi_cdf(self, monkeypatch,
                                                             condition, timing):
        import json
        import takeoff_model as tk
        captured = []
        original = tk.simulate

        def capture(*args, **kwargs):
            if kwargs.get("follower") is None:     # the US run, not China's
                captured.append(kwargs["onset_years"].copy())
            return original(*args, **kwargs)

        monkeypatch.setattr(tk, "simulate", capture)
        at = _fresh_app()
        # Takeoff re-pairs every `_TK_DRAW_STRIDE`th of these dates with its
        # scenarios, so their CDF is the RSI tab's to within one full-sample draw.
        at.query_params.update(tab="takeoff", rsi_atc_penalty="50",
                               rsi_timing=timing, rsi_notyet=condition, rsi_notyet_ramp="180",
                               pc_rsiw_rli_90="70", tk_seed="9182")
        at.run()
        _assert_no_error(at, "RSI / inherited configuration")
        curve = json.loads(at.get("plotly_chart")[_rsi_cdf_index(at)].proto.spec)["data"][-1]
        today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        grid = np.array([(datetime.fromisoformat(d) - today).total_seconds()
                         / (365.25 * 86400) for d in curve["x"]])
        _switch_tab(at, "Takeoff")
        assert captured
        np.testing.assert_allclose(100 * tk.cdf(captured[-1], grid), curve["y"],
                                   rtol=0, atol=100 / N_SAMPLES + 1e-9)
        assert at.session_state["rsi_atc_penalty"] == 50
        assert at.session_state["pc_rsiw_rli_90"] == 70
        _switch_tab(at, "Takeoff")
        assert at.slider(key="rsi_atc_penalty").value == 50
        second = json.loads(at.get("plotly_chart")[_rsi_cdf_index(at)].proto.spec)["data"][-1]
        assert second["y"] == curve["y"]

    def test_horizon_resets_and_rsi_settings_survive_reset(self):
        """*Reset takeoff assumptions* restores the Takeoff horizon but keeps the RSI
        settings Takeoff inherits."""
        at = _fresh_app()
        at.query_params.update(tab="takeoff", rsi_atc_penalty="50")
        at.run()
        _assert_no_error(at, "Takeoff / inherited RSI penalty")
        assert at.session_state["rsi_atc_penalty"] == 50
        cards = [(m.label, m.value) for m in at.metric]
        at.number_input(key="tk_end_year").set_value(2035).run()
        _assert_no_error(at, "Takeoff / year end")
        assert _qp(at, "tk_end_year") == ["2035"]
        # The year crops the charts; the cards come from scenarios run to 2040.
        assert [(m.label, m.value) for m in at.metric] == cards
        eci = json.loads(_tk_charts(at)[12].proto.spec)
        assert eci["layout"]["xaxis"]["range"][1].startswith("2035-12-31")
        at.button(key="tk_reset").click().run()
        assert at.number_input(key="tk_end_year").value == 2030
        assert "tk_end_year" not in at.query_params
        assert at.session_state["rsi_atc_penalty"] == 50

    def test_horizon_at_its_minimum_renders(self):
        """*Project through* this year leaves under the rate chart's six-month
        window: the chart gives way to a caption and every section after it
        still draws."""
        at = self._app()
        at.number_input(key="tk_end_year").set_value(datetime.now().year).run()
        _assert_no_error(at, "Takeoff / project through this year")
        assert any("six-month rate" in c.value for c in at.caption)
        assert any(e.label.startswith("How fast ECI climbs") for e in at.expander)

    def test_reset_and_url_roundtrip(self):
        at = self._app()
        assert not _has_widget(at, "button", "tk_preset_Central")
        at.number_input(key="tk_transfer").set_value(20).run()
        _assert_no_error(at, "Takeoff / low transfer")
        assert _qp(at, "tk_transfer") == ["20"]
        fresh = _fresh_app()
        fresh.query_params.update(dict(at.query_params))
        fresh.run()
        _assert_no_error(fresh, "Takeoff / shared scenario")
        assert fresh.number_input(key="tk_transfer").value == 20
        at.button(key="tk_reset").click().run()
        assert at.number_input(key="tk_transfer").value == 60
        assert "tk_transfer" not in at.query_params

    def test_compute_follows_the_data_center_projection_unless_toggled_off(self, monkeypatch):
        """On by default: each draw's compute growth comes from the US
        largest-run projection. Off: the flat sidebar rate, with its spread."""
        import takeoff_model as tk
        seen = []
        original = tk.simulate

        def capture(*args, **kwargs):
            if kwargs.get("follower") is None:     # the US run, not China's
                seen.append(kwargs.get("compute_rates"))
            return original(*args, **kwargs)

        monkeypatch.setattr(tk, "simulate", capture)
        import streamlit as st
        st.cache_data.clear()             # an earlier case may have cached this run
        at = self._app()
        rates = seen[-1]
        assert rates is not None and len(set(np.round(rates, 6))) > 10
        assert 1.5 < np.exp(np.median(rates)) < 5
        at.checkbox(key="tk_dc_compute").uncheck().run()
        _assert_no_error(at, "Takeoff / flat compute")
        assert seen[-1] is None

    def test_gaps_between_milestones_and_a_capped_pace_view(self):
        """Under the three cards, coding to RSI and RSI to ultraintelligence
        each get a median and ordered 80%/90% intervals; spreads widen the
        takeoff's. The pace chart's view stays capped though runaways reach
        ~1e300."""
        import takeoff_model as tk
        at = self._app()
        labels = ["Coding automation \u2192 RSI", "RSI \u2192 ultraintelligence"]
        for label in labels:
            assert any(m.label == label for m in at.metric), label
        pace = json.loads(_tk_charts(at)[5].proto.spec)
        assert pace["layout"]["yaxis"]["range"][1] <= np.log10(1000) + 1e-9
        assert not any(m.label.startswith("FOOM") for m in at.metric)

        def ci80():
            # The fifth headline card, RSI -> ultraintelligence, leads the page.
            text = [c.value for c in at.caption if c.value.startswith("80% CI")][4]
            return text
        wide = ci80()
        for key in tk.POINT_ESTIMATE:
            if key not in m_takeoff._TK_NOT_WIDGETS:       # the RSI bar's spread is no widget
                at.number_input(key="tk_" + key).set_value(0)
        at.run()
        _assert_no_error(at, "Takeoff / point estimates")
        assert ci80() != wide

    def test_china_takeoff_lags_the_us_and_follows_its_settings(self):
        """Section 5 runs China as a follower of the US scenarios: its three
        milestones read behind the US's, and cutting distillation and the leak
        pushes them further behind."""
        at = self._app()
        assert [m.label for m in at.metric if m.label.startswith("China: ")] == [
            "China: Automated coder", "China: RSI", "China: Ultraintelligence"]

        def lags(app):
            out = [_span_mo(re.match(r"Behind the US: ([^(]+)", c.value).group(1))
                   for c in app.caption if c.value.startswith("Behind the US: ")]
            assert len(out) == 3
            return out
        before = lags(at)
        assert all(v > 0 for v in before)
        assert "Distillation" in str(at.table[-1].value)
        at.number_input(key="tk_cn_distill").set_value(0.0)
        at.number_input(key="tk_cn_leak").set_value(0.0).run()
        _assert_no_error(at, "Takeoff / China without copying")
        assert all(a > b for a, b in zip(lags(at), before))

    def test_china_takeoff_chart_dates_china_at_training(self):
        """China's past line on the frontiers chart sits at each release less
        the China lag, and the gap bars measure it against US trained."""
        import json
        at = self._app()
        lag = at.number_input(key="cn_ship_lag").value
        [spec] = [sp for sp in (json.loads(c.proto.spec) for c in at.get("plotly_chart"))
                  if ((sp["layout"].get("meta") or {}).get("vpGap") or {}).get("h")]
        tr = {t.get("name"): t for t in spec["data"]}
        cn = tr["China trained (releases less lag)"]
        assert len(cn["x"]) > 5
        for x, txt in zip(cn["x"], cn["text"]):
            rel = re.search(r"released (.+)$", txt).group(1)
            assert f"{datetime.fromisoformat(x[:10]) + timedelta(days=lag):%b %Y}" == rel
        us = tr["US trained (internal models in)"]
        top = spec["layout"]["meta"]["vpGap"]["top"]
        first = (datetime.fromisoformat(us["x"][0][:10]) - datetime(1970, 1, 1))
        assert top[0] == [int(first.total_seconds()) * 1000, us["y"][0]]

    def test_coding_is_never_dated_after_ultraintelligence(self):
        """A model at the ultraintelligence threshold has automated coding, on
        both sides, even with the threshold just above today's frontier."""
        at = _fresh_app()
        at.query_params["tab"] = "takeoff"
        at.run()
        lowest = at.number_input(key="tk_ultra_eci").min
        at.number_input(key="tk_ultra_eci").set_value(lowest).run()
        cards = {m.label: m.value for m in at.metric}

        def month(v):
            d = datetime.strptime(v, "%b %Y")
            return d.year * 12 + d.month
        assert month(cards["Full coding automation"]) <= month(cards[f"Ultraintelligence: ECI {lowest:g}"])
        assert month(cards["China: Automated coder"]) <= month(cards["China: Ultraintelligence"])

    def test_ultra_minimum_sits_a_year_past_the_trained_frontier(self):
        """The threshold's lowest setting is a multiple of 5 above today's
        trained frontier plus a year of today's climb."""
        at = _fresh_app()
        at.query_params["tab"] = "takeoff"
        at.run()
        _assert_no_error(at, "Takeoff / ultra minimum")
        lowest = at.number_input(key="tk_ultra_eci").min
        floor = m_takeoff._tk_trained_now(m_takeoff._TK_ECI_TODAY) + m_takeoff._TK_ECI_TODAY
        assert lowest % 5 == 0 and floor < lowest <= max(floor + 5, m_takeoff._TK_ULTRA_RANGE[0])
        assert f"{lowest:g}" in at.number_input(key="tk_ultra_eci").proto.help

    def test_pace_help_quotes_the_live_base(self):
        """Today's-growth help quotes the 2024-25 compute/algorithm split the
        model computes, not typed numbers."""
        import takeoff_model
        at = _fresh_app()
        at.query_params["tab"] = "takeoff"
        at.run()
        r = m_takeoff._tk_eci_rates(dict(takeoff_model.DEFAULTS), m_takeoff._tk_hist_compute_rate())
        text = at.number_input(key="tk_eci_today").proto.help
        assert f"{r['ppy']:.2f}" in text and f"{r['algo_ppy']:.2f}" in text

    def test_pace_and_transfer_sit_with_the_threshold(self):
        """Today's ECI growth sits beside the threshold under *Moves the dates
        most*, transfer under *What decides ultraintelligence*; neither under
        *Advanced*."""
        at = _fresh_app()
        at.query_params["tab"] = "takeoff"
        at.run()
        top = next(e for e in at.sidebar.expander if e.label == "Moves the dates most")
        decides = next(e for e in at.sidebar.expander
                       if e.label == "What decides ultraintelligence")
        advanced = next(e for e in at.sidebar.expander if e.label == "Advanced")
        assert {"tk_ultra_eci", "tk_eci_today"} <= {w.key for w in top.number_input}
        assert "tk_transfer" in {w.key for w in decides.number_input}
        assert not {"tk_eci_today", "tk_transfer"} & {w.key for w in advanced.number_input}

    def test_the_sweeps_top_three_lead_the_sidebar(self):
        """*Moves the dates most* is Takeoff's first sidebar group, open, and
        holds exactly the three sweep leaders; the groups after it start
        collapsed, and the moved controls keep URL tracking and reset."""
        at = _fresh_app()
        at.query_params["tab"] = "takeoff"
        at.run()
        labels = [e.label for e in at.sidebar.expander]
        first = labels.index("Moves the dates most")
        assert first < labels.index("What decides ultraintelligence")
        top = at.sidebar.expander[first]
        assert top.proto.expanded
        assert [w.key for w in top.number_input] == [
            "tk_ultra_eci", "tk_eci_today", "tk_returns"]
        for label in ("What decides ultraintelligence", "What decides RSI", "Advanced"):
            assert not next(e for e in at.sidebar.expander if e.label == label).proto.expanded
        at.number_input(key="tk_returns").set_value(2.0).run()
        _assert_no_error(at, "Takeoff / high returns")
        assert _qp(at, "tk_returns") == ["2.0"]
        at.button(key="tk_reset").click().run()
        assert at.number_input(key="tk_returns").value == 1.0
        assert "tk_returns" not in at.query_params

    def test_resets_name_what_they_reset(self):
        """Takeoff's two resets say which half of the tab they reset."""
        at = _fresh_app()
        at.query_params["tab"] = "takeoff"
        at.run()
        assert at.button(key="tk_reset").label == "Reset takeoff assumptions"
        assert at.button(key="reset_rsi").label == "Reset evidence settings"

    def test_china_sources_total_is_a_median(self):
        """The China source table's rows are medians, so the total row says so
        and the caption says they do not add up."""
        at = _fresh_app()
        at.query_params["tab"] = "takeoff"
        at.run()
        tab = next(t for t in at.table if "Source of China's ECI gain" in t.value.columns)
        assert "Total (median)" in list(tab.value["Source of China's ECI gain"])
        assert any("do not add up" in c.value for c in at.caption)

    def test_china_section_says_where_each_side_starts(self):
        """The starting table says where each side starts: the US from its
        internal model or latest release, China from its measured frontier.
        Each *How* cell is one clause; its full derivation is a footnote on
        that row's label in the caption under the table."""
        at = self._app()
        t = next(x.value for x in at.table if "How" in x.value.columns)
        assert list(t[""]) == ["United States", "China", "Gap"]
        # Whichever of the two starts is higher: the internal model carried
        # to today, or the latest release plus the ship lag.
        assert ("internal" in t["How"].iloc[0]
                or "latest release" in t["How"].iloc[0])
        assert "anchor" in t["How"].iloc[1]
        assert all(len(h) < 80 and ";" not in h and "(" not in h for h in t["How"])
        how = next(c.value for c in at.caption if "in full" in c.value)
        assert "trained-to-release lag" in how and "days of climb" in how
        assert "The scored frontier" in how and "carried to today on China" in how
        assert "Model 3 Early" in how
        assert "measured models only" in t["Where the model starts (trained, today)"].iloc[1]
        assert not any("partly made up" in str(m.value) for m in at.markdown)
        assert "like for like" in t["Pace (ECI/yr)"].iloc[2]
        names = [d.get("name", "") for el in at.get("plotly_chart")
                 for d in json.loads(el.proto.spec)["data"]]
        assert "US trained (internal models in)" in names
        assert "China today (trained, the model's start)" in names

    def test_no_chart_stacks_every_traces_hover_at_a_date(self):
        """Plotly's 'x' hovermode labels every trace at the hovered date, a pile
        where measured points meet the projection: charts with measured points
        hover per point, projection-only ones in one unified box."""
        at = self._app()
        modes = [json.loads(el.proto.spec)["layout"].get("hovermode")
                 for el in at.get("plotly_chart")]
        assert "x" not in modes

    def test_pace_over_time_is_quarterly_measured_then_projected(self):
        """One point a quarter end, Q1 2024 to Q4 2030: measured through the
        last quarter end before today, projected after, joined there."""
        qs = m_takeoff_china._cn_tk_quarters()
        assert (qs[0], qs[-1], len(qs)) == (datetime(2024, 3, 31), datetime(2030, 12, 31), 28)
        at = self._app()
        import base64
        spec = next(json.loads(el.proto.spec) for el in at.get("plotly_chart")
                    if "US releases (measured)" in el.proto.spec)
        tr = {t["name"]: t for t in spec["data"] if t.get("name")}
        ys = lambda y: (np.frombuffer(base64.b64decode(y["bdata"]), dtype=y["dtype"])
                        if isinstance(y, dict) else np.asarray(y, dtype=float))
        meas, proj = tr["US trained (measured)"], tr["US: projected (median)"]
        assert meas["x"][-1] == proj["x"][0]
        assert ys(meas["y"])[-1] == pytest.approx(ys(proj["y"])[0])
        assert proj["x"][-1].startswith("2030-12-31")
        assert tr["China releases (measured)"]["x"][-1] == meas["x"][-1]

    def test_chinas_internal_lead_is_one_setting_on_both_tabs(self):
        """Takeoff's China settings carry the internal lead Pacing uses (the
        shared `cn_ship_lag`); a longer lead raises China's starting level."""
        at = self._app()

        def start(app):
            t = next(x.value for x in app.table if "How" in x.value.columns)
            return float(t["Where the model starts (trained, today)"].iloc[1].split()[0])
        before = start(at)
        at.number_input(key="cn_ship_lag").set_value(84).run()
        _assert_no_error(at, "Takeoff / China internal lead 84 days")
        assert start(at) > before
        _switch_tab(at, "Pacing")
        assert at.number_input(key="cn_ship_lag").value == 84

    def test_gap_cards_never_show_a_negative_span(self):
        """A scenario whose ECI reaches ultraintelligence before its RSI date
        reads 0 on the gap cards, never a negative interval edge."""
        at = self._app()
        cis = [c.value for c in at.caption if re.match(r"(80|90)% CI", c.value)]
        assert cis
        assert not any(re.search(r"(:|–)\s*-", t) for t in cis), cis

    def test_the_gap_chart_starts_at_zero(self):
        """The RSI-to-ultraintelligence panel plots no negative gap, matching
        the cards."""
        at = self._app()
        dist = json.loads(_tk_charts(at)[15].proto.spec)
        gap = [tr for tr in dist["data"] if tr.get("legendgroup") == "gap"]
        assert gap
        def xs(x):
            return (np.frombuffer(base64.b64decode(x["bdata"]), dtype=x["dtype"])
                    if isinstance(x, dict) else np.asarray(x, float))
        assert all(xs(tr["x"]).min() >= 0 for tr in gap)

    def test_zero_transfer_runs_at_the_reference_pace(self, monkeypatch):
        """With no AI feedback (no transfer, and no post-RSI compute boost, a
        separate channel), research runs at the frozen-AI reference pace."""
        import takeoff_model as tk
        captured = []
        original = tk.simulate

        def capture(*args, **kwargs):
            result = original(*args, **kwargs)
            if kwargs.get("follower") is None:     # the US run, not China's
                captured.append(result)
            return result

        monkeypatch.setattr(tk, "simulate", capture)
        at = self._app()
        at.number_input(key="tk_transfer").set_value(0)
        # Breakthroughs make the path lumpy around the smooth reference.
        at.number_input(key="tk_jump_share").set_value(0)
        at.number_input(key="tk_rsi_compute_boost").set_value(1.0).run()
        _assert_no_error(at, "Takeoff / zero feedback")
        progress = captured[-1]["workflow_progress"]
        # The weekly integration's error grows with difficulty, whose lognormal
        # tail reaches several times the setting.
        np.testing.assert_allclose(progress["pace"], progress["reference_pace"], rtol=2e-3)

    def test_parallelization_does_not_move_difficulty(self, monkeypatch):
        """Difficulty is set from r alone; parallelization moves only returns to inputs."""
        import takeoff_model as tk
        seen = []
        original = tk.simulate

        def capture(params, **kwargs):
            seen.append(dict(params))
            return original(params, **kwargs)

        monkeypatch.setattr(tk, "simulate", capture)
        import streamlit as st
        st.cache_data.clear()
        at = self._app()
        base = seen[-1]["difficulty"]
        at.number_input(key="tk_parallelization").set_value(0.8).run()
        _assert_no_error(at, "Takeoff / parallelization 0.8")
        assert seen[-1]["parallelization"] == 0.8
        assert seen[-1]["difficulty"] == base
        at.number_input(key="tk_returns").set_value(2.0).run()
        assert seen[-1]["difficulty"] == pytest.approx(base / 2)

    def test_malformed_url_values_and_tab_switching(self):
        at = _fresh_app()
        at.query_params.update(tab="takeoff", tk_compute_growth="nan", tk_seed="-2")
        at.run()
        _assert_no_error(at, "Takeoff / invalid URL")
        assert at.number_input(key="tk_compute_growth").value == 2.0
        at.number_input(key="tk_returns").set_value(2.0).run()
        _switch_tab(at, "Takeoff")
        _switch_tab(at, "Takeoff")
        assert at.number_input(key="tk_returns").value == 2.0


class TestDataCentersByCountry:
    """The by-country panel: renders under every control, and its headline
    tracks the horizon and the China scope."""

    def _dc_app(self):
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Data Centers")
        return at

    def _headline(self, at):
        return [str(m.value) for m in at.markdown
                if "capacity at end-" in str(m.value)]

    def test_renders_with_headline_and_table(self):
        at = self._dc_app()
        _assert_no_error(at, "Data Centers / by country")
        assert "Buildout by country: US vs China" in \
            " ".join(str(h.value) for h in at.subheader)
        head = self._headline(at)
        assert len(head) == 1 and "China-accessible" in head[0] \
            and "end-2027" in head[0]
        table = at.table[-1].value
        # The panel runs from this year to the sidebar's "Project through" year.
        end = at.radio(key="dc_end_year").value
        assert list(table["Year end"]) == \
            [str(y) for y in range(datetime.now().year, end + 1)]
        assert "China-accessible" in table.columns
        assert "China (domestic only)" in table.columns
        # The mainland-only figure is a hover anchored on that phrase now.
        assert "Mainland China alone" in head[0]
        assert at.radio(key="dc_cty_since").value == 2024

    def test_headline_names_both_sides_and_the_lag(self):
        """The headline gives China's and the US's values, the ratio and the
        lag, each read from the table it summarizes."""
        at = self._dc_app()
        head = self._headline(at)[0]
        table = at.table[-1].value
        last = table.iloc[-1]
        assert last["US"].split(" (")[0] in head
        assert last["China-accessible"].split(" (")[0] in head
        assert "for the US" in head and "larger)" in head
        assert re.search(r"China is (about \d+ months (behind|ahead of) the US|ahead)", head)
        assert head.endswith(f": {last['China (domestic only)'].split(' (')[0]}.")

    def test_lead_and_glossary(self):
        """The tab opens with its question, and the metric and networking
        selectors define their terms."""
        at = self._dc_app()
        assert "Data Centers" in [h.value for h in at.header]
        assert m_datacenters._DC_LEAD in [m.value for m in at.markdown]
        assert "H100-equivalents" in at.selectbox(key="dc_metric").proto.help
        assert "train one model together" in at.selectbox(key="dc_pool_n").proto.help

    def test_fallback_matches_are_called_hollow(self):
        """No dagger is drawn on the release-timing chart, so no caption
        mentions one."""
        at = self._dc_app()
        caps = " ".join(str(c.value) for c in at.caption)
        assert "hollow circles are" in caps
        assert "\u2020 marks a fallback" not in caps and "\u2020 not an ECI" not in caps

    def test_buildout_headline_counts_the_green_connectors(self):
        """The release-timing headline's "within N days" and the green
        connector threshold are one constant."""
        at = self._dc_app()
        heads = [str(m.value) for m in at.markdown
                 if "frontier models ship a median" in str(m.value)]
        assert heads
        within = {int(d) for h in heads for d in re.findall(r"within (\d+) days", h)}
        caps = " ".join(str(c.value) for c in at.caption)
        assert {int(re.search(r"green ≤(\d+)", caps).group(1))} == within

    def test_sits_above_the_buildout_panel_and_shares_the_sidebar_selector(self):
        at = self._dc_app()
        heads = [str(h.value) for h in at.subheader]
        assert heads.index("Buildout by country: US vs China") < \
            heads.index("Per-company: does the buildout predict release timing?")
        assert heads.index("Buildout by country: US vs China") > heads.index(
            "Largest data center by company over time "
            "(including networking multiple data centers)")
        # One networking selector, in the sidebar, drives both sections.
        assert len([sb for sb in at.selectbox if sb.key == "dc_pool_n"]) == 1
        at.sidebar.selectbox(key="dc_pool_n")   # raises if not in the sidebar
        at.sidebar.radio(key="dc_cty_since")

    def test_every_control_renders(self):
        at = self._dc_app()
        for label in at.selectbox(key="dc_pool_n").options:
            at.selectbox(key="dc_pool_n").set_value(label).run()
            _assert_no_error(at, f"by country / {label}")
            assert self._headline(at), label
        for label in at.radio(key="dc_cty_pace").options:
            at.radio(key="dc_cty_pace").set_value(label).run()
            _assert_no_error(at, f"by country / {label}")
        for yr in at.radio(key="dc_cty_since").options:
            at.radio(key="dc_cty_since").set_value(yr).run()
            _assert_no_error(at, f"by country / since {yr}")

    def test_follows_the_projection_range(self):
        at = self._dc_app()
        at.radio(key="dc_end_year").set_value(2030).run()
        _assert_no_error(at, "by country / through 2030")
        head = self._headline(at)
        assert "capacity at end-2030" in head[0]
        assert list(at.table[-1].value["Year end"]) == \
            [str(y) for y in range(datetime.now().year, 2031)]
        at.radio(key="dc_start_year").set_value(2023).run()
        _assert_no_error(at, "by country / from 2023")

    def test_lag_ignores_the_chart_start(self):
        """The lag's running max reads the whole record, so *Chart starts*
        moves only the axis."""
        at = self._dc_app()
        lag = lambda: list(at.table[-1].value["China lag (months)"])
        before = lag()
        for yr in at.radio(key="dc_start_year").options:
            at.radio(key="dc_start_year").set_value(yr).run()
            assert lag() == before, yr

    def test_cones_toggle(self):
        """Hiding the cones drops the shaded bands and keeps the numbers."""
        def _bands(at):
            return sum(1 for el in at.get("plotly_chart")
                       for d in json.loads(el.proto.spec)["data"] if d.get("fill"))

        def _cone_bands(at):
            # The ECI forecast at the bottom of the tab has fan bands of its
            # own, unaffected by this toggle.
            return sum(1 for el in at.get("plotly_chart")
                       for d in (lambda t: [] if any(
                           x.get("name") == "Median projection" for x in t)
                           else t)(json.loads(el.proto.spec)["data"])
                       if d.get("fill"))

        at = self._dc_app()
        assert at.checkbox(key="dc_cty_cones").value is True
        assert _cone_bands(at) > 0
        before = _bands(at)
        at.checkbox(key="dc_cty_cones").set_value(False).run()
        _assert_no_error(at, "by country / cones off")
        assert _cone_bands(at) == 0 and _bands(at) < before
        assert self._headline(at)

    def test_both_panels_render_with_planned_buildout_off(self):
        at = self._dc_app()
        at.checkbox(key="dc_future").set_value(False).run()
        _assert_no_error(at, "Data Centers / no planned buildout")
        assert self._headline(at)
        assert TestDataCentersRegionShare._HEAD in [str(h.value) for h in at.subheader]

    def test_both_panels_render_under_every_metric(self):
        at = self._dc_app()
        for label in at.selectbox(key="dc_metric").options:
            at.selectbox(key="dc_metric").set_value(label).run()
            _assert_no_error(at, f"Data Centers / {label}")
            assert self._headline(at), label
            assert TestDataCentersRegionShare._HEAD in \
                [str(h.value) for h in at.subheader], label

    def test_reset_restores_panel_defaults(self):
        at = self._dc_app()
        at.radio(key="dc_cty_since").set_value(2026).run()
        at.button(key="dc_reset").click().run()
        _assert_no_error(at, "by country / reset")
        assert at.radio(key="dc_cty_since").value == 2024


# ===========================================================================
# Data Centers: tenant vs operator attribution
# ===========================================================================

class TestDataCentersRegionShare:
    """The world-share charts near the bottom of the Data Centers tab, moved
    from the China tab in place of the catalogue-only region chart."""

    def _app(self):
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Data Centers")
        return at

    _HEAD = "Share of world AI compute by region"

    def test_renders_before_compute_eci(self):
        at = self._app()
        _assert_no_error(at, "Data Centers / world shares")
        heads = [str(h.value) for h in at.subheader]
        assert heads[-3:] == [self._HEAD, "Compute ⟷ ECI", "ECI Forecasts"]
        assert "Share of catalogued capacity by region" not in heads
        text = " ".join(str(m.value) for m in at.markdown)
        assert "of the world's AI compute is in the US" in text
        assert "Where it is heading" in text
        caps = " ".join(str(c.value) for c in at.caption)
        assert "epoch.ai/publications/chip-smuggling" in caps
        assert "Rates:" in caps

    def test_the_headline_states_both_readings(self):
        """The point of the section is the gap between the published
        estimates and what the tracked sites alone say."""
        at = self._app()
        [line] = [str(m.value) for m in at.markdown
                  if "of the world's AI compute is in the US" in str(m.value)]
        us_guess, cn_guess = (int(x) for x in
                              re.findall(r"\*\*(\d+)% \(", line))
        us_tracked, cn_tracked = (
            int(x) for x in re.search(r"say (\d+)% and (\d+)%", line).groups())
        assert us_tracked > us_guess and cn_guess > cn_tracked

    def test_the_headline_is_the_split_the_chart_prints_today(self):
        """Headline, bars and the projection's Today edge read one central
        split; the sampled draws give only the ranges."""
        at = self._app()
        [line] = [str(m.value) for m in at.markdown
                  if "of the world's AI compute is in the US" in str(m.value)]
        us_guess, cn_guess = (int(x) for x in
                              re.findall(r"\*\*(\d+)% \(", line))
        cen = m_world_compute._wc_central_shares(datetime.now(), [0.0])
        assert us_guess == round(float(cen[m_world_compute._WC_LABELS[0]][0]))
        assert cn_guess == round(float(cen[m_world_compute._WC_LABELS[1]][0]))
        spec = json.loads(next(c for c in at.get("plotly_chart")
                               if "Share of world compute" in c.proto.spec
                               and "stackgroup" in c.proto.spec).proto.spec)
        edge = {a["text"] for a in spec["layout"]["annotations"]
                if a.get("xanchor") == "left"}
        assert f"{us_guess}%" in edge and f"{cn_guess}%" in edge

    def test_the_headline_ranges_are_the_bars_whiskers(self):
        """The US and China ranges in the headline are the Today bars'
        whiskers (10th and 90th of the same draws), to two figures."""
        at = self._app()
        [line] = [str(m.value) for m in at.markdown
                  if "of the world's AI compute is in the US" in str(m.value)]
        rng = [(float(a), float(b)) for a, b in
               re.findall(r"\*\*\d+% \(([\d.]+)\u2013([\d.]+)%\)", line)]
        assert len(rng) == 2 and "80% ranges" in line
        bar = next(tr for c in at.get("plotly_chart")
                   for tr in json.loads(c.proto.spec).get("data", [])
                   if tr.get("name") == "Best guess")
        for i, (lo, hi) in enumerate(rng):
            med, e = bar["x"][i], bar["error_x"]
            assert lo == float(f"{med - e['arrayminus'][i]:.2g}")
            assert hi == float(f"{med + e['array'][i]:.2g}")
            assert lo <= med <= hi

    def test_not_on_the_china_tab(self):
        at = _fresh_app()
        at.run()
        _switch_tab(at, "China")
        assert self._HEAD not in [str(h.value) for h in at.subheader]


class TestDataCentersParty:
    """The DC tab's attribution radio: defaults to tenant (shared sites count
    under every listed user), flips to operator, and resets."""

    def _app(self):
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Data Centers")
        return at

    @staticmethod
    def _names(at):
        return {d.get("name") for el in at.get("plotly_chart")
                for d in json.loads(el.proto.spec)["data"]}

    def test_operator_view_moves_sites_to_landlords_and_resets(self):
        """Leased clusters move to their landlords, so some owner the tenant
        view never names (Oracle, for Stargate Abilene) appears."""
        at = self._app()
        assert at.radio(key="dc_party").value == "Tenant (who trains there)"
        tenant = self._names(at)
        at.radio(key="dc_party").set_value(
            "Operator (who owns the building)").run()
        _assert_no_error(at, "Data Centers / operator")
        assert "Oracle" in self._names(at) - tenant
        [b for b in at.button if b.key == "dc_reset"][0].click().run()
        _assert_no_error(at, "Data Centers / reset")
        assert at.radio(key="dc_party").value == "Tenant (who trains there)"

    def test_shared_sites_keep_every_tenant_on_a_shifted_clock(self):
        """Shifting dates to a later milestone moves points, never tenants:
        the same companies are charted on every clock, Cursor (whose only
        site is shared Colossus 2) among them."""
        at = self._app()
        base = self._names(at)
        assert "Cursor" in base
        for timing in ("Training run finished", "Model release"):
            at.selectbox(key="dc_timing").set_value(timing).run()
            _assert_no_error(at, f"Data Centers / {timing}")
            assert self._names(at) == base, timing


# ===========================================================================
# Pacing tab
# ===========================================================================

def _card_bar(m):
    """The US bar's ECI, from the crossing card's hover."""
    return float(re.search(r"at ECI ~([\d.]+)", m.proto.help).group(1))


class TestPacingTab:
    """The Pacing tab: renders with its defaults, follows the threshold, and
    resets."""

    def _app(self):
        """The pause scenario most of these tests read: pace 0%, models
        withheld from the pause and the methods leak fully cut today. The defaults (no
        pacing, both levers off) are covered on their own."""
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        _plan(at, pace=0)
        at.checkbox(key="pc_withhold").check().run()
        at.slider(key="pc_leak_cut").set_value(100).run()
        return at

    @staticmethod
    def _state(at):
        """The plan panel's state-of-play table, picked by its columns."""
        return next(t.value for t in at.table
                    if "At pause start" in t.value.columns)

    @staticmethod
    def _entities(at):
        """The race table, picked by its columns — the pause panel's own
        breakdown table renders after it, so position is not an address."""
        return next(t.value for t in at.table if "Entity" in t.value.columns)

    def test_toggling_a_box_back_restores_the_numbers(self):
        """Every rerun draws from `_APP_SEED`, so checking and unchecking a
        lever returns the exact cards, on this tab and the China tab."""
        at = self._app()

        def cards():
            return [(str(m.label), str(m.value), str(m.delta)) for m in at.metric]

        before = cards()
        at.checkbox(key="pc_stop_dist").check().run()
        assert cards() != before
        at.checkbox(key="pc_stop_dist").uncheck().run()
        assert cards() == before
        at.run()
        assert cards() == before

        _switch_tab(at, "China")
        china = cards()
        at.run()
        assert cards() == china

    def test_internal_models_join_the_race_charts_us_line_by_default(self):
        """Known internal models are on the drawn US line (which China's
        gap hovers read) unless the toggle is off."""
        import json
        at = self._app()

        def us_line():
            for el in at.get("plotly_chart"):
                for t in json.loads(el.proto.spec)["data"]:
                    if t.get("name") == "US (actual)":
                        return " ".join(t["text"])
        def behind():
            return [v for v in self._state(at)["Behind the US"] if v != "—"]
        assert at.toggle(key="pc_internal").value is True
        assert "Model 4 (internal)" in us_line() and "Capella (internal)" in us_line()
        # Pause late enough that China's ECI lies between the released
        # frontier and Model 7, where only the internal line covers it.
        _plan(at, start=m_pacing._pc_pause_default_mo() + 8)
        on = behind()
        at.toggle(key="pc_internal").set_value(False).run()
        _assert_no_error(at, "Pacing / internal off")
        assert "(internal)" not in us_line()
        # The state-of-play gap reads the same line, so it moves with it.
        assert on and behind() and on != behind()

    def test_the_dotted_lines_show_only_what_the_settings_changed(self):
        """Projections are dashed; the no-pacing, no-lever counterfactuals
        are dotted and drawn only once the settings move a country off them.
        China's reruns the projection's own sim and draws, so a pause and
        levers move only the projection."""
        import json

        def traces(at):
            for el in at.get("plotly_chart"):
                d = {t.get("name"): t for t in json.loads(el.proto.spec)["data"]}
                if "China, projected" in d:
                    return d
            raise AssertionError("no pause chart")

        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        d = traces(at)
        assert "China if the US kept going" not in d
        assert "US, no pacing" not in d
        assert d["China, projected"]["line"]["dash"] == "dash"
        assert d["US, projected"]["line"]["dash"] == "dash"
        free = d["China, projected"]["y"]

        p = traces(self._app())
        assert p["China if the US kept going"]["line"]["dash"] == "dot"
        assert p["US, no pacing"]["line"]["dash"] == "dot"
        assert p["China if the US kept going"]["y"] == pytest.approx(free)
        assert p["China, projected"]["y"][-1] < free[-1] - 5

    def test_the_us_climb_starts_on_the_last_us_release(self):
        """The dashed US climb joins the actual line, with no blank stretch
        before the sim's first month (China's anchor)."""
        import json
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        for el in at.get("plotly_chart"):
            data = json.loads(el.proto.spec)["data"]
            names = [t.get("name") for t in data]
            if "China, projected" in names:
                break
        else:
            raise AssertionError("no pause chart")
        actual = data[names.index("US (actual)")]
        climb = data[names.index("US, projected")]
        assert climb["x"][0] == actual["x"][-1]
        assert climb["y"][0] == pytest.approx(actual["y"][-1])
        assert climb["y"][1] >= climb["y"][0]
        assert climb["x"] == sorted(climb["x"])     # never runs back in time

    def test_the_pacing_date_and_model_access_grey_out_with_no_pacing(self):
        """With no phases nothing starts on a pacing date: the state of play
        reads today, the model-access lever is disabled and ignored even when
        set, and a phase brings both back at its start."""
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        assert not [c for c in at.caption if "Pacing starts" in str(c.value)]
        assert at.checkbox(key="pc_withhold").disabled
        assert any("Today" in t.value.columns for t in at.table)
        before = [(str(m.label), str(m.value)) for m in at.metric]
        at.session_state["pc_withhold"] = True
        at.run()
        assert [(str(m.label), str(m.value)) for m in at.metric] == before
        _plan(at, pace=50)
        start = f"{_pc_add_months(datetime.now(), _pc_pause_default_mo()):%b %Y}"
        assert any(f"Pacing starts {start}" in str(c.value) for c in at.caption)
        assert not at.checkbox(key="pc_withhold").disabled

    def test_compute_ratios_show_without_a_crossing(self):
        """At the defaults (no pacing) China does not catch up by *Project
        through*, yet the compute ratios and mix still draw, to that year."""
        at = _fresh_app()
        # Without breakthroughs: with them China catches up by 2031 at the median.
        at.session_state["tk_jump_share"] = 0.0
        at.run()
        _switch_tab(at, "Pacing")
        _assert_no_error(at, "Pacing / defaults")
        assert not any("China catches up" in md.value for md in at.markdown
                       if md.value != m_pacing._PC_LEAD)
        tbl = next(x.value for x in at.table if "Compares" in x.value.columns)
        end = at.session_state["pc_end_year"]
        assert any(c == f"End-{end}, China not caught up" for c in tbl.columns)
        # No pacing, so the pacing date is a bare date, not "Pacing starts".
        assert not any("Pacing starts" in c for c in tbl.columns)
        # The third card quotes the table's end-column installed ratio.
        lead = next(m for m in at.metric if "US compute lead" in str(m.label))
        row = tbl[tbl["Compares"].str.startswith("Installed compute")].iloc[0]
        cell = row[f"End-{end}, China not caught up"]
        assert cell.endswith("US " + lead.value)

    def test_crossing_cards_sit_above_the_milestone_table(self):
        """Crossing date, chance of crossing by the horizon, time to surpass
        and the US compute lead at the crossing, all four above the milestone
        table; the first card's title leaves the pacing settings to its
        hover."""
        at = self._app()
        labels = [str(m.label) for m in at.metric]
        assert labels[-4:] == ["China reaches paused US frontier",
                               f"Chance China surpasses by {labels[-3][-7:-3]}EOY",
                               "Time for China to surpass",
                               "US compute lead at the crossing"]
        assert at.metric[-3].value.endswith("%")
        tbl = next(x.value for x in at.table if "Compares" in x.value.columns)
        cross = next(c for c in tbl.columns if c.startswith("China catches up"))
        row = tbl[tbl["Compares"].str.startswith("Installed compute")].iloc[0]
        assert row[cross].endswith("US " + at.metric[-1].value)
        assert "(80%)" in at.metric[-1].proto.delta
        # Order on the page: the cards, then the warning, then the table.
        def walk(node):
            for c in getattr(node, "children", {}).values():
                yield c
                yield from walk(c)

        body = [e for e in walk(at.main)
                if type(e).__name__ in ("Metric", "Warning", "Table")]
        ms = next(i for i, e in enumerate(body) if type(e).__name__ == "Table"
                  and "Milestone" in e.value.columns)
        assert [type(e).__name__ for e in body[ms - 5:ms]] == [
            "Metric", "Metric", "Metric", "Metric", "Warning"]
        assert any(md.value == "##### China's compute by source"
                   for md in at.markdown)
        # The mix links to the China tab section that sources it.
        link = f"(?tab=china&to={captions._heading_anchor(m_china._CC_SOURCES_HEAD)})"
        assert any(link in c.value for c in at.caption)
        assert captions._heading_anchor(m_china._CC_SOURCES_HEAD) == \
            "where-chinas-compute-comes-from"

    def test_compute_ratios_show_what_the_compute_levers_cost_china(self):
        """The ratio table under the breakdown: the US is frozen, China closes
        the compute gap by the crossing, and the DUV bans leave the US
        further ahead than the same date with no compute levers."""
        at = self._app()

        def table(at):
            return next(x.value for x in at.table if "Compares" in x.value.columns)

        def ratios(at):
            """{column kind: US lead} on the all-China-can-use row, columns
            named pause / cross / base by their date-bearing headers."""
            t = table(at)
            row = t[t["Compares"].str.contains("all China can use")].iloc[0]
            kind = {c: ("base" if "no compute levers" in c else
                        "cross" if "catches up" in c else "pause")
                    for c in t.columns[1:]}
            return {kind[c]: float(re.search(r"US ([\d.,]+)\u00d7", row[c])
                                   .group(1).replace(",", ""))
                    for c in t.columns[1:]}

        base = ratios(at)
        assert base["cross"] < base["pause"]
        # Paused, US clusters keep growing past the frozen run: an overhang
        # that is 1x at the pause and grows by the crossing.
        tbl = table(at)
        assert list(tbl.columns[1:3]) == [
            c for c in tbl.columns if c.startswith(("Pause,", "China catches up,"))]
        over = tbl[tbl["Compares"].str.startswith("US overhang")].iloc[0]
        assert over.iloc[1].endswith("\u2192 1.0\u00d7 unused")
        assert float(re.search(r"([\d.]+)\u00d7", over.iloc[2]).group(1)) > 1.0
        # Each cell gives both sides' values, not a bare ratio.
        assert " vs " in over.iloc[1] and "log OP" in over.iloc[1]
        # The DUVi bans bind only from ~2030, past this crossing, so cut legal
        # sales and smuggling instead, which bite from today.
        at.slider(key="pc_cut_legal").set_value(100).run()
        at.slider(key="pc_cut_smuggling").set_value(100).run()
        cut = ratios(at)
        assert cut["cross"] > cut["base"]
        # Installed compute is in the table, in H100e, and in the chart too.
        inst = table(at)
        inst = inst[inst["Compares"].str.startswith("Installed compute")].iloc[0]
        assert "M H100e" in inst.iloc[1]
        names = [d.get("name", "") for el in at.get("plotly_chart")
                 for d in json.loads(el.proto.spec)["data"]]
        assert "US (keeps installing whatever it trains)" in names
        assert "China, no compute levers" in names

    def test_methods_toggle_keeps_diffusion_running(self):
        """At 15% pace, with the leak only half cut, diffusion keeps part of
        its rate and China crosses sooner; uncut, it runs at the US's pace,
        sooner still. Read on its average rate: China's takeoff closes every
        copying channel on the gap, so at the crossing itself the leak has
        nothing left to add. (15%, not a quarter: the US now starts from its
        trained frontier, and at a quarter China no longer crosses before 2032.)"""
        at = self._app()
        # The public ECI line's own rate, so the paced US is still caught
        # before 2032 and the leak has a crossing to move.
        at.session_state["tk_eci_today"] = round(vp_fit_ppy(), 2)
        # Absorption timing is checked on a smooth US path with copying a stock
        # of its own; with breakthroughs, or copied ideas using up China's own,
        # the slow and fast crossings can tie.
        at.session_state["tk_jump_share"] = 0.0
        at.session_state["tk_copied_difficulty"] = 0.0
        _plan(at, pace=15)

        def surpass(at):
            m = next(m for m in at.metric
                     if "Time for China to surpass" in str(m.label))
            return _span_mo(m.value)

        def diffusion(at):
            t = next(x.value for x in at.table if "Source" in x.value.columns)
            return t[t["Source"].str.startswith("US software")].iloc[0]

        base = surpass(self._paired(at))
        assert diffusion(at)["China ECI/yr at US/China cross"] == "Dried up"
        self._paired(at.slider(key="pc_leak_cut").set_value(50))
        _assert_no_error(at, "Pacing / methods leak half cut")
        half, half_rate = surpass(at), float(diffusion(at)["Overall China ECI/yr"])
        assert half < base
        self._paired(at.slider(key="pc_leak_cut").set_value(0))
        _assert_no_error(at, "Pacing / methods leak not cut")
        assert surpass(at) <= half
        at.slider(key="pc_leak_cut").set_value(100).run()
        self._paired(at.slider(key="pc_leak_absorb").set_value(2.0))
        _assert_no_error(at, "Pacing / methods leak absorbed slowly")
        # The card shows tenths of a year, where test samples can tie the first two.
        assert half <= surpass(at) < base
        self._paired(at.slider(key="pc_leak_cut").set_value(0))
        row = diffusion(at)
        assert "leak not cut" in row["Source"]
        assert float(row["Overall China ECI/yr"]) > half_rate

    def test_defenses_that_tighten_only_ever_slow_china(self):
        """At quarter pace with no other lever, the defense schedule delays
        China's catch-up, a faster halving delays it more, and the settings
        hover says so."""
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        at.selectbox(key="pc_end_year").set_value(2035).run()
        _plan(at, pace=25)

        def surpass(at):
            m = next(m for m in at.metric
                     if "Time for China to surpass" in str(m.label))
            return _span_mo(m.value)
        base = surpass(self._paired(at))
        self._paired(at.checkbox(key="pc_sec_sched").check())
        _assert_no_error(at, "Pacing / defenses tighten")
        on = surpass(at)
        assert any("Defenses tighten from today" in str(c.value)
                   for c in at.caption)
        self._paired(at.slider(key="pc_sec_halve").set_value(0.5))
        assert base < on <= surpass(at)

    def test_a_vendor_cutoff_only_ever_slows_china(self):
        """At quarter pace, stopping US data vendors delays China's catch-up,
        a larger vendor share or slower replacement delays it more, and the
        breakdown's notes say so; the checkbox greys out with the leak fully cut."""
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        at.selectbox(key="pc_end_year").set_value(2035).run()
        _plan(at, pace=25)

        def surpass(at):
            m = next(m for m in at.metric
                     if "Time for China to surpass" in str(m.label))
            return _span_mo(m.value)
        base = surpass(self._paired(at))
        self._paired(at.checkbox(key="pc_vendor_cut").check())
        _assert_no_error(at, "Pacing / vendor cutoff")
        on = surpass(at)
        assert any("US data vendors stop selling" in str(e.value)
                   for e in [*at.caption, *at.markdown])
        at.slider(key="pc_vendor_share").set_value(60).run()
        self._paired(at.slider(key="pc_vendor_replace").set_value(5.0))
        assert base <= on <= surpass(at) and base < surpass(at)
        at.slider(key="pc_leak_cut").set_value(100).run()
        assert at.checkbox(key="pc_vendor_cut").disabled

    def test_theft_levers_speed_china_and_lift_the_sl5_caveat(self):
        """With the US paused, stolen software brings China's catch-up
        sooner, counted in the US-software row with the leak, whose slider
        greys out at 100% stolen; stolen weights today leave only the US's
        climb to its Jul 2027 pause, get their own row, and drop the
        secure-weights warning."""
        at = self._app()

        def surpass(at):
            m = next(m for m in at.metric
                     if "Time for China to surpass" in str(m.label))
            return _span_mo(m.value)
        base = surpass(self._paired(at))
        assert any("SL5" in str(w.value) for w in at.warning)
        self._paired(at.slider(key="pc_theft_share").set_value(100))
        _assert_no_error(at, "Pacing / software theft")
        assert surpass(at) < base
        assert at.slider(key="pc_leak_cut").disabled
        src = next(x.value for x in at.table if "Source" in x.value.columns)
        assert src["Source"].str.contains("100% stolen").any()
        assert not src["Source"].str.startswith("Theft").any()
        at.slider(key="pc_theft_share").set_value(0).run()
        self._paired(at.checkbox(key="pc_theft_weights").check())
        _assert_no_error(at, "Pacing / weight theft")
        assert surpass(at) < base
        src = next(x.value for x in at.table if "Source" in x.value.columns)
        assert src["Source"].str.startswith("Theft").any()
        assert not any("SL5" in str(w.value) for w in at.warning)

    def test_defenses_can_cover_software_theft(self):
        """With the US paused and its software stolen, defenses that also
        cover US software hold China back longer than distillation-only
        ones."""
        at = self._app()

        def surpass(at):
            m = next(m for m in at.metric
                     if "Time for China to surpass" in str(m.label))
            return _span_mo(m.value)
        at.slider(key="pc_theft_share").set_value(100).run()
        at.checkbox(key="pc_sec_sched").check().run()
        covered = surpass(self._paired(at))
        _assert_no_error(at, "Pacing / defenses cover theft")
        self._paired(at.selectbox(key="pc_sec_on").set_value(
            "Distillation only"))
        assert surpass(at) < covered

    def test_the_leak_follows_the_us_ai_speed_up(self):
        """At 45% pace from Jan 2027 the leak's average to the crossing runs
        above 45% of its rate at pacing start: it follows the paced US's
        ECI/yr, which Takeoff's AI speed-up raises, not today's pace alone.
        (On average: at the crossing itself China's takeoff has closed every
        copying channel on the gap.)"""
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        at.selectbox(key="pc_end_year").set_value(2035).run()
        _plan(at, pace=45)
        self._paired(_plan(at, run=False, start=3))
        t = next(x.value for x in at.table if "Source" in x.value.columns)
        row = t[t["Source"].str.startswith("US software")].iloc[0]
        start = float(row["China ECI/yr at US pacing start"])
        overall = float(row["Overall China ECI/yr"])
        assert overall > 1.2 * 0.45 * start

    def test_a_pause_dries_up_diffusion_without_the_leak_lever(self):
        """A paused US leaks no new methods: with the leak lever off,
        diffusion still dries up after the pause."""
        at = self._app()
        self._paired(at.slider(key="pc_leak_cut").set_value(0))
        t = next(x.value for x in at.table if "Source" in x.value.columns)
        row = t[t["Source"].str.startswith("US software")].iloc[0]
        assert "leak not cut" in row["Source"]
        assert row["China ECI/yr at US/China cross"] == "Dried up"
        legend = " ".join(str(c.value) for c in at.caption)
        assert "leaked before the pause" in legend

    def test_why_states_the_gap_and_the_slowing_rate(self):
        """The breakdown says how much gap is left at the pause and how fast
        China closes it: each channel's rate at the pause and at the
        crossing, distillation and diffusion drying up, innovation not."""
        at = self._app()
        # To 2035, so 100+ samples cross and the breakdown draws under every lever below.
        at.selectbox(key="pc_end_year").set_value(2035).run()
        lead = [str(m.value) for m in at.markdown
                if "At the pause" in str(m.value)]
        assert len(lead) == 1 and "short" in lead[0]
        why = next(t.value for t in at.table if "Source" in t.value.columns)
        assert {"China ECI/yr at US pause", "China ECI/yr at US/China cross"} <= set(why.columns)
        rate = {}
        for _, r in why.iterrows():
            src = str(r["Source"]).split(",")[0]
            if r["China ECI/yr at US pause"] not in ("\u2014", "") \
                    and src not in ("Total",) \
                    and not src.startswith(("Time", "Crossover")):
                end = r["China ECI/yr at US/China cross"]
                rate[src] = (float(r["China ECI/yr at US pause"]),
                             0.0 if end in ("Stopped", "Dried up")
                             else float(end))
        assert rate["Distillation"][1] < rate["Distillation"][0]
        # The bottom row turns the three total rates into months, slowest last.
        # At the defaults (models withheld, no stop lever) distillation dries
        # up; the stop lever relabels it as stopped, from the pause on.
        dist = why[why["Source"].str.startswith("Distillation")].iloc[0]
        assert dist["China ECI/yr at US/China cross"] == "Dried up"
        diff = why[why["Source"].str.startswith("US software")].iloc[0]
        assert diff["China ECI/yr at US/China cross"] == "Dried up"
        at.checkbox(key="pc_stop_dist").check().run()
        at.select_slider(key="pc_dist_cut").set_value(100).run()
        cut = next(t.value for t in at.table if "Source" in t.value.columns)
        cut = cut[cut["Source"].str.startswith("Distillation")].iloc[0]
        assert (cut["China ECI/yr at US pause"] == cut["Overall China ECI/yr"]
                == cut["China ECI/yr at US/China cross"] == "Stopped")
        at.checkbox(key="pc_stop_dist").uncheck().run()
        months = why[why["Source"].str.startswith("Time")].iloc[0]
        m = [_span_mo(months[c]) for c in
             ("China ECI/yr at US pause", "Overall China ECI/yr", "China ECI/yr at US/China cross")]
        # The pause's rate, distillation still flowing, beats the overall rate.
        # China's AI speed-up climbs toward the crossing as distillation dries
        # up, and with AI speed and copies growing with capability it can
        # close faster there than at the pause.
        assert m[0] < m[1]
        # The crossover row dates each rate from the pause; the crossing
        # column has no date of its own.
        cross = why[why["Source"] == "Crossover date"].iloc[0]
        assert cross["China ECI/yr at US/China cross"] == ""
        assert re.match(r"[A-Z][a-z]{2} \d{4}$", cross["Overall China ECI/yr"])
        assert rate["US software"][1] < rate["US software"][0]
        assert rate["Innovation"][1] == pytest.approx(rate["Innovation"][0],
                                                      abs=0.2)

    def test_an_rd_compute_cut_slows_the_us_and_quotes_a_pacing_plan(self):
        """No phase moves compute by default and then nothing is drawn for
        it. A *Cut US R&D compute* phase at ÷10 puts the US line below a dotted
        no-cut line, China's below its own, and quotes a pacing plan; a cut
        that ends loses less."""
        def traces(at):
            for el in at.get("plotly_chart"):
                d = {t.get("name"): t for t in json.loads(el.proto.spec)["data"]}
                if "China, projected" in d:
                    return d
            raise AssertionError("no pause chart")

        def plan(at):
            return [re.search(r"pacing at (\d+)% for (\d+) months", str(c.value))
                    for c in at.caption if "About the same" in str(c.value)]

        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        assert not plan(at)
        free_cn = traces(at)["China, projected"]["y"]

        _plan(at, cut=10)
        _assert_no_error(at, "Pacing / R&D compute cut")
        d = traces(at)
        assert "US, no pacing" not in d
        assert d["US, no compute cut"]["line"]["dash"] == "dot"
        # It takes the unpaced line's legend slot, on the US row.
        assert d["US, no compute cut"]["legendrank"] == 30 and " " not in d
        assert any("(compute cut)" in str(m.label) for m in at.metric)
        cut_us = d["US, projected"]["y"][-1]
        assert cut_us < d["US, no compute cut"]["y"][-1] - 5
        assert d["China if the US kept going"]["y"] == pytest.approx(free_cn)
        assert d["China, projected"]["y"][-1] < free_cn[-1]
        assert any("At the compute cut" in t.value.columns for t in at.table)
        (m,) = plan(at)
        pct, months = int(m.group(1)), int(m.group(2))
        assert 0 <= pct < 100 and pct % 5 == 0 and months >= 1

        _plan(at, end=_pause_mo(at) + 12)
        _assert_no_error(at, "Pacing / R&D compute cut for a year")
        assert plan(at)
        assert traces(at)["US, projected"]["y"][-1] > cut_us

    def test_an_rsi_ban_slows_the_us_and_quotes_a_pacing_plan(self):
        """Off by default. Its button adds a banning phase: the US falls
        below a dotted no-ban line, the cards and table name the ban, a
        pacing plan is quoted, and a longer review slows the US more; with
        a compute cut too, the dotted line names both."""

        def traces(at):
            for el in at.get("plotly_chart"):
                d = {t.get("name"): t for t in json.loads(el.proto.spec)["data"]}
                if "China, projected" in d:
                    return d
            raise AssertionError("no pause chart")

        def plan(at):
            return [c for c in at.caption if "About the same" in str(c.value)]

        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        assert not plan(at)

        at.button(key="pc_add_ban").click().run()
        _assert_no_error(at, "Pacing / RSI ban")
        assert at.selectbox(key="pc_win1_ban").value == 1
        d = traces(at)
        assert d["US, no RSI ban"]["line"]["dash"] == "dot"
        assert any("(RSI ban)" in str(m.label) for m in at.metric)
        assert any("At the RSI ban" in t.value.columns for t in at.table)
        assert plan(at)
        one = d["US, projected"]["y"][-1]
        assert one < d["US, no RSI ban"]["y"][-1]

        at.selectbox(key="pc_win1_ban").set_value(6).run()
        _assert_no_error(at, "Pacing / RSI ban, 6-month reviews")
        assert traces(at)["US, projected"]["y"][-1] < one - 5

        at.button(key="pc_add_cut").click().run()
        _assert_no_error(at, "Pacing / RSI ban and compute cut")
        assert at.selectbox(key="pc_win2_cut").value == 2
        assert "US, no plan" in traces(at)

    def test_a_deployment_lag_slows_the_us_less_than_an_rsi_ban(self):
        """An *Internal deployment lag* phase (`_pc_lag_rule`,
        `takeoff.simulate`'s `deploy_lag`) reruns the US on older models'
        help: the US ends below the dotted no-lag line, a longer lag lower,
        and an RSI ban of the same months, which also holds back training,
        lower still; *Time bought* points at the Ultraintelligence row."""
        def end(at):
            for el in at.get("plotly_chart"):
                d = {t.get("name"): t for t in json.loads(el.proto.spec)["data"]}
                if "China, projected" in d:
                    return d
            raise AssertionError("no pause chart")

        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        at.button(key="pc_add_lag").click().run()
        _assert_no_error(at, "Pacing / deployment lag")
        assert at.selectbox(key="pc_win1_lag").value == 6.0
        assert any("in use or not" in c.value for c in at.caption)
        d = end(at)
        assert d["US, no deployment lag"]["line"]["dash"] == "dot"
        six = d["US, projected"]["y"][-1]
        assert six < d["US, no deployment lag"]["y"][-1]
        at.selectbox(key="pc_win1_lag").set_value(12.0).run()
        _assert_no_error(at, "Pacing / 12-month deployment lag")
        assert end(at)["US, projected"]["y"][-1] < six
        _plan(at, ban=6.0)
        _assert_no_error(at, "Pacing / 6-month RSI ban")
        assert end(at)["US, projected"]["y"][-1] < six - 5

    def test_a_ban_on_ai_in_ai_rd_slows_the_us(self):
        """A *Ban AI in AI R&D* phase (`_pc_ai_rule`, `takeoff.simulate`'s
        `ai_limit`) reruns the US without AI's help in research: the no-ban
        path stays as a dotted line above it, and allowing models up to an
        ECI level slows the US less than banning all AI."""
        def traces(at):
            for el in at.get("plotly_chart"):
                d = {t.get("name"): t for t in json.loads(el.proto.spec)["data"]}
                if "China, projected" in d:
                    return d
            raise AssertionError("no pause chart")

        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        at.button(key="pc_add_noai").click().run()
        _assert_no_error(at, "Pacing / AI R&D ban")
        assert at.selectbox(key="pc_win1_ai").value == 0
        # *Time bought* says to read the ban in the Ultraintelligence row.
        assert any("used or not" in c.value for c in at.caption)
        d = traces(at)
        assert d["US, no AI R&D ban"]["line"]["dash"] == "dot"
        none = d["US, projected"]["y"][-1]
        assert none < d["US, no AI R&D ban"]["y"][-1] - 5

        at.selectbox(key="pc_win1_ai").set_value(200).run()
        _assert_no_error(at, "Pacing / AI R&D ban above ECI 200")
        some = traces(at)["US, projected"]["y"][-1]
        assert none < some < d["US, no AI R&D ban"]["y"][-1]

        # With the deepest compute cut on offer as well: two levers read as the plan.
        at.button(key="pc_add_cut").click().run()
        at.selectbox(key="pc_win2_cut").set_value(30).run()
        _assert_no_error(at, "Pacing / AI R&D ban and compute cut ÷30")
        both = traces(at)
        assert both["US, projected"]["y"][-1] < some
        assert "US, no plan" in both

    def test_a_share_cap_is_the_cut_it_implies(self):
        """A *Cap R&D share* phase (`_pc_share_kept`) at 22% of compute, R&D
        66% today, draws the same US line as a ÷3 cut; at or above today's
        share it changes nothing, and its number inputs survive the run."""
        def us(at):
            for el in at.get("plotly_chart"):
                d = {t.get("name"): t for t in json.loads(el.proto.spec)["data"]}
                if "China, projected" in d:
                    return d["US, projected"]["y"], d
            raise AssertionError("no pause chart")

        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        at.button(key="pc_add_share").click().run()
        _assert_no_error(at, "Pacing / R&D share cap")
        assert at.number_input(key="pc_win1_share").value == 25.0
        assert at.number_input(key="pc_win1_rdshare").value == 66.0
        at.number_input(key="pc_win1_share").set_value(22.0).run()
        capped, d = us(at)
        assert capped[-1] < d["US, no compute cut"]["y"][-1] - 5
        at.session_state["pc_win1_kind"] = "cut"
        at.session_state["pc_win1_cut"] = 3
        assert us(at.run())[0] == pytest.approx(capped, rel=1e-6)
        at.session_state["pc_win1_kind"] = "share"
        at.session_state["pc_win1_share"] = 70.0
        flat, d = us(at.run())
        assert "US, no compute cut" not in d

    def test_a_training_freeze_slows_the_us_and_deepens_a_ban(self):
        """A *Freeze training compute* phase (`_PC_HOLD`, `takeoff.simulate`'s
        `train_hold`) reruns the US with training compute held at its level
        when the phase starts: the US ends below its no-plan line, and
        further below with all AI banned from AI R&D as well."""
        def last(at):
            for el in at.get("plotly_chart"):
                d = {t.get("name"): t for t in json.loads(el.proto.spec)["data"]}
                if "China, projected" in d:
                    return d["US, projected"]["y"][-1], d
            raise AssertionError("no pause chart")

        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        at.button(key="pc_add_hold").click().run()
        _assert_no_error(at, "Pacing / training freeze")
        held, d = last(at)
        assert held < d["US, no compute cut"]["y"][-1] - 5
        at.button(key="pc_add_noai").click().run()
        _assert_no_error(at, "Pacing / training freeze and AI R&D ban")
        assert last(at)[0] < held

    def test_a_compute_freeze_and_a_research_pause_each_slow_the_us(self):
        """*Freeze compute buildup* (`takeoff.simulate`'s `compute_freeze`)
        and *Pause algorithmic research* (`research_pause`) each rerun the US
        below its no-plan line. The freeze alone also holds US installed
        compute and the race's US capacity (`_pc_buildup_clock`), so the
        compute lead card falls."""
        def chart(at, trace):
            for el in at.get("plotly_chart"):
                d = {t.get("name"): t for t in json.loads(el.proto.spec)["data"]}
                if trace in d:
                    return d
            raise AssertionError(f"no chart with {trace}")

        def lead(at):
            (m,) = [m for m in at.metric if "compute lead" in m.label]
            return float(m.value.rstrip("×").replace(",", ""))

        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        lead0 = lead(at)
        at.button(key="pc_add_freeze").click().run()
        _assert_no_error(at, "Pacing / compute freeze")
        d = chart(at, "China, projected")
        assert d["US, projected"]["y"][-1] < d["US, no compute freeze"]["y"][-1] - 5
        assert "US (buildup frozen as planned)" in chart(
            at, "US (buildup frozen as planned)")
        assert lead(at) < lead0

        at.button(key="pc_win1_x").click().run()
        at.button(key="pc_add_research").click().run()
        _assert_no_error(at, "Pacing / research pause")
        d = chart(at, "China, projected")
        assert d["US, projected"]["y"][-1] < d["US, no research pause"]["y"][-1] - 5
        assert lead(at) == pytest.approx(lead0)

    def test_a_capability_cap_holds_the_us_at_its_level(self):
        """A *Cap capability* phase (`_pc_cap_rule`, `_tk_cap`) reruns the US
        with no model past the cap: the US line rises to the cap and holds
        there through the phase while the no-plan line climbs on, and the
        plan's labels name the cap."""
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        at.button(key="pc_add_cap").click().run()
        _assert_no_error(at, "Pacing / capability cap")
        ss = at.session_state
        today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        a, b = (_pc_add_months(today, ss[f"pc_win1_{f}"]) for f in ("start", "end"))
        for el in at.get("plotly_chart"):
            d = {t.get("name"): t for t in json.loads(el.proto.spec)["data"]}
            if "China, projected" in d:
                break
        else:
            raise AssertionError("no pause chart")
        us, free = d["US, projected"], d["US, no capability cap"]
        held = [y for x, y in zip(us["x"], us["y"])
                if a.isoformat() < x[:10] < b.isoformat()]
        # The phase opens now, so the US climbs to the cap and holds there,
        # below the no-plan line by the phase's end.
        assert held and max(held) <= ss["pc_win1_capeci"] + 1
        assert max(held) - held[-1] < 0.5
        free_at = dict(zip(free["x"], free["y"]))
        last = max(x for x in us["x"] if x[:10] < b.isoformat())
        assert free_at[last] > max(held) + 5

    def test_each_kind_of_pause_runs_and_the_full_stop_buys_most(self):
        """The kinds-of-pause presets (`_PC_PRESET_HELP`) each run without
        error and carry their help; half a year after they end the US stands
        lower under the full stop than under the training pause, whose
        research carried on and shipped at the lift, and lower with compute,
        research and AI use all paused than with any one of them."""

        def us_at(at, when):
            for el in at.get("plotly_chart"):
                d = {t.get("name"): t for t in json.loads(el.proto.spec)["data"]}
                if "US, projected" in d:
                    xs = [x[:10] for x in d["US, projected"]["x"]]
                    return d["US, projected"]["y"][next(i for i, x in enumerate(xs) if x >= when)]
            raise AssertionError("no pause chart")

        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        names = list(m_pacing._pc_plan_presets(datetime.now()))
        end = _pc_add_months(datetime.now(), 30).date().isoformat()
        got = {}
        for name in m_pacing._PC_PRESET_HELP:
            at.button(key=f"pc_preset_{names.index('Clear plan')}").click().run()
            btn = at.button(key=f"pc_preset_{names.index(name)}")
            assert btn.help == m_pacing._PC_PRESET_HELP[name]
            btn.click().run()
            _assert_no_error(at, f"Pacing / {name}")
            got[name] = us_at(at, end)
        # Half a year after the pause ends, the training pause's backlog has
        # shipped; the full stop is still two years behind.
        assert got["Full stop, 2 years"] < got["Training past today's frontier, 2 years"] - 5
        # Stopping all three of compute, research and AI use is slower than any one.
        assert got["All three, 2 years"] < min(
            got[n] for n in ("Compute buildup, 2 years", "Algorithmic research, 2 years",
                             "Internal AI use, 2 years"))

    def test_time_bought_reads_the_plan_against_no_plan(self):
        """*Time bought* (`_pc_render_time_bought`) appears once the plan does
        anything: per milestone the US's median date without and with the
        plan, each scenario's delay and the chance of coming after a chosen
        date. Its plan dates are the milestone table's, and its default chart
        draws each milestone's not-yet share with and without the plan."""
        def table(at):
            return next((x.value for x in at.table
                         if "With the plan (median)" in x.value.columns), None)

        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        assert table(at) is None                       # no plan, nothing bought
        _plan(at, cut=12)
        _assert_no_error(at, "Pacing / time bought")
        t = table(at)
        assert list(t["Milestone"]) == ["Automated coder", "RSI", "Ultraintelligence"]
        ms = next(x.value for x in at.table if "Gap" in x.value.columns)
        month = lambda v: datetime.strptime(v[:8], "%b %Y")
        for i in range(2):
            a, b = month(t["With the plan (median)"].iloc[i]), month(ms["US (median, 80%)"].iloc[i])
            assert abs((a.year - b.year) * 12 + a.month - b.month) <= 1
            assert month(t["No plan (median)"].iloc[i]) <= a
        # The plan opens a month or so before the coder's median, so only RSI's
        # median is sure to move.
        assert month(t["No plan (median)"].iloc[1]) < month(t["With the plan (median)"].iloc[1])
        pct = lambda col, i: int(t[col].iloc[i].rstrip("%"))
        assert pct("After Mar 2029, with the plan", 1) > pct("After Mar 2029, no plan", 1) + 20
        assert t["Time bought (median, 80%)"].iloc[1].split(" ")[1] in ("mo", "yr")
        names = [tr.get("name") for el in at.get("plotly_chart")
                 for tr in json.loads(el.proto.spec)["data"]]
        assert "RSI, with the plan" in names and "RSI, no plan" in names

    def test_time_bought_by_start_date_falls_as_the_plan_waits(self):
        """The *By start date* views move the whole plan through
        `_PC_TB_SHIFTS` (`_pc_plan_when`, one seeded Takeoff run per start):
        the chance RSI comes after the date falls as the plan starts later,
        the start at shift 0 carries the table's own chance, and the median
        time bought shrinks with the wait."""
        def lines(at):
            for el in at.get("plotly_chart"):
                spec = json.loads(el.proto.spec)
                if spec["layout"].get("xaxis", {}).get("title", {}).get("text") == \
                        "The plan's first phase starts":
                    return {tr["name"]: tr for tr in spec["data"]}
            raise AssertionError("no by-start chart")
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        _plan(at, cut=12, run=False)
        at.session_state["pc_tb_view"] = m_pacing._PC_TB_VIEWS[1]
        at.run()
        _assert_no_error(at, "Pacing / time bought by start, chance")
        rsi = lines(at)["RSI"]
        assert len(rsi["y"]) >= 7
        assert all(b <= a + 2 for a, b in zip(rsi["y"], rsi["y"][1:]))
        assert rsi["y"][0] > rsi["y"][-1] + 10
        t = next(x.value for x in at.table if "With the plan (median)" in x.value.columns)
        here = rsi["marker"]["size"].index(11)
        assert round(rsi["y"][here]) == int(t["After Mar 2029, with the plan"].iloc[1].rstrip("%"))
        assert any("or better of coming after Mar 2029" in c.value for c in at.caption)

        at.session_state["pc_tb_view"] = m_pacing._PC_TB_VIEWS[2]
        at.run()
        _assert_no_error(at, "Pacing / time bought by start, months")
        y = [v for v in lines(at)["RSI"]["y"] if v is not None]
        assert y[0] > y[-1] >= 0

    def test_the_plan_builder_sets_phases_presets_and_compute_by_use(self):
        """No plan draws no plan chart. A preset adds its phases to the list;
        a *Reallocate compute* phase shows only its uses and opens with
        compute moved from training to experiments, which reruns the US (a dotted no-cut line, a rule naming the
        uses) at an unchanged total; overlapping phases' compute shares
        multiply; a phase's X removes it; and *Clear plan* clears it all."""

        def charts(at, trace):
            return [d for d in ({t.get("name"): t for t in json.loads(el.proto.spec)["data"]}
                                for el in at.get("plotly_chart")) if trace in d]

        def lanes(at):
            """The plan's lanes chart as {trace name: lane}, or None."""
            for el in at.get("plotly_chart"):
                spec = json.loads(el.proto.spec)
                if "Compute buildup" in str(spec["layout"].get("yaxis", {})):
                    return {t["name"]: t["y"][0] for t in spec["data"]}
            return None

        def preset(at, name):
            j = list(m_pacing._pc_plan_presets(datetime.now())).index(name)
            at.button(key=f"pc_preset_{j}").click().run()
            _assert_no_error(at, f"Pacing / preset {name}")

        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        assert lanes(at) is None

        # Each of the three kinds of pause sits in its own lane.
        preset(at, "All three, 2 years")
        assert at.session_state["pc_win_n"] == 3
        assert [at.session_state[f"pc_win{i}_kind"] for i in (1, 2, 3)] == [
            "freeze", "research", "noai"]
        assert lanes(at) == {"1. Freeze compute buildup": "Compute buildup",
                             "2. Pause algorithmic research": "Algorithmic research",
                             "3. No AI in AI R&D": "Internal use of AI"}
        assert "US, no plan" in charts(at, "China, projected")[0]

        preset(at, "Clear plan")
        at.button(key="pc_add_realloc").click().run()
        assert at.session_state["pc_win_n"] == 1
        assert not [w for w in at.selectbox if w.key == "pc_win1_pace"]
        assert at.selectbox(key="pc_win1_train").value == 50
        assert at.selectbox(key="pc_win1_exp").value == m_pacing._PC_REALLOC_EXP
        assert any("total is unchanged" in str(c.value) for c in at.caption)
        (race,) = charts(at, "China, projected")
        assert race["US, no compute cut"]["line"]["dash"] == "dot"
        assert race["US, projected"]["y"][-1] != pytest.approx(
            race["US, no compute cut"]["y"][-1])
        notes = [a.get("text", "") for el in at.get("plotly_chart")
                 for a in json.loads(el.proto.spec)["layout"].get("annotations", [])]
        assert any(f"training 50%, experiments {m_pacing._PC_REALLOC_EXP}%" in t for t in notes)
        assert lanes(at) == {f"1. training 50%, experiments {m_pacing._PC_REALLOC_EXP}%":
                             "Compute buildup"}

        # A phase's X removes that phase and moves the later ones up.
        today = datetime.now()
        _phases(at, *(m_pacing._pc_phase(today, "pace", 12 * k, 12 * (k + 1), pace=p)
                      for k, p in enumerate((75, 50, 25))))
        second_start = at.selectbox(key="pc_win2_start").value
        at.button(key="pc_win1_x").click().run()
        _assert_no_error(at, "Pacing / removing phase 1")
        assert at.session_state["pc_win_n"] == 2
        assert at.selectbox(key="pc_win1_pace").value == 50
        assert at.selectbox(key="pc_win1_start").value == second_start
        assert not [b for b in at.button if b.key == "pc_win3_x"]
        assert any(e.label == "Pacing plan" for e in at.expander)

        preset(at, "Clear plan")
        assert at.session_state["pc_win_n"] == 0
        assert lanes(at) is None

    def test_phases_alone_set_the_pacing_date_and_fill_to_the_cap(self):
        """The plan box has no widget outside its phases: the pacing date is
        the earliest phase's start, and follows it. Presets keep adding
        phases to `_PC_WIN_MAX`, where a caption says the plan is full."""

        def preset(at, name):
            j = list(m_pacing._pc_plan_presets(datetime.now())).index(name)
            at.button(key=f"pc_preset_{j}").click().run()
            _assert_no_error(at, f"Pacing / preset {name}")

        def starts(at):
            (c,) = [c for c in at.caption if "Pacing starts" in str(c.value)]
            return str(c.value)

        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        assert not [c for c in at.caption if "Pacing starts" in str(c.value)]
        at.button(key="pc_add_cut").click().run()
        assert at.selectbox(key="pc_win1_end").value == m_pacing._PC_PAUSE_MO_MAX
        assert f"{_pc_add_months(datetime.now(), _pc_pause_default_mo()):%b %Y}" in starts(at)
        at.selectbox(key="pc_win1_start").set_value(30).run()
        _assert_no_error(at, "Pacing / phase 1 starts later")
        assert f"{_pc_add_months(datetime.now(), 30):%b %Y}" in starts(at)

        preset(at, "Clear plan")
        for _ in range(3):
            preset(at, "All three, 2 years")
        assert at.button(key=f"pc_preset_{list(m_pacing._pc_plan_presets(datetime.now())).index('All three, 2 years')}").disabled
        at.button(key="pc_add_freeze").click().run()
        assert at.session_state["pc_win_n"] == m_pacing._PC_WIN_MAX == 10
        assert all(at.button(key=f"pc_add_{k}").disabled for k in m_pacing._PC_PHASE_KINDS)
        assert any("plan is full" in str(c.value) for c in at.caption)

    def test_pacing_shows_a_loading_pill_only_when_its_settings_change(self, monkeypatch):
        """A Pacing rerun on new settings steps a pill through
        `_PC_LOADING_STEPS` and clears it; a rerun that changes nothing draws
        none."""
        import streamlit as st
        shown = []
        real = st.delta_generator.DeltaGenerator.progress

        def progress(self, value, text=None, **kw):
            shown.append(text)
            return real(self, value, text, **kw)
        monkeypatch.setattr(st.delta_generator.DeltaGenerator, "progress", progress)

        def steps():
            seen = [int(m.group(1)) for m in (
                re.search(r"pacing projection, step (\d) of 3", t or "") for t in shown) if m]
            shown.clear()
            return seen

        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        assert steps() == [1, 2, 3] and not at.get("progress")
        at.run()
        assert steps() == [] and not at.get("progress")
        _plan(at, pace=50)
        _assert_no_error(at, "Pacing / loading pill")
        assert steps() == [1, 2, 3] and not at.get("progress")

    @staticmethod
    def _paired(el):
        """Run `el` (the app or a widget) on a fixed seed, so two Monte Carlo
        readings differ by the setting changed, not by a fresh draw."""
        np.random.seed(0)
        return el.run()

    def test_us_pause_panel_states_its_assumptions_in_the_body(self):
        """The US-pause counterfactual renders its crossing metrics; the
        weight-security alert sits above the milestone table and the methods
        toggle."""
        at = self._app()
        labels = " ".join(str(m.label) for m in at.metric)
        assert "paused US frontier" in labels
        assert "Time for China to surpass" in labels
        caps = " ".join(str(c.value) for c in at.caption)
        md = " ".join(str(m.value) for m in at.markdown)
        assert "**Assumes**" not in md
        assert any("SL5 secure weights" in str(w.value) for w in at.warning)
        assert at.slider(key="pc_leak_cut").value == 100
        # The clock line follows the sidebar default (run finished).
        clock = next(m.help for m in at.metric if "paused US frontier" in str(m.label))
        assert "Dates are training-run finishes" in clock

    def test_pause_scenario_checkboxes(self):
        """Both scenario checkboxes render unchecked; cutting distillation
        pushes China's crossing later, and cutting remote compute (on top)
        renders and never pulls it earlier."""
        at = self._app()
        # To 2035, so enough samples cross for the settings hover to draw.
        at.selectbox(key="pc_end_year").set_value(2035).run()

        def _surpass_mo(at):
            m = next(m for m in at.metric
                     if "Time for China to surpass" in str(m.label))
            return _span_mo(m.value)

        assert at.checkbox(key="pc_withhold").value is True
        assert at.checkbox(key="pc_stop_dist").value is False
        assert at.slider(key="pc_cut_remote").value == 0
        base = _surpass_mo(self._paired(at))
        # Serving the paused frontier publicly restores the full teacher:
        # China can only cross sooner (or the same, within rounding).
        # Each channel's setting sits in the "these settings" hover under
        # Why this US-China gap?; match case-insensitively.
        def _md(at):
            return " ".join(str(c.value) for c in at.caption).lower()

        self._paired(at.checkbox(key="pc_withhold").uncheck())
        _assert_no_error(at, "Pacing / paused models served")
        assert _surpass_mo(at) <= base + 1
        assert "stays queryable" in _md(at)
        self._paired(at.checkbox(key="pc_withhold").check())
        assert "release freeze" in _md(at)
        self._paired(at.checkbox(key="pc_stop_dist").check())
        _assert_no_error(at, "Pacing / distillation stopped")
        dist_off = _surpass_mo(at)
        assert dist_off > base
        assert "cut today" in _md(at)
        self._paired(at.slider(key="pc_cut_remote").set_value(100))
        _assert_no_error(at, "Pacing / remote compute cut")
        assert _surpass_mo(at) >= dist_off - 1  # rounding guard
        assert ("largest domestic cluster" in _md(at)
                or "domestic pace only" in _md(at))

    def test_part_remote_cut_sets_back_less_than_a_full_one(self):
        """A 20% remote-access cut delays China's crossing no less than none
        and no more than a full cut, says its size in the hover, and leaves
        the abroad row standing: only a full cut reads Stopped."""
        at = self._app()

        def _surpass_mo(at):
            m = next(m for m in at.metric
                     if "Time for China to surpass" in str(m.label))
            return _span_mo(m.value)

        def _abroad(at):
            tbl = next(x.value for x in at.table if "Source" in x.value.columns)
            row = tbl[tbl["Source"].str.startswith("Compute, clusters abroad")]
            return list(row.iloc[0][1:])

        base = _surpass_mo(self._paired(at))
        self._paired(at.slider(key="pc_cut_remote").set_value(20))
        _assert_no_error(at, "Pacing / remote access cut 20%")
        part = _surpass_mo(at)
        assert "20% cut to remote access" in " ".join(
            str(c.value) for c in at.caption)
        assert "Stopped" not in _abroad(at)
        self._paired(at.slider(key="pc_cut_remote").set_value(100))
        assert base - 1 <= part <= _surpass_mo(at) + 1
        assert _abroad(at) == ["Stopped"] * 3

    def test_advanced_cutoff_dates_delay_the_controls(self):
        """The advanced sliders date each control. Default is 'Now' (= the
        checkbox alone); pushing a cut-off out gives China more time on
        that channel, so its crossing lands between 'no control' and
        'cut today' — never outside that bracket."""
        at = self._app()

        def _surpass_mo(at):
            # Unrounded: the card's tenth of a year is coarser than the 1-month slack.
            return at.session_state["_pc_surpass_mo"]

        assert at.select_slider(key="pc_dist_when").value == "Now"
        assert at.select_slider(key="pc_remote_when").value == "Now"
        base = _surpass_mo(self._paired(at))

        self._paired(at.checkbox(key="pc_stop_dist").check())
        _assert_no_error(at, "Pacing / distillation cut today")
        now_d = _surpass_mo(at)
        late = at.select_slider(key="pc_dist_when").options[-1]
        self._paired(at.select_slider(key="pc_dist_when").set_value(late))
        _assert_no_error(at, "Pacing / distillation cut late")
        assert base - 1 <= _surpass_mo(at) <= now_d + 1
        md = " ".join(str(c.value) for c in at.caption).lower()
        assert f"cut {late}".lower() in md
        at.checkbox(key="pc_stop_dist").uncheck().run()

        self._paired(at.slider(key="pc_cut_remote").set_value(100))
        _assert_no_error(at, "Pacing / remote cut today")
        now_r = _surpass_mo(at)
        self._paired(at.select_slider(key="pc_remote_when").set_value(late))
        _assert_no_error(at, "Pacing / remote cut late")
        assert base - 1 <= _surpass_mo(at) <= now_r + 1
        md = " ".join(str(c.value) for c in at.caption)
        assert late in md

    def test_chinese_run_length_trades_compute_against_wall_clock(self):
        """A longer Chinese run lifts the path (more compute in one model)
        and shifts it right (the run takes longer), so it helps while the lift
        is worth more of China's climb than the months it costs. At the
        defaults that is a U-curve: a few months' stretch beats matching, a
        year's run gives back more than the best stretch (China's automated
        climb is fast). Matching the bar's length is the default and changes
        nothing."""
        at = self._app()

        def _surpass_mo(at):
            # Unrounded: at the tests' sample count a few months' run and a
            # year can round to the same tenth of a year.
            return at.session_state["_pc_surpass_mo"]

        sl = at.slider(key="pc_cn_run")
        assert sl.value == 2 and sl.max == 12
        base = _surpass_mo(self._paired(at))
        assert not [c for c in at.caption if "Chinese run" in str(c.value)]

        mids = {}
        for L in (3, 4, 5, 6):
            self._paired(at.slider(key="pc_cn_run").set_value(L))
            _assert_no_error(at, f"Pacing / {L}-month Chinese run")
            mids[L] = _surpass_mo(at)
        cap = " ".join(str(c.value) for c in at.caption)
        assert "6-month Chinese run" in cap and "4 months of extra" in cap
        self._paired(at.slider(key="pc_cn_run").set_value(12))
        _assert_no_error(at, "Pacing / 12-month Chinese run")
        long_run = _surpass_mo(at)
        assert max(mids.values()) < base, (mids, base)
        assert long_run > min(mids.values()), (mids, long_run)

    def test_duvi_levers_compound_with_the_domestic_slider(self):
        """Each DUVi lever is named in the settings hover even when its cut
        rounds to zero, and the cuts stack multiplicatively with the slider:
        1 - (1 - slider)(1 - duv)."""
        at = self._app()
        # The export-control law already holds both bans, so their boxes are shut.
        assert at.checkbox(key="cn_export_law").value is True
        assert at.checkbox(key="pc_duv_ban").disabled and at.checkbox(key="pc_duv_service").disabled
        at.checkbox(key="cn_export_law").uncheck().run()
        # To 2035, so 100+ samples cross and the breakdown draws under every lever below.
        at.selectbox(key="pc_end_year").set_value(2035).run()
        assert at.checkbox(key="pc_duv_ban").value is False
        assert at.checkbox(key="pc_duv_service").value is False
        assert at.slider(key="pc_duv_decay").disabled
        assert at.slider(key="pc_duv_wafer").disabled
        assert at.slider(key="pc_duv_growth").disabled

        def _slowed(at, names):
            md = " ".join(str(c.value) for c in at.caption)
            m = re.search(r"domestic buildout slowed (\d+)% \(\d+% from the "
                          r"DUVi " + names, md)
            assert m, f"the settings hover names the {names}"
            return int(m.group(1))

        at.checkbox(key="pc_duv_ban").check().run()
        _assert_no_error(at, "Pacing / DUVi import ban")
        imp = _slowed(at, "import ban")
        assert not at.slider(key="pc_duv_growth").disabled
        at.slider(key="pc_duv_growth").set_value(5.0).run()
        assert _slowed(at, "import ban") > imp
        at.slider(key="pc_duv_growth").set_value(2.4).run()

        at.checkbox(key="pc_duv_service").check().run()
        _assert_no_error(at, "Pacing / DUVi import and servicing bans")
        assert not at.slider(key="pc_duv_decay").disabled
        both = _slowed(at, "import and servicing bans")
        # The import ban binds mostly next decade; servicing bites from 2027.
        assert imp < both / 2 and both < 100
        at.slider(key="pc_duv_decay").set_value(40).run()
        assert _slowed(at, "import and servicing bans") > both
        at.slider(key="pc_duv_decay").set_value(15).run()
        # Output bound by 7nm wafers shrinks with the fleet at once.
        at.slider(key="pc_duv_wafer").set_value(0).run()
        assert _slowed(at, "import and servicing bans") < both
        at.slider(key="pc_duv_wafer").set_value(
            m_china_sources._DUV_WAFER_SHARE_PCT).run()

        at.slider(key="pc_duv_decay").set_value(15).run()
        at.slider(key="pc_dom_slow").set_value(50).run()
        stacked = _slowed(at, "import and servicing bans")
        assert abs(stacked - round(100 * (1 - 0.5 * (1 - both / 100)))) <= 1

    def test_compute_mix_shows_what_the_chip_levers_remove(self):
        at = self._app()
        assert "##### China's compute by source" in [str(m.value)
                                                     for m in at.markdown]

        def _pct(at):
            caps = " ".join(str(c.value) for c in at.caption)
            m = re.search(r"with no levers \(([+-]\d+)%\)", caps)
            # A zero change prints no parenthesis.
            return int(m.group(1)) if m else 0

        assert _pct(at) == 0
        at.slider(key="pc_cut_legal").set_value(100).run()
        assert _pct(at) < 0

    def test_chip_growth_sliders_move_the_mix_with_and_without_levers(self):
        """Slower legal and smuggled chip growth shrinks China's mix and its
        no-lever comparison alike, so the levers' change stays relative."""
        at = self._app()

        def _tots(at):
            caps = " ".join(str(c.value) for c in at.caption)
            m = re.search(r"~([\d.]+)M H100e under .*?against "
                          r"~([\d.]+)M with no levers", caps)
            return float(m.group(1)), float(m.group(2))

        pol, base = _tots(at)
        assert pol == base
        at.slider(key="pc_smug_growth").set_value(0).run()
        at.slider(key="pc_legal_growth").set_value(0).run()
        _assert_no_error(at, "Pacing / chip growth 0%")
        pol0, base0 = _tots(at)
        assert pol0 == base0 < base

    def test_smuggling_and_legal_sales_levers_stack_on_the_slowdown(self):
        """Cutting smuggling or stopping legal sales slows China's domestic
        compute growth, each named in the settings hover, and the two
        stack."""
        at = self._app()

        def _slowed(at):
            md = " ".join(str(c.value) for c in at.caption)
            m = re.search(r"domestic buildout slowed (\d+)%", md)
            return int(m.group(1)) if m else 0

        assert _slowed(at) == 0
        at.slider(key="pc_cut_smuggling").set_value(50).run()
        _assert_no_error(at, "Pacing / smuggling cut")
        smug = _slowed(at)
        assert smug > 0
        assert "50% smuggling cut" in " ".join(str(c.value)
                                               for c in at.caption)
        # Starting it later leaves China more of the channel.
        late = at.select_slider(key="pc_smug_when").options[-1]
        at.select_slider(key="pc_smug_when").set_value(late).run()
        assert _slowed(at) < smug
        at.select_slider(key="pc_smug_when").set_value("Now").run()
        at.slider(key="pc_cut_legal").set_value(50).run()
        part = _slowed(at)
        assert part > smug
        assert "50% legal-sales cut" in " ".join(str(c.value)
                                                 for c in at.caption)
        at.slider(key="pc_cut_legal").set_value(100).run()
        _assert_no_error(at, "Pacing / legal sales stopped")
        assert _slowed(at) > part
        assert "stopping legal sales" in " ".join(str(c.value)
                                                  for c in at.caption)
        both = _slowed(at)
        at.checkbox(key="pc_hbm").check().run()
        _assert_no_error(at, "Pacing / HBM controls")
        assert _slowed(at) >= both
        assert "the HBM controls" in " ".join(str(c.value)
                                              for c in at.caption)

    def test_why_breakdown_tracks_the_sliders(self):
        """The bottom breakdown splits the card's months across sources:
        rows add to the total, and cutting a channel collapses its row."""
        at = self._app()
        # To 2035, so 100+ samples cross and the breakdown draws under every lever below.
        at.selectbox(key="pc_end_year").set_value(2035).run()

        _KEYS = {"domestic": "Compute, domestic", "abroad": "Compute, clusters abroad",
                 "innovation": "Innovation", "diffusion": "US software",
                 "distillation": "Distillation", "run": "Longer training",
                 "speedup": "AI speed-up", "other": "Other:",
                 "total": "Total"}

        def _rows(at):
            t = next(x.value for x in at.table if "Source" in x.value.columns)
            out = {}
            for _, r in t.iterrows():
                key = next((k for k, sub in _KEYS.items()
                            if r["Source"].startswith(sub) or
                            (len(sub) > 6 and sub in r["Source"])), None)
                if key and r["Overall China ECI/yr"] != "\u2014":
                    v = r["Overall China ECI/yr"]
                    out[key] = 0.0 if v == "Stopped" else float(v)
            return out

        base = _rows(self._paired(at))
        assert {"innovation", "diffusion", "distillation", "total"} <= set(base)
        # The compute rate shows once, on whichever compute row is larger;
        # the unrounded gains carry both.
        assert {"domestic", "abroad"} & set(base)
        base_after = dict(at.session_state["_pc_why_after"])
        assert base_after["compute_abroad"] > 0
        parts = sum(v for k, v in base.items() if k != "total")
        # Exact before display (Other takes the remainder); each of up to six
        # rows then rounds to a tenth.
        assert parts == pytest.approx(base["total"], abs=0.3)
        # Each source reads its own average, so none sits above both its
        # start and end rates; what they leave is the Other row.
        assert "other" in base
        # Innovation and diffusion always close part of it; the compute
        # split's domestic row can be zero while its setback is regrown.
        assert base["innovation"] > 0 and base_after["diffusion"] > 0
        assert all(v >= 0 for k, v in base.items() if k != "other")

        # A realistic data cut only shrinks the channel (~25% per 10x less
        # data); a total one stops it.
        at.checkbox(key="pc_stop_dist").check().run()
        self._paired(at.select_slider(key="pc_dist_cut").set_value(90))
        _assert_no_error(at, "Pacing / why with distillation cut 90%")
        part = _rows(at)
        assert part["distillation"] < base["distillation"]
        self._paired(at.select_slider(key="pc_dist_cut").set_value(100))
        _assert_no_error(at, "Pacing / why with distillation cut")
        cut = _rows(at)
        assert cut["distillation"] < base["distillation"] / 2
        assert cut["distillation"] < part["distillation"]
        at.checkbox(key="pc_stop_dist").uncheck().run()

        # Cutting remote access collapses exactly the row that prices it:
        # the shadow the breakdown subtracts becomes the run itself.
        self._paired(at.slider(key="pc_cut_remote").set_value(100))
        _assert_no_error(at, "Pacing / why with remote access cut")
        rem = _rows(at)
        rem_after = dict(at.session_state["_pc_why_after"])
        # All compute is then domestic: the abroad row reads Stopped and the
        # domestic row carries the compute rate.
        assert rem_after["compute_abroad"] == pytest.approx(0.0, abs=0.05)
        # Zero when China crosses before the setback is regrown, which live
        # data decides; the "Regrowing" check below is the structural one.
        assert at.session_state["_pc_why_after"]["compute_domestic"] >= 0
        tbl = next(x.value for x in at.table if "Source" in x.value.columns)
        abroad = tbl[tbl["Source"].str.startswith("Compute, clusters abroad")]
        assert list(abroad.iloc[0][1:]) == ["Stopped"] * 3
        # The domestic row is rebuilding at a pause inside the setback, not
        # missing data. The setback's length is live data (the domestic
        # buildout pace), so the pause moves to 3 months out to sit inside it.
        self._paired(_plan(at, run=False, start=3))
        tbl = next(x.value for x in at.table if "Source" in x.value.columns)
        dom = tbl[tbl["Source"].str.startswith("Compute, domestic")].iloc[0]
        assert dom["China ECI/yr at US pause"] == "Regrowing"
        _plan(at, start=_pc_pause_default_mo())
        # Dating the cut later leaves part of it standing.
        when = at.select_slider(key="pc_remote_when").options
        self._paired(at.select_slider(key="pc_remote_when").set_value(
            when[len(when) // 2]))
        _assert_no_error(at, "Pacing / why with remote access cut later")
        later_after = dict(at.session_state["_pc_why_after"])
        # More than a cut today leaves.
        assert later_after["compute_abroad"] > rem_after["compute_abroad"]
        at.select_slider(key="pc_remote_when").set_value("Now").run()
        at.slider(key="pc_cut_remote").set_value(0).run()

        self._paired(at.slider(key="pc_cn_run").set_value(6))
        _assert_no_error(at, "Pacing / why with a 6-month run")
        run = _rows(at)
        assert run["run"] > 0

    def test_pause_dates_follow_timing_in_lockstep(self):
        """'Date points at' shifts both countries' pause-panel dates to the
        chosen milestone (construction → release ≈ run + 1 mo later), while
        the US–China gap stays put. The default is run-finished, so start
        from construction."""
        from datetime import datetime as _dt

        at = self._app()

        def _cross_date(at):
            m = next(m for m in at.metric
                     if "paused US frontier" in str(m.label))
            return _dt.strptime(str(m.value), "%b %Y")

        def _surpass_mo(at):
            m = next(m for m in at.metric
                     if "Time for China to surpass" in str(m.label))
            return _span_mo(m.value)

        self._paired(at.selectbox(key="pc_timing").set_value(
            "Data center construction"))
        _assert_no_error(at, "Pacing / pause on construction clock")
        d_con, s_con = _cross_date(at), _surpass_mo(at)
        self._paired(at.selectbox(key="pc_timing").set_value("Model release"))
        _assert_no_error(at, "Pacing / pause on release clock")
        d_rel, s_rel = _cross_date(at), _surpass_mo(at)
        # 2-mo run + China's 21-day release lag ≈ 3 months later, ± a
        # month's rounding.
        diff_mo = ((d_rel.year - d_con.year) * 12 + d_rel.month - d_con.month)
        assert 1 <= diff_mo <= 5
        # Time to surpass is trained against trained on every clock.
        assert abs(s_rel - s_con) <= 1
        clock = next(m.help for m in at.metric if "paused US frontier" in str(m.label))
        assert "Dates are model releases" in clock
        assert "China's dates sit 49 days nearer" in clock

    def test_a_longer_us_release_lag_raises_the_trained_bar(self):
        """The bar is the best model the US has trained by the pause: the
        Takeoff path, anchored a US trained-to-release lag past the latest
        release, so a longer lag lifts it and China crosses no sooner."""
        at = self._app()

        def _card(at):
            return next(m for m in at.metric
                        if "paused US frontier" in str(m.label))
        base = _card(at)
        bar0 = _card_bar(base)
        # Wide enough that the bar, shown to the whole point, moves whatever the pace.
        self._paired(at.number_input(key="us_ship_lag").set_value(250))
        _assert_no_error(at, "Pacing / 250-day US release lag")
        later = _card(at)
        assert _card_bar(later) > bar0
        assert "250 days ahead of the released" in next(
            m.help for m in at.metric
            if "Time for China to surpass" in str(m.label))

    def test_race_bar_is_the_state_of_play_us_run(self):
        """The race below runs to the US row's largest training run, at the
        default pause and at a later one."""
        at = self._app()
        for mo in (None, m_pacing._PC_PAUSE_MO_MAX - 1):
            if mo is not None:
                _plan(at, start=mo)
                _assert_no_error(at, f"Pacing / pause {mo}")
            us = self._state(at).iloc[0]["Largest trainable run (capacity)"].split()[0]
            titles = [json.loads(el.proto.spec)["layout"].get("title", {})
                      .get("text", "") for el in at.get("plotly_chart")]
            race = next(t for t in titles if t.startswith("First \u2265"))
            assert race.startswith(f"First \u2265{us} log OP"), (us, race)

    def test_domestic_only_never_reads_above_china_accessible(self):
        """Domestic-only China is the accessible paths less the compute the
        sites abroad bought, so it can't read higher, even today."""
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        _assert_no_error(at, "Pacing default")
        t = next(el.value for el in at.table if "Frontier ECI" in el.value.columns)
        eci = {r[t.columns[0]]: float(r["Frontier ECI"].split()[0].lstrip("~"))
               for _, r in t.iterrows()}
        assert eci["China (domestic only)"] <= eci["China-accessible"], eci

    def test_state_of_play_describes_both_sides_at_the_pause(self):
        """The panel opens with what each side has when the music stops:
        the US ahead of China on compute and on capability, China's lag in
        months, and a METR horizon read off the ECI bridge."""
        at = self._app()
        t = self._state(at)
        assert list(t["At pause start"]) == [
            "United States", "China-accessible", "China (domestic only)"]
        us, cn = (t.iloc[i] for i in (0, 1))
        assert float(us["Largest trainable run (capacity)"].split()[0]) > \
            float(cn["Largest trainable run (capacity)"].split()[0])
        assert float(us["Frontier ECI"].split()[0].lstrip("~")) > \
            float(cn["Frontier ECI"].split()[0].lstrip("~"))
        assert us["Behind the US"] == "—" and cn["Behind the US"].endswith("mo")
        # p80 is the more demanding bar, so its horizon is the shorter one.
        def _hrs(cell):
            units = {"y": 2000, "mo": 176, "w": 40, "d": 8, "h": 1, "m": 1 / 60}
            return sum(float(n) * units[u] for n, u in
                       re.findall(r"([\d.]+)(mo|y|w|d|h|m)", cell.replace(",", "")))
        for _, row in t.iterrows():
            assert _hrs(row["METR horizon (p80)"]) < \
                _hrs(row["METR horizon (p50, work time: 1 week = 40 h)"]), row
        # The bar the crossing metric quotes is the US row of this table.
        m = next(m for m in at.metric if "paused US frontier" in str(m.label))
        assert abs(_card_bar(m)
                   - float(us["Frontier ECI"].split()[0].lstrip("~"))) <= 1

    def test_run_length_moves_the_compute_not_the_pause_date(self):
        """Run length is no longer what dates the pause — the slider is —
        but it still sets the window the capacity is quoted in: a 6-month
        run is up to 3x the ops of a 2-month one, less the growth in the
        four months earlier it had to start to finish by the pause."""
        at = self._app()

        def _pause_month(at):
            hlp = next(m.proto.help for m in at.metric
                       if "paused US frontier" in str(m.label))
            return hlp.split("The US pauses in ")[1].split(" at ECI")[0]

        def _us_ops(at):
            return float(self._state(at).iloc[0][
                "Largest trainable run (capacity)"].split()[0])

        month, ops_2mo = _pause_month(at), _us_ops(at)
        at.radio(key="pc_run").set_value("6-month run").run()
        _assert_no_error(at, "Pacing / pause with 6-month run")
        assert _pause_month(at) == month
        assert 0 < _us_ops(at) - ops_2mo <= np.log10(3) + 0.05

    def test_both_charts_end_at_the_projection_range(self):
        """Timeline and pause charts both run to *Project through*, like
        every other tab's projection chart."""
        import json

        def _ends(at):
            out = []
            for el in at.get("plotly_chart"):
                xaxis = json.loads(el.proto.spec)["layout"]["xaxis"]
                if xaxis.get("type") == "category":
                    continue   # the compute mix: whole years, to 2030 at most
                rng = xaxis["range"]
                out.append(int(str(rng[1])[:4]))
            return out

        at = self._app()
        # A range ending before the default pause draws no pause chart; it
        # must still render.
        at.selectbox(key="pc_end_year").set_value(2027).run()
        _assert_no_error(at, "Pacing / through 2027")
        for yr in (2029, 2031, 2035):
            at.selectbox(key="pc_end_year").set_value(yr).run()
            _assert_no_error(at, f"Pacing / through {yr}")
            ends = _ends(at)
            assert len(ends) == 6, ends
            # The plan chart, the pause chart, *Time bought* and the two
            # compute charts stop on the grid exactly; the threshold timeline
            # pads a few months past.
            assert ends[:5] == [yr] * 5, ends
            assert ends[5] in (yr, yr + 1), ends

    def test_why_table_nets_out_the_cards_china_lag(self):
        """The Why table's months net out China's release lag from the
        sidebar, the same days the "Time for China to surpass" card nets."""
        at = self._app()
        at.number_input(key="cn_ship_lag").set_value(49).run()
        _assert_no_error(at, "Pacing / China lag 49d")
        md = " ".join(str(m.value) for m in at.markdown
                      if "actual average" in str(m.value))
        assert "49-day lag" in md

    def test_race_table_years_stop_at_project_through(self):
        """P(EOY …) columns run from next year through Project through, at
        most three, so a short range never repeats its last year."""
        at = self._app()
        nxt = datetime.now().year + 1
        for end in (2027, 2035):
            if end < nxt:
                continue
            at.selectbox(key="pc_end_year").set_value(end).run()
            _assert_no_error(at, f"Pacing / through {end}")
            cols = [c for c in self._entities(at).columns if c.startswith("P(EOY")]
            assert cols == [f"P(EOY {y})" for y in range(nxt, min(end, nxt + 2) + 1)]

    def test_horizon_too_narrow_still_describes_the_pause(self):
        """A pause past the projection range has no crossing to report, so
        the panel says so — but the state of play at the pause doesn't
        depend on the crossing and still renders."""
        at = self._app()
        at.selectbox(key="pc_end_year").set_value(2028).run()
        _plan(at, start=48)
        _assert_no_error(at, "Pacing / pause past the projection range")
        card = next(m for m in at.metric if "paused US frontier" in str(m.label))
        assert str(card.value) == "After 2028"
        assert list(self._state(at)["At pause start"]) == [
            "United States", "China-accessible", "China (domestic only)"]

    def test_us_pause_bar_follows_the_pause_phase(self):
        """The pause is its phase's start: pausing later freezes a better
        model, so the bar rises and the crossing lands later."""
        at = self._app()

        def _bar(at):
            return _card_bar(next(m for m in at.metric
                                  if "paused US frontier" in str(m.label)))

        def _cross(at):
            return datetime.strptime(str(next(
                m.value for m in at.metric
                if "paused US frontier" in str(m.label))), "%b %Y")

        sl = at.selectbox(key="pc_win1_start")
        assert sl.value == _pc_pause_default_mo()   # months; labelled a date
        assert sl.options[18] == f"{_pc_add_months(datetime.now(), 18):%b %Y}"
        base, base_d = _bar(at), _cross(at)
        _plan(at, start=15)
        _assert_no_error(at, "Pacing / pause 15 months out")
        assert _bar(at) > base
        assert _cross(at) > base_d
        _plan(at, start=18)

    def test_pacing_slows_the_us_and_delays_china(self):
        """With no phases (no pacing) China does not catch the US in the
        window and the panel says so rather than going blank; a phase at
        10% keeps the US climbing, so China catches it later than a pause,
        on a bar that has moved up."""
        at = _fresh_app()
        # Without breakthroughs: with them China catches up by 2031 at the median.
        at.session_state["tk_jump_share"] = 0.0
        at.run()
        _switch_tab(at, "Pacing")
        assert at.checkbox(key="pc_withhold").value is False
        assert at.slider(key="pc_leak_cut").value == 0
        assert at.slider(key="pc_theft_share").value == 0
        card = next(m for m in at.metric if "(no pacing)" in str(m.label))
        assert str(card.value).startswith("After ")
        # The crossing's dependence on the scale-dependent share rides its help.
        assert "pay off only at scale" in str(card.help)
        assert "of samples by" in str(card.delta)
        assert at.get("plotly_chart")      # the race chart still draws

        def _cross(at, word):
            m = next(m for m in at.metric if word in str(m.label))
            return datetime.strptime(str(m.value), "%b %Y"), _card_bar(m)

        _plan(at, pace=0)
        pace = at.selectbox(key="pc_win1_pace")
        assert pace.options[0] == "100% \u00b7 no pacing" and pace.options[-1] == "0% \u00b7 pause"
        paused, paused_bar = _cross(at, "paused US frontier")
        _plan(at, pace=10)
        _assert_no_error(at, "Pacing / paced at 10%")
        paced, start_bar = _cross(at, "paced US")
        assert paced > paused
        assert start_bar == paused_bar      # same US level when pacing starts
        assert any("At pacing start" in t.value.columns for t in at.table)

    def test_a_window_restarts_a_paused_us(self):
        """A pause that ends hands the US to the next phase, so it can
        resume: the card stops calling the US paused and China catches it
        no sooner."""
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        _plan(at, pace=0)

        def card():
            m = next(m for m in at.metric if "US" in str(m.label)
                     and ("paced" in str(m.label) or "paused" in str(m.label)))
            return str(m.label) + " " + m.proto.help, str(m.value)

        label, paused = card()
        assert "paused US frontier" in label
        start = _pause_mo(at)
        at.selectbox(key="pc_win1_end").set_value(start + 3).run()
        at.button(key="pc_add_pace").click().run()
        at.selectbox(key="pc_win2_start").set_value(start + 3)
        at.selectbox(key="pc_win2_end").set_value(start + 40).run()
        _assert_no_error(at, "Pacing / pause resumed by a phase")
        label, resumed = card()
        assert "paced US" in label and "2 pacing phases" in label
        if not resumed.startswith("After"):
            assert datetime.strptime(resumed, "%b %Y") >= \
                datetime.strptime(paused, "%b %Y")

    def test_a_pacing_window_slows_the_us_until_it_ends(self):
        """A pause phase before a lightly paced one lowers the US frontier
        at the pacing date; a phase that ends before it starts is ignored,
        and removing the phase restores the cards."""
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")

        def cards():
            return [(str(m.label), str(m.value), str(m.delta)) for m in at.metric]

        def bar():
            return _card_bar(next(m for m in at.metric
                                  if "paced US" in str(m.label)))

        _plan(at, pace=95)
        before, bar0 = cards(), bar()
        start = _pause_mo(at)
        at.button(key="pc_add_pace").click().run()
        assert at.selectbox(key="pc_win2_pace").value == 50
        at.selectbox(key="pc_win2_pace").set_value(0)
        at.selectbox(key="pc_win2_start").set_value(0)
        at.selectbox(key="pc_win2_end").set_value(start).run()
        _assert_no_error(at, "Pacing / pause phase")
        assert bar() < bar0
        assert "2 pacing phases" in next(
            m.proto.help for m in at.metric if "paced US" in str(m.label))
        at.selectbox(key="pc_win2_end").set_value(0).run()
        assert any("is ignored" in c.value for c in at.caption)
        assert bar() == bar0
        at.button(key="pc_win2_x").click().run()
        assert cards() == before

    def test_us_path_inherits_takeoffs_coder_and_rsi(self):
        """Unpaced, the US follows the Takeoff tab's scenarios, so its
        automated-coder and RSI marks land within a couple of months of the
        Takeoff cards' medians (the cards date the event, the marks the month
        the released frontier reaches that scenario's ECI there). Pausing
        before them leaves no mark."""
        import json
        at = _fresh_app()
        at.query_params["tab"] = "takeoff"
        at.run()
        card = {str(m.label): datetime.strptime(str(m.value), "%b %Y")
                for m in at.metric if str(m.label) in (
                    "Full coding automation", "RSI: AI directs research")}
        _switch_tab(at, "Pacing")

        def marks(at):
            out = {}
            for el in at.get("plotly_chart"):
                for tr in json.loads(el.proto.spec)["data"]:
                    m = re.match(r"<b>(US [^<]+)</b>",
                                 str(tr.get("hovertemplate", "")))
                    if m:
                        out[m.group(1)] = datetime.fromisoformat(
                            str(tr["x"][0])[:10])
            return out

        got = marks(at)
        for name, label in (("US automated coder", "Full coding automation"),
                            ("US RSI", "RSI: AI directs research")):
            assert abs((got[name] - card[label]).days) <= 75, (name, got, card)
        _plan(at, pace=0)
        _plan(at, start=0)
        assert "US RSI" not in marks(at)

    def test_milestone_table_dates_both_sides(self):
        """Under the chart, one row each for automated coder, RSI and
        ultraintelligence (at ECI 250), dating both sides. Paced, the US
        reaches automated coding first."""
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        _plan(at, pace=40)
        t = next(x.value for x in at.table if "Milestone" in x.value.columns
                 and "Gap" in x.value.columns)
        assert list(t["Milestone"]) == ["Automated coder", "RSI",
                                        "Ultraintelligence"]
        assert t["At ECI"].iloc[2] == "~250"
        coder = t.iloc[0]
        # The gap is the two median dates' difference, in words.
        us_d = datetime.strptime(coder["US (median, 80%)"][:8], "%b %Y")
        cn_d = datetime.strptime(coder["China (median, 80%)"][:8], "%b %Y")
        mo = (cn_d.year - us_d.year) * 12 + cn_d.month - us_d.month
        assert mo > 0 and coder["Gap"] == f"China {_pc_span(mo, 0)} later"
        assert coder["US (median, 80%)"][:3] in (
            "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())

    def test_unpaced_us_milestones_match_takeoff(self, monkeypatch):
        """Unpaced (the default), the US column dates each milestone exactly as
        Takeoff's cards do, median and 80% range: Pacing runs each scenario's
        own Takeoff date (the coder's `coding_at`, as the card) through its
        clock rather than re-finding the ECI, which landed early wherever ECI
        is flat before the event. Paced to 40%, RSI and ultraintelligence move later.
        Within a month (three at the 80% ends), not to it: Pacing's samples cycle through the
        scenarios China's takeoff is twinned with (`_cn_tk_rows`), a subset
        of Takeoff's at production samples."""
        monkeypatch.setenv("_VP_SAMPLES", "2000")
        at = AppTest.from_file(SCRIPT, default_timeout=180).run()
        cards = {m.label.split(":")[0]: m.value for m in at.metric}
        ci80 = [c.value for c in at.caption if c.value.startswith("80% CI: ")][:3]
        _switch_tab(at, "Pacing")
        t = next(x.value for x in at.table if "Milestone" in x.value.columns
                 and "Gap" in x.value.columns)
        us = list(t["US (median, 80%)"])

        def months(text):
            d = datetime.strptime(text.strip(), "%b %Y")
            return d.year * 12 + d.month
        for i, card in enumerate(("Full coding automation", "RSI", "Ultraintelligence")):
            lo, hi = ci80[i].removeprefix("80% CI: ").split(" \u2013 ")
            got = re.match(r"(\w{3} \d{4}) \((\w{3} \d{4}) \u2013 (\w{3} \d{4})\)", us[i])
            assert got, us[i]
            # Medians within a month; the 80% ends, tail percentiles of the
            # subset, within three.
            for want, have, tol in zip((cards[card], lo, hi), got.groups(), (1, 3, 3)):
                assert abs(months(want) - months(have)) <= tol, (card, us[i])
        _plan(at, pace=40)
        t = next(x.value for x in at.table if "Milestone" in x.value.columns
                 and "Gap" in x.value.columns)
        # The plan opens around the coder's median month, so only the two later
        # medians must move; the coder's may not move earlier.
        moved = [months(after[:8]) - months(before[:8])
                 for before, after in zip(us, t["US (median, 80%)"])]
        assert moved[0] >= 0 and min(moved[1:]) > 0, moved

    def test_milestone_marks_sit_at_the_shared_level(self):
        """Each milestone's US and China marks sit at the one median level
        both sides reach it at (the hover's ECI), not at the median line's
        height on the median date, which put China's RSI ~2 points high."""
        at = _fresh_app().run()
        _switch_tab(at, "Pacing")
        spec = next(json.loads(c.proto.spec) for c in at.get("plotly_chart")
                    if "China, 80% range" in [t.get("name") for t in json.loads(c.proto.spec)["data"]])
        marks = {}
        for tr in spec["data"]:
            sym = tr.get("marker", {}).get("symbol")
            if sym in ("star", "hexagram") and tr["x"][0] is not None:
                lvl = float(re.search(r"ECI ~(\d+)", tr["hovertemplate"]).group(1))
                assert abs(tr["y"][0] - lvl) <= 0.5, tr["hovertemplate"]
                marks.setdefault(sym, []).append(tr["y"][0])
        assert len(marks.get("hexagram", [])) == 2, marks
        for ys in marks.values():
            assert len(set(ys)) == 1, marks

    def test_china_runs_its_own_takeoff(self):
        """China's path is China's takeoff, twinned with the US scenarios: the
        method hover says so, and unpaced China dates each milestone after the
        US, by about what Takeoff's section 5 says (a year, give or take)."""
        at = _fresh_app().run()
        behind = [_span_mo(re.match(r"Behind the US: ([^(]+)", c.value).group(1))
                  for c in at.caption if c.value.startswith("Behind the US: ")]
        _switch_tab(at, "Pacing")
        helps = " ".join(str(m.help) for m in at.metric)
        assert "China runs the Takeoff tab's model too" in helps
        t = next(x.value for x in at.table if "Milestone" in x.value.columns
                 and "Gap" in x.value.columns)

        def month(text):
            d = datetime.strptime(text[:8], "%b %Y")
            return d.year * 12 + d.month
        gaps = [month(r["China (median, 80%)"]) - month(r["US (median, 80%)"])
                for _, r in t.iterrows()]
        assert all(g > 0 for g in gaps)
        assert all(abs(g - b) <= 4 for g, b in zip(gaps, behind)), (gaps, behind)

    def test_china_already_level_reads_so_not_a_negative_span(self):
        """With the US's weights stolen every month, China is level before the
        pause: the cards
        say so instead of dating a crossing in the past or a negative span, and
        the breakdown, which times a catch-up, is left out."""
        for params in (dict(pc_theft_weights="true", pc_wt_mode="Ongoing"),):
            at = _fresh_app()
            at.query_params.update(tab="pacing", **_PAUSE_URL, **params)
            at.run()
            _assert_no_error(at, f"Pacing / China already level {params}")
            cards = {m.label: m.value for m in at.metric}
            assert cards["China reaches paused US frontier"] == "Before the pause", cards
            assert cards["Time for China to surpass"] == "Already level"
            assert not [t for t in at.table if "Source" in t.value.columns]

    def test_stage_trend_in_a_shared_link(self):
        """Weighing both speeds, the default, puts RSI between one trend and own
        rates; a garbled value runs the default."""
        def rsi(**params):
            at = _fresh_app()
            at.query_params.update(tab="takeoff", **params)
            at.run()
            _assert_no_error(at, f"Takeoff / {params}")
            card = next(m.value for m in at.metric if m.label.startswith("RSI: AI directs"))
            return datetime.strptime(card, "%b %Y")
        mix = "By type of work, weighing both speeds"
        base, one = rsi(), rsi(tk_stage_trend="Same trend for all work")
        own = rsi(tk_stage_trend="By type of work, each at its own rate")
        assert one < own and one <= base <= own
        assert rsi(tk_stage_trend="Bogus") == rsi(tk_stage_trend=mix) == base
        rsi(tk_stage_trend="By type of work, scaled to the index")
        assert rsi(tk_index_speed_prior="0") >= rsi(tk_index_speed_prior="100")

    def test_malformed_china_settings_in_a_shared_link_are_held_in_range(self):
        """Pacing reads Takeoff's China settings without drawing their inputs,
        so a shared link's out-of-range or garbled value is clamped there."""
        for params in (dict(tk_cn_theft="500", tk_cn_distill="-50"),
                       dict(tk_cn_distill="abc", tk_cn_leak="nan"),
                       dict(tk_cn_compute="Bogus")):
            at = _fresh_app()
            at.query_params.update(tab="pacing", **_PAUSE_URL, **params)
            at.run()
            _assert_no_error(at, f"Pacing / malformed China settings {params}")
            assert any("China" in m.label for m in at.metric)

    def test_a_pause_after_the_horizon_says_so(self):
        at = _fresh_app()
        at.query_params.update(tab="pacing", **{**_PAUSE_URL, "pc_win1_start": "100"},
                               pc_end_year="2027")
        at.run()
        _assert_no_error(at, "Pacing / pause after the horizon")
        cards = {m.label: m.value for m in at.metric}
        assert cards["Time for China to surpass"] == "Pause after 2027"

    def test_rates_at_a_pause_today_are_todays(self):
        """China's channels run back before today at today's rates, so a pause
        today reads real rates, not zero."""
        at = _fresh_app()
        at.query_params.update(tab="pacing", **{**_PAUSE_URL, "pc_win1_start": "0"})
        at.run()
        why = next(t.value for t in at.table if "Source" in t.value.columns)
        row = why[why["Source"].str.startswith("Innovation")].iloc[0]
        assert float(row["China ECI/yr at US pause"]) > 1.0
        dist = why[why["Source"].str.startswith("Distillation")].iloc[0]
        assert float(dist["China ECI/yr at US pause"]) > 1.0

    def test_milestone_table_follows_the_takeoff_threshold(self):
        """Takeoff's ultraintelligence threshold sets the Pacing milestone's ECI
        and the chart's top."""
        at = _fresh_app()
        at.run()
        at.session_state["tk_ultra_eci"] = 300.0
        _switch_tab(at, "Pacing")
        t = next(x.value for x in at.table if "Milestone" in x.value.columns
                 and "Gap" in x.value.columns)
        assert t["At ECI"].iloc[2] == "~300"

    def test_renders_with_headline_and_table(self):
        at = self._app()
        _assert_no_error(at, "Pacing")
        assert "Pacing" in [str(h.value) for h in at.header]
        # The US-vs-China headline is a country line; the default roster is
        # companies, so it appears only under the 'Country' attribution.
        assert not [m for m in at.markdown if "China-accessible" in str(m.value)]
        assert at.radio(key="pc_run").value == "2-month run"
        table = self._entities(at)
        ents = list(table["Entity"])
        # The default roster is companies only; countries live under the
        # 'Country' attribution instead.
        assert "Anthropic" in ents and "OpenAI" in ents
        assert "United States" not in ents
        assert "Plan crosses" in table.columns

    def test_country_attribution_races_countries(self):
        at = self._app()
        at.radio(key="pc_party").set_value("Country").run()
        _assert_no_error(at, "Pacing / country")
        head = [str(m.value) for m in at.markdown
                if "China-accessible" in str(m.value)]
        assert len(head) == 1 and "United States" in head[0]
        ents = list(self._entities(at)["Entity"])
        assert "United States" in ents
        assert "China-accessible" in ents
        assert "China (domestic only)" in ents
        assert "Anthropic" not in ents

    def test_paused_us_does_not_cross_its_own_bar_after_the_pause(self):
        """The race's bar and its rows are both on the run-finished clock, so
        a US paused on that clock reaches its own pause-date level by the
        pause month, not a run length later."""
        from datetime import datetime as _dt

        at = self._app()
        at.radio(key="pc_party").set_value("Country").run()
        _assert_no_error(at, "Pacing / country, paused")
        assert at.selectbox(key="pc_timing").value == "Training run finished"
        now = _dt.now()
        m = now.month - 1 + int(_pause_mo(at))
        pause = _dt(now.year + m // 12, m % 12 + 1, 1)
        table = self._entities(at)
        us = table[table["Entity"] == "United States"].iloc[0]
        assert _dt.strptime(str(us["Projected (median)"]), "%b %Y") <= pause

    def test_race_bar_is_the_us_run_at_the_pause(self):
        """No threshold control: the race runs to the *Largest training
        run* the state-of-play table gives the US, so the chart title and
        that cell quote one number — and a later pause start raises both."""
        at = self._app()
        import json

        def _title(at):
            return next(json.loads(el.proto.spec)["layout"]
                        .get("title", {}).get("text", "")
                        for el in at.get("plotly_chart")
                        if "by entity" in str(json.loads(el.proto.spec)
                                              ["layout"].get("title", {})
                                              .get("text", "")))

        assert not [b for b in at.selectbox if b.key == "pc_threshold"]
        us_run = self._state(at).iloc[0]["Largest trainable run (capacity)"].split(
            " (")[0]
        assert us_run in _title(at)
        _plan(at, start=42)
        _assert_no_error(at, "Pacing / bar at a later pause")
        later = self._state(at).iloc[0]["Largest trainable run (capacity)"].split(" (")[0]
        assert float(later.split()[0]) > float(us_run.split()[0])
        assert later in _title(at)

    def test_timing_toggle_shifts_the_dates(self):
        """The default dates a crossing at 'Training run finished';
        going back to 'Data center construction' takes off one run length
        (2mo at the default run), so a plan crossing moves earlier."""
        at = self._app()
        assert at.selectbox(key="pc_timing").value == \
            "Training run finished"
        # The bar is a Monte Carlo median and a crossing snaps to a
        # catalogued step, so a re-draw between the two runs can move a date
        # further than the shift does — the US bar currently lands inside a
        # run of near-equal OpenAI steps. Seed both renders so the bar is
        # identical and the shift is the only thing that moved.
        np.random.seed(0)
        at.run()
        base = dict(zip(self._entities(at)["Entity"],
                        self._entities(at)["Plan crosses"]))
        np.random.seed(0)
        at.selectbox(key="pc_timing").set_value(
            "Data center construction").run()
        _assert_no_error(at, "Pacing / construction")
        shifted = dict(zip(self._entities(at)["Entity"],
                           self._entities(at)["Plan crosses"]))
        import datetime as _dt
        moved = 0
        for ent, val in base.items():
            if val == "—" or ent not in shifted or shifted[ent] == "—":
                continue
            d0 = _dt.datetime.strptime(val, "%b %Y")
            d1 = _dt.datetime.strptime(shifted[ent], "%b %Y")
            assert d1 < d0, ent
            moved += 1
        assert moved > 0
        at.selectbox(key="pc_timing").set_value("Model release").run()
        _assert_no_error(at, "Pacing / model release")

    def test_every_pooling_option_renders(self):
        at = self._app()
        for label in at.selectbox(key="pc_pool").options:
            at.selectbox(key="pc_pool").set_value(label).run()
            _assert_no_error(at, f"Pacing / {label}")

    def test_operator_attribution_changes_the_roster(self):
        at = self._app()
        tenant_ents = set(self._entities(at)["Entity"])
        at.radio(key="pc_party").set_value(
            "Operator (who owns the building)").run()
        _assert_no_error(at, "Pacing / operator")
        op_ents = set(self._entities(at)["Entity"])
        # Leased clusters move to their landlords, so some operator the
        # tenant roster never names appears.
        assert op_ents - tenant_ents, (op_ents, tenant_ents)

    def test_reset_restores_defaults(self):
        at = self._app()
        _plan(at, start=42)
        at.radio(key="pc_party").set_value(
            "Operator (who owns the building)").run()
        [b for b in at.button if b.key == "pc_reset"][0].click().run()
        _assert_no_error(at, "Pacing / reset")
        assert at.session_state["pc_win_n"] == 0
        assert at.radio(key="pc_party").value == "Tenant (who trains there)"
        assert at.selectbox(key="pc_pool").value == \
            "Nearby + announced fabric"
        assert at.selectbox(key="pc_timing").value == \
            "Training run finished"


class TestPacingExplains:
    """The Pacing tab says what it asks, and its text follows the levers set."""

    @staticmethod
    def _pacing(pace=None):
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Pacing")
        if pace is not None:
            _plan(at, pace=pace)
        _assert_no_error(at, f"Pacing at {pace}")
        return at

    def test_lead_and_section_titles(self):
        at = self._pacing()
        assert "Pacing" in [h.value for h in at.header]
        md = [m.value for m in at.markdown]
        assert m_pacing._PC_LEAD in md
        assert "##### US and China frontier ECI" in md
        assert any(m.startswith("##### State of play, today") for m in md)
        assert "SL5: RAND's top security level" in \
            at.checkbox(key="pc_theft_weights").proto.help

    def test_unpaced_cards_never_advise_pacing(self):
        """At 100% there is no pacing to tighten: the card says so and the
        hint only widens the window."""
        at = self._pacing()
        labels = [str(m.label) for m in at.metric]
        assert "China catches the US (no pacing)" in labels
        assert not any("pace the US harder" in str(m.delta) for m in at.metric)

    def test_paused_us_milestones_read_paused(self):
        """A paused US never reaches a milestone above its pause level, so
        the cell says paused instead of a date past the window."""
        at = self._pacing(0)
        t = next(t.value for t in at.table if "US (median, 80%)" in t.value.columns)
        us = list(t["US (median, 80%)"])
        assert not any(str(c).startswith("after ") for c in us), us
        assert "paused" in us, us

    def test_payoff_help_reads_the_live_fit(self):
        at = self._pacing()
        fit, _, rate = m_pacing._pc_payoff_fit(d_eci.load_eci_compute(mtime=d_eci._eci_mtime()))
        h = at.radio(key="pc_payoff").proto.help
        assert f"~{fit:.1f} ECI" in h and f"{rate:.1f} ECI a year" in h
        assert f"~{m_pacing._pc_compute_payoff(fit, rate, 'ifp'):.0f} ECI" in h

    def test_text_follows_the_levers(self):
        """With the leak uncut and nothing withheld, the run-out note names
        neither; the race caption gives China its own band; the mix caption
        drops a zero change."""
        at = self._pacing(0)
        caps = " ".join(str(c.value) for c in at.caption) + " ".join(
            str(m.value) for m in at.markdown)
        assert "Diffusion shrinks as the gap it feeds on closes" in caps
        assert "with models withheld" not in caps
        assert "rows run on its own evidence band" in caps
        assert "(+0%)" not in caps and "(-0%)" not in caps
        assert "runs at the share" in at.select_slider(key="pc_dist_when").proto.help


class TestTodayForwardMode:
    """The *Today forward mode* toggle on the six projection tabs: the
    projection charts open at today with relative hover dates, and the RSI
    tab's diagnostic charts are left alone."""

    TABS = ["METR Horizon", "ECI", "Remote Labor Index", "Takeoff",
            "Revenue", "Pacing"]
    _DATE = re.compile(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) "
                       r"(\d{1,2}, )?\d{4}\b|\b\d{4}-\d{2}-\d{2}\b")

    @staticmethod
    def _specs(at):
        import json
        return [json.loads(el.proto.spec) for el in at.get("plotly_chart")]

    @staticmethod
    def _hover_strings(spec):
        out = []
        for tr in spec["data"]:
            for k in ("hovertext", "hovertemplate"):
                v = tr.get(k)
                if isinstance(v, str):
                    out.append(v)
                elif isinstance(v, list):
                    out.extend(x for x in v if isinstance(x, str))
            if "text" in str(tr.get("hoverinfo", "")) and "text" not in str(tr.get("mode", "")):
                v = tr.get("text")
                out.extend(v if isinstance(v, list) else [v] if isinstance(v, str) else [])
            # A template's dates land in the customdata column it now reads.
            if "customdata" in str(tr.get("hovertemplate", "")):
                out.extend(x for x in tr.get("customdata") or [] if isinstance(x, str))
        return out

    # Tabs whose dated charts all go forward: {tab: (forward, all charts)}.
    # Pacing's other chart is China's compute mix, bars by calendar year.
    _ALL_FORWARD = {"Pacing": (4, 5)}

    def _starts_today(self, spec):
        rng = spec["layout"].get("xaxis", {}).get("range")
        return bool(rng) and str(rng[0])[:10] == datetime.now().strftime("%Y-%m-%d")

    @pytest.mark.parametrize("tab", TABS)
    def test_projection_charts_open_at_today_with_relative_hovers(self, tab):
        at = _fresh_app()
        at.run()
        _switch_tab(at, tab)
        assert at.checkbox(key="today_fwd").value is False
        before = [self._starts_today(sp) for sp in self._specs(at)]
        assert not all(before)
        at.checkbox(key="today_fwd").set_value(True).run()
        _assert_no_error(at, f"today forward on {tab}")
        specs = self._specs(at)
        fwd = [sp for sp in specs if self._starts_today(sp)]
        assert fwd, tab
        if tab in self._ALL_FORWARD:
            assert (len(fwd), len(specs)) == self._ALL_FORWARD[tab], tab
        for sp in fwd:
            hovers = self._hover_strings(sp)
            # A chart whose gap bars are its hover dates them from today.
            assert (any("from today" in h or h == "today" for h in hovers)
                    or "today" in ((sp["layout"].get("meta") or {}).get("vpGap") or {})), tab
            assert not any(self._DATE.search(h) for h in hovers), tab
            assert sp["layout"].get("hovermode") != "x unified"

    def test_metr_y_axis_zooms_to_the_projection(self):
        """The METR axis is sized to its history; from today the fan sits in
        a sliver of it, so the mode refits the y-range."""
        at = _fresh_app()
        at.query_params["tab"] = "metr"
        at.run()
        _switch_tab(at, "METR Horizon")
        before = self._specs(at)[0]["layout"]["yaxis"]["range"]
        at.checkbox(key="today_fwd").set_value(True).run()
        after = self._specs(at)[0]["layout"]["yaxis"]["range"]
        assert after[1] - after[0] < 0.7 * (before[1] - before[0])
        assert after[0] > before[0]

    def test_toggle_sits_at_the_foot_of_the_sidebar(self):
        at = _fresh_app()
        at.run()
        _switch_tab(at, "METR Horizon")
        sb = at.sidebar.checkbox
        assert sb[-1].key == "today_fwd"
        _switch_tab(at, "Data Centers")
        assert not [c for c in at.checkbox if c.key == "today_fwd"]

    def test_takeoff_converts_its_projections_not_the_evidence(self):
        """The RSI projection's CDF and the thirteen takeoff projections (the
        ECI growth chart, task types and China's takeoff included) go forward; the evidence
        charts above them keep their history."""
        at = _fresh_app()
        at.run()
        _switch_tab(at, "Takeoff")
        at.checkbox(key="today_fwd").set_value(True).run()
        specs = self._specs(at)
        fwd = [sp for sp in specs if self._starts_today(sp)]
        assert len(fwd) == 14
        assert fwd[0]["layout"]["yaxis"]["title"]["text"] == "Chance crossed by then"
        assert len(specs) > len(fwd)

    def test_toggle_survives_a_tab_switch_and_its_reset(self):
        at = _fresh_app()
        at.run()
        _switch_tab(at, "METR Horizon")
        at.checkbox(key="today_fwd").set_value(True).run()
        _switch_tab(at, "Revenue")
        assert at.checkbox(key="today_fwd").value is True
        # The projection converts; the Chinese-lab and US-vs-China charts have
        # no projection and keep their history, like the RSI tab's diagnostics.
        proj, *rest = self._specs(at)
        assert self._starts_today(proj) and len(rest) == 3
        assert not any(self._starts_today(sp) for sp in rest)
        # No tab's reset clears it.
        _switch_tab(at, "Pacing")
        at.button(key="pc_reset").click().run()
        assert at.checkbox(key="today_fwd").value is True


class TestRetiredLinks:
    def test_retired_links_get_no_special_handling(self):
        """Old tab names open the default tab, and any URL param the app does
        not track (a retired setting, ?region=, ?ecg_highlight=) is dropped on
        the first run, so Share view never hands it on."""
        for slug in ("rsi", "computecap", "ecigap", "pausing", "ukcyber"):
            at = _fresh_app()
            at.query_params["tab"] = slug
            at.run()
            _assert_no_error(at, f"retired ?tab={slug}")
            assert at.session_state["_active_tab"] == "Takeoff", slug
        at = _fresh_app()
        at.query_params.update(tab="eci", region="china", ecg_highlight="OpenAI",
                               tk_human_accel="2.5", tk_onset_low="3")
        at.run()
        _assert_no_error(at, "retired params")
        # ?region=china no longer picks US vs China.
        assert at.selectbox(key="eci_entity_b").value == "\u2014"
        for k in ("region", "ecg_highlight", "tk_human_accel", "tk_onset_low"):
            assert k not in at.query_params, k
        assert "tab" in at.query_params


class TestSidebarTools:
    def test_share_view_sits_under_the_tab_picker_on_every_tab(self):
        """Share view is drawn last (the URL must be synced first) into a slot
        right under the tab picker, above every tab's own controls; and no
        tab's reset button is a bare "Reset"."""
        for tab in _SLUG_FOR_TAB.values():
            at = _fresh_app()
            at.query_params["tab"] = tab
            at.run()
            _assert_no_error(at, f"sidebar tools / {tab}")
            kids = list(at.sidebar.children.values())
            [i] = [i for i, k in enumerate(kids)
                   if getattr(k, "key", None) == "_sidebar_tools"]
            assert i <= 2, (tab, i)
            assert any("share-view-btn" in h.body for h in kids[i].get("html")), tab
            assert not [b for b in at.button if b.label == "Reset"], tab


    def test_changed_badge_counts_and_resets(self):
        """The badge counts settings off their defaults and its button restores
        them; at the defaults it is not drawn."""
        at = _fresh_app()
        at.query_params["tab"] = "datacenters"
        at.run()
        def badge():
            return [m.value for m in at.sidebar.markdown if "changed" in m.value]
        assert not badge()
        default_log = at.checkbox(key="dc_log").value
        at.checkbox(key="dc_log").set_value(not default_log)
        at.selectbox(key="dc_timing").set_value(
            next(o for o in at.selectbox(key="dc_timing").options
                 if o != at.selectbox(key="dc_timing").value))
        at.run()
        _assert_no_error(at, "badge / changed")
        [text] = badge()
        assert "2 settings changed" in text
        at.button(key="_reset_changed").click().run()
        _assert_no_error(at, "badge / reset")
        assert at.checkbox(key="dc_log").value == default_log
        # The browser is told too; without set_value the box stays ticked on screen.
        assert at.checkbox(key="dc_log").proto.set_value
        assert not badge()


class TestSectionDeepLinks:
    """`?to=<anchor>` is how a section link survives a fresh load — a bare
    `#fragment` is dropped by the Community Cloud iframe and again by every
    `st.query_params` write."""

    _SLUGS = {"datacenters": "per-company-does-the-buildout-predict-release-timing",
              "pacing": "compute-thresholds",
              "takeoff": "co-bench"}

    def _script(self, at):
        [s] = [e.body for e in at.get("html")
               if e.body.lstrip().startswith("<script>") and "__vpAnchorTab" in e.body]
        return s

    def _app(self, **params):
        at = _fresh_app()
        for k, v in params.items():
            at.query_params[k] = v
        at.run()
        return at

    def test_the_script_rides_along_on_every_tab(self):
        for tab, slug in _SLUG_FOR_TAB.items():
            at = self._app(tab=slug)
            _assert_no_error(at, f"anchor script / {tab}")
            assert f'var TAB = "{slug}";' in self._script(at), tab

    def test_links_follow_the_tab_after_a_switch(self):
        """A tab switch keeps the page, so the watcher installed on the first
        tab must read each run's tab, not its own closure's, or every heading
        on the new tab hands out a link to the old one."""
        s = self._script(self._app(tab="revenue"))
        assert "window.__vpAnchorTab = TAB;" in s
        share = s[s.index("function shareUrl"):s.index("function relabel")]
        assert "window.__vpAnchorTab" in share and "TAB" not in share
        assert "a[data-vp-anchor]" in s

    def test_to_scrolls_and_is_consumed(self):
        for tab, slug in self._SLUGS.items():
            at = self._app(tab=tab, to=slug)
            _assert_no_error(at, f"?to= / {tab}")
            assert f'var TO = "{slug}";' in self._script(at), tab
            # Left in the URL it would re-jump the page on every later rerun.
            assert "to" not in at.query_params, tab

    def test_a_slug_that_is_not_one_never_reaches_the_script(self):
        at = self._app(tab="revenue", to="</script><img src=x onerror=alert(1)>")
        _assert_no_error(at, "?to= injection")
        assert 'var TO = "";' in self._script(at)
        assert "to" not in at.query_params

    def test_every_section_heading_stays_inside_the_whitelist(self):
        """A heading's own link icon offers `?to=<its id>`, so a heading the
        whitelist would then refuse hands out a dead link. Streamlit slugifies
        client-side; the two properties that survive it are checked here."""
        for tab in _SLUG_FOR_TAB.values():
            at = self._app(tab=tab)
            _assert_no_error(at, f"headings / {tab}")
            heads = list(at.get("header")) + list(at.get("subheader"))
            assert heads, tab
            for el in heads:
                assert len(el.body) <= 120, (tab, el.body)
                assert re.match(r"[A-Za-z0-9]", el.body), (tab, el.body)
