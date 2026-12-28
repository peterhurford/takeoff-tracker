"""The app shell: page setup, the tab picker, and one run of the selected tab.

`run()` is one script run. Everything a run builds for itself goes in its
`run_state` store; the modules hold only what every run shares.
"""

import streamlit as st

import frontier_thresholds as thresholds
import takeoff_model as takeoff

from tracker import datasets, run_state
from tracker.config import _APP_SEED, DATA_DIR
from tracker.deploy_version import deploy_version, version_mark
from tracker.stats import _seeded_rng
from tracker.today_forward import _render_gap_hover, _today_fwd_toggle, _TODAY_FWD_TABS
from tracker.tab_names import (
    _DEFAULT_TAB, _SLUG_FOR_TAB, _TAB_LABEL, _TAB_MAIN_N, _TAB_OPTIONS, _TAB_SLUG,
)
from tracker.url_state import (
    _anchor_slug, _hydrate_session_from_url, _render_anchor_links, _render_changed_badge,
    _sync_session_to_url,
)
from tracker.export_law import _EXPORT_LAW_KEY
from tracker.ship_lag import _SHIP_LAG_DEFAULTS, _US_MODEL_LAG_KEY
from tracker.models.pacing import _pc_loading_done
from tracker.tabs.eci import render_eci
from tracker.tabs.metr import render_metr
from tracker.tabs.rli import render_rli
from tracker.tabs.revenue import render_revenue
from tracker.tabs.employment import render_employment
from tracker.tabs.release_lag import render_release_lag
from tracker.tabs.lab_accel import render_lab_accel
from tracker.tabs.pacing import render_pacing
from tracker.tabs.china import render_compute_capabilities
from tracker.tabs.datacenters import render_data_centers
from tracker.tabs.takeoff import render_takeoff

_RENDER = {
    "METR Horizon": render_metr, "ECI": render_eci, "Remote Labor Index": render_rli,
    "Takeoff": render_takeoff,
    "Frontier Thresholds": lambda: thresholds.render(st), "Revenue": render_revenue,
    "Employment": render_employment, "Data Centers": render_data_centers,
    "China": render_compute_capabilities, "Pacing": render_pacing,
    "Release Lag": render_release_lag, "Lab Acceleration": render_lab_accel,
}

# Tighten default Streamlit padding, and style the inline hover footnotes
# `_fn()` emits (see "Caveats belong on the thing they qualify" in docs/conventions.md).
# The bubble is dark on purpose: it floats above the (light-only) page.
# Read at import: the package reloads when the code or a data file changes.
_VERSION = deploy_version(DATA_DIR)

_STYLE = f"<style>{version_mark(_VERSION)}\n" + """
    .block-container { padding-top: 2rem !important; }
    /* The sidebar's tab list (`_active_tab`): small chips with no radio dots,
       packed tight, so the main tabs take a few short rows. */
    .st-key-_active_tab [role="radiogroup"] { gap: 0.2rem 0.25rem !important; }
    [data-testid="stSidebarHeader"] { height: 2rem; min-height: 0; }
    [data-testid="stSidebarUserContent"] { padding-top: 0.25rem; }
    .st-key-_active_tab [data-testid="stRadioOption"] { margin: 0 !important;
        padding: 0.1rem 0.55rem; border-radius: 0.7rem;
        border: 1px solid rgba(128,128,128,0.35); }
    .st-key-_active_tab [data-testid="stRadioOption"] > div > div:first-child {
        display: none; }
    .st-key-_active_tab [data-testid="stRadioOption"] p {
        font-size: 0.86rem !important; line-height: 1.4; }
    /* The tabs under *More* (from `_TAB_MAIN_N`, 6, so n+7): their chips here are hidden,
       and the expander's buttons select them instead. */
    .st-key-_active_tab [role="radiogroup"] > :nth-child(n+7) { display: none !important; }
    .st-key-_more_tabs button { min-height: 0; padding: 0.1rem 0.55rem; }
    .st-key-_more_tabs button p { font-size: 0.86rem !important; }
    .st-key-_active_tab [data-testid="stRadioOption"][data-selected="true"] {
        background: rgba(255,75,75,0.12); border-color: rgba(255,75,75,0.7); }
    .st-key-_active_tab [data-testid="stRadioOption"][data-selected="true"] p {
        font-weight: 600; }
    /* The Takeoff tab's loading bar (`_tk_loading`, and the first-run bar when
       the app opens on Takeoff): boxed, tall and in large type so a
       multi-second wait reads as one. */
    /* Takeoff's headline cards (the `tk_headline` slot): big dates, labels and CIs. */
    .st-key-tk_headline [data-testid="stMetricValue"] { font-size: 3.4rem !important;
        line-height: 1.15; font-weight: 700; }
    .st-key-tk_headline [data-testid="stMetricLabel"] p { font-size: 1.25rem !important;
        font-weight: 600; }
    .st-key-tk_headline [data-testid="stCaptionContainer"],
    .st-key-tk_headline [data-testid="stCaptionContainer"] * { font-size: 1.15rem !important; }
    /* Takeoff's evidence sections (`_evidence_section`): smaller headings,
       each sitting tight over its one-line expander. */
    [class*="st-key-ev_head_"] h3 { font-size: 1.2rem !important;
        padding: 0.6rem 0 0 0 !important; }
    /* The 90% CI lines (`_tk_ci`) sit quieter under the 80% ones. */
    [class*="st-key-tk_ci90_"] [data-testid="stCaptionContainer"],
    [class*="st-key-tk_ci90_"] [data-testid="stCaptionContainer"] * {
        font-size: 0.9rem !important; opacity: 0.6; }
    [class*="st-key-tk_ci90_"] { margin-top: -0.6rem; }
    /* Sized to the six headline cards it stands in for, so they replace it
       without the page jumping. */
    [data-testid="stProgress"] { min-height: 25.5rem; padding: 3rem 2.5rem;
        display: flex; flex-direction: column; justify-content: center;
        border-radius: 1rem; background: rgba(41,128,185,0.10);
        border: 2px solid rgba(41,128,185,0.45); }
    [data-testid="stProgress"] p { font-size: 2.3rem !important; line-height: 1.3;
        font-weight: 500; text-align: center; margin-bottom: 1.5rem; }
    [data-testid="stProgress"] div[role="progressbar"] div {
        height: 7rem !important; border-radius: 3.5rem !important; }
    /* A first load of any other tab (`_BOOT_PILL`) and a Pacing rerun on new
       settings (`_pc_loading_start`): the same bar as a small pill pinned
       over the page, out of the flow, so the tab draws under it and nothing
       moves when it goes. */
    .st-key-_boot_pill, .st-key-pc_plan_pill { position: fixed; top: 0.6rem; left: 50%;
        transform: translateX(-50%); z-index: 1000000; width: min(24rem, 80vw);
        padding: 0.5rem 0.9rem 0.65rem; border-radius: 0.6rem; background: #fff;
        border: 1px solid rgba(41,128,185,0.45);
        box-shadow: 0 2px 10px rgba(0,0,0,0.12); }
    :is(.st-key-_boot_pill, .st-key-pc_plan_pill) [data-testid="stProgress"] {
        min-height: 0; padding: 0;
        display: block; border: 0; border-radius: 0; background: none; }
    :is(.st-key-_boot_pill, .st-key-pc_plan_pill) [data-testid="stProgress"] p {
        font-size: 0.9rem !important;
        font-weight: 400; text-align: left; margin-bottom: 0.3rem; }
    :is(.st-key-_boot_pill, .st-key-pc_plan_pill) [data-testid="stProgress"] div[role="progressbar"] div {
        height: 0.35rem !important; border-radius: 0.2rem !important; }
    [data-testid="stTable"] table { margin-top: 0 !important; margin-bottom: 0.5rem !important; }
    .vp-fn, .vp-fn-a { position: relative; cursor: help; }
    /* Anchored: the note hangs off the words it qualifies. */
    .vp-fn-a {
        display: inline;
        border-bottom: 1px dotted currentColor;
        text-decoration-skip-ink: none;
    }
    .vp-fn-a:hover { border-bottom-style: solid; }
    /* Fallback marker, for a note with no phrase to sit on. */
    .vp-fn {
        display: inline-block;
        font-size: 0.85em; font-weight: 600; line-height: 1;
        padding: 0 0.28em; margin: 0 0.1em; border-radius: 0.65em;
        border: 1px solid currentColor; opacity: 0.75; vertical-align: baseline;
    }
    .vp-fn:hover { opacity: 1; }
    .vp-fn > .vp-fn-body, .vp-fn-a > .vp-fn-body {
        visibility: hidden; opacity: 0; transition: opacity 0.12s ease;
        position: absolute; bottom: 1.6em; left: 0; z-index: 1000;
        width: max-content; max-width: min(30rem, 70vw);
        padding: 0.55rem 0.7rem; border-radius: 0.45rem;
        background: rgba(28, 29, 36, 0.97); color: #F4F4F6;
        border: 1px solid rgba(255, 255, 255, 0.14);
        box-shadow: 0 3px 14px rgba(0, 0, 0, 0.32);
        font-size: 0.82rem; font-weight: 400; line-height: 1.42;
        white-space: normal; text-align: left; opacity: 0;
    }
    .vp-fn:hover > .vp-fn-body,
    .vp-fn-a:hover > .vp-fn-body { visibility: visible; opacity: 1; }
    /* Near the right edge the bubble would overflow the column. */
    .vp-fn-r > .vp-fn-body { left: auto; right: 0; }
    /* Takeoff's loop strip: inherits the theme's text colour. */
    .vp-loop { display: flex; flex-wrap: wrap; align-items: center; gap: 0.35rem;
               margin: 0.2rem 0 0.4rem; }
    .vp-loop-box { border: 1px solid currentColor; border-radius: 0.5rem;
                   padding: 0.35rem 0.6rem; font-size: 0.9rem; line-height: 1.25; }
    .vp-loop-box small { display: block; opacity: 0.7; font-size: 0.78rem; }
    .vp-loop-arrow { opacity: 0.6; font-size: 0.82rem; }
</style>"""


def _drop_caches_if_code_changed(digest, seen, memo):
    """Clear `st.cache_data` and `memo` when `digest` differs from the one
    `seen` (a process-lifetime holder) recorded last run, then record it.

    A cache_data key covers only the cached function's own source, not what it
    calls, so every process-wide cache goes when the app's code changes
    (`TestCodeChangeClearsCaches`)."""
    if getattr(seen, "digest", digest) != digest:
        clear = getattr(st.cache_data, "clear", None)
        if clear is not None:
            clear()
        memo.clear()
    seen.digest = digest


def run(code_digest, seen):
    """One script run. `code_digest` fingerprints the app's code; `seen` is the
    process-lifetime holder the entry script keeps."""
    run_state.begin()
    _drop_caches_if_code_changed(code_digest, seen, takeoff.__dict__.setdefault("_vp_fig_memo", {}))
    st.set_page_config(page_title="AI Capability Projections", layout="wide")

    st.markdown(_STYLE, unsafe_allow_html=True)

    # Read ?tab= from URL for deep-linking; with none, the app opens on `_DEFAULT_TAB`.
    url_tab = st.query_params.get("tab", "").lower()
    default_tab_idx = _TAB_SLUG.get(url_tab, _TAB_OPTIONS.index(_DEFAULT_TAB))

    # On a session's first run only, a loading bar shows while the data loads and
    # the tab draws. Every later rerun skips it, since a bar flashing in on each
    # click would distract. Opening on Takeoff it is the tall box Takeoff's own bar
    # (`_tk_loading`) then takes over from, cleared before the tab draws; on any
    # other tab a pill pinned over the page (`.st-key-_boot_pill`), up until the
    # tab has drawn (`test_a_first_load_of_another_tab_clears_its_loading_pill`).
    boot_bar = boot_pill = None
    boot_tab = _TAB_OPTIONS[default_tab_idx]
    if "_vp_booted" not in st.session_state:
        boot_bar = st.empty()
        if boot_tab == _DEFAULT_TAB:
            boot_bar.progress(0.05, text="**Loading the dashboard:** reading the METR, "
                                         "Epoch, data-center and RSI data\u2026")
        else:
            boot_pill = boot_bar.container(key="_boot_pill").progress(
                0.2, text=f"**Loading {_TAB_LABEL.get(boot_tab, boot_tab)}:** "
                          "reading the data\u2026")
    run_state.get()["boot_pill"] = boot_pill
    datasets.load()

    with st.sidebar:
        active_tab = st.radio("Tab", _TAB_OPTIONS, index=default_tab_idx, horizontal=True,
                              key="_active_tab", label_visibility="collapsed",
                              format_func=lambda t: _TAB_LABEL.get(t, t))
        with st.expander("More", expanded=active_tab in _TAB_OPTIONS[_TAB_MAIN_N:]):
            with st.container(key="_more_tabs", horizontal=True, gap="small"):
                for t in _TAB_OPTIONS[_TAB_MAIN_N:]:
                    st.button(t, key=f"_more_tab_{_SLUG_FOR_TAB[t]}",
                              type="primary" if t == active_tab else "secondary",
                              on_click=st.session_state.__setitem__,
                              args=("_active_tab", t))
        # Share view (and the changed-settings badge) sit here, under the tab
        # picker, though drawn at the end of the run once the URL is synced.
        sidebar_tools = st.container(key="_sidebar_tools")

    # Keep URL in sync with selected tab (omit when at default)
    if active_tab == _DEFAULT_TAB:
        if "tab" in st.query_params:
            del st.query_params["tab"]
    else:
        st.query_params["tab"] = _SLUG_FOR_TAB[active_tab]

    # a/b are ECI-only params; drop them on any other tab
    if active_tab != "ECI":
        for p in ("a", "b"):
            if p in st.query_params:
                del st.query_params[p]

    # ?to= is consumed on arrival, so later reruns don't jump the page back.
    url_to = _anchor_slug(st.query_params.get("to", ""))
    if "to" in st.query_params:
        del st.query_params["to"]

    _hydrate_session_from_url()
    # The lag widgets draw on two tabs only; reassigning keeps their values
    # (and the URL's) when another tab's run would drop an undrawn widget's key.
    for k in (*_SHIP_LAG_DEFAULTS, _US_MODEL_LAG_KEY, _EXPORT_LAW_KEY):
        if k in st.session_state:
            st.session_state[k] = st.session_state[k]
    st.session_state["_vp_booted"] = True
    if boot_pill is not None:
        boot_pill.progress(0.6, text=f"**Loading {_TAB_LABEL.get(boot_tab, boot_tab)}:** "
                                     "drawing the charts\u2026")
    elif boot_bar is not None:
        boot_bar.empty()

    try:
        with _seeded_rng(_APP_SEED):
            _RENDER[active_tab]()
    finally:
        _pc_loading_done()
        if boot_bar is not None:
            boot_bar.empty()

    # Rendered after the tab's own controls, at the foot of the sidebar. The
    # charts above read the key from session state, which a click updates
    # before the rerun, so the late position costs nothing.
    if active_tab in _TODAY_FWD_TABS:
        with st.sidebar:
            st.markdown("---")
            _today_fwd_toggle()

    _sync_session_to_url()

    # Section deep links: honour ?to=, and make every heading emit one.
    _render_anchor_links(url_to, _SLUG_FOR_TAB[active_tab])
    _render_gap_hover()

    _render_changed_badge(sidebar_tools)

    # ── Share view: copy the (now state-synced) URL to the clipboard ──────
    with sidebar_tools:
        st.html(
            """
            <button id="share-view-btn" onclick="copyShareView(this)">
              🔗 Share view
            </button>
            <style>
              #share-view-btn {
                width: 100%;
                padding: 0.5rem 0.75rem;
                font-size: 0.875rem;
                font-weight: 600;
                font-family: "Source Sans Pro", sans-serif;
                color: rgb(49, 51, 63);
                background-color: #fff;
                border: 1px solid rgba(49, 51, 63, 0.2);
                border-radius: 0.5rem;
                cursor: pointer;
                transition: all 0.15s ease;
              }
              #share-view-btn:hover {
                border-color: rgb(255, 75, 75);
                color: rgb(255, 75, 75);
              }
              #share-view-btn.copied {
                border-color: rgb(33, 195, 84);
                color: rgb(33, 195, 84);
              }
            </style>
            <script>
              function _flash(btn, text) {
                const orig = btn.innerHTML;
                btn.innerHTML = text;
                btn.classList.add("copied");
                setTimeout(function () {
                  btn.innerHTML = orig;
                  btn.classList.remove("copied");
                }, 1500);
              }
              function _fallbackCopy(url, btn) {
                const ta = document.createElement("textarea");
                ta.value = url;
                ta.style.position = "fixed";
                ta.style.opacity = "0";
                document.body.appendChild(ta);
                ta.select();
                try { document.execCommand("copy"); _flash(btn, "✓ Copied!"); }
                catch (e) { _flash(btn, "⚠ Copy failed"); }
                document.body.removeChild(ta);
              }
              function copyShareView(btn) {
                let url;
                try { url = window.parent.location.href; }
                catch (e) { url = document.referrer || window.location.href; }
                if (navigator.clipboard && navigator.clipboard.writeText) {
                  navigator.clipboard.writeText(url).then(
                    function () { _flash(btn, "✓ Copied!"); },
                    function () { _fallbackCopy(url, btn); }
                  );
                } else {
                  _fallbackCopy(url, btn);
                }
              }
            </script>
            """,
            unsafe_allow_javascript=True,
        )
