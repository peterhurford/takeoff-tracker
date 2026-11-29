"""URL persistence: hydrate settings from the query string, write changed ones back, and the
changed-settings badge.

The settings list imports every tab, and tabs import this module for its callbacks, so
`_all_tracked` loads `tracker.tracked_settings` on first use."""

import re

import streamlit as st


# Section deep links (`?to=<anchor slug>`).
#
# Streamlit gives every heading an `id`, but a `#heading` link cannot reach it
# on a fresh load: Community Cloud serves the app in an iframe whose src copies
# the query string and drops the fragment, and every `st.query_params` write
# rebuilds the URL from path + search alone, dropping it again. `?to=` rides
# the query string instead. It is consumed on arrival so later reruns don't
# jump the page back, and `_render_anchor_links()` rewrites each heading's own
# link icon to emit this form.
_ANCHOR_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,120}$")


def _anchor_slug(raw):
    """`raw` if it looks like a Streamlit heading anchor, else ''.

    Whitelisting the shape is what lets the slug be inlined into the injected
    script as a bare literal.
    """
    s = str(raw).strip().lstrip("#").lower()
    return s if _ANCHOR_SLUG_RE.match(s) else ""


# Internal cache keys: never round-trip through URL
_URL_EXCLUDED_SUFFIXES = ("_seg_config",)


def _all_tracked():
    """(ordered keys, combined defaults) across every tab (`tracked_settings.every_tab`)."""
    from tracker.tracked_settings import every_tab
    return every_tab()


def _coerce_url_value(raw, default):
    if isinstance(default, bool):
        return raw in ("1", "true", "True")
    if isinstance(default, int):
        try:
            return int(raw)
        except (TypeError, ValueError):
            return default
    if isinstance(default, float):
        try:
            return float(raw)
        except (TypeError, ValueError):
            return default
    return str(raw)


def _coerce_unknown_url_value(raw):
    s = str(raw)
    if s.lstrip("-").isdigit():
        try:
            return int(s)
        except ValueError:
            pass
    try:
        return float(s)
    except ValueError:
        return s


def _hydrate_session_from_url():
    keys, defaults = _all_tracked()
    qp = st.query_params
    # Remember which keys came from URL so we don't poison the baseline snapshot with them
    if "_url_keys_at_load" not in st.session_state:
        st.session_state["_url_keys_at_load"] = set(qp.keys())
    for k in keys:
        if k in st.session_state:
            continue
        if k not in qp:
            continue
        raw = qp[k]
        if k in defaults:
            st.session_state[k] = _coerce_url_value(raw, defaults[k])
        else:
            st.session_state[k] = _coerce_unknown_url_value(raw)


_BASELINE_SENTINEL = object()


def _changed_settings():
    """Tracked settings off their defaults: exactly what the URL carries, so
    the badge counts what *Share view* would hand out."""
    return [k for k in _all_tracked()[0] if k in st.query_params]


def _reset_changed(keys):
    """Write each changed setting's default back. Popping alone resets the
    server's value but not the browser's widget, which keeps showing (and later
    resends) the old one (`test_changed_badge_counts_and_resets`)."""
    defaults = {**_all_tracked()[1], **st.session_state.get("_url_auto_defaults", {})}
    for k in keys:
        if k in defaults:
            st.session_state[k] = defaults[k]
        else:
            st.session_state.pop(k, None)
        if k in st.query_params:
            del st.query_params[k]
    st.session_state.pop("_tk_fit_message", None)


def _render_changed_badge(slot):
    """"N settings changed" over Share view, with one button restoring them
    (`test_changed_badge_counts_and_resets`). Nothing shows at the defaults."""
    changed = _changed_settings()
    if not changed:
        return
    n = len(changed)
    with slot, st.container(horizontal=True, vertical_alignment="center",
                            key="_changed_badge"):
        st.badge(f"{n} setting{'s' * (n != 1)} changed", icon=":material/tune:",
                 color="orange")
        st.button("Reset all", key="_reset_changed", on_click=_reset_changed,
                  args=(changed,), type="tertiary",
                  help="Restore every setting off its default: " + ", ".join(changed))


# Query params read directly rather than tracked as settings.
_URL_DIRECT_PARAMS = ("tab", "to", "a", "b")


def _sync_session_to_url():
    keys, defaults = _all_tracked()
    qp = st.query_params
    # Anything else in the URL (a retired setting, a typo) is dropped, so it is
    # never shared on (`test_retired_links_get_no_special_handling`).
    for k in [k for k in qp.keys() if k not in _URL_DIRECT_PARAMS and k not in set(keys)]:
        del qp[k]
    if "_url_baseline" not in st.session_state:
        st.session_state["_url_baseline"] = {}
    baseline = st.session_state["_url_baseline"]
    url_keys_at_load = st.session_state.get("_url_keys_at_load", set())
    # Defaults a tab computes at run time (`tk_mult_at`) override the static ones.
    auto = st.session_state.get("_url_auto_defaults", {})
    for k in keys:
        if k not in st.session_state:
            if k in qp:
                del qp[k]
            continue
        val = st.session_state[k]
        # Capture baseline for keys whose initial value wasn't supplied via URL
        if k not in baseline and k not in url_keys_at_load and k not in defaults:
            baseline[k] = val
        if k in auto:
            eff_default = auto[k]
        elif k in defaults:
            eff_default = defaults[k]
        elif k in baseline:
            eff_default = baseline[k]
        else:
            eff_default = _BASELINE_SENTINEL
        if val == eff_default:
            if k in qp:
                del qp[k]
            continue
        if isinstance(val, bool):
            qp[k] = "1" if val else "0"
        else:
            qp[k] = str(val)


def _render_anchor_links(scroll_to, tab_slug):
    """Make heading anchors shareable, and honour `?to=` on arrival.

    Streamlit's own link icon offers a bare `#fragment`, which is dropped
    before the heading exists (see the `?to=` note above), so each main-column
    heading link is rewritten to an absolute `?tab=…&to=…` URL of the *outer*
    page — the one a reader would share — while the click itself stays an
    in-page scroll. Arriving with `?to=` polls for the heading, since Streamlit
    streams the page in and Plotly resizes after insert; the re-settle stops on
    the first sign of the reader scrolling for themselves.
    """
    st.html(
        """
        <script>
        (function () {
          var TAB = "%s";
          var TO = "%s";
          // The watcher below outlives this run, so it reads the tab from here.
          window.__vpAnchorTab = TAB;

          function root() {
            return document.querySelector('[data-testid="stMain"]') || document.body;
          }
          function find(id) {
            return root().querySelector('[id="' + CSS.escape(id) + '"]')
                   || document.getElementById(id);
          }
          function shareUrl(id) {
            var loc;
            try { loc = window.parent.location; } catch (e) { loc = window.location; }
            var u;
            try { u = new URL(loc.href); } catch (e) { u = new URL(window.location.href); }
            u.hash = "";
            var tab = window.__vpAnchorTab;
            if (tab) { u.searchParams.set("tab", tab); }
            u.searchParams.set("to", id);
            return u.toString();
          }
          function relabel() {
            // Links already rewritten are rewritten again: a tab switch keeps
            // the page, and React may hand an old link a new heading's `#id`.
            var sel = ["h1", "h2", "h3", "h4", "h5", "h6"].map(function (h) {
              return h + " a[href^='#'], " + h + " a[data-vp-anchor]";
            }).join(", ");
            root().querySelectorAll(sel).forEach(function (a) {
              var href = a.getAttribute("href") || "";
              var id = href.charAt(0) === "#"
                       ? decodeURIComponent(href.slice(1)) : a.dataset.vpAnchor;
              if (!id) { return; }
              var url = shareUrl(id);
              if (a.href !== url) { a.href = url; }
              var bound = a.dataset.vpAnchor !== undefined;
              a.dataset.vpAnchor = id;
              if (bound) { return; }
              a.addEventListener("click", function (ev) {
                ev.preventDefault();
                var el = find(a.dataset.vpAnchor);
                if (el) { el.scrollIntoView({block: "start"}); }
              });
            });
          }
          function jumpLink(ev) {
            // A main-column link to `?to=` on this tab (the Takeoff jump
            // bar) scrolls in place instead of reloading the app.
            var a = ev.target.closest && ev.target.closest("a[href]");
            if (!a || a.closest("h1, h2, h3, h4, h5, h6")) { return; }
            var u;
            try { u = new URL(a.getAttribute("href"), window.location.href); }
            catch (e) { return; }
            var id = u.searchParams.get("to");
            var tab = u.searchParams.get("tab");
            if (!id || (tab && tab !== window.__vpAnchorTab)) { return; }
            var el = find(id);
            if (!el) { return; }
            ev.preventDefault();
            ev.stopPropagation();
            el.scrollIntoView({block: "start"});
          }
          function watch() {
            root().addEventListener("click", jumpLink, true);
            relabel();
            new MutationObserver(relabel).observe(root(), {childList: true, subtree: true});
          }
          function jump(tries) {
            var el = find(TO);
            if (!el) {
              if (tries < 150) { setTimeout(function () { jump(tries + 1); }, 100); }
              return;
            }
            el.scrollIntoView({block: "start"});
            var n = 0;
            var timer = setInterval(function () {
              var e = find(TO);
              if (e) { e.scrollIntoView({block: "start"}); }
              if (++n >= 12) { stop(); }
            }, 250);
            function stop() {
              clearInterval(timer);
              ["wheel", "touchstart", "keydown"].forEach(function (ev) {
                window.removeEventListener(ev, stop, true);
              });
            }
            ["wheel", "touchstart", "keydown"].forEach(function (ev) {
              window.addEventListener(ev, stop, true);
            });
          }

          if (!window.__vpAnchorWatch) { window.__vpAnchorWatch = true; watch(); }
          else { relabel(); }
          if (TO && !window.__vpAnchorJumped) { window.__vpAnchorJumped = true; jump(0); }
        })();
        </script>
        """ % (tab_slug, scroll_to),
        unsafe_allow_javascript=True,
    )
