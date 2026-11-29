"""Today-forward mode: projection charts relabelled as time from today, and the gap hover."""

from datetime import datetime
import calendar
import re

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from tracker.dates import _as_datetime, _MONTHS, _pc_add_months, _today


# One sidebar toggle (`today_fwd`, URL-tracked, no tab's reset touches it) that
# turns a projection chart into "from here on": the x-axis opens at today and
# every date in a hover reads relative to it ("1mo 3d from today"). It is
# applied as a post-process on the finished figure (`_today_forward`) rather
# than threaded through each tab's hover builder, so a chart is opted in by one
# call before `st.plotly_chart` and nothing else about it changes. Only the
# projection charts carry it (METR, ECI, RLI, the RSI blend's CDF, revenue and
# both Pacing charts) — a diagnostic chart of past data has no "forward".
_TODAY_FWD_KEY = "today_fwd"
_TODAY_FWD_DEFAULTS = {_TODAY_FWD_KEY: False}
_TODAY_FWD_TABS = ("METR Horizon", "ECI", "Remote Labor Index", "Takeoff",
                   "Revenue", "Pacing")

# The visible data must cover at least this share of the recorded y-range,
# else the axis is refit to it: a chart whose y-range was sized to its
# history leaves the forward part in a sliver at the top, while a bounded
# 0–100% axis that the curve mostly spans stays as it is.
_TODAY_FWD_Y_COVER = 0.7


def _today_fwd_on():
    return bool(st.session_state.get(_TODAY_FWD_KEY, False))


def _today_fwd_toggle():
    """The sidebar checkbox; one per run, so render it once per tab."""
    st.checkbox("Today forward mode", key=_TODAY_FWD_KEY,
                help="Start the projection charts at today, with no history, "
                     "and show hover dates as time from today rather than "
                     "calendar dates. Tables and cards keep calendar dates.")


def _rel_date_label(d, today=None):
    """`d` as time from today: 'today', '12 days from today', '1mo 3d from
    today', '2y 1mo ago'. Whole calendar months, then days; past 30 days the
    two largest non-zero units are kept."""
    today = today or _today()
    d = datetime(d.year, d.month, d.day)
    days = (d - today).days
    if days == 0:
        return "today"
    ahead = days > 0
    a, b = (today, d) if ahead else (d, today)
    n = abs(days)
    if n <= 30:
        span = f"{n} day{'s' if n != 1 else ''}"
    else:
        months = (b.year - a.year) * 12 + (b.month - a.month)
        if _pc_add_months(a, months) > b:
            months -= 1
        rem = (b - _pc_add_months(a, months)).days
        parts = [(months // 12, 'y'), (months % 12, 'mo'), (rem, 'd')]
        parts = [f"{v}{u}" for v, u in parts if v]
        span = " ".join(parts[:2])
    return f"{span} {'from today' if ahead else 'ago'}"


_DATE_RES = (
    (re.compile(rf"\b({_MONTHS}) (\d{{1,2}}), (\d{{4}})\b"), '%b %d, %Y'),
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), '%Y-%m-%d'),
    (re.compile(rf"\b({_MONTHS}) (\d{{4}})\b"), '%b %Y'),
)


def _relativize_dates(text, today):
    """Every calendar date in a hover string → its `_rel_date_label`. A
    month-only date is read at mid-month and marked '~'."""
    for rx, fmt in _DATE_RES:
        def _sub(m, fmt=fmt):
            try:
                d = datetime.strptime(m.group(0), fmt)
            except ValueError:
                return m.group(0)
            if fmt == '%b %Y':
                return "~" + _rel_date_label(d.replace(day=15), today)
            return _rel_date_label(d, today)
        text = rx.sub(_sub, text)
    return text


_HT_X_RE = re.compile(r"%\{x(\|[^}]*)?\}")


def _today_forward(fig, today=None):
    """Rewrite `fig` in place for today-forward mode; returns it.

    The x-range opens at today (the recorded end is kept; without a recorded
    range the latest x in the data ends it). Every hover string —
    `hovertext`, a `text` used only for hover, and any `hovertemplate` — has
    its dates made relative; a template's `%{x|…}` is replaced by a
    `customdata` column of relative labels, since Plotly can only format x as
    a calendar date. A unified hover would still print the calendar date as
    its header, so those charts fall back to per-point hovers.
    """
    today = today or _today()
    rng = fig.layout.xaxis.range
    end = None
    if rng and rng[1] is not None:
        end = _as_datetime(rng[1]) or rng[1]
    else:
        xs = [_as_datetime(x) for tr in fig.data
              for x in (tr.x if tr.x is not None else ())]
        xs = [x for x in xs if x is not None]
        end = max(xs) if xs else None
    if end is not None and (not isinstance(end, datetime) or end > today):
        fig.update_xaxes(range=[today, end])
    if fig.layout.hovermode and 'unified' in str(fig.layout.hovermode):
        fig.update_layout(hovermode='closest')
    _today_fwd_refit_y(fig, today, end)
    meta = fig.layout.meta
    if isinstance(meta, dict) and "vpGap" in meta:
        fig.update_layout(meta=dict(meta, vpGap=dict(
            meta["vpGap"], today=calendar.timegm(today.timetuple()) * 1000)))
    # With the history gone the fan starts at the left edge, under an inside
    # top-left legend; put the legend above the plot instead.
    fig.update_layout(legend=dict(orientation='h', x=0, xanchor='left',
                                  y=1.02, yanchor='bottom'))

    def _rel(v):
        if isinstance(v, str):
            return _relativize_dates(v, today)
        if v is None:
            return v
        return [_relativize_dates(t, today) if isinstance(t, str) else t
                for t in v]

    for tr in fig.data:
        hi = str(tr.hoverinfo or '')
        if tr.hovertext is not None:
            tr.hovertext = _rel(tr.hovertext)
        if (tr.text is not None and 'text' in hi
                and 'text' not in str(getattr(tr, 'mode', '') or '')):
            tr.text = _rel(tr.text)
        tmpl = tr.hovertemplate
        if tmpl:
            if isinstance(tmpl, str) and _HT_X_RE.search(tmpl) and tr.x is not None:
                if tr.customdata is None:
                    tr.customdata = [
                        (_rel_date_label(dx, today) if (dx := _as_datetime(x))
                         else str(x)) for x in tr.x]
                    tmpl = _HT_X_RE.sub('%{customdata}', tmpl)
            tr.hovertemplate = _rel(tmpl)
    return fig


def _today_fwd_refit_y(fig, today, end):
    """Refit the y-range to the data from today on, when that data covers
    under `_TODAY_FWD_Y_COVER` of the recorded range. Two-point traces with
    hover skipped are reference levels, not data, and are left out. A log
    axis is refit in log10, as Plotly stores its range."""
    is_log = str(fig.layout.yaxis.type or '') == 'log'
    ys = []
    for tr in fig.data:
        if tr.x is None or tr.y is None:
            continue
        if str(tr.hoverinfo or '') == 'skip' and len(tr.x) <= 2:
            continue
        for x, y in zip(tr.x, tr.y):
            dx = _as_datetime(x)
            if dx is None or dx < today or (isinstance(end, datetime) and dx > end):
                continue
            try:
                y = float(y)
            except (TypeError, ValueError):
                return   # categorical y — nothing to refit
            if not np.isfinite(y) or (is_log and y <= 0):
                continue
            ys.append(np.log10(y) if is_log else y)
    if not ys:
        return
    lo, hi = min(ys), max(ys)
    rng = fig.layout.yaxis.range
    if rng and None not in rng:
        cur_lo, cur_hi = float(rng[0]), float(rng[1])
        span = cur_hi - cur_lo
        if span > 0 and (hi - lo) / span >= _TODAY_FWD_Y_COVER:
            return
        lo, hi = max(lo, cur_lo), min(hi, cur_hi)
    pad = 0.05 * (hi - lo) if hi > lo else (0.5 if not is_log else 0.1)
    fig.update_yaxes(range=[lo - pad, hi + pad])


def _tf(fig):
    """`_today_forward` when the toggle is on; the chart's own figure otherwise."""
    return _today_forward(fig, _today()) if _today_fwd_on() else fig


def _gap_series(fig, names):
    """The traces named `names` joined into one line [(ms, y), …] as drawn:
    an `hv` trace gets its steps as explicit corners, so straight
    interpolation between points reads the line off the chart."""
    segs = []
    for tr in fig.data:
        if tr.name not in names or tr.x is None or tr.y is None:
            continue
        pts = []
        for x, y in zip(tr.x, tr.y):
            d = _as_datetime(x)
            if d is None or y is None or not np.isfinite(float(y)):
                continue
            ms = calendar.timegm(d.timetuple()) * 1000 + d.microsecond // 1000
            if pts and tr.line.shape == 'hv':
                pts.append((ms, pts[-1][1]))
            pts.append((ms, round(float(y), 3)))
        if pts:
            segs.append(pts)
    return [p for s in sorted(segs, key=lambda s: s[0][0]) for p in s]


_GAP_HOVER_DISTANCE = 6  # px; Plotly's default 20 snaps to a dot almost anywhere


def _gap_hover(fig, top, bottom, v_label, h_label=None, names=None):
    """Tag `fig` for the page's gap hover (`_render_gap_hover`): over the
    plot, a vertical bar joins the `top` and `bottom` lines (trace names) at
    the pointer's date, labelled `v_label` (ahead, behind) with `{gap}` the
    ECI between them, and under it the date and each line's ECI by `names`;
    with `h_label`, a horizontal bar also runs from the bottom line back to
    where the top line first had its ECI, `{gap}` the time between. The
    bars are the hover: the lines they read carry none (`TestGapHover`)."""
    fig.update_layout(meta=dict(vpGap=dict(
        top=_gap_series(fig, top), bottom=_gap_series(fig, bottom),
        v=list(v_label), h=list(h_label) if h_label else None,
        names=list(names) if names else None)),
        # A point's tooltip hides the bars, so it takes a pointer on the dot,
        # and stays small: name and ECI, then its dates.
        hoverdistance=_GAP_HOVER_DISTANCE, hoverlabel_font_size=11)
    return fig


def _add_today_vline(fig):
    """The dashed 'Today' divider every projection chart carries."""
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    fig.add_vline(x=today, line=dict(color='gray', width=1, dash='dash'),
                  opacity=0.5)
    fig.add_annotation(
        x=today, y=1.0, yref='paper', text='Today', showarrow=False,
        font=dict(size=10, color='gray'), yanchor='top')
    return today


def _add_today_diamond(fig, trace_name, fmt, label="", log=False, color='#7f8c8d',
                       position='bottom right'):
    """Mark where the line named `trace_name` (a projection's median) stands
    today: a labelled diamond. Returns the value, or None when no such line
    spans today. `log` interpolates in log space, as a log axis draws it."""
    tr = next((t for t in fig.data if t.name == trace_name
               and t.x is not None and len(t.x) > 1), None)
    if tr is None:
        return None
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)

    def secs(d):
        # Plain conversions: pandas.to_datetime segfaults under numpy 2.5.
        if isinstance(d, str):
            d = datetime.fromisoformat(d)
        elif isinstance(d, np.datetime64):
            return float(d.astype('datetime64[s]').astype(np.int64))
        return d.timestamp()
    xs = np.array([secs(d) for d in tr.x])
    ys = np.asarray(tr.y, dtype=float)
    t = today.timestamp()
    if not xs[0] <= t <= xs[-1]:
        return None
    v = (float(np.exp(np.interp(t, xs, np.log(ys)))) if log
         else float(np.interp(t, xs, ys)))
    note = f": {label}" if label else ""
    fig.add_trace(go.Scatter(
        x=[today], y=[v], mode='markers+text', text=[f"today (est.) {fmt(v)}{note}"],
        textposition=position, textfont=dict(size=12), showlegend=False,
        marker=dict(symbol='diamond', size=13, color=color,
                    line=dict(color='white', width=1)),
        name='Today', hovertemplate=f"Today (est.): {fmt(v)}{note}<extra></extra>"))
    return v


def _render_gap_hover():
    """Draw the gap bars `_gap_hover` tags a chart for. Plotly's own hover
    cannot draw between two traces, so this page script reads the tag off
    each chart's `layout.meta` and draws on an SVG over the plot, placed with
    the chart's own axes (`xaxis.p2l` / `l2p`), on every pointer move. While
    Plotly shows a point's own tooltip the bars stand down, so the two never
    overlap."""
    st.html(
        """
        <script>
        (function () {
          var NS = "http://www.w3.org/2000/svg", FONT = "sans-serif";
          function at(pts, x) {
            // The line's y at x, straight between points; null off its ends.
            if (!pts.length || x < pts[0][0] || x > pts[pts.length - 1][0]) { return null; }
            var lo = 0, hi = pts.length - 1;
            while (lo < hi) {
              var mid = (lo + hi + 1) >> 1;
              if (pts[mid][0] <= x) { lo = mid; } else { hi = mid - 1; }
            }
            var a = pts[lo], b = pts[lo + 1];
            if (!b || b[0] === a[0]) { return a[1]; }
            return a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]);
          }
          function reach(pts, y) {
            // When the line first reaches y; null if it never does.
            for (var i = 0; i < pts.length; i++) {
              if (pts[i][1] >= y) {
                if (i === 0) { return pts[0][1] === y ? pts[0][0] : null; }
                var a = pts[i - 1], b = pts[i];
                return a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]);
              }
            }
            return null;
          }
          function span(ms) {
            var mo = Math.abs(ms) / (30.44 * 864e5);
            if (mo < 1) { return Math.round(mo * 30.44) + "d"; }
            var y = Math.floor(Math.round(mo) / 12), m = Math.round(mo) % 12;
            return (y ? y + "y" : "") + (y && m ? " " : "") + (m ? m + "mo" : "");
          }
          function el(tag, attrs) {
            var e = document.createElementNS(NS, tag);
            for (var k in attrs) { e.setAttribute(k, attrs[k]); }
            return e;
          }
          var MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep",
                     "Oct", "Nov", "Dec"];
          function when(x, today) {
            // The date as the chart's hovers give it: relative in today-forward mode.
            if (today == null) {
              var d = new Date(x);
              return MON[d.getUTCMonth()] + " " + d.getUTCFullYear();
            }
            var dd = Math.round((x - today) / 864e5);
            if (dd === 0) { return "today"; }
            var n = Math.abs(dd) <= 30 ? Math.abs(dd) + (Math.abs(dd) === 1 ? " day" : " days")
                                       : span(x - today);
            return n + (dd > 0 ? " from today" : " ago");
          }
          function bar(svg, x1, y1, x2, y2, text, side, sub) {
            var vert = x1 === x2;
            svg.appendChild(el("line", {x1: x1, y1: y1, x2: x2, y2: y2,
              stroke: "#333", "stroke-width": 1.5}));
            [[x1, y1], [x2, y2]].forEach(function (p) {
              svg.appendChild(el("line", vert
                ? {x1: p[0] - 4, x2: p[0] + 4, y1: p[1], y2: p[1], stroke: "#333", "stroke-width": 1.5}
                : {x1: p[0], x2: p[0], y1: p[1] - 4, y2: p[1] + 4, stroke: "#333", "stroke-width": 1.5}));
            });
            var t = el("text", vert
              ? {x: x1 + (side < 0 ? -7 : 7), y: (y1 + y2) / 2, "dominant-baseline": "middle",
                 "text-anchor": side < 0 ? "end" : "start"}
              : {x: Math.min(x1, x2), y: y1 + 15, "text-anchor": "start"});
            t.setAttribute("style", "font-weight: 600; font-size: 12px; fill: #222;"
              + " font-family: " + FONT + "; paint-order: stroke; stroke: rgba(255,255,255,0.9); stroke-width: 4px;");
            t.textContent = text;
            svg.appendChild(t);
            if (sub) {
              t.setAttribute("y", Number(t.getAttribute("y")) - 8);
              var u = t.cloneNode(false);
              u.setAttribute("y", Number(t.getAttribute("y")) + 16);
              u.setAttribute("style", t.getAttribute("style").replace("font-weight: 600", "font-weight: 400"));
              u.textContent = sub;
              svg.appendChild(u);
            }
          }
          function draw(gd, ev) {
            var svg = gd.__vpGapSvg;
            while (svg.firstChild) { svg.removeChild(svg.firstChild); }
            var g = gd.layout && gd.layout.meta && gd.layout.meta.vpGap;
            var fl = gd._fullLayout;
            if (!g || !ev || !fl || !fl.xaxis || !fl.yaxis) { return; }
            // One hover at a time: a point's own tooltip wins over the bars.
            if (gd.querySelector(".hoverlayer .hovertext")) { return; }
            var xa = fl.xaxis, ya = fl.yaxis, r = gd.getBoundingClientRect();
            FONT = (fl.font && fl.font.family) || "sans-serif";
            var px = ev.clientX - r.left, py = ev.clientY - r.top;
            if (px < xa._offset || px > xa._offset + xa._length
                || py < ya._offset || py > ya._offset + ya._length) { return; }
            svg.setAttribute("width", r.width);
            svg.setAttribute("height", r.height);
            var x = xa.p2l(px - xa._offset);
            var X = function (v) { return xa._offset + xa.l2p(v); };
            var Y = function (v) { return ya._offset + ya.l2p(v); };
            var top = at(g.top, x), bot = at(g.bottom, x);
            if (top === null || bot === null) { return; }
            var side = px > xa._offset + xa._length * 0.8 ? -1 : 1;
            var gap = top - bot;
            if (Math.abs(gap) >= 0.05) {
              bar(svg, px, Y(top), px, Y(bot),
                  g.v[gap >= 0 ? 0 : 1].replace("{gap}", Math.abs(gap).toFixed(1)), side,
                  g.names ? when(x, g.today) + ": " + g.names[0] + " " + top.toFixed(1)
                            + ", " + g.names[1] + " " + bot.toFixed(1) : null);
            }
            if (g.h) {
              var x0 = reach(g.top, bot);
              if (x0 !== null && Math.abs(x - x0) > 864e5) {
                bar(svg, X(x0), Y(bot), px, Y(bot),
                    g.h[x >= x0 ? 0 : 1].replace("{gap}", span(x - x0)), 1);
              }
            }
          }
          function bind(gd) {
            if (gd.__vpGapSvg && gd.contains(gd.__vpGapSvg)) { return; }
            var svg = document.createElementNS(NS, "svg");
            svg.setAttribute("style", "position:absolute;left:0;top:0;pointer-events:none;"
                                      + "overflow:visible;z-index:1001");
            if (getComputedStyle(gd).position === "static") { gd.style.position = "relative"; }
            gd.appendChild(svg);
            gd.__vpGapSvg = svg;
            if (gd.__vpGapBound) { return; }
            gd.__vpGapBound = true;
            // Drawn a frame late, so Plotly has placed or cleared its own tooltip.
            var last = null, queued = false;
            gd.addEventListener("mousemove", function (ev) {
              last = ev;
              if (queued) { return; }
              queued = true;
              requestAnimationFrame(function () { queued = false; draw(gd, last); });
            });
            gd.addEventListener("mouseleave", function () { last = null; draw(gd, null); });
            if (gd.on) { gd.on("plotly_hover", function () { draw(gd, null); }); }
          }
          function scan() {
            document.querySelectorAll(".js-plotly-plot").forEach(function (gd) {
              if (gd.layout && gd.layout.meta && gd.layout.meta.vpGap) { bind(gd); }
            });
          }
          if (!window.__vpGapWatch) {
            window.__vpGapWatch = true;
            var queued = false;
            new MutationObserver(function () {
              if (queued) { return; }
              queued = true;
              requestAnimationFrame(function () { queued = false; scan(); });
            }).observe(document.body, {childList: true, subtree: true});
          }
          scan();
        })();
        </script>
        """,
        unsafe_allow_javascript=True,
    )
