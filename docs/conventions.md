# App-wide conventions

Cross-tab mechanisms: ship lags, section deep links, today-forward mode, and where caveats go.

## Trained-to-release lags

`us_ship_lag` (60 days, set by hand from two measurements since Aug 2026 of the trained US frontier's lead over the released one, both on *Release Lag*: at each new best release, `_rl_release_leads`, mean 65 on Epoch's Dec 31 scores (57 before: GPT-6.3 Astra's lead went from 42 to 84 days when Model 4's estimate passed its score; Peter kept 60, and the test allows 10 days either side), and at each ECI level, `_rl_level_leads`, mean 70; never a daily average of the lead, which counts the days since the release that the forecasts already add; a release's own training-to-release lag, median 17, is not this) and `cn_ship_lag` (21), `_SHIP_LAG_DEFAULTS`, are app-wide sidebar
settings (`_ship_lag_inputs`: US on Takeoff, both on Pacing), read by `_ship_lag` and
reassigned at dispatch so a tab switch keeps them. Takeoff and Pacing date *trained* models.
Takeoff's ECI paths start at today's trained frontier (`_tk_trained_now`: the latest
trained model, e.g. Anthropic's Model 4 projected onto Epoch's scale, carried to today at
`tk_eci_today`, never below the latest US release plus the US lag of that climb), passed
as `_tk_eci_scale(lead_years=…)`; `eci["released"]` keeps the release
(`test_today_is_the_trained_frontier_a_ship_lag_past_the_release`), and release-dated
milestone cards are pulled back over 0.7–1.3× the US lag (`_pc_report_lag_days`). On Pacing
a China release at t races the US as of t less China's lag (`_PcUsPath.path_cn`); the bar, the
milestone table and the time to surpass are trained against trained on every clock, while
on *Model release* each side's dates add its own lag (the race's too, by site country), so
China's sit 39 days nearer the US's (the lag difference) (`test_pause_dates_follow_timing_in_lockstep`,
`test_a_longer_us_release_lag_raises_the_trained_bar`). The Data Centers tab's *Model
release* and every *Model out* hover ask when one model ships, not how far the frontier leads,
so US sites use `dc_us_model_lag` (21, the median 2026 release's training-to-release days,
`test_the_data_center_lag_is_the_median_releases_own`), never `us_ship_lag`; mainland and Johor
sites and China's country lines use `cn_ship_lag` (`_dc_release_lag`). The settings show only on
that clock (`test_release_dates_follow_each_countrys_lag`). Pacing's data-center race keeps
`us_ship_lag`.

## Section deep links

`?to=<heading anchor>` scrolls to a section; a bare `#fragment` cannot. Community Cloud
serves the app in an iframe whose src copies the query string and drops the fragment, and
every `st.query_params` write rebuilds the URL from path + search alone, dropping it again.
Three things are load-bearing:

1. **The slug is whitelisted, not escaped** (`_anchor_slug()`): it is inlined into the
   injected script as a bare literal.
2. **`to` is consumed on arrival.** Left in the URL, every later rerun would jump the page
   back, and *Share view* would hand out the old section.
3. **`_render_anchor_links()` rewrites each main-column heading's link icon** to an absolute
   `?tab=…&to=…` URL of the outer page, and intercepts the click as an in-page scroll —
   Streamlit's own icon offers the `#fragment` form. Sidebar headings are left alone. The
   arrival scroll polls for the heading (the page streams in) and re-settles briefly (Plotly
   resizes after insert), stopping on the reader's first scroll. Its watcher is installed
   once per page and outlives tab switches, so it reads the tab from `window.__vpAnchorTab`,
   which each run sets (`test_links_follow_the_tab_after_a_switch`).
   Any other main-column link to `?to=` on the same tab (Takeoff's jump bar) is
   caught the same way and scrolls in place instead of reloading.

A heading carries no live number: its text is its anchor, so the link would change with the
data.

`TestAnchorSlug` and `TestSectionDeepLinks` guard it; the latter also holds every heading
inside the whitelist, since the icon hands out a link the app must then accept. The METR tab
has no main-column headings, so it has no section to link to.

## Today-forward mode

A sidebar checkbox (`today_fwd`, URL-tracked, reset by no tab) at the foot of
the sidebar on the six projection tabs (`_TODAY_FWD_TABS` — METR, ECI,
RLI, Takeoff, Revenue, Pacing), rendered by the dispatch after the tab's own
controls. On, a chart opens at today with no history and every hover date
reads relative to today (`_rel_date_label`: days to 30, then the two largest
of y/mo/d, calendar months). It is a post-process on the finished figure,
`_today_forward()`, applied by wrapping the chart in `_tf()` at
`st.plotly_chart`; nothing about the tab's hover builders changes. Four things
are load-bearing:

1. **Only the projection charts opt in** — the RSI tab's CoBench, survey, code
   and detour charts are diagnostic and keep their history; the blend's CDF is
   the one RSI chart wrapped. Tables, cards and annotations keep calendar
   dates; the toggle's help says so.
2. **A `hovertemplate`'s `%{x|…}` becomes a `customdata` column** of relative
   labels, since Plotly can only format x as a calendar date; a trace that
   already carries `customdata` is left alone. `text` is rewritten only when
   it serves as hover text and is not drawn on the chart.
3. **Unified hover falls back to per-point hover**, because the unified header
   prints the x value as a calendar date and nothing can reformat it.
4. **The y-axis refits to the forward data** (`_today_fwd_refit_y`) when that
   data covers under `_TODAY_FWD_Y_COVER` of the recorded range — an axis sized
   to its history leaves the fan in a sliver at the top — and is kept when the
   curve mostly spans it (the blend's 0–100% CDF). Two-point hover-skipped
   traces are reference levels, not data; a log axis refits in log10, a
   categorical one (the Pacing race timeline) is left alone. The legend moves
   above the plot, since the fan now starts under an inside top-left one.

Guarded by `TestTodayForward` (unit) and `TestTodayForwardMode` (integration).

## Projection charts hover per point

ECI, METR, RLI and Employment (`_fc_layout`) and Revenue's `_rev_chart` hover the one dot or line under the
pointer. A trend line carries invisible markers larger than any model's (`_fc_line_hit`):
Plotly gives overlapping hovers to the smaller marker, so with a bare line the line would
hide the dots it runs through (`test_projection_charts_hover_one_dot_or_line`).

## Gap bars on hover

`_gap_hover(fig, top, bottom, v_label, h_label=None)` puts two lines (trace names, `hv`
steps made explicit) in `layout.meta.vpGap`. `_render_gap_hover()`, a page script the
dispatch runs on every tab, draws over each tagged chart a vertical bar between the lines
at the pointer's date, with their ECI gap and, under it, the date (relative in
today-forward mode) and each line's ECI; with `h_label` a horizontal bar back to
when the top line first had the bottom line's ECI. The bars are the hover: the
projected lines they read carry no tooltip, only model points and marks do. One hover at
a time: while a point's tooltip shows, the bars stand down (drawn a frame after Plotly's
hover, so they can check), and `hoverdistance` drops to `_GAP_HOVER_DISTANCE` (6px) so
that tooltip needs the pointer on the dot. That tooltip stays small (11px, set there too): bold name and ECI, then its dates, no series box. Plotly's own hover can't draw between
two traces, so the script draws an SVG placed with the chart's own axes. Tagged: Release
Lag's trained vs released, Pacing's US and China frontier ECI, and China's takeoff
chart (`_cn_tk_fig`, both bars). Each pair is trained against trained: that chart
draws China's releases at their estimated training finish (`_ship_lag('cn')` earlier),
as Pacing does, since China has no published training dates. Guarded by `TestGapHover`,
`test_frontiers_chart_carries_its_gap_hover` and
`test_china_takeoff_chart_dates_china_at_training`.

## Caveats belong on the thing they qualify

Prefer a hover to a paragraph — applied across every tab. Keep in the visible
line only what a reader needs *before* deciding to look closer: the claim the
section makes, and anything the page would be misleading without. The method, the
provenance and the caveats go in hovers. Chart **legends stay visible** — they are
keys, not caveats.

Three mechanisms, in order of preference:

1. **`st.metric(..., help=…)`** where a metric exists. Native tooltip, no raw
   HTML. The *Capabilities Milestones* row is the worked example: a card per milestone,
   each with its own note (`_notes` by slug, plus `_pc_clock_note()` for the
   release-vs-internal split), and a two-line caption under them. Widget `help=` does the same
   for controls, which is why every sidebar control has one.
2. **`_fn_caption(text, *notes)`** for prose qualifying a chart, where there is no
   widget to hang `help=` on. Each note is a `(phrase, note)` pair, and **the
   phrase is looked up in the visible line and made hoverable in place** — a
   footnote hangs off the words it qualifies, not off a marker parked at the end
   of the sentence. So write the line to contain the phrase; a phrase that isn't
   there falls back to a trailing `?`, which is the exception, not the design
   (`test_footnotes_anchor_to_their_phrase` holds the live app at zero
   fallbacks). Matching is whole-word, since a substring match would wrap "check" inside
   "Cross-checked" and split the word across a tag. It stays an `st.caption`, not
   an `st.markdown` — the element type is what tells fine print from body text, to
   the reader and to the tests that address one and not the other.
3. **`_fn_line(...)`** for a body-prominent line that must not read as fine print
   (the buildout headline). `st.warning` takes no
   HTML, so the efficiency caveats use `_fn_line` with a warning glyph instead of
   a yellow box.

`_fn_span()` wraps the anchored phrase (dotted underline, `.vp-fn-a`); `_fn()` is
the standalone fallback marker (`.vp-fn`). Their CSS lives in the global `<style>`
block at the top of the file. The bubble is dark on purpose — it floats above the
page.

## Tab leads and top-of-page order

Each tab opens with `_tab_intro(title, lead)`: the title equal to its `_TAB_LABEL`
and a one- or two-sentence bolded question plus answer. Then come the headline
cards, the main chart, and a collapsed *How to read this* expander holding the
method notes only: a warning, a scope line or a legend qualifies what is drawn
and stays visible under the chart
(`test_warnings_and_legends_stay_out_of_the_expander`). Cards computed from the chart's trajectories go in an
`st.container()` placed before the chart and filled after it. Frontier Thresholds
(`frontier_thresholds.py`) follows the same order with `st.header` + `st.markdown`.
Takeoff and Pacing keep their own deliberate orders (`docs/takeoff.md`,
`docs/china-pacing.md`). `TestTabTopOrder` holds the order on every other tab.

Under every title, `_data_through` (via `_tab_intro(..., through=)`) prints *Data
through* the oldest of each source's newest entry on or before today (`_newest`;
hand-entered tables count by their newest dated row, Data Centers by its newest
timeline point), footnoting each source's own date when there are several. A tab
with no dated source prints no line. Frontier Thresholds computes its own from its
events (`test_data_through_sits_under_the_title`).

## Number formats

Durations in cards, tables and captions go through `_pc_span`: months below 24, then
years with one decimal ("15.5 mo", "2.5 yr"); `_tk_span` adds days and weeks below a
month, and `_tk_span_bound` prints an interval bound under half a day as "<1 d", not
"0 d". Visible multipliers use "×" ("Odds 2×", "10×"); keys and code keep `x`. Hovers
and prose durations are not routed through it. `TestConsistentFormats` holds all three
on every tab.

A Takeoff help text or caption types no model number: a default, fit or model output is
computed (`num(name)` from `tracker/models/takeoff_numbers.py`, the constant, or the run's
result); an outside source's figure or a setting's meaning stays typed and joins
`_TYPED_OK` (`test_help_texts_type_no_model_number`; `docs/takeoff.md`, *Quoted numbers*).

## Light theme only

`.streamlit/config.toml` sets `[theme] base = "light"` and no `[theme.dark]`, which
removes Streamlit's appearance toggle. Every chart hardcodes white paper and dark ink,
so don't add a dark section without making them theme-aware first
(`test_the_app_is_locked_to_the_light_theme`).

`test_every_milestone_card_carries_its_caveats_on_hover` pins the split for the
milestone row: every card has a hover naming its fit and its clock, and the
caption stays short.

**Editing these blocks by script:** a naive paren-counter will not do — an
f-string like `.split(' (')` puts an unbalanced paren inside a literal, and a
scan that counts it runs on through thousands of lines. Tokenize, or edit by hand.

## Sidebar tools

*Share view* is drawn at the end of the run, once the URL is synced, into
`_sidebar_tools`, a slot reserved right under the tab picker, so it sits above every
tab's controls. Every tab's main reset reads *Reset to defaults*
(`test_share_view_sits_under_the_tab_picker_on_every_tab`), except Takeoff's two, which
name what they reset: *Reset takeoff assumptions* and *Reset evidence settings*
(`test_resets_name_what_they_reset`).

Above it, `_render_changed_badge` shows *N settings changed* when any tracked setting is
off its default, counted as the URL's tracked keys (`_changed_settings`), so it counts
exactly what *Share view* hands out. *Reset all* pops those keys, and each widget
re-initialises to its default (`test_changed_badge_counts_and_resets`).

## No backward compatibility for old links

Tab slugs are `_SLUG_FOR_TAB` only, with no aliases for renamed or merged tabs.
`_sync_session_to_url` deletes any query param that is neither a tracked setting nor in
`_URL_DIRECT_PARAMS` (`tab`, `to`, `a`, `b`), so a retired setting in an old link is
dropped on the first run and Share view never passes it on. When renaming a setting or
slug, don't add a migration (`test_retired_links_get_no_special_handling`). The
per-widget "not in options → pop" guards stay: they stop any malformed value from
crashing a selectbox, not just old ones.
