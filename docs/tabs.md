# Tabs, and the smaller tabs' design records

The full tab table, plus the UK Cyber, ECI organization-matching and Frontier Thresholds records.

## Tabs and Render Functions

| Tab | Function | Data Source | Metric |
|---|---|---|---|
| METR Horizon | `render_metr()` | `benchmark_results_1_1.yaml` + `metr_q4_2026_horizons.csv` → `load_metr_all()` / `load_frontier()` | log₂(minutes). Two suites on one frontier: the 15 models METR reran on TH1.1 pooled with TH2 take the CSV's figure 10 values (`suite` 'combined'), older models keep the yaml's TH1.1 values, and a 2026 model on TH1.1 alone is 'th11_only': always drawn hollow grey, never frontier, since TH1.1 tops out at 30 h (`TestLoadFrontier`). Pooled rows have no published 80% series, so p80 is p50 × exp(ln 4 / that model's figure 15 logistic slope). Their `p50_lo`/`p50_hi` are 95% bounds, as the yaml's are; the chart's bars and the position priors (the two sidebar defaults and `_pc_metr_eta`) go through `_metr_pos_ci`, which takes the 80% pair where a row has one, so bars mix 80% (pooled) and 95% (older), as the caption says. *GPT-4o+ only* is on by default. On the default *Project through* year the chart's x-axis stops at the first of the month `_VIEW_MONTHS_AHEAD` (8) months past today (`_default_view_end`; counted from today, not the default year, so the view does not widen on Jan 1: `test_default_view_does_not_widen_at_new_year`) with the y-axis fitted to the 50% band there, so the 80% and 90% bands run off the top; the simulation and milestone table still run to Dec 31, and any other year shows its whole span (`test_default_view_ends_eight_months_past_today`). Frontier names are placed by `_clear_label_positions` (greedy, in pixels at `_METR_PLOT_PX`, above-left or below-right of the trend); grey points are named on hover only (`test_frontier_names_do_not_overlap`) |
| ECI | `render_eci()` | `epoch_capabilities_index.csv` → `load_eci_frontier()` | linear score: the projection, by default piecewise with two segments broken at the entity's named model in `_ECI_DEFAULT_BREAKS` (Mythos Preview (internal) for US best and the frontier (Anthropic's internal models are on by default), Claude Fable 5 with them off; GLM-5.1 for China best), else at the split with the least squared error, keeping three models a side (`_eci_default_break_idx`, `test_piecewise_breaks_at_the_named_model_else_at_the_best_fit`, `test_eci_defaults_to_a_two_segment_piecewise_fit`), whose data-driven CIs reset when the projected frontier changes (`test_a_new_entity_takes_its_own_rate_ci`) and whose linear rate CI defaults to the frontier's slowest and fastest year on record, each window run to the first release a year on so a wait between releases is not read as a slow year (`_eci_yearly_gain_range`, `test_rate_ci_defaults_to_the_slowest_and_fastest_year_on_record`; half to twice the fit under `_ECI_MIN_GAIN_WINDOWS` (6) year-long windows, where overlapping years pin it too tight, or on a piecewise segment), the fan's median held at the fit's own rate so the projection carries the trend on without a kink (`_split_from_ci`, `test_projection_carries_the_trend_on_without_a_kink`), *months behind* (`_render_eci_gap_history`), then *Where each lab stands* (`_render_eci_leaderboard`), all three driven by *Entity* (the reference) and *Compare to* (the subject); the one whose best scores higher is always *Entity*, a pick or `?a=`/`?b=` link the other way round swapping them (`_eci_leader_first`, `test_entity_is_always_the_one_ahead`). The gap views read each entity's full-window frontier (`_eci_gap_frontier`); *Frontier (any lab)* (`_ECI_FRONTIER_LABEL`) as *Entity* reproduces the old Company Gap tab. From the subject's latest release a measured line runs to today, and from today the months-behind chart carries a band off the projection's own sampled paths (`_render_eci_tab` returns them; `_eci_projected_gap`): today's gap, plus a month a month, less each path's ECI gain at the reference's own projected median rate (`_eci_ref_rate`, the same centring as the subject's band), so the median is a straight line rather than following the reference's frontier steps (`test_projected_gap_runs_from_the_release_gap_at_the_reference_rate`). On a piecewise fit the reference's overlay line splits at the reference's own default break (`overlay_break`, so the US line on the China chart breaks at Mythos Preview (internal) while China's breaks at GLM-5.1), and its last segment sets the band's rate (`_eci_ref_rate(label, since)`, `test_piecewise_fits_the_reference_from_the_same_breakpoint`). Every gap view uses one measure (`_eci_months_since_passed`): months since the reference first *released* a model scoring above it, so the leader reads 0 however old its model. Each release's gap (`_eci_gap_history`) takes it at release, never a level interpolated between two sparse releases, so no lab trails one inside the frontier by more than the frontier (`test_a_lab_never_trails_another_by_more_than_the_frontier_holding_it`). The gap now (`_eci_gap_now`: the headline and the table's *gap now*) takes it today, where the chart's band starts, with the ECI points beside it (`test_behind_now_is_the_release_measure_taken_today`, `test_the_headline_gap_is_where_the_chart_crosses_today`); converting points at the trend rate instead read 10.0mo against the chart's 8 when the reference ran above its trend. Both views name the reference in full (`_eci_ref_name`: "US best", never "US", which reads as excluding the US labs in it). On the projection only frontier points are named, alternating above-left and below-right of the rising trend, a model within 30 days of the one before always above it (`_eci_label_positions`), and right-edge labels closer than ~13px stack into one (`_eci_edge_label_groups`; `test_a_model_is_named_once_and_close_edge_labels_stack`). The default view is zoomed as METR's is (`_default_view_end`: x to 8 months past today, y fitted to the 50% band there, a milestone above the 90% band left off-axis; `test_default_view_ends_eight_months_past_today`). Its METR horizons (hovers, current-model cards; also Data Centers' *ECI Forecasts* and Pacing's pause table) come from `_eci_to_metr_min`: one lab-neutral OLS of log2 METR minutes on ECI over every METR model Epoch scores (`_eci_metr_pairs`, TH1.1-only rows left out as capped), its band the fit's 80% residual, stored in `_ECI_METR_FIT` and rewritten by `refit_eci_metr.py --write` (`TestEciMetrFit`) |
| Remote Labor Index | `render_rli()` | `_RLI_RAW` → `load_rli_data()` | logit-transformed score; the linear fits start from `_rli_start_interval` (its *Pos CI* default, an 80% interval the projection centres on): the newest record blended with the one before carried on the trend, widened by the frontier's release scatter, as ECI starts from its blended anchor. Centring on the fitted line with ±1 point instead landed 3 of the last 8 releases above the band's 90th percentile (`test_rli_start_interval_holds_the_newest_record_and_backtests`) |
| Takeoff, evidence half (was the RSI tab) | `render_rsi(end_year)` | `_RSI_RAW` → `load_rsi_data()`; `anthropic_rd_automation.csv` → `load_rsi_automation()`; `_RSI_SURVEY`; `_RSI_CODE_RAW` → `load_rsi_code()`, with `openai_code_per_contributor.csv` → `load_rsi_openai_code()` beside it; `_RSI_DIR_RAW` → `load_rsi_direction()`; `openai_experiment_velocity.csv` → `load_rsi_experiments()`; `metr_aeci.csv` → `load_metr_aeci()`; `_TASTEVAL_RAW` → `load_tasteval()`; `openai_perplexity.csv` → `load_openai_perplexity()` | CoBench score % (logit-projected), AL2+/AL3+/AL4+ shares of R&D tasks % (logit-projected) plus AL5 shifted off their lag ladder, all on one chart, staff speedup ×, merged code per contributor ×, OpenAI experiments per experimenter ×, next-step win rate %, TasteVal compute multiplier × and prediction error (MASE), OpenAI base-model log-perplexity (display only) |
| UK Cyber | `render_ukcyber()` | `aisi_cyber_narrow.csv` → `load_ukcyber()`; `aisi_cyber_tlo.csv` → `load_ukcyber_tlo()` | success rate % + open-weight lag in months; plus a TLO cyber-range cross-check in steps (`_render_ukcyber_tlo()`) and a callout for models only the range has measured (`_render_ukcyber_newest_open()`) |
| Revenue | `render_revenue()` | `_OPENAI_REVENUE` / `_ANTHROPIC_REVENUE`; `_CN_REVENUE` | ARR in billions; optional summed line (`rev_combined`, off by default) via `_rev_combined_series()`; then a data-only Chinese-lab chart (`_render_rev_china()`: MiniMax, Zhipu API, Alibaba MaaS, Moonshot, DeepSeek), run rates only, each point classed company-stated or press-reported (`TestRevenueChina`); closes on US vs China (`_render_rev_us_china()`): each side summed by `_rev_sum_series` (China from the date every lab reports, each lab held flat past its last report), with the ratio and the date the US labs stood at China's total, then the top-N vs top-N ratio over time (`_rev_ratio_path`), held flat and nowcast to today at each lab's last-interval growth (`_rev_value_nowcast`) (`TestRevenueUsChina`) |
| Employment | `render_employment()` | RLI frontier + slider assumptions | unemployment % / jobs lost; the *Today* card's help says its excess over the base rate is the model's implied displacement, not a measurement (`test_today_card_and_errors_say_what_they_are`); its linear fits start where the RLI tab's do, `_rli_start_interval` as the *Start CI* default drawn by the shared `_rli_start_draws` (`test_starting_rli_level_is_the_rli_tabs`); the superexponential start stays centred on its fitted curve, as on the RLI tab |
| Data Centers | `render_data_centers()` | `data_centers.csv` + timelines → `load_data_centers()` | H100-equiv / power / cost; carries a US-vs-China by-country projection (`_dc_render_country_panel()`), the world-share charts (`_render_world_shares()`), and ends with *Compute ⟷ ECI* and *ECI Forecasts* (`_render_compute_eci()`, see below) |
| China (slug `china`, was Compute/capabilities/diffusion) | `render_compute_capabilities()` | data centers (`dc_all`) + ECI | Grounds China's share of world compute and its range, capability lag vs compute deficit, where China's chips come from and how much rests on US policy, and when a DUVi ban binds (`_CC_LEAD`; Pacing's compute mix links to its sources section). Headline cards (China's share of world compute, its stock, with remote access, the US lead, each with an 80% range; `_render_cc_headline()`, `TestCcHeadline`), *Compute by company*: US labs beside Chinese companies at end-2025, at home and rented abroad, three views (`_render_cc_companies()`, `TestCcCompanies`), China's compute mix by source 2022–2030 (`_render_cc_compute_sources()`: projections faded, our own numbers hatched, the legend showing channels plain beside grey *Projected (IFP)* and *Our estimate / projection (hatched)* keys; `TestChinaComputeSources`, `test_the_legend_keys_channels_and_bases_apart`), the CTS lithography ceiling (`_render_cc_duv_ceiling()`), China's installed compute by channel beside the US's on one linear axis (`_render_cc_compute_vs_us()`, `TestCcComputeVsUs`), and ends with US vs China through the compute lens, its frontier chart and *What drives China's frontier* run on the Takeoff model (`docs/china-pacing.md`; order: `TestCcComputeSourcesTab`) |
| Pacing | `render_pacing()` | data centers (`dc_all`) | China's catch-up to a US pause, then the date each entity first commands a run of the paused US scale |
| Frontier Thresholds | `frontier_thresholds.render(st)` | `frontier_thresholds.json` | dated threshold events per lab and risk category; no projection (see *Frontier Thresholds* below) |
| Release Lag | `render_release_lag()` | `metr_aeci.csv` (`produced`) + ECI | days: the *snapshot lag* (each released Claude model, training finish to release, `_rl_snapshot_rows`) against the *frontier lead* (each internal model to the first Claude or US release at its ECI, `_rl_lead_rows`; unmatched models lead by at least the days so far). The lead is what `us_ship_lag` means; the snapshot lag is what ECI's *Date at training finish* (`eci_trained`, default on, `_eci_redate_trained`) moves non-Anthropic US releases back by, Anthropic's taking METR's own finish dates (`test_training_finish_dates_fable_5_2_as_model_3_early`, `test_it_shows_snapshot_lag_and_frontier_lead`). The toggle's help splits that lag into METR's measured availability-to-release and the assumed ~14 days, and names GPT-5.5 as the one non-Claude check (`test_training_finish_help_says_what_the_us_lag_rests_on`) |

## Project through and card dates

METR, ECI, RLI, UK Cyber, Revenue and Employment offer `_end_year_options()` (this year and
the next three) and default to `_default_end_year()`, the year after this one or after the
latest row, whichever is later (Employment one more). `_proj_end()` keeps a projection at
least two days long when the data already passes the chosen year. Projection cards come
from `_card_targets()`, which drops any date not after today. `TestEndYearFromToday` and
`test_cards_are_dated_after_today` guard these.

On METR, ECI and RLI the CI inputs and breakpoints default off the fit at *Project as of*,
so `_reset_on_as_of_change()` pops them when that changes, and switching the vantage point
gives what a session opened there gives (`TestAsOfRederivesCi`).

Their frontiers are running maxima, so readings floor at the newest record, a milestone it
passed reads 100% and arrives at its date, and the record's own card says "measured" with no
CI (`TestMeasuredCard`, `TestRliMilestones`). ECI's US-best milestones are generated,
the next four multiples of 5 above the record (`_eci_next_milestones`), listed in the
milestone table only, not drawn on the chart; a view with no
milestones shows no "Milestone details" expander (`TestEciExplains`). RLI's are the next
four of `_RLI_MILESTONE_LEVELS` above the record (`test_milestones_are_the_next_round_levels`).

Revenue's fans start at each line's last report, at the growth fit over the last year of
reports (`_rev_year_n`; Anthropic's and the combined line's from its first report after it
passed OpenAI, `_rev_caught_up`, since its growth before was catch-up), and that growth halves every sampled half-life (`rev_hl_lo` /
`rev_hl_hi`, 80% CI, `_REV_HALF_LIFE`), so each fan levels off instead of compounding
(`TestRevenueGrowthSlows`).

Revenue and Employment arrival tables come from `_arrival_row()`: percentiles over every
sample, a non-crosser counting as past the window, so a median inside the window does not
move with *Project through*; under half crossing reads "Beyond range"
(`TestArrivalIgnoresTheWindow`).
On Revenue (not backtesting) a milestone above the latest report whose median month is
already past gets *(implied by trend, not yet reported)* (`_rev_median_past`); the caption
names OpenAI's TickerTrends tracker line from `_REV_OAI_TRACKER_FROM` and Anthropic's one
press-reported point, `_REV_ANT_PRESS_POINT`; the doubling table gives full dates and growth
in percent (`test_sources_and_tables_say_what_they_are`).

## UK Cyber tab caveats

Five load-bearing constraints; don't "simplify" them away:

1. **The frontier is closed-weight only** — open-weight models are the subject being measured against it, so `load_ukcyber()` excludes them from the running max.
2. **Lag is interpolated between the bracketing frontier models and carries a bracket.** `_ukc_frontier_crossing()` interpolates between the last model below a score and the first above; `ukc_lag_rows()` returns `lag_months` plus `lag_lo`/`lag_hi` from those two. Snapping to the next model up (the earlier implementation) equates scores that can be far apart, understating a lag across a wide frontier gap. Nothing shipped inside the gaps, so the bracket is real uncertainty, not noise. (Rejected: last-model-below, defensible but maximally pessimistic; OLS-curve dating, which imports global fit error into a local question.)
3. **`lag_lo` is the AISI-compatible bound.** AISI's printed annotations use next-model-up, exactly `lag_lo`, so `test_optimistic_bracket_reproduces_aisi_published_lags` doubles as the calibration check on the digitization. Changing the lag method must not break it.
4. **The TLO cross-check compares on `lag_lo`, not the point estimate.** `aisi_cyber_tlo.csv` reuses the same helpers by storing steps in `cyber_score`, but the two datasets' frontiers differ in density, so point estimates aren't comparable — a score inside a wide gap gets inflated, one below every frontier model gets no interpolation at all (`lag_hi` is `None`, a lower bound) — and the ordering inverts for sampling reasons rather than capability. On `lag_lo` the two reproduce AISI's published "4 to 7 months" headline exactly. `test_reproduces_both_figure_titles` guards this.
5. **The suites don't cover the same models, and a callout says so.** Kimi K3 got a selective set (ExploitBench + TLO), not the 70-task narrow suite, so it's missing from the chart, projection and 90% ETA by data availability, not by a filter. `ukc_open_only_on_tlo()` finds the newest open-weight model in TLO but not narrow rows; `_render_ukcyber_newest_open()` shows it as a bordered callout with the `lag_lo`–`lag_hi` bracket (TLO's frontier is too sparse for a point estimate). It returns `None` once narrow catches up, and ignores a TLO-only model *older* than every open-weight point on the chart. Both it and `_render_ukcyber_tlo()` read `ukc_tlo_lag_rows()`, so they can't drift onto different frontiers. Guarded by `TestUkCyberOpenOnlyOnTlo`.

Country and openness are perfectly confounded (no US open-weight, no Chinese closed-weight models). The tab says "China" because the two Chinese models are also the only open-weight ones; `_UKC_CONFOUND_PLAIN` is folded into the fine-print caption so that's stated wherever it does. If it ever needs banner prominence again, promote that same constant rather than writing a second wording to keep in sync.

`ukc_target_eta()` ("when do open-weight models reach `_UKC_TARGET`") = the frontier's interpolated crossing plus the min/max measured lag. `ukc_target_eta_direct()` fits the open-weight points themselves as a cross-check only — they sit close together in time, which makes that slope very sensitive, so it is never the headline.
Its card counts months from today only while the window lies ahead; once it has opened the
caption gives the opening month and whether any open-weight model is measured at the target
(`test_open_window_says_when_it_opened`).

## ECI tab — organization matching

Every per-company view resolves a company by *substring* match on Epoch's `Organization`
field, through `load_eci_frontier(orgs=…)` / `_ECI_ENTITY_SPECS`. Don't make it an
exact-key lookup: Epoch spells Google several different ways, so a map keyed on one spelling
drops models and draws a different frontier point.

**Adding a company is one row in `_ECI_COMPANIES`.** `_ECG_COLORS`, `_ECG_COUNTRY`,
`_ECI_ENTITY_SPECS` and `_ECI_ENTITY_SLUG` are derived from it at import — don't hand-write
them. `_ECI_COUNTRY_ENTITIES` stays separate (the "best" aggregates and *Frontier (any lab)*
are country filters, not companies) and must come first, since `_ECI_ENTITY_OPTIONS[0]` is
the tab's default.

Keep each company's `orgs` list minimal — substring matching makes longer variants redundant
("Google" already catches "Google DeepMind,Google"). Matching is unambiguous only while no
`Organization` string names two companies; `TestEciOrgMatching` asserts that against the live
CSV, plus the Google spellings and slug round-tripping.

**One frontier point per release date.** `_best_per_date()` reduces a date's models to
its best-scoring one *before* the running max, so a same-day pair puts only the flagship
on the frontier (GPT-5.4 Pro, not GPT-5.4). Otherwise both clear the max, planting a
vertical pair in the OLS whose membership depends on CSV row order. Every ECI frontier goes through it: `load_eci_frontier`,
`load_eci_compute`, `_cc_country_frontier` and `_cc_company_frontier_models`.
`test_one_frontier_model_per_date` and `test_frontier_does_not_depend_on_row_order`
guard it.

## Frontier Thresholds

`?tab=thresholds` dispatches to `frontier_thresholds.render(st)`. The events in
`frontier_thresholds.json` transcribe the user-supplied September 6, 2026 timeline;
they are not independently source-verified. Keep model/configuration, domains,
framework version, assessment type, date qualifications, and safeguards together.
Do not map the lab-specific labels onto a common severity axis. The default view selects one risk category (`ft_category`) and renders separate
bordered lab panels. `CATEGORY_MILESTONES` supplies curated domain-specific labels
and hover text; never reuse a mixed-domain threshold string in these panels.
Charts explicitly disable rangesliders and legends. `CHART_LABEL_IDS` keeps labels
sparse while additional milestones get smaller points. Each panel shows a compact
table and a selectable, visible explanation. The full chronology is collapsed.


The `ft_` defaults participate in URL hydration/sync. The timeline deliberately
bypasses `_tf`: the shared Today forward projection control must not hide historical
events. `test_frontier_thresholds.py` checks semantic distinctions, overlapping
reassessments, CSV exports, URL filters, reset, empty states, and tab switching.
