# China and Pacing tabs: design record

The lithography ceiling, China's crossing simulation, and the Pacing tab. Read before changing `_duv_*`, `_cn_src_*`, `_cc_cn_*` or `_pc_*` pause/race code. Hand-set judgments are recorded in `CHINA_COMPUTE_JUDGMENTS.md`.

## China tab — lithography ceiling (before US vs. China)

`_render_cc_duv_ceiling()` charts `cts_duv_production.csv` as published: US-and-allied
AI chips made per year against China's **lithography-bounded ceiling**, with DUVi imports
continuing or banned from 2027, at the report's AI-push allocation (the other two in the
hover). Under them it draws China's estimated 2026 output (CTS) and its own trend. Three
things are load-bearing:

1. **The China levels are ceilings, never China's path.** The report assumes every
   non-lithography bottleneck solved and TSMC-grade yields by 2031, and calls its own
   numbers unrealistic near term. They also count chips made per year, not the largest
   single run every other chart here tracks.
2. **China's path is its own trend, capped by the ceiling.** `_duv_policy_cut()` grows
   CTS's 2026 Chinese-designed output (`_DUV_CN_2026_H100E`, ~0.85M H100e, the stored
   2026 domestic flow) at `_DUV_CN_OUTPUT_GROWTH`, the rate of CTS's no-new-controls
   path, over a deterministic quantile grid (`_duv_realized_grid()`),
   takes min(trend, ceiling), and returns 1 − (growth under the policy ÷ growth with
   neither ban) over today → the Pacing horizon. That path starts under the banned
   ceiling, so an import ban binds only once output grows into it: ~10% to 2031 at the
   default 2.5×/yr. **That number is set mostly by the output growth rate**
   (1% at 1.2×/yr, ~3% at 1.6×, ~18% at 4×), which is chip output, not installed compute, so it is
   its own constant, and Pacing exposes it as `pc_duv_growth`
   (`test_faster_output_growth_reaches_the_ceiling_sooner`). Don't revert to the
   ceiling-to-ceiling ratio; it charged the ban ~24% for a limit China hasn't reached.
3. **A servicing ban erodes the fleet: wafer-bound output at once, HBM-bound output once
   the fleet falls below it.** `pc_duv_service` lowers the ceiling by (1 − `pc_duv_decay`)
   per year from `_DUV_POLICY_YEAR`. The wafer-bound share of China's trend (output bound by
   7nm wafer capacity, like the non-HBM Ascend 950PR) shrinks by the same factor at once
   (`test_wafer_bound_output_shrinks_with_the_fleet_at_once`); it runs from
   `_DUV_WAFER_SHARE_NOW` (30%) in mid-2026 to `pc_duv_wafer` (`_DUV_WAFER_SHARE_PCT`,
   default 100%, CTS's case where HBM never limits chip count) in mid-2028, held after
   (`_duv_wafer_share`, `test_wafer_bound_share_rises_to_the_slider_by_its_year`). The
   HBM-limited rest is cut only where the eroded ceiling crosses it
   (`test_servicing_ban_waits_for_the_fleet_to_fall_to_hbm_output`). At the defaults: ~27%
   less chip-output growth in 2028, ~24% to 2031 alone, ~34% with the import ban. The
   rate (`_DUV_SERVICE_DECAY_PCT`, 15%) and both shares are judgments the report does
   not give; they sit under the pause panel's *Advanced* beside `pc_duv_growth`, and
   `CHINA_COMPUTE_JUDGMENTS.md` §5 records them.

On the Pacing tab the chip-supply levers (DUVi, HBM, smuggling, legal sales) act year by
year: `_duv_cut_path` gives each calendar year's DUVi cut, the compute mix
(`_cn_src_with_policy(dom_cut_path=…)`) turns all of them into the share of China's in-China
compute growth removed that year (`_cn_src_supply_cut`), and the sim subtracts it from the
compute term (`comp_cut`; `test_supply_cut_goes_year_by_year`), as does the remote-access
setback's regrowth. Only `pc_dom_slow` stays a constant cut. The "these settings" hover
quotes each lever's average cut to the horizon, naming each active DUVi lever even when
its cut rounds to 0%.

Guarded by `TestDuvProduction` (unit), `TestCcDuvCeilingTab` and
`test_duvi_levers_compound_with_the_domestic_slider` (integration).

## China tab — headline row (top)

Four cards (`_render_cc_headline`, values from `_cc_headline`) read the other tabs'
functions at today: China's share of world compute (`_wc_central_shares`, Data Centers'
headline median), its in-China stock (`_wc_stocks`), the total with remote access
(`_pc_cn_installed`) and the US lead (`_pc_us_installed` over that, Pacing's today cell),
each with an 80% range. The share and stock ranges draw `_wc_stocks`' z from
`_wc_stock_z`, seeded at `_APP_SEED` and shared with Data Centers' share whiskers, so
the share range matches that tab's headline draw for draw; the lead's is
`_pc_lead_band_at`, the body of Pacing's `_pc_compute_lead_band`. Both restore the
generator, so no other number moves (`test_headline_cards_are_the_other_tabs_numbers`,
`TestCcHeadline`).

## China tab — section order

The tab runs in three parts after the headline cards: who holds the compute (*Who holds
the compute*, then the glossary expander under that first chart); where China's comes from
(*Where China's compute comes from*, the lithography ceiling); how it compares with the US
(*China's installed compute beside the US's*, *US vs. China*). Companies come first because
the rest of the tab counts China as one buyer, and that framing needs its caveat before it
is used (`TestCcComputeSourcesTab`).

## China tab — who holds the compute

`_render_cc_companies` draws US labs beside Chinese companies at end-2025 (`_CC_CO_AS_OF`),
each bar split into at home and rented abroad, from `_cc_companies(view)`:

1. **US labs are Epoch's chip users, not owners.** A lab's own slice (DeepMind's of
   Google's fleet), owned or rented. The owners rows (`company_compute.csv`) appear only in
   the caption's hover, since they are the clouds the labs rent from.
2. **Every view adds to China's one total**, the compute-sources stock at that year, in
   China plus remote access (`test_every_view_adds_to_chinas_total`). *Published numbers only*
   (default) names published numbers alone (the CSV's `reported` rows plus
   `_cc_cn_catalogue_sites`, Epoch's attributed sites in mainland China) and leaves the rest
   as one grey *company unknown* bar; *Best guess by company* splits the in-China stock by
   `_CC_CN_CO_SHARES` (judgment §14) and remote access by the reported rentals; *US labs
   only* keeps China as one bar, the country framing the other two correct.
3. **Johor's catalogued sites are not added to ByteDance in *Published numbers only*.** The
   Substrate's 611k already counts its Malaysian rentals, so adding them again would
   double-count.

4. **The largest single site each company can use** sits under it
   (`_render_cc_largest_sites`), end of 2025 and today, whatever the view: a site counts in
   full for every user Epoch lists, else its operator, and for no one when no party is
   recorded, so DayOne's Johor campus counts for no Chinese firm. The caption's gap
   (`_cc_site_gap`) takes the US side from sites with one listed user, so a shared site
   (Colossus 2) never sets it, and quotes the untenanted Johor campus apart as the
   smaller-gap case (`TestCcLargestSites`).

The lead line is read off the rows (`_cc_companies_lead`); `TestCcCompanies` (unit) and
`test_company_views_switch_the_bars` (integration) guard it.

## China tab — the frontiers under the takeoff, and what drives China's

*US vs. China* ends on the Takeoff tab's model, not a straight-line trend: the frontier
chart is `_cn_tk_fig` over `_cn_tk_run` (China as a follower of each US scenario, Takeoff's
section 5), so its settings move it, and the end-year gap card is the paired per-draw gap
in points (median, 80%), not months, since a takeoff breaks today's months-per-point
(`test_gap_cards_today_in_months_end_year_from_the_takeoff`).

*What drives China's frontier* (`_cc_cn_drivers`, `_cc_cn_drivers_fig`) is one 100% bar
per period: since `_CC_CALIB_SINCE` measured (each `_cc_cn_channels` rate × the years),
then today to end-2027 and to the horizon under the takeoff, each source averaged over the
scenarios whose total gain sits in `_CC_DRIVER_MID_Q`, so the parts add to a typical total
(per-source medians would not). Compute's ECI is split across domestic, legal, smuggled and
remote access by each channel's share of the chips added over the period
(`_cc_cn_chips_added`). That is an attribution, said so in the caption: the takeoff grows
China's training runs at one rate, so "without smuggling" would need a counterfactual run
(Pacing's levers) and would also move experiment compute (`TestCcCnDrivers`,
`test_frontier_chart_runs_the_takeoff_and_the_breakdown_its_sources`).

The caption quotes distillation and US methods diffusing (papers, open code) apart, never
summed as "copying": diffusion is open research and flows both ways, and theft is off by
default. Compute's projected share is small partly by design: Takeoff's serial speed-up
shortens runs as progress quickens, so each model trains on less compute (switching it off
lifted China's compute ECI at year 3 from 3.1 to 6.6 and its negative draws from 27% to 0%).

*If the chips from abroad stopped today* is the counterfactual the split is not: China's
takeoff rerun on the same draws with smuggling or remote access cut today
(`_cc_cn_chip_counterfactual`). Training compute's level takes log(total compute with the
cut / without) (`_cn_src_compute_ratio`, remote access included) held from falling, so a lost
stock stalls growth until the trend makes it up (`_cc_cn_setback_rate`, as Pacing's
remote-access setback); experiment compute takes the same ratio. The table gives the median
ECI lost and its 80% range beside the split's credit. Two extra China runs, so
`_cn_tk_simulate` keeps 8 entries; the cut starts at midnight, so a rerun's inputs match
and both hit the cache (`test_a_chip_cut_today_is_the_same_all_day`).

## China tab — China beside the US, absolute

After the lithography ceiling, in its own section, *China's installed compute beside
the US's* (`_render_cc_compute_vs_us`, `_cc_compute_vs_us`) puts each year-end's stock by
channel (the installed chart's numbers, remote access included) next to the US's
(`_pc_us_installed`, Pacing's) on one linear axis, the US multiple over each pair and
China's total over its bar so a sliver still reads. Installed only: the US has no
added-per-year series to match the flows chart (`TestCcComputeVsUs`). A *Log scale*
toggle (`cc_vsus_log`, off) reads the early years; its help says stacked heights stop
reading as shares there.

## China tab — by-source legend

Each by-source bar carries its year's fade and hatch, and a legend swatch copies a trace's
first point, so the data bars stay out of the legend (`showlegend=False`, grouped by
channel) and a zero-height plain bar per channel stands in for them, with two grey keys for
the bases (`test_the_legend_keys_channels_and_bases_apart`). Pacing's
`_pc_render_compute_mix` draws plain bars with no fade or hatch, so it needs none.

## China tab text

`_CC_LEAD` opens the tab: its question, then the claims the tab grounds for the other tabs
(China's share of world compute and its range, capability lag vs compute deficit, where the
chips come from and how much rests on US policy, when a DUVi ban binds). A glossary caption footnotes log OP, H100e, ECI and OOM. ECI
projection charts drawn with the buildout band (Pacing's offset one) label the region past
today `_CC_PROJECTED` rather than *planned / under construction*. Chart A's widening phrase
and the smuggled-share interval are computed from the live fits, and CTS's 2026 point is called an estimate (`TestCcExplains`).

## China's crossing simulation (Pacing tab's pause panel)

`_cc_cn_crossing_sim` dates when China's ECI frontier reaches a bar. The China tab's own
"When does China reach ECI 166" section that used it was removed; the Pacing tab's pause panel
is its consumer. Load-bearing:

1. **The pace band reality-checks the bottom-up rate** against China's observed slope
   over `_CC_GAP_WINDOWS` (`_cc_cn_pace_band`).
2. **Each side starts from a blended anchor** (`_cc_frontier_anchor`): the newest
   record's date and name, at the mean of its ECI and the previous record carried to
   that date on the since-2024 trend, each path's start drawn uniformly across the two
   (`anchor_spread`, from t=0, inside the `level` channel). A record a hair above the
   last cannot erase the trend growth since, nor a jump above trend set the level
   alone; carrying *every* record forward would pick the biggest past jump
   (DeepSeek-R1, o1). The China tab's projections and Pacing (both sides; Pacing's US
   bar only when no Takeoff run) start there; the *gap today* cards quote the records
   (`TestCcFrontierAnchor`).
3. **Release steps are carried by level noise, not a release wait.** `level_sd` adds a
   per-sample offset, `_cc_frontier_level_sd` (sqrt 2 x China's scatter around its
   since-2024 trend), phased in over the median release gap; `release_gap_days` stays a
   sim option, unused. A rolling-origin backtest over China's 2025–26 releases puts ~80%
   of levels and dates inside the 80% band (`TestCcCrossingBacktest`); a rate spread
   alone covered ~16%, and a release wait on top skewed dates late. With `channels` the
   offset is its own `level` entry, left out of Pacing's breakdown rows.
4. **Today's gap card converts points to months** at the US frontier's projected ECI a
   year (`_gap_months`), said in its hover; the end-year card is the takeoff's, in points
   (see *the frontiers under the takeoff* above).
5. **One channel split, shared.** `_cc_cn_channels` splits China's observed slope into
   compute (at China's compute growth over the window, `_CC_CN_HIST_COMPUTE`, ×2.12, above
   the forward band's ×1.68 mid, so China decelerates; `compute_fwd` is the forward term),
   innovation (residual), diffusion and distillation; the China tab's drivers
   breakdown, Takeoff's China run and the Pacing sim's bands all read it, so the tabs size
   distillation alike (`TestCcCnChannels`).
6. **Three-channel algorithmic engine.** `_cc_cn_crossing_sim` splits the measured
   rate into innovation (`_cc_pure_innovation_band`, never decays) + diffusion
   (nodist − pure, decays only after a pause, `_CC_DIFF_ABSORB_YRS` absorption ramp
   via `t_pause`) + distillation (algo − nodist, decays with gap/gap₀). With
   `pure_lo=None` or `t_pause=None` it reduces to the two-channel law, so the
   moving-US crossing is unchanged; the split bites in the Pacing tab's pause panel
   and the scenario table's four rows.
   `_cc_cn_target_years` stays as the constant-rate comparison quoted in the caption.
   `TestCcCnCrossingSim` pins the limits (saturated = constant-rate; frozen US = slower;
   pause-to-frozen-bar later than the crossing with the US still moving). The pace band is shared via
   `_cc_cn_pace_band` with the Pacing tab's pause panel so the two crossings stay ordered.
   The engines section carries a measured distillation control: `_cc_frontier_grade_algo`
   refits on frontier-grade models — within 5 ECI of the running frontier **and** trained
   within `_CC_FG_FLOP_MARGIN` of the running-max training run, against the
   **full-window** frontier (`load_eci_frontier(full_window=True)`). Both criteria are
   load-bearing: against the ECI tab's Feb-2024 cutoff every earlier model would pass as
   "near-frontier", and without the compute screen the subset admits
   the models nearest the frontier at the least compute — the heaviest distillers
   (DeepSeek/Qwen/Kimi). The surviving fingerprint is one-way: the refit's b_time runs
   below pooled (followers ride a teacher); a_partial does **not** rise —
   reasoning-era models reach the frontier at sub-frontier compute — so there is no
   two-way gradient. The refit's pair still replaces the pooled one for every
   frontier-facing projection (US-vs-China slopes, the pause bar mapping and climb, the
   compute terms), with pooled as fallback; `TestCcFrontierGradeAlgo` pins the b_time
   drop, the screen's bite and the coverage guard. Its n counts models (~12 at margin 5),
   and margin 3 may be too thin to fit, so `_cc_tight_fg` gives the innovation bands
   (`_cc_innovation_algo_band`, `_cc_pure_innovation_band`) margin 3 when it fits, else
   margin 5, before pooled — pooled there
   collapses the pure-innovation band to a point. Measured by country, distillation is
   a *level*, not a rate: `_cc_cn_level_offset` (the country dummy at matched compute
   and date, quoted live in the control caption and the Pacing distillation checkbox)
   puts Chinese models above their US compute-peers while the two iso-compute rates are
   indistinguishable; `TestCcCnLevelOffset` guards it.

## Pacing tab

**Text.** `_PC_LEAD` opens the tab; the main chart and the state-of-play table carry
section titles, and the METR column names its work-time unit. At 100% pace with no windows
the first card reads *China catches the US (no pacing)* and never advises pacing harder; a
paused US's milestone cells read *paused*. The run-out note, the mix caption and the race
caption follow the levers set and China's own evidence band (`TestPacingExplains`).

Below the time-bought section everything is collapsed: *Why this US-China gap?*
(`pc_ex_why`), *Compute: how far ahead the US is* (`pc_ex_compute`, the ratios and the mix)
and *State of play and the compute race* (`pc_ex_race`), so the open page is the plan, the ECI
race, its cards, the milestone table and the time bought.

`render_pacing()` renders the pause counterfactual **first**
(`_pc_render_us_pause()`) and the *Compute Thresholds* race second — the tab's
question is what a US pause on a chosen date buys, and the race is the per-actor
detail behind it. That race answers "when can each entity first mount one ≥T-op
training job", at a 2mo/6mo run length (`_PC_RUN_OPTIONS`, default 2mo, reusing
the loader's `train_flop*` columns — 30% utilization, Epoch 8-bit OP/s).
Deliberately thin: it reuses the Data Centers tab's machinery rather than growing
its own. **T has no control of its own** — it is the US's own largest training run
at the pause (`caps[_DC_CTY_US]`, the *Largest training run* cell of the
state-of-play table), so the two halves of the tab cannot describe different
scales and the bar moves with the pause date and the run length alike.
`_PC_FALLBACK_THRESHOLD` is only the floor for a catalogue with no US capacity to
read.

*Capabilities Milestones* and the RSI blend live at the **bottom of the RSI
tab** (`_pc_render_milestones()`), not here — they are still named `_pc_*` with
the ETA helpers they call, and the machinery is unchanged. Eleven cards, driven by
the RSI tab's own *Milestone dates point at* selector (`rsi_timing`): `_pc_metr_eta()`
for the METR frontier reaching `_PC_METR_TARGET_HRS` — about one work-month — at each
of `_PC_METR_LEVELS` (at the month-scale bar p50's earlier firing is its own card and
weight rather than the exclusion it got at the old 40h bar), `_pc_rli_eta()` for the RLI frontier reaching `_PC_RLI_TARGET_PCT`
(above that tab's own milestone table; starting from `_rli_start_interval`, as the tab does), `_pc_rsi_eta()` for the CoBench frontier
reaching `_RSI_SUBSTITUTION_BAR` (Anthropic's own full-substitution bar, which the
RSI tab dates too), `_pc_rsi_survey_eta()` for self-reported staff speedup reaching
`_PC_RSI_SURVEY_TARGET_X` (about a doubling and a half past the most recent round),
`_pc_rsi_code_eta()` for code per Anthropic contributor, and on its own card per OpenAI
contributor, reaching `_RSI_CODE_TARGET`, `_pc_rsi_auto_eta()` for the AL4 share of Anthropic's model
R&D work reaching `_RSI_AUTO_TARGET` (the app's bar, not the post's — see the
RSI tab section in `docs/takeoff.md`), `_pc_rsi_al5_eta()` for the AL5 share — model R&D with no
human in the loop — reaching `_RSI_AL5_TARGET`, the same 90% bar, which is
**not a fitted series** but the AL4 rung shifted by the ladder's own step (see
the R&D automation section in `docs/takeoff.md`; it is a card only, `_PC_RSI_CARD_ONLY`, outside the projection,
its weights and Takeoff's coding blend, and carries the loudest caveat; its hover adds `_tk_staff_al5_note()`, the AL4-to-AL5 gaps Anthropic's staff survey implies through Takeoff's hours per level, `TestStaffAl5Check`), `_pc_nextstep_eta()` for the detour study's frontier reaching
`_RSI_DIR_TARGET` (that study's own practical ceiling — see the RSI tab section in `docs/takeoff.md`), and `_pc_tasteval_predict_eta()` for TasteVal's experiment-prediction error closing `_TASTEVAL_PREDICT_TARGET`% of its gap to the noise floor (section 3.6). That last is **the paper's sigmoid refit with the models P-Zero scored since** (`_TASTEVAL_PREDICT_DATES`: the refit's crossing, the paper's interval scaled by the same ratio): its 95% interval is read as an 80% band (the bootstrap holds the four tasks fixed), drawn off a quantile grid and appended last so the other cards keep their seeded draws (`test_tasteval_prediction_card_reproduces_the_papers_dates`). Like AL5 it is card-only (`_PC_RSI_CARD_ONLY`): predicting results is a research skill, not coding; the TasteVal section above it draws its curve undated. They render at most `_PC_CARDS_PER_ROW` (4) to a row — wider and a label truncates mid-word — with the rows **balanced** rather than filled greedily, so twelve cards read 4–4–4 (`TestMilestoneCardLayout`). Each reproduces
its own tab at that tab's defaults — METR: GPT-4o-broken segment, DT over
[DT/2, DT*2], position over the current model's CI, p50 slope fits the trend; RLI: single OLS in
logit space, odds-doubling time over [DT/2, DT*2] floored at 5 days, position
± 1 point; RSI CoBench: single OLS in logit space, odds-doubling time over
`_rsi_dt_ci()`'s widened interval (slow edge `_RSI_SLOW_STEP_MULT`× the slowest frontier
step), position ± `_PC_RSI_POS_CI` around the measured score, not the fitted line; RSI
survey: OLS on log(multiple − 1) (`_rsi_survey_fit`) over every round the tab fits (the carried-over
`estimated` point included, as on the tab), doubling time over
`_rsi_survey_dt_ci()`'s t-widened interval, position over the
fitted multiple ÷ and × `_RSI_SURVEY_POS_FACTOR`, widened to reach the latest
round (`_fan_start_on_trend`, so the fan's median continues the trend); merged code: the same,
over the quarters from 2025 on, with `_rsi_code_dt_ci()` and
`_RSI_CODE_POS_FACTOR`; R&D automation: single OLS in logit space over the six
labelled months, odds-doubling over `_rsi_auto_dt_ci()`, position over the
figure's own 90% interval on the latest month; AL5: that same draw shifted by a
lag drawn over [censored ladder, max(`_RSI_AL5_TAU_HI_MULT`x it, 4 years)]; next-step: single OLS in
logit space, odds-doubling over `_rsi_dir_dt_ci()` (widened to span every frontier
step's rate), position on the fit ± `_RSI_DIR_POS_CI` points widened to reach
the measured score (the study's own binomial SE at n=`_RSI_DIR_N`); OpenAI's internal horizon (`_pc_rsi_horizon_eta()`, to `_RSI_HORIZON_TARGET_HRS`): OLS on log(50% horizon) over the monthly fits, DT over [DT/2, DT*2], position on the fit with the latest month's envelope read as 95%, on its own generator — rather
than fitting its own, so the tabs can't quote different dates for the same milestone. `test_metr_eta_reproduces_the_metr_tab_defaults`,
`test_rli_eta_reproduces_the_rli_tab_defaults` and
`test_rsi_eta_reproduces_the_rsi_tab_defaults` pin that.

Five of the twelve are dated off *released* models (METR p50 and p80, RLI, the detour
study and TasteVal's prediction fit — publicly benchmarked or run on shipped models); CoBench, the staff survey, merged code, experiment
velocity, OpenAI's internal horizon and both R&D-automation cards (AL4 and AL5) are internal
measurements, driven by work on models the lab has internal access to
before release. So `_pc_report_lag()` pulls the five back
by `_pc_report_lag_days()` (0.7–1.3× the US trained-to-release lag, sampled so the spread lands in the CI) whenever *Milestone dates point at* is not `_PC_TIMING_RELEASE`; the other seven
are already on that clock and must not be shifted twice.

A checkbox (`rsi_notyet`, default off, in the blend's *Set your own weights*
expander — below its consumers, so it is read via session state a rerun early,
like the weights themselves) conditions the cards and blend on
"not crossed yet": `_pc_condition_on_today()` rejects samples dating a milestone
at or before today — moving the samplers' own `days_to ≥ 0` truncation from the
(stale) anchor date to the present, by rejection rather than clamping — and the
blend mixes with each weight × survival, which together are exactly the mixture
conditioned on the observation, so a definition that put mass in the ruled-out
region loses credence in proportion. The adjustment is shown, not tabulated as a
probability: the Weight column reads prior → effective share, and the CDF
carries a dotted ghost of the unconditioned blend (`raw_days` through
`_pc_rsi_dist_fig`; its height at today is the mass the update removed — the
grid start widens to the ghost's 0.5th percentile so that stays visible). A
fully-crossed component drops out. A companion number input (`rsi_notyet_ramp`,
default 30d, 0 = off) extends the update into the near future as a soft
likelihood, not a wider hard cut: a sample t days out is kept w.p. t/N inside
the window — the closer a crossing, the more visible its run-up would already
be. On the release clock an active window grows by that range's lower bound
via `_pc_ramp_for()` — a model shipping that soon finished training a
report lag earlier — and the fine print quotes the window actually applied. Survival stays the expected likelihood, so the weight × survival mixing is
unchanged. `rsi_unseen_pct` (default 50%, *Chance a crossing would still be unseen*)
softens the cut for a crossing made inside a lab and not yet visible: it is the likelihood
of no sign yet given such a crossing, so a past sample is kept with that probability at
its own date, and inside the ramp a sample keeps max(q, t/N), so each CDF passes through
today with no step. One likelihood for every milestone, set directly: the blend's share at
today is its output, read out under the input (*Today (est.)*, the Bayes arithmetic in its
hover), and it rises as milestones
pass. Solving q to hit a typed share at today instead would pin that share, so a passing
milestone would only displace others' mass. The 50% default reads ~22% at today on the
Dec 2026 forecasts (25%: ~12%). 0 restores the hard cut; 100 is no update. `_pc_condition_setting()` turns the
checkbox and share into the machinery's `condition` (False, or the share).
`test_condition_on_today_truncates_and_reweights`,
`test_condition_ramp_discounts_the_near_future`,
`test_unseen_keeps_that_share_of_the_past`, `test_unseen_is_one_likelihood_for_every_milestone`.

A card whose own series has already reached its bar (`_pc_passed()`, the first
reading at or past it) reads *Passed* with that reading, and its blend draws all sit on
that date, check on or off. The reality check then weighs it like any crossing before
today: survival q, so it keeps that share of its weight, all of it at today. Zeroing it instead would discard the evidence, and as every card passed the
blend would shrink to the last unpassed one (`TestPcPassed`).

Under the cards sits *Automated coder projection* (`_pc_render_rsi_blend()`):
no single benchmark defines the threshold, so each milestone is treated as one
candidate definition and `_PC_RSI_WEIGHTS` as the credence each gets: 10 for each of the eleven
research cards; AL5 is not in the projection at all. The result
is `_pc_rsi_blend()`, the **mixture of their date distributions, not an average
of their medians**, drawn as a CDF (`_pc_rsi_dist_fig()`) between the
cards and the weights table — cumulative rather than a density because a mixture
of eleven components is lumpy where they sit and the bin width becomes a
presentation choice, while "X% by date D" is the question the section answers.
Sampled daily with an x-spike so the hover tracks continuously; the axis runs
to the tab's *Project through* year end (`rsi_end_year`, threaded through as
`horizon`; a median past it goes unannotated — the curve ending below 50%
already says so), falling back to the 98th percentile without one.
Each component keeps its own spread, so a late-but-uncertain
milestone widens the blend instead of only shifting it, which an average of the
medians cannot express. Three things are load-bearing. The eta functions take
`samples=True` (via `_pc_eta_out`) so the blend mixes the *same* draw the cards
report, rather than re-rolling and disagreeing with its own table. Weights are
keyed by slug, not by the card label, because the labels are built from the
target constants. And the weights editor's reset **assigns the defaults rather
than popping the keys** — a popped key is re-hydrated straight back out of the
URL on the next run, so on a shared link the reset would never take.

The race half's
headline is the US-vs-China line, so it renders only under the `Country`
attribution; the threshold reaches the display through the chart title.

1. **One roster per attribution, never mixed.** `pc_party` (`_PC_PARTY_OPTIONS` =
   `_DC_PARTY_OPTIONS` + `Country`) picks the entity kind. Tenant/operator race the
   charted companies via `_dc_company_networked_series` at the sidebar's pooling
   level (`pc_pool` reuses `_DC_NETWORK_OPTIONS` verbatim; 'none' → `cluster_of={}`,
   'all' → `None`), with `_dc_hidden_companies` applied and † from
   `_dc_unattributed_companies` — see *Tenant vs operator, and shared tenancy* in `docs/data-centers.md`.
   'Country' races **every** country instead via `_dc_country_steps` (mode `'site'`
   when nothing pools, else `'company'`) on the **unfiltered** site list, China
   listed twice (China-accessible and domestic-only, never plain "China"). Countries
   are never mixed into a company roster, where the US would read as a tenant. The US reference pace for the borrowed trend is passed as
   `ref_steps` (the US country series) since company rosters no longer contain it.
2. **The projection is the by-country model, unchanged.** `_pc_projection()` calls
   `_dc_cty_fit` (since=`_DC_DEFAULTS["dc_cty_since"]`, plan horizon anchored) and
   `_dc_cty_trajectories` (plan slip by `_dc_plan_quality`); paces come from
   `_dc_cty_pace` at its default — China's rows on their evidence band, other
   non-US entities on the US pace — widened by `|g_own − g_ref|/1.282`; short histories re-anchor the US fit
   at their own last step. Don't fork these — drift between the two tabs' cones reads
   as a bug.
3. **Crossing math is per-sample first-hit.** `_pc_crossing_idx` returns the first
   grid index reaching T with `len(grid)` as the never-crossed sentinel (NaN never
   hits); per sample it is non-decreasing in T, so every percentile is too —
   `test_crossing_idx_monotone_in_threshold`. `_pc_idx_date` maps a percentile back
   to a grid date, `None` past the grid (rendered as past the horizon). The grid runs monthly
   from today to `_PC_HORIZON`. An entity whose catalogued steps cross before today
   is "already there" via `_pc_plan_crossing`, not the Monte Carlo. A *Date points
   at* selectbox (`pc_timing`, `_DC_TIMING_OPTIONS` verbatim) shifts the input
   series by `_dc_timing_shift(label, run_days)` before rows are built, exactly as
   the DC tab does — default is run-finished (capacity-online, or +30d for
   release, one click away); the fine print states which milestone the dates mean.

The US plan is the *Pacing plan* expander at the top of the tab (`_pc_render_plan_builder`,
open by default, `pc_ex_plan`). It separates the three things a pause can stop: its add-phase
buttons stand in columns by `_PC_PHASE_GROUPS` (*Compute buildup*: freeze buildup, freeze
training compute, cut, cap R&D share, reallocate; *Algorithmic research*: pause research; *Internal use of AI*:
ban AI in AI R&D, ban runaway RSI; *Training and overall pace*: cap capability, slow everything),
every kind in one (`test_plan_phases_carry_pace_and_compute_into_the_schedule`), each lever's
explanation in its button's help (`_PC_PHASE_HELP`). Only its buttons change it: the add-phase
buttons (`_pc_add_phase`) and the presets, and whatever they do lands as phases in the list, up to `_PC_WIN_MAX`. Each phase is
a row naming its kind, with only that kind's setting(s), its dates and an X
(`pc_win{i}_kind/pace/cut/share/rdshare/start/end/train/exp/agents/ban`, `_PC_PHASE_FIELDS`);
A cut, share cap or ban opens with no end, the others a year long. `_pc_phase_effect` reads only the kind's fields, so the others, kept at their defaults, do
nothing. There are no always-live rows above the phases: a lever outside a phase would change
the plan without a click and without showing in the list. A pacing phase runs the US at its own pace on
`_pc_paced_clock` from start to end, then hands it back; at 100% it sets no pace, so a
non-pacing phase leaves the pace alone, and the slowest wins where phases overlap
(`_pc_pace_plan`). A lone pacing phase that starts the plan and has no end (its end the last
month on offer, shown *No end*) is the plan's pace for good, `pace` with no windows, so a
pause reads as a pause; anything else is pace 1 plus windows. The pacing date is the earliest
phase's start (`_pc_first_phase_mo`, today with none, captioned in the box), and sets the
snapshot, the race bar and the from-pacing-start levers
(`test_phases_alone_set_the_pacing_date_and_fill_to_the_cap`,
`test_a_window_restarts_a_paused_us`, `test_a_pacing_window_slows_the_us_until_it_ends`). Each
pace change is drawn as a thin purple rule labelled "pause", "N× slower" or "no pacing"
(`_pc_pace_changes`, `_pc_pace_rule_label`) beside a dashed unpaced-US line; phase dates run to
`_PC_PAUSE_LAST_YM` (Dec 2035), so the bar China crosses moves (`_cc_cn_crossing_sim(us_path=…)` returns trained
and released paths; released trails trained by the ship lag, which reproduces the old capped
climb at 0). A phase's compute shares cut or move the compute behind US research while it
runs (`_pc_plan_levers`' `no_pace` false). It is not a clock: the Takeoff
run is rerun with `takeoff.simulate(compute_cut=…)` (`_tk_cut_path`, a month's ramp in and
out; `_tk_run_cut`, memoized per rerun by `_tk_run_cut_seeded`), twice, the second on coding
dates moved to where the cut run trains the same ECI (`_tk_cut_onset`; the inherited dates
are calendar dates from a projection that knows no cut, and a third pass moves them by days;
`test_a_cut_moves_coding_dates_to_the_same_capability`). The second pass stops a whole
number of years at least `_PC_CUT_RUN_PAST` past the chart's end, on one of the full run's
months (`_tk_finish(years=…)`): the simulation is causal, so those months are the full
run's (`test_a_cut_run_stopped_early_is_the_full_run_so_far`). The first pass cannot stop
early, since a coding date moved past the stop still ramps coding help before it; a
milestone's ECI is then the median over the draws reaching it inside the shortened run.
Under a research pause with China's breakthroughs on, China's takeoff then runs on that slowed
US and the US runs once more on its breakthroughs, as `_tk_run` does on the free one; there
the ones due during it land over the `tk_cn_jump_lag` after it ends, in the order China found
them (`_tk_inbound(pause=…)`;
`test_a_slowed_us_takes_china_breakthroughs_from_china_on_it`). The pass roughly doubles a
plan's US run (0.5-0.8 s to 1.4-3.1 s at 2,000 draws), so other plans keep the free run's.
`_pc_takeoff_us(cut=…)` hands that
run to the panel as `tk`, so the US line, milestones, paced clock (the two levers stack) and
China's follower run (`tk['run']` into `_cn_tk_run`) all read it, while the dotted no-lever
lines and `free` China stay on the uncut `tk_free`
(`test_an_rd_compute_cut_delays_every_us_milestone`). Off, no extra run happens and nothing
is drawn. The caption under it (`_pc_cut_plan_note`) quotes the nearest pacing plan,
`_pc_cut_equivalent`: the 5%-step pace and month count whose paced uncut median best tracks
the cut run's median ECI up to ultraintelligence
(`test_a_cut_reads_back_the_pacing_plan_that_makes_its_path`); compute changes whose median
path is no slower get "do not slow the US" instead. It offers no button to swap the plan in,
which would change the plan from a caption rather than the list.

A *Cap R&D share of compute* phase holds R&D to `pc_win{i}_share`% of a lab's total compute,
R&D being `pc_win{i}_rdshare`% of it today (default 66, pacing-ai.com's "today"; the sources
in `_PC_PHASE_HELP`), so every use keeps `_pc_share_kept` = share / rdshare, capped at 1: the
same span as a cut of rdshare / share, entered in AIFP's units as number inputs rather than
options (`test_a_share_cap_is_the_cut_it_implies`). Nothing else reads total compute.
A *Cut US R&D compute* phase divides every use by `pc_win{i}_cut` (`_PC_CUT_OPTIONS`); a
*Reallocate compute* phase's `pc_win{i}_train/exp/agents` (`_PC_USE_OPTIONS`, % of no-plan,
opening at 50/150/100, training moved to experiments) set the share each use keeps; a
value over 100 is compute moved in, and `_pc_compute_total_note` says what the three sum to
at Takeoff's training and experiment shares. Overlapping phases' shares multiply
(`_pc_cut_spans`), and `_pc_cut_schedule` hands Takeoff a tuple of `(start, end, kept)` spans
that `_tk_cut_path` turns into one log path per use for
`simulate(compute_cut=(years, {use: logs}))`; equal paths match a single cut exactly
(`test_a_cut_schedule_gives_each_use_its_own_path`,
`test_plan_phases_carry_pace_and_compute_into_the_schedule`). `pc_win_n` is no widget but the
count a kind's button (`_pc_add_phase`) raises and a row's X (`_pc_remove_phase`, later phases
moving up) lowers. Add a setting to a phase and it must join `_PC_DEFAULTS` and
`_PC_PHASE_FIELDS` (`_PC_RESET_KEYS` reads the latter). The preset buttons
(`_pc_plan_presets`, `_pc_apply_preset`) each add their phases to the end of the list, from
`_PC_PAUSE_DEFAULT_YM`, a phase with no end running to the last month on offer (a link's end past it, as that month counts down from today, reads as no end: `_pc_clamp_end`); a preset that
would pass `_PC_WIN_MAX` is disabled, with a caption saying why, since a greyed button alone
reads as a dead click; *Clear plan* empties the list, and once the plan does anything the box
draws it (`_pc_plan_fig`: one lane per group, each phase a bar labelled by `_pc_phase_label`,
x-axis ending at the projection range; `test_the_plan_builder_sets_phases_presets_and_compute_by_use`).
The compute race and the state-of-play capacities below do not move with the cut: they
count installed compute, which the cut puts to other uses rather than removes
(`test_an_rd_compute_cut_slows_the_us_and_quotes_a_pacing_plan`).
A rerun whose Pacing settings differ from the last one drawn (`_pc_loading_start`, the
`_PC_RESET_KEYS` values against `_pc_drawn`) pins a pill over the page that steps through
`_PC_LOADING_STEPS` (US rerun, China's takeoff, charts) and the dispatch clears; a rerun
that changes no setting draws none, so opening a section does not flash it
(`test_pacing_shows_a_loading_pill_only_when_its_settings_change`).
*Time bought* (`_pc_render_time_bought`, under the milestone table once the plan has a phase) reads the US alone, each Takeoff scenario with and without the plan: median dates, each scenario's own delay (`_pc_time_bought`; the median delay, not the gap between two medians, and *past* the chart's end where the plan's run never arrives) and the chance a milestone comes after `pc_tb_date`. `_pc_plan_when(today, shift)` gives the plan's dates with every phase moved `shift` months, by reading the plan helpers at a moved `today`; shift 0 is the panel's own slowed run (`_pc_slow_args`, shared with `_pc_render_us_pause`), so the table's dates are the milestone table's, and any other shift makes its own run under Takeoff's seed without going through the single-entry cut memo, which would evict the panel's run. `pc_tb_view` picks the chart: the not-yet share over time (no extra runs), or against the start date (`_PC_TB_SHIFTS`, one run per start, only when that view is open) the chance or the median time bought, with `_pc_even_odds_start` naming the latest start that keeps even odds. Dates past *Project through* read as never throughout (`test_time_bought_reads_the_plan_against_no_plan`, `test_time_bought_by_start_date_falls_as_the_plan_waits`, `test_time_bought_reads_delay_per_scenario_and_the_even_odds_start`). With an AI ban in the plan (`_pc_ai_rule`), a caption points the reader to the Ultraintelligence row: RSI is a capability test, and the ban mostly slows progress past it (`test_a_ban_on_ai_in_ai_rd_slows_the_us`).

A *Freeze training compute* phase has no setting but its dates: its kept shares are the marker `_PC_HOLD`, so it is a compute span to the labels and rules, `_tk_cut_path` leaves it out, and `_tk_cut_hold` hands `takeoff.simulate(train_hold=…)` one hold over all such phases; a fixed share would be wrong, since the freeze is each scenario's own compute growth since the start (`test_a_training_freeze_slows_the_us_and_deepens_a_ban`). *Freeze compute buildup* (`_PC_FREEZE`, `compute_freeze=`) and *Pause algorithmic research* (`_PC_RESEARCH`, `research_pause=`) are marker spans the same way, each opening for two years. The buildup freeze alone also moves the compute half: `_pc_buildup_clock` (the paced clock at pace 0 inside each freeze) is the time US installed compute, cluster capacity and the lead card read at, and `render_pacing` reads every US entity's race projection at it (`_pc_warp_traj`; a company is US when most of its sites are); the lead card's band is left out under a freeze, since its world has none (`test_a_buildup_freeze_holds_us_capacity_a_year_behind`, `test_a_compute_freeze_and_a_research_pause_each_slow_the_us`). Two or more levers read as "the plan" in the dotted line's name, the first card and the state-of-play header (`_pc_plan_levers`).

A *Cap capability* phase (`pc_win{i}_capeci`, `_PC_CAP_OPTIONS`) is the shared limit OpenAI proposed in perplexity, set in ECI: `_pc_cap_rule` makes one cap over its phases at the lowest level, `_pc_slow_args` makes it a gain over today's frontier, and the rerun applies it through `_tk_finish(cap=…)` (`docs/takeoff.md`). A cap phase opens now for two years, since the US passes a fixed level before the other kinds' default start; a US already past the level at the start holds where it stands, and level 0 is today's frontier. *How it lifts* (`pc_win{i}_lift`, `_PC_LIFT_OPTIONS`) ends it at once or raises it from the phase's end at a multiple of today's ECI pace; the rise reshapes the path only (`_tk_cap(rate=…)`), so its delay is a lower bound. China is not capped (`test_plan_phases_carry_pace_and_compute_into_the_schedule`, `test_a_capability_cap_holds_the_us_at_its_level`).

**Kinds of pause.** "Pause" in the literature almost never means a pace of 0%, which stops research, compute buildup and training at once. The presets (`_pc_plan_presets`, built from `_pc_phase`) each pause one thing for two years from now, so they compare (`_PC_PRESET_HELP`, `test_each_kind_of_pause_runs_and_the_full_stop_buys_most`): compute buildup, algorithmic research, internal AI use (no AI in AI R&D), all three, training past today's frontier (the cap most proposals ask for: FLI's 2023 letter, PauseAI, RSPs, OpenAI's perplexity limits), and a full stop (pace 0%, the upper bound). Half a year after they end, in the test suite's 400-draw run, the US stands at ECI ~254 (compute), ~256 (research), ~295 (internal AI use), ~206 (all three), ~281 (training cap) and ~194 (full stop).

A *Ban AI in AI R&D* phase (`pc_win{i}_ai`, `_PC_AI_OPTIONS`: 0 for all AI, else the highest ECI allowed) runs on the same rerun path: `_pc_ai_rule` makes one ban over its phases at the strictest level, and `_pc_render_us_pause` hands `takeoff.simulate(ai_limit=…)` that ECI as a gain over today's frontier (the simulator's unit). `_pc_phase_effect` gives the phase no pace, compute or review, so the rule reads the setting itself (`test_plan_phases_carry_pace_and_compute_into_the_schedule`, `test_a_ban_on_ai_in_ai_rd_slows_the_us`).
A *Ban runaway RSI* phase (`pc_win{i}_ban`, `_PC_BAN_OPTIONS`, review months as floats so a URL's 0.5 (*2 weeks*, Anthropic's voluntary 14 days) survives `_coerce_url_value`, opening at 1) runs on the same rerun path: `_pc_ban_rule` makes one ban from the first banning phase's start to the last one's end
(for good when that is the last month on offer) at the longest review, and
`takeoff.simulate(review=(start, months, end))` ends autopilot and holds every successor model
and fast batch finishing in that span for at least that much human review (1 month is today's
validation, which AI verification otherwise shrinks toward a day). `_pc_takeoff_us(cut,
review)` and `_tk_run_cut(run, cut, review)` take both, so the two stack; the labels
name whichever is on (`_pc_plan_levers`' `lever`: "US, no RSI ban", "At the RSI ban"). Measured Dec 2026, 2,000 samples, ban from Jul 2027: the ultraintelligence
median moves Aug 2028 to Sep 2028 at 2 weeks, Oct 2028 at 1 month, Dec 2028 at 2, Mar 2029
at 3 and Aug 2029 at 6: a review is a delay per step, not a cap on how big a step is. Caps on AI instances are not modeled
(`test_an_rsi_ban_slows_the_us_and_quotes_a_pacing_plan`,
`test_an_rsi_ban_delays_ultraintelligence_more_for_longer_reviews`).
An *Internal deployment lag* phase (`pc_win{i}_lag`, `_PC_LAG_OPTIONS`, 3-12 months, opening at 6, Larsen's 6-9) is the pacing-ai.com proposal, separate from the RSI ban: `_pc_lag_rule` makes one lag over its phases at the longest, and `takeoff.simulate(deploy_lag=(start, months, end))` gives research the help of the model as it stood `months` earlier while training keeps its cadence. The RSI ban looks like a lag but also starts the next run only once the reviewed model deploys and tests milestones on that model, so it buys far more: Dec 2026, 2,000 samples, two years from today, RSI moves 1.0 month under a 6-month lag against 8.0 under a 6-month review, ultraintelligence 3.5 against 8.9 (`test_a_deployment_lag_slows_the_us_less_than_an_rsi_ban`). Milestones and the US path China races read the newest model, used or not, so *Time bought* points at the Ultraintelligence row as it does for the AI R&D ban.

Anthropic's first waiting period ([post](https://www.anthropic.com/news/piloting-a-speed-limit), [policy](https://www.anthropic.com/document/model-8-waiting-period-policy), Dec 21 2026) is a 14-day version of this lag, not of the RSI ban's review per gain: Model 8 finished training Dec 3 and could not do capabilities research through Dec 16, while other models, people and Model 8's own further training carried on. Capabilities work was 0.3% of Model 8's compute-weighted use (95% CI 0.1-1.1%) against 12% (11-14%) in Model 7's first 14 days, excluding compute spent evaluating each model and training new versions. Model 8's ideas, RL tasks and data from the period stay out of frontier capabilities training afterwards; the bar on training on its math and science results was lifted when it ended. Anthropic may lengthen the wait for future models.
Crossing dates are percentiles over every sample, a never-crossed one counting as
past the window; under half crossing, the cards read *After <year>* with the share that
does and the breakdown is skipped. Which milestone the dates mean is in the crossing card's
hover (`test_pacing_slows_the_us_and_delays_china`). Pause-scenario tests set one phase at
0% with no end (`_plan` in `test_integration.py`) in `TestPacingTab._app`. The pacing date and `_pc_render_us_pause()` follow. The US path is the Takeoff tab's: `_pc_takeoff_us` reads `_tk_run`
(seeded, so it neither depends on nor shifts this tab's stream) and each sample follows one
Takeoff scenario's ECI path (`_pc_tk_interp`), the trained bar a ship lag ahead; the chart
marks when the paced US reaches automated coding and RSI (`us_ms`): each scenario's own
Takeoff date (`_pc_takeoff_us`'s `when`) run through the pacing clock, so unpaced they are
Takeoff's cards to the month, not where the path re-reaches that ECI, which lands early
wherever ECI is flat before the event (`test_unpaced_us_milestones_match_takeoff`; the coder is `coding_at` on both). Each mark sits at its median date and the median level, which both sides share, so a milestone's two marks are level (`test_milestone_marks_sit_at_the_shared_level`). Without a Takeoff run the compute-derived straight climb stands in. **China's path is China's takeoff** (`_pc_cn_takeoff_paths`, with a Takeoff run; the channel
sim below is the fallback without one): Takeoff's follower model (`_cn_tk_run`, section 5 of
`docs/takeoff.md`) under this panel's levers, put on the sim's grid and channel names by
`_pc_cn_on_grid`, so the cards, the *Why* breakdown, the state of play and the milestone table
read it unchanged. Each sample follows one of the US scenarios China's takeoff is twinned with
(`_cn_tk_rows`, at most `_CN_TK_DRAWS`), so its China shares that scenario's structural draws;
the US column therefore matches Takeoff's cards to within a month, not exactly
(`test_unpaced_us_milestones_match_takeoff`). Levers map as: the paced clock moves the teacher
(released) and the leak (algorithmic ECI); `pc_withhold` caps the teacher; the distillation
cut and the defense schedule scale distillation (`distill_scale`), the leak cut and the
schedule the leak by the month an idea left the US (`leak_scale`), so a cut fades over the
absorption window; software theft is a share of US algorithmic progress from its date plus
the one-off jump (`theft_jump`), weight theft a lift to the trained US (`weight_theft`); the
training band, `comp_slow`, `comp_dead` and the supply cuts bend China's training compute
(`compute_rate` → a log path), the compute mix its experiment compute (`experiment_offset`).
AI's speed-up is the model's own, so `pc_tk_follow` and `_pc_speedup_table`'s use here are
gone. Channels: own research at today's rate is *innovation*, what AI adds past it *AI
speed-up*; compute and own research are smoothed over one training-plus-validation cycle,
since models deploy in steps and a rate read at an instant would read 0 between them. Two
consequences the old sim did not have: every copying channel closes on the gap, so at the
crossing itself distillation and the leak read *Dried up* (tests read their average instead,
`test_the_leak_follows_the_us_ai_speed_up`, `test_methods_toggle_keeps_diffusion_running`);
and leaked or stolen ideas close on the US's *trained* frontier, so a release freeze stops
distillation but not them. With no lever moved the paced run is Takeoff's own (cached); with
one it reruns to the panel's horizon only (~5 s at production samples). Crossings count from
today on: before today a path is China's level today run back, which with stolen weights above
the US would "cross" on past dates. When half the samples are level before the
pacing starts the cards read *Before the pause* / *Already level* and the breakdown is left
out (`test_china_already_level_reads_so_not_a_negative_span`); a pause after *Project
through* reads *Pause after <year>* (`test_a_pause_after_the_horizon_says_so`). Channels run
back before today at their first half-year's rates, so rates read at a pause today are
today's (`test_rates_at_a_pause_today_are_todays`). The chart's caption says both lines are
best *trained* models, and China's start is its measured frontier. Under the chart a table dates automated coder, RSI and
ultraintelligence (Takeoff's `tk_ultra_eci`, via `_pc_takeoff_us`'s `ultra`) for both sides from `ms_years`, the same per-sample first
crossings the chart's marks take medians of (`test_milestone_table_dates_both_sides`, `test_milestone_table_follows_the_takeoff_threshold`); the chart's top sits `_PC_ECI_VIEW_PAST_ULTRA` above that level
(`test_speedup_multiplies_chinas_rate_and_is_its_own_channel`). It is capability-indexed and
unpaced: pacing slows the US, not what AI at a given ECI does for research. The pacing date and
the `_pc_capacity_at()` reading it implies are rendered by `render_pacing()`, not
by the panel, because the race below needs the same bar; the panel takes
`pause_d` and `caps` as arguments. The US pauses on that date, frozen at whatever
its compute-derived climb reached by then,
per sample (`us_pause_level` and the sim target are arrays — only the climb is
uncertain, the date is chosen). Phase dates are selectboxes over
months-from-today with `format_func` labelling each position with the date
(`_pc_add_months`, whole calendar months so no label repeats): they read as date
pickers while the stored value stays an int, which round-trips through the URL and
can never go stale the way the scenario cut-off *labels* can. With no phases the snapshot
and race read today, and `pc_withhold` is disabled and ignored
(`test_the_pacing_date_and_model_access_grey_out_with_no_pacing`). Presets and new phases
start at `_pc_pause_default_mo()`, the offset to `_PC_PAUSE_DEFAULT_YM` (Jul 2027) rather
than a hardcoded month count. The pause is on the
**run-finished** clock; the displayed date carries `timing_label`'s
offset (each side's own release lag on *Model release*). `_pc_capacity_at()` reads
it off the series shifted by one run, the clock the race's rows use by default, so
a paused US reaches its own bar by the pause month
(`test_paused_us_does_not_cross_its_own_bar_after_the_pause`). The US climb pace
still comes from the **sidebar-pooled US series**, so the networking selector moves
the bar, scaled by the China tab's US calibration (`_cc_rate_calibration`). Just above *Compute Thresholds* sits the *state of play* table (the panel hands its rows back through `state_out`), off
that same `_pc_capacity_at()` reading (the race's own `_pc_projection` at the pause
date, so the two sections cannot disagree) — three rows (US, China-accessible,
China domestic-only) of each side's
largest training run, frontier ECI (US = the sim's bar, China = its own sampled
paths at that date, the domestic row those paths less the compute the sites
abroad bought — `chan['compute'] - chan['compute_domestic']`, the same shadow term
the breakdown prices, so the two Chinese rows cannot disagree; floored at 0, since before
today plus the ship lag the channel runs back negative,
`test_domestic_only_never_reads_above_china_accessible`), the ECI→METR
p50/p80 horizons (capped at `_PC_METR_CAP_HRS`,
past which the bridge reads in centuries) and China's lag in months, taken off the
same US line the chart draws. It renders **before** the crossing bail, so a
projection range too narrow for a catch-up still describes the pause. A caption sensitivity reruns China's compute term
at the catalogued China-accessible pace (sites abroad) vs the export-control band.
The bar is the best model the US has *trained* by the pause: the Takeoff path (already
trained), or without one the released-frontier climb (from the blended US anchor's date, each path started across its spread) plus
the US trained-to-release lag of extra climb. The policy levers below (and their *Advanced* expander) draw in the sidebar, under *Policy levers* above *Compute settings*, through the `levers_box` slot `render_pacing` makes. The US level the distillation gap starts from is the US trend at China's
anchor date (`us_anchor_cn`), not the US's later best. Three scenario checkboxes plus a slowdown slider: `pc_withhold` (default off; label says "from pacing start") — a US
*release freeze from pause-run start*: nothing ships once the final run begins, so
distillation's teacher is the released frontier as of run start (`dist_teacher`, ~one
run's climb + ship lag below the bar); labs do ship during big runs, so this is a
policy assumption, not a pipeline fact — hence the label says freeze;
`pc_stop_dist` (default off) and `pc_cut_remote` (0–100%, default 0) — cut the
distillation channel at today (`t_dist_stop` in `_cc_cn_crossing_sim`) to `dist_keep` of
its rate, set by `pc_dist_cut` (share of harvested data stopped, default 95%) through
`_pc_dist_keep`: ~25% less per 10× less data (IFP), so only 100% stops it
(`test_distillation_keeps_a_quarter_less_per_tenfold_data_cut`); and cut remote
compute as a *level setback* (`comp_dead`): at 100% China's largest run falls back to its
biggest domestic cluster, the compute term is dead until the domestic buildout regrows
the lost OOMs at its catalogued pace, domestic band thereafter (also suppresses the
China-accessible sensitivity, whose premise it removes). A part cut of share s leaves each
run the larger of (1 − s) of what it used abroad and its domestic cluster: the setback is
min(−log10(1 − s), gap to domestic), dead until whichever regains the old level first (the
rest abroad at `g_mid`, or domestic at its pace), and only a run that fell to domestic
moves to the domestic band, keeping its place in it (`comp_slow`'s third entry). So the
crossing stops responding once the cut exceeds the gap, by design: the race reads the
largest run, and a deeper cut then costs only total compute, which the mix
(`remote_share`) and the lead card take in proportion
(`test_part_remote_cut_sets_back_less_than_a_full_one`). The pace band deliberately
stays on the default compute band — it is shared with the CC crossing.
Beside them, `pc_duv_ban` and `pc_duv_service` (default off) compound the CTS-derived
DUVi import and servicing cuts into it (see *lithography ceiling* above), as do
`pc_cut_smuggling` and `pc_cut_legal` (each 0–100% of its channel) and `pc_hbm` (IFP's foreign-HBM controls,
`_PC_HBM_CUT` = 9% of domestic output), from their own *Advanced* dates
(`pc_smug_when` / `pc_legal_when` / `pc_hbm_when`, default *Now*): `_cn_src_channel_cut`
reads the China tab's compute mix (`_cn_src_projection`) for the share of China's in-China
compute growth that channel supplies to the horizon
(`test_smuggling_and_legal_sales_levers_stack_on_the_slowdown`). Beside the legal and
smuggling levers, `pc_legal_growth` / `pc_smug_growth` (0–100%, defaults 25% and 45%, the
rates of CTS's stored no-new-controls path) set how fast each channel's chip count grows
past 2027 (each chip ×1.37/yr regardless); another value tilts the stored flows
(`_cn_src_projection`). They are a
forecast, not a lever: they enter `_pc_china_compute`'s `mix` and every no-lever comparison
(`_cn_src_growth_kw`), so they size what a lever removes without counting as one; China
tab and `_cn_tk_calibration` read the defaults. Moving them off the default moves China's
takeoff through `_cn_src_compute_ratio`, whose base is the default projection
(`test_chip_count_growth_moves_only_its_own_channel`,
`test_levers_cut_the_growing_channels_by_their_own_share`,
`test_chip_growth_sliders_move_the_mix_with_and_without_levers`). Under *Advanced* (*Any other slowdown*), `pc_dom_slow` (0–90%, default 0) slows China's *own* buildout further, for whatever the chip levers don't cover —
equipment/fab controls rather than access controls. The cut comes off the **domestic
component** of each band, not the band itself: `g_hi_eff -= g_dom_hi·p`, likewise for
`lo`, so the export-control band keeps whatever access abroad adds on top while a run
already confined to domestic clusters (remote cut on) takes the cut in full, and the
two levers stack instead of one subsuming the other. `g_dom` is slowed too, so the
remote cut's setback takes proportionally longer to regrow, and the breakdown's
`comp_shadow` cap falls with it. Without a catalogued domestic pace to decompose
against, the whole band scales by `1−p`.
An *Advanced* expander dates the two cuts (`pc_dist_when` / `pc_remote_when`,
`_pc_when_options` month labels — strings, so they round-trip through the URL and
reset to a constant `Now` = the lever alone; a stale label is dropped). Sliders are `disabled` without their lever. It also carries
`pc_cn_run` (2–12 months, min = the bar's own run length, default = it): China need
not match the length the bar was set at. A longer run is a one-off **level** move,
never a faster rate — ×(L/L_us) compute into one model, worth `a_partial` per ×10 —
paid for with L−L_us months of wall clock, so China's whole deliverable path lifts by
`cn_gain` and shifts right by `cn_extra`. The organic sim is untouched (algorithmic
channels don't speed up because a run is longer); the lift is applied by re-reading
the *same* sampled paths against a bar lowered by `cn_gain` via `_pc_cross_years`,
which must reproduce the sim's own interpolated crossings exactly — that pairing is
what makes the stated net free of MC noise. Live, it is a U-curve: 3–6 months' stretch
beats matching (copying has dried up near the crossing, so a level lift is worth more
months than it costs), but China's automated climb is fast enough that a year's run loses
more than its lift (`test_chinese_run_length_trades_compute_against_wall_clock`).
A dated remote cut
must not slow the years *before* it: the band stays on the export-control default
until the cut and `comp_slow=(t_cut, a_partial·g_domestic)` takes over after, while
the setback is sized at the cut date (today's OOM gap widened by `(g_mid − g_dom)`
per year of lead, so it grows with the delay only while clusters abroad outgrow domestic
ones), and a later cut is never worse for China
overall. A full cut *at* today keeps the old global band cap instead. Above the milestone table under the chart
sits an `st.warning` that it assumes ~SL5 secure weights, shown while `pc_theft_weights` is
off. *US software reaching China* is one channel, `diffusion`, its breakdown row *US software,
leaked or stolen*, cut two ways (both sliders default 0). `pc_theft_share` is the share of US
research stolen from `pc_theft_when`: China jumps by that share of the gap today's ~0.8 OOM run
gap does not explain, plus `a_partial`·log10 of the training compute `pc_theft_realloc` (2.5x,
`_PC_THEFT_REALLOC`) frees, then on the stolen share moves at the faster of its own algorithmic
channels and the US's ECI/yr times its software share (`theft_soft` in the sim). `pc_leak_cut`
stops that share of the open leak (papers, talent; ~34% of US software progress today, stashed
as `_pc_leak_share` for its help) from `pc_leak_when`, fading over `pc_leak_absorb` years
(default `_CC_DIFF_ABSORB_YRS`) to the share left (`test_methods_toggle_keeps_diffusion_running`).
The leak runs on the share not stolen, so it greys out at 100% stolen
(`test_theft_levers_speed_china_and_lift_the_sl5_caveat`, `test_theft_only_ever_helps_china`,
`test_stolen_software_lands_with_the_leak`). `pc_theft_weights` lifts China to the US trained level
at `pc_wt_when`, once or monthly (`pc_wt_mode`), in its own *Theft* row; §10 of
`CHINA_COMPUTE_JUDGMENTS.md`. The leak also follows the US: at each
year it is the paced US's ECI/yr on the Takeoff path (AI speed-up included) over today's
trend, times the share the leak lets through, averaged over that same absorption window
(`_pc_diff_flow`, passed as `diff_flow`; the pace alone without a Takeoff run), so a pause
dries it up with the lever off, the two never stack, and a speeding US leaks faster
(`test_the_leak_follows_the_us_ai_speed_up`)
(`test_a_pause_dries_up_diffusion_without_the_leak_lever`). `pc_sec_sched` (*Defenses tighten over time*, default off) multiplies
distillation, the leak and the share stolen by `_pc_sec_keep`: a six-month sprint removes `pc_sec_sprint`% (50),
then the rest halves every `pc_sec_halve` years (1); `pc_sec_on` limits it to distillation or US software
(`test_defenses_can_cover_software_theft`). `pc_vendor_cut` (*Stop US data vendors selling to
Chinese labs*, default off) multiplies the leak by `_pc_vendor_keep` from `pc_vendor_when`:
`pc_vendor_share`% (25) gone, returning linearly over `pc_vendor_replace` years (1.5); it
greys out when the leak is fully cut or fully stolen (`test_a_vendor_cutoff_only_ever_slows_china`;
judgment in `CHINA_COMPUTE_JUDGMENTS.md` §15).
`_pc_diff_flow` integrates it month by month over the absorption window
(`test_defenses_that_tighten_only_ever_slow_china`; judgment in `CHINA_COMPUTE_JUDGMENTS.md` §9). Each lever's state in
words (distillation teacher, cut dates, compute band) sits in the "these settings"
hover under the table. The panel adds **no release-queue
wait** (unlike the CC 161 section — a queue delays both sides alike); dates follow the
sidebar's *Date points at* (`off_us`, `off_us_rel`, `off_cn`; see *Trained-to-release
lags* in `docs/conventions.md`); the
chart (actual points included) rides the same clock, x-axis titled by milestone.
The four crossing cards (date, the share of samples crossing by *Project through* (`_pc_crossing_stats`'s `share_x`, a sample level by the pacing start counted), time to surpass, and the US lead in total installed compute at the crossing or the horizon's end, `_pc_compute_lead`, the ratio table's own installed reading: `_pc_us_installed` over `_pc_cn_installed`, so only the chip and remote-access levers, the chip-growth sliders and the crossing date move it, `test_compute_lead_reads_china_from_its_compute_mix`, `test_compute_lead_moves_once_per_lever`, `test_compute_lead_is_the_us_over_china_from_one_world`; its delta is an 80% range at that date, `_pc_compute_lead_band`: drawn CTS output, the mix's domestic and smuggled stocks and the US split, legal sales and remote access central, under its own seed with the generator's state put back so the crossing draws do not move, `test_compute_lead_band_brackets_the_card_and_moves_no_draw`; `test_crossing_cards_sit_above_the_milestone_table`) sit above the SL5 warning and the milestone table, the pacing settings in the first card's hover; the panel ends with `_pc_render_why()`, *Why this US-China gap?*: each source's ECI/yr at the pause,
its average from the pause to the crossing, and at the crossing (`_pc_rate_at`), then a row
turning each total into months to close the gap; the average's months are the actual
catch-up, net of China's release lag `cn_ship_lag` as the card nets it (`test_why_table_nets_out_the_cards_china_lag`). Each source's average is its own median post-pause ECI over
the span; the medians fall short of the median run's gap, and an *Other* row
(`_PC_WHY_OTHER`) carries the difference so rows add to the total. Distillation reads
"Blocked" at the crossing when withholding or the stop lever has dried it up. The compute
split (`comp_shadow`, a domestic-only counterfactual) has no rate of its own, so the
measured compute rate shows once, on the first compute row
(`test_why_states_the_gap_and_the_slowing_rate`, `test_why_breakdown_tracks_the_sliders`).
Under it, drawn with or without a crossing (`test_compute_ratios_show_without_a_crossing`), `_pc_render_compute_ratios()` (*largest run, trained and trainable*: US clusters keep growing at `g_us` while its largest trained run grows at `pace` of that, frozen if paused; the gap is an overhang row) charts and tabulates how far ahead the US is
(US ÷ China, log axis, to *Project through*): largest trainable run (cluster capacity,
`_pc_capacity_at`, read for today and the pause off one projection via `also=`) for China's
usable run and its domestic clusters, against a US run frozen at the pause; and total
installed compute in millions of H100e. The US is its central share of the world outside
China (`_pc_us_installed`), the world being the Data Centers identity (`_wc_stocks`: Epoch's
end-2025 chip-sales total plus CTS's US-and-allied output, counted two months after it is made, and China's domestic output since)
less China's in-China stock under the same `mix`, still installing through the pause. So
a smuggling or legal-sales cut keeps those chips in the world outside China and the US gains
its share of them, while a domestic cut, which removes chips from the world, leaves the US
alone. China is
its compute mix under `mix` (`_pc_cn_installed`: domestic + legal + smuggled + remote from
`_cn_src_with_policy`), so every lever moves it exactly once through the mix and none
through the sim's `dom_keep`/`sup`, which stay in the crossing only. The in-China and
remote series are each log-linear between Dec-31 stocks. Past CTS's last year (2030) the
mix itself runs on to 2035 (`_cn_src_extended`: domestic output with the lithography
ceiling, the US-chip channels with US-and-allied output; judgment §6), under the same
levers, so *Project through* never extrapolates a stock at 2030's own growth. The remote stock loses `remote_share` of itself at the
`remote_cut` date rather than year-end. `pc_dom_slow` now slows domestic output's growth from next year
(`dom_cut`), not the whole mainland's world-share rate. Dashed lines and a last table column
give the same date with no compute levers (the mix at the chip-growth sliders only). The table (`Compares` column)
gives one row per comparison, each cell both values then the ratio, columns dated by the
pacing start and the crossing card's date (end of *Project through* when China does not catch up; no pacing, a bare date); no caption sits under it. Capacity is not the China
tab's ~50× *actual-run* gap (`test_compute_ratios_show_what_the_compute_levers_cost_china`). Under it, `_pc_render_compute_mix()` stacks China's installed compute by source
(the China tab's mix) under these levers, `_cn_src_with_policy`, against the no-lever
total (`test_compute_mix_shows_what_the_chip_levers_remove`); a caption links its sources
to the China tab's `_CC_SOURCES_HEAD` section, the anchor from `_heading_anchor`
(`test_crossing_cards_sit_above_the_milestone_table`).
Note for tests: this table renders *after* the race table, so address
the race table by its columns (`TestPacingTab._entities`), never by position.
China
races the paused frontier in an ECI chart (US kink + fan + crossing diamond); the
paused stock stays distillable while a gap remains, then China runs on its
indigenous band plus its export-control-bound compute term. The *US (actual)* line is the running max of US releases (at training date) and, under the *Known internal models* toggle (`pc_internal`, default on), Anthropic's and OpenAI's internal models at first internal use; it feeds the drawn US line China's hovers read and the snapshot's *Behind the US* (`_pc_internal_pts`, releases at release less the US lag), while the rate calibration and distillation teacher stay on releases (`test_internal_models_join_the_race_charts_us_line_by_default`). The dashed US climb is drawn from the last point on that line, not the sim's first month at China's anchor, its months starting after that point, so it joins the actual line and never runs back in time (`test_the_us_climb_starts_on_the_last_us_release`). Projections are dashed; the dotted *US, no pacing* and *China if the US kept going*
are the counterfactuals, drawn only where the settings move a country off them, China's
from the same sim and draws with the US unpaced and every lever off
(`test_the_dotted_lines_show_only_what_the_settings_changed`). The gap between the US and China lines is read off the page's gap bars (`_gap_hover`, `docs/conventions.md`), vertical in ECI and horizontal in time; the projected lines carry no tooltip of their own, so the bars are the hover. A *Project through*
dropdown (`pc_end_year`, options 2027–2035, default 2031) sets the crossing-search horizon and — like every
other tab's *Project through* — the x-axis of **both** charts: the timeline runs to the
grid end (+120d pad) instead of auto-fitting to content, and the pause panel takes
`horizon=` (sim `horizon_yrs` from China's anchor, floored at 1yr) so its fan ends on the
year the P(cross by …) column is quoted for.

*What compute buys* (`pc_payoff`, under *Advanced*) sets the catch-up's ECI per 10×
training compute (`_pc_compute_payoff`): our frontier-grade fit (~7.4), IFP's 10.8 months
of US progress (~15.5 at the US's 17.2 ECI/yr), or their mean, the default. `_pc_payoff_fit`
gives the sim and the control's help the same fit and US rate
(`test_payoff_help_reads_the_live_fit`). Channels are rescaled to China's observed
slope, so it moves what the chip levers buy, not the no-lever crossing
(`test_compute_payoff_default_is_the_mean_of_ours_and_ifps`).

Guarded by `TestPacing` (unit) and `TestPacingTab` (integration).
