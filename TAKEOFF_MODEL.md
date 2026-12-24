# Research feedback from today through takeoff

Version: `<!--=version-->takeoff-v32-followers<!--/-->`. Checkpoint `6e22ad2` preserves the earlier explorer. These are scenario forecasts with
explicit proxy calibration, not statistically identified probabilities.

Every number the model, its defaults or its data produce sits between HTML comment marks naming it,
computed by `tracker/models/takeoff_numbers.py` as of <!--=as_of-->2026-12-24<!--/-->: `python check_takeoff_numbers.py`
checks them and `--write` refreshes them (`test_takeoff_numbers.py`). Simulated ones are the app's
default run (seed <!--=seed-->42<!--/-->, <!--=scenarios-->1,000<!--/--> scenarios); medians are given as months.

## Today, coding automation, and existing assistance

Every simulation starts today and runs to December 31 of `_TK_SIM_END_YEAR` (<!--=sim_end_year-->2040<!--/-->); the
calendar horizon (`tk_end_year`, default <!--=d.end_year-->2030<!--/-->) only crops the charts. The exact final RSI samples remain the coding-automation dates,
including weights, conditioning, penalty, clock, past dates, and the late tail — with
the AL5 card's weight set to zero, since full autonomy is not a coding milestone.
They no longer shift an otherwise identical post-coding simulation forward in time.

Research is partially automated today. Initial human-hour shares (calibrated below),
coding automation (<!--=d.coding_today-->70<!--/-->%), and the software progress rate behind the public ECI line
(one doubling per <!--=m.software_months-->8.4<!--/--> months, Epoch's pretraining estimate, 95% CI 4.5–14.3, applied
to all of algorithms' share) are assumptions: ECI fixes only algorithms' points a year, not how many doublings they are.
Today's rate is that one sped up until modeled ECI growth equals `tk_eci_today`, by
default the trained US frontier's smoothed climb at its latest model (`_TK_ECI_TODAY`,
read live; the math section shows it and the doubling it implies); it already includes
existing AI assistance. One full cycle (training plus validation, <!--=cycle_months-->4<!--/-->
months) of undeployed discoveries initializes both the actual and same-compute reference
pipelines, the steady state, so the next model ships at today's pace. Fast gains ship within a
month, so today's model already carries their share of all but the latest month of that backlog;
only that month waits for the fast channel. Those discoveries must
still pass validation; the model does not invent a pre-today trajectory.

For future RSI dates, remaining coding hours decline smoothly from the assumed current
share to 5% at the coding milestone. This supplies an incremental coding-productivity
channel. Endogenous coding gains and this ramp overlap, so the model uses their maximum,
not their product. Past coding dates are already satisfied, with existing assistance
normalized into today's baseline. Never-arriving coding dates still have research paths.
RSI requires the coding date to have arrived, or a deployed model at ECI <!--=d.ultra_eci-->250<!--/-->: a model at
ultraintelligence has automated coding whatever the inherited date says. This anchoring
constraint is not a joint statistical fit of coding and research capabilities.

The RSI tab's coding dates and this model's research-direction curves read the same
underlying progress, so a late coding date should go with a scenario slow to hand direction
over. The app runs the model once, ranks scenarios by the month direction would first be
under the RSI bar with coding no gate (`direction_ready`; never-ready ones by capability
four years out), reassigns the coding dates along that ranking through a Gaussian copula
(correlation <!--=d.coding_pairing-->0.9<!--/--> by default, a judgment), and runs again. Only the pairing changes; the dates' distribution is the RSI tab's exactly.

## Fast and slow feedback

Research combines labor and experiment compute through a CES mean (`substitution`, default
<!--=d.substitution-->-0.2<!--/-->, elasticity <!--=elasticity-->0.83<!--/--> as in Erdil et al.'s chess estimate and Davidson's illustration, under
which unlimited labor at most multiplies output about <!--=ces_cap-->32<!--/-->x; -0.5 caps it at 4x, -1 at 2x),
multiplies by research quality, and discounts increasingly difficult discoveries. Agents,
experiments, and training have disjoint shares of one growing compute budget.

A better model does more research per unit of inference compute, through fewer tokens per
task or cheaper ones: AI's speed on the work it has taken over is multiplied by the deployed
model's effective training compute (vs today's) to the power `speed_slope` (default
<!--=d.speed_slope-->0.7<!--/-->, drawn per scenario). That is Trammell & Carey's ε_P (*Scaling for Performance*,
Epoch, Dec 2026), 0.71 from how far open models are trained past the loss-minimizing size and
roughly 0.25–1 across their methods, for pretraining alone. It covers better algorithms and more
training compute alike, so `ai_copies`, a further power on algorithmic efficiency alone, is
<!--=d.ai_copies-->0<!--/--> in the app (the model file keeps <!--=m.ai_copies-->1<!--/-->); both on would count algorithms twice. Since
only AI's share speeds up, this and the compute channel below add <!--=copies_labor_pct-->3.2<!--/-->% a year to
research labor today (people at <!--=human_share-->47<!--/-->% of the work, AI <!--=d.ai_speed-->30<!--/-->x faster, a year of algorithms
and compute making AI <!--=ai_speedup_yearly-->6.5<!--/-->x as fast), <!--=copies_over_coding_pct-->1.6<!--/-->% on top of coding at the default uplift
and coding fit, whose K^(1 - theta) already speeds AI's share; it counts in full once autopilot
takes over at RSI. The staff survey's coding fit is netted of it, and the experiment calibration
credits it before research judgment. With AI's work held fixed (power 0) the ultraintelligence
median is <!--=ab.work_fixed.ultra-->Aug 2028<!--/--> (against <!--=ultra-->Aug 2028<!--/-->) and <!--=ab.work_fixed.s3-->80<!--/-->% of scenarios make 3 years of
progress in RSI's first year (against <!--=s3-->82<!--/-->%). At 0.25 and 1, the ends of their range, the median
is <!--=ab.work_low.ultra-->Aug 2028<!--/--> and <!--=ab.work_high.ultra-->Aug 2028<!--/-->, and <!--=ab.work_low.s10-->39<!--/-->% and <!--=ab.work_high.s10-->44<!--/-->% make 10 years.

Labor speeds up as the human share h of research hours falls, by Amdahl's law:
(h0 + (1 - h0)/s) / (h + (1 - h)/s), with s = `ai_speed` (default <!--=d.ai_speed-->30<!--/-->x) and h0 today's
share, through the same transfer discount as coding and judgment. RSI is where h is
lowest, so it is where this term is largest.
AI coding's gain K is split by `human_uplift` theta (default <!--=d.human_uplift-->0.75<!--/-->, drawn per scenario,
logit-normal, 90% within <!--=uplift_lo-->0.35<!--/-->-<!--=uplift_hi-->0.94<!--/-->; a judgment, Peter, Nov 18 2026: the staff survey needs a
steep coding slope at lower uplift, <!--=coding_fit_half-->1.48<!--/--> at 0.5): K^theta multiplies labor directly, speeding the hours
people still do, and K^(1 - theta) multiplies s inside the Amdahl term. At 1 every hour
speeds up alike (the earlier model); at 0 the gain stays under Amdahl's bound
(`test_human_uplift_one_is_the_old_labor_equation_and_zero_slows_milestones`). The
calibration reads coding through the same split: the coding elasticity is the one slope at
which the evidence window's coding labor multiple, K^theta (1 - T + T A) over the same
without coding, averaged over quantiles of the theta draws, matches what the uplift-1 fit
gives (<!--=coding_fit_one-->0.91<!--/-->; <!--=d.coding_slope-->1.17<!--/--> at the default <!--=d.human_uplift-->0.75<!--/-->, `test_coding_fit_follows_uplift`), and the experiment
calibration's labor term is that average
(`test_calibration_reads_coding_through_the_uplift_draws`). Human review
held back deliberately for safety is a separate policy scenario (Pacing's ban), not this.

Compute growth comes from the Data Centers tab by default: each draw takes one sampled US
largest-training-run trajectory (recorded steps, catalogued plans under slip, then the
fitted trend) averaged over a fixed five years, whatever the chart horizon. Off, it is the
flat `compute_growth`, for the projection only: today's trend stays read at the Data Centers fit. From the end of <!--=compute_slow_year-->2029<!--/-->, when the largest site's cost on the projected
trend outruns what lab revenue (Revenue tab) and
hyperscaler capex can fund, compute keeps `compute_slowdown`% (default <!--=d.compute_slowdown-->50<!--/-->) of its log growth,
today's <!--=hist_compute_x-->2.8<!--/-->× a year becoming <!--=slow_compute_x-->1.7<!--/-->×. That is an assumption: no published estimate gives the later rate. From each scenario's own RSI
date, `rsi_compute_boost` (default <!--=d.rsi_compute_boost-->2<!--/-->) multiplies its log compute growth, standing in for AI
speeding chip design, fabs and spending: Forethought's chip-technology and chip-production
feedback loops. It waits <!--=d.rsi_compute_delay-->18<!--/--> months (a chip generation, a fab's build) and ramps in over
<!--=d.rsi_compute_ramp-->12<!--/--> months; the frozen-AI reference never gets it. The size is an assumption. With the delay the
ultraintelligence median is <!--=ultra-->Aug 2028<!--/-->, and <!--=ab.boost_1x.ultra-->Aug 2028<!--/--> with no boost; with no delay it is
<!--=ab.boost_now.ultra-->Aug 2028<!--/-->, since scale-dependent gains
then wait less. The
other research inputs keep their own growth, so research inputs slow by compute's share.

Research judgment is gated by who directs research: people still in the direction stage
keep today's judgment, and AI judgment (rising with capability, uncapped) applies to the
rest, so quality = h_dir + (1 - h_dir) x AI judgment. Ungated, judgment compounding with
capability drove takeoff whether or not people had left; gated, it takes over as
research direction is handed off, which is RSI.

**Trend by type of work.** The automation index gives one trend for all work. Anthropic's split by
task type (`anthropic_automation_by_type.csv`, April to October 2026) gives each activity its own AL4
line, drawn from its fit's uncertainty, with AL5 trailing by the same drawn gap; there, deciding
trails and every type climbs more slowly than the index. By default (`tk_stage_trend`, *weighing both
speeds*) each scenario takes one of two speeds:
the index's, where one shift a day, common to every type, keeps their average at the index's share,
or each type's own rate. The odds start at `tk_index_speed_prior` (<!--=d.index_speed_prior-->50<!--/-->%) and are updated by how well each
speed forecasts October from July in two readings: the split's tasks, and whole workstreams by fifth from
crispest to fuzziest (`anthropic_automation_by_fuzziness.csv`). A reading's evidence is its mean miss in
log-odds, normal, with its groups' scatter plus a shock they share (drawn apart for each reading; one
half-normal scale, 0.5, a judgment) integrated out. Tasks favor their own rates, workstreams the index's.
The default's median RSI is <!--=rsi-->Mar 2028<!--/--> and ultraintelligence <!--=ultra-->Aug 2028<!--/-->. One trend for all work gives
<!--=ab.one_trend.rsi-->Jan 2028<!--/--> and <!--=ab.one_trend.ultra-->Aug 2028<!--/-->; the index's speed alone <!--=ab.split_scaled.rsi-->Feb 2028<!--/--> and
<!--=ab.split_scaled.ultra-->Aug 2028<!--/-->; own rates alone <!--=ab.split_own.rsi-->Apr 2028<!--/--> and <!--=ab.split_own.ultra-->Aug 2028<!--/-->.

Two settings tie that handoff to judgment. `judgment_today` (default <!--=d.judgment_today-->1<!--/-->) is AI judgment against
people's today, L, so quality = (h_dir + (1 - h_dir) L J) / (h_dir0 + (1 - h_dir0) L), with J
AI judgment over today's AI's: today's quality stays 1 and the calibrated pace is untouched,
and L only changes what each share handed over buys. The default counts AI and people alike;
benchmark readings that AI already out-judges experts (TasteVal's 4.9x compute multiplier)
are not taken as a level. `direction_adoption` (k, default <!--=d.direction_adoption-->0.5<!--/-->) moves research direction
along its human-hours curve J^k times as fast, so labs delegate sooner as AI judgment grows:
at k = 0.5 and 4x today's judgment the stage halves twice as fast. J is a function of capability, so
RSI is still a capability threshold, only a lower one. Nothing measures k. At 0 the median
RSI is <!--=ab.no_adoption.rsi-->Aug 2028<!--/--> (against <!--=rsi-->Mar 2028<!--/-->) and ultraintelligence <!--=ab.no_adoption.ultra-->Sep 2028<!--/--> (against <!--=ultra-->Aug 2028<!--/-->): handing direction over
buys research only as fast as AI judgment grows, so the RSI date is mostly a marker of the
takeoff, not what paces it. L of 0.75 or 1.5 puts the ultraintelligence median at <!--=ab.judgment_low.ultra-->Aug 2028<!--/--> or
<!--=ab.judgment_high.ultra-->Jul 2028<!--/-->.

Difficulty is set from the returns to research r (the tab's control, default <!--=d.returns-->1<!--/-->): difficulty = <!--=d.parallelization-->0.5<!--/--> / r, the semi-endogenous relation
in which each doubling of cumulative effort buys r doublings of efficiency at the default
input exponent of <!--=d.parallelization-->0.5<!--/-->. It is held there so the parallelization setting changes only how
much extra input buys, not how fast ideas get harder. Today's pace has held steady while
compute grew at its historical rate (the data-center series' own fit, <!--=hist_compute_x-->2.8<!--/-->x/yr). Two other
inputs are explicit. Human research staff grow <!--=d.hiring_growth-->100<!--/-->% a year until a scenario's RSI (the app's
default, a research-staff reading of the S-1's ~170% headcount growth; the model file keeps <!--=m.hiring_growth-->30<!--/-->%) (and
change <!--=d.staff_after_rsi-->-30<!--/-->% a year after); more staff finish the share of work people still do sooner, so
they matter until autopilot and not after. Experiment compute grows at a fixed share of the
frontier's log growth, fitted so labor and experiments together hold today's pace steady
with AI frozen, slowing in step after <!--=compute_slow_year-->2029<!--/-->. Each r implies one share, which moves with
today's measured pace and falls as r rises, to a floor of zero, where the frozen-AI pace accelerates.
The fit targets a share of today's pace: with AI frozen, research slows toward it. The app
(`frozen_from_history`; the model file keeps 1) reads it from 2024-25, when AI help was still
small: the software part of the trained US frontier's pace in Jan 2025 over today's, plus that
pace's acceleration from Jul 2024 to Jul 2025 over how fast ideas get harder today (difficulty
times today's software rate), clipped to 0.05-2. 2024-25's pace was slowing, so the share is
lower where r is high, since there inputs held less of the slowdown back. Anthropic's AI R&D
Risk Update (Dec 2026) likewise expects progress without AI to slow back toward historical
rates. Off, each scenario draws its share between `frozen_pace_low` and `_high` (0.46-1).

Difficulty reads a lab's own stock S, so a lab that discovers less under a policy finds its next
ideas easier: the give-back. Each scenario draws the share k it keeps: 1, 0.4 or 0.2 in 50, 30
and 20% of scenarios (`giveback_kept`, `_b`, `_c` and their weights). While behind (S < S_ref), a
policy run from its start pays penalty k P(S) + (1 - k) P(S_ref), S_ref the paired no-policy run's
stock that month, and the research a step buys moves by the same amount; a run ahead pays P(S). The
no-policy path is unchanged.
Measured growth is about 3x a year (OpenAI's disclosed compute, 0.2, 0.6 and 1.9 GW over
2023–25; Epoch puts final training runs near a tenth of its R&D compute). Forethought's r counts researcher effort alone, so its figures (Eth & Davidson 1–4, or
0.5–2 with hardware fixed; Davidson & Houlden 1.2) do not transfer one-for-one.

Discoveries are measured in log fixed-quality algorithmic efficiency. By the app's default, <!--=d.fast_share-->60<!--/-->%
can be delivered through fast improvements (tooling, kernels, and small updates) and <!--=slow_share-->40<!--/-->%
through successor training (the model file keeps <!--=m.fast_share-->25<!--/-->% fast); each scenario draws its own share around that setting. The split is an assumption about deployable efficiency gains,
not a claim that all tooling improvements translate into compute savings. It sums to 100%,
and an improvement never appears in both channels.

Cycles speed up with AI (default on): a model's validation shrinks with the share of
verification AI does (to about a day on autopilot), and each new training run shortens when
capability grows faster than today, by today's growth rate over the current one, since a
run should not outlast the time better methods take to beat it. Shorter runs train on less
compute, which the adoption rule weighs. Off, the ultraintelligence median is <!--=ab.no_serial.ultra-->Aug 2028<!--/--> (against
<!--=ultra-->Aug 2028<!--/-->) and the share making 10 years of progress in RSI's first
year <!--=ab.no_serial.s10-->40<!--/-->% (against <!--=s10-->42<!--/-->%).
Labs re-split the compute not used for training between running AI researchers and
experiments as AI changes what each is worth, following the labor-compute mean's
first-order condition from today's split (on by default). Today's agent share is <!--=agent_share-->6.3<!--/-->% at the
median, the geometric mean of OpenAI's measured 2% of research compute (Nov 2026) and the
20% assumed before, drawn per scenario (logit-normal in the non-training pool, 80% about
<!--=agent_lo-->1.7<!--/-->–<!--=agent_hi-->19<!--/-->%). Each scenario's labor and experiment inputs are normalized at its own split, so
today's pace is the calibrated one at any split and the share acts only through re-splitting:
at 2% and 20% the ultraintelligence median is <!--=ab.agents_2.ultra-->Aug 2028<!--/--> and <!--=ab.agents_20.ultra-->Aug 2028<!--/-->. With AI labor abundant and the two
complements, the agents' share falls to about <!--=agent_share_2030-->0.8<!--/-->% by 2030 at the median. Re-splitting moves
little (the share making 10 years of progress in RSI's first year is <!--=ab.no_resplit.s10-->41<!--/-->% without it, <!--=s10-->42<!--/-->% with),
because experiments already hold most of the pool while training keeps its own. A scenario's software ceiling is also tied to its returns to research (correlation
<!--=d.ceiling_returns_corr-->0.5<!--/-->): a nearer ceiling comes with lower r. The ultraintelligence median is <!--=ultra-->Aug 2028<!--/--> linked and
<!--=ab.ceiling_unlinked.ultra-->Aug 2028<!--/--> unlinked; among r > 2 scenarios where labor substitutes for compute, <!--=foom_r2s2-->85<!--/-->%
make 10+ years of progress in RSI's first year, against <!--=ab.ceiling_unlinked.foom_r2s2-->85<!--/-->% unlinked.
The fast path validates its start-of-cycle discoveries over an assumed <!--=d.fast_months-->1<!--/--> month. The
slow path freezes discoveries at training start, accumulates physical training compute,
and is used for research after training (<!--=d.training_months-->3<!--/--> months) plus `internal_validation` of the
<!--=d.validation_months-->1<!--/-->-month validation: <!--=d.internal_validation-->0<!--/--> in the app, so validation gates only public release; <!--=m.internal_validation-->1<!--/--> in the model file.
The next cycle picks up later discoveries. Fast improvements enhance the available research
system without requiring a new frontier model. Breadth still depends on successor capability.
Training capacity remains reserved during validation; fast work uses the experiment/agent
budgets rather than creating additional resources.

Three further channels, on in the app (`tk_speed_slope` <!--=d.speed_slope-->0.7<!--/-->, `tk_copies_compute` <!--=d.copies_compute-->1<!--/-->,
`tk_exp_software` <!--=d.exp_software-->0.5<!--/-->) and off at 0 in the model file, the model without them exactly there
(`test_speed_copies_and_experiment_settings_at_zero_are_todays_model`):
AI's speed on automated work grows as capability to `speed_slope` (drawn per
scenario, lognormal, row 25; above); copies also grow as
the compute running them (total compute, agent cuts and the agents' re-split share,
a step lagged) to `copies_compute`; and `exp_software` of the deployed model's
log algorithmic gain multiplies experiment compute in the CES (logit-normal per
scenario, row 26). `calibrate_feedback` sees all three over its window: AI's
speed-up through `_tk_window_speedup`, cheaper experiments through
`experiment_software`. At <!--=d.exp_software-->0.5<!--/--> the latter leaves OpenAI's <!--=experiments_growth-->3.93<!--/-->x experiment growth
a fitted judgment elasticity of <!--=judgment_fitted-->0.15<!--/--> (floored at 0).

## Acceleration and autonomy are different outcomes

Both pace charts use 2025 units. *Overall net research speedup* shows ongoing useful
research production before validation, including work still in training/validation
queues, beside the same-compute reference's own production pace, not the actual/reference
ratio. *Capability relative to 2025* is that pace with its staff, compute and difficulty
factors held at today's. The net and reference series use
the derivative of the simulated discovery process, with the same increasing-difficulty
penalty, sampled near monthly boundaries within the weekly integration resolution.
They start from today's already-assisted rate and can fall if difficulty outpaces gains.
No minimum of 1× is imposed.

The reporting anchor is today's research pace, by the model's one definition: ECI
growth less compute's share over the public 2024–25 line's algorithmic growth, set through
`tk_eci_today` (default <!--=d.eci_today-->25<!--/--> ECI a year, read live, a pace of <!--=pace_today-->1.70<!--/-->×). Each draw keeps its RSI activity
multiple's spread around that median. The chart rescales each draw to it before taking
percentiles and never multiplies existing assistance in a second time; the dates move only
through the software pace the same setting gives the dynamics.
Both modeled pace series start at that level, rather than appearing near zero while
waiting for the first new successor.

Additional validated deliveries after today, in months of research at the 2025 pace
(`cumulative_2025_quantiles`), are computed but not charted. The series starts at zero because it measures an additional amount,
not a pace multiplier. Gains still wait for validation; none are backfilled into it.
The section 3 table reads ECI, not pace: the share of scenarios whose first 12 months
gaining at least 2× or 3× the frontier's 2025 ECI gain begin before each year-end. The internal
three-month delivered-rate and actual/reference diagnostics remain available for model
analysis and validated milestone definitions; they are not the chart's ongoing pace.

**RSI** is the first time research direction (the stage that chooses what to try next)
needs at most a bar of its baseline human hours, with the coding date arrived. The bar is
uncertain, so each scenario draws its own: lognormal, median <!--=d.full_human-->5<!--/-->% (*Human work at RSI*), 90%
within <!--=bar_lo-->2.5<!--/-->–<!--=bar_hi-->10<!--/-->% (`test_each_scenario_draws_its_own_rsi_bar`). AI cannot direct
research before it can code, so until a draw's coding date its direction hours hold at its
bar (`test_research_direction_waits_for_coding`). Human hours
feed back into research through the Amdahl labor term and through who directs research.
From RSI on, autopilot (the default) drops every stage's remaining human hours: at RSI
experiment design still needs about <!--=rsi_hours_experiments-->11<!--/-->% of its hours and verification about <!--=rsi_hours_verification-->16<!--/-->%, and from
then on none do. The ultraintelligence median is <!--=ultra-->Aug 2028<!--/--> with autopilot and <!--=ab.no_autopilot.ultra-->Sep 2028<!--/--> without. Every draw
runs to the horizon, so its capability path continues past RSI. A review rule
(`simulate(review=(start, months[, end]))`, Pacing's RSI ban) turns autopilot off from `start`
until `end` (for good without one) and holds each successor's validation and each fast cycle
finishing in that span to at least `months`
(`test_a_review_rule_ends_autopilot_and_holds_each_gain_for_review`,
`test_a_review_rule_with_an_end_lifts_at_the_end`). An AI limit
(`simulate(ai_limit=(start, level[, end]))`, Pacing's ban on AI in AI R&D) gives research only
the help of a model at `level` (an ECI gain over today's; None for no AI, which also idles agent
compute) from `start`: hours handed over, coding, copies and judgment read that model, autopilot
and the trend proxy are off, and labor never falls below the staff alone. With no AI, coding is people's alone too: the transferable share's help is gone (coding at 1 - transfer of today's), in the coding term and in that floor (`test_a_ban_on_ai_takes_todays_coding_help_too`). Training goes on and
the milestones stay capability tests, so RSI is when a model could direct research, used or not
(`test_an_ai_limit_keeps_ai_above_a_level_out_of_research`).
A research pause (`simulate(research_pause=(start[, end]))`) stops the software stock, by
people and AI alike, while compute grows and training goes on at full run length; a compute freeze
(`simulate(compute_freeze=(start[, end]))`) holds every use's compute at its level at `start`
and grows it from there after `end`, the time lost never made up.
The stages are direction, experiment design/interpretation, and verification/integration.
Human hours follow the R&D automation index's own projection rather than an exponential:
the share of tasks at each level over the coming years (AL4 at the milestone card's median
rate, AL5 as AL4 shifted by a gap), times the human time each level takes in each stage,
gives each stage its own curve. Direction keeps most of its hours at AL4 (AI works from a
person's high-level prompt and the person decides what ships), so its curve holds near
its start until AL5 arrives; experiments, handed over at AL4, fall sooner. AL5 has never
been measured, so each scenario draws its own AL4-to-AL5 gap from the AL5 card's distribution: a median at
the measured spacing of the rungs below (<!--=al5_gap_months-->12.6<!--/--> months), a floor at the shortest measured step
(<!--=al5_floor_months-->6.0<!--/-->) and a long slow tail (90th percentile <!--=al5_gap_p90_years-->4<!--/--> years, a judgment rather than a fit: twice
the slow reading of the ladder, <!--=al5_slow_months-->33<!--/--> months, if that were longer). Research direction, the stage RSI is defined on, also reads an independent source,
the next-step study: direction needs people in proportion to the odds a researcher still
picks the better step, above the odds left at the study's own ceiling. Its dates and the
ladder's are averaged, the study at <!--=nextstep_weight-->50<!--/-->% (`_TK_NEXTSTEP_WEIGHT`). Each stage moves along its curve at the index's
past-year pace, in months of capability progress at today's rate, so faster progress
compresses it. A
persistent human-work floor (default <!--=d.human_floor-->0<!--/-->) and the stage paces remain adjustable. The available research system includes validated fast gains.

**Capability as ECI.** Each draw's deployed model is read as ECI from its two parts, both
relative to today's model: today's US frontier score, plus <!--=eci_per_10x_compute-->7.1<!--/--> points per 10x of training
compute (the Compute/capabilities tab's frontier-grade exchange rate, refitted each run), plus <!--=eci_per_10x_algo-->19.4<!--/--> points per
10x of algorithmic efficiency, the rate that makes today's modeled growth, breakthroughs' expected progress included, equal the ECI
frontier's <!--=d.eci_today-->25<!--/--> points a year today. Both rates fit that climb; algorithms earn more
because compute explains only about <!--=eci_compute_ppy-->3.2<!--/--> of the <!--=d.eci_today-->25<!--/--> points (the tab's own fixed-compute fits put
algorithms at <!--=eci_algo_fg-->10.9<!--/--> points a year on frontier-grade models and <!--=eci_algo_pooled-->16.1<!--/--> on all, against the <!--=eci_algo_left-->21.8<!--/--> left over). Coding counts as automated once a model reaches the ultraintelligence threshold under the same reading.
Ultraintelligence is defined as an ECI level on this chart: <!--=d.ultra_eci-->250<!--/--> by default, adjustable in the sidebar.

## Parameter uncertainty

Every factor is lognormal around its setting, from one fixed set of uniform draws per
scenario mapped to normal scores, so paired comparisons survive any change of setting.
`uncertainty` (default <!--=d.uncertainty-->40<!--/-->%) is the 1σ of each log for rates, cycle times and workflow
hours. Four settings that decide whether takeoff runs away get their own spreads, sized
to the literature:

| Setting | 1σ | Range it gives | Source |
|---|---|---|---|
| Returns to research r | <!--=returns_sigma-->0.65<!--/--> in ln r | ~90%: <!--=returns_lo-->0.34<!--/-->–<!--=returns_hi-->2.9<!--/-->× the setting | Davidson & Houlden 0.4–3.6 around 1.2; Eth & Davidson 0.5–2 with hardware fixed |
| Judgment elasticity | <!--=judgment_sigma-->0.7<!--/--> in its log | 80%: <!--=judgment_lo-->0.4<!--/-->–<!--=judgment_hi-->2.5<!--/-->× | Its three readings (next-step ~<!--=judgment_nextstep-->0.22<!--/-->, TasteVal before and after its break ~<!--=judgment_tasteval_pre-->0.29<!--/--> and ~<!--=judgment_tasteval_post-->0.86<!--/-->) disagree by ~<!--=judgment_disagree-->3.9<!--/-->×; the band holds all of them |
| Judgment-rate change | <!--=d.drift_spread-->15<!--/--> points per 10× | 80%: ±<!--=drift_range-->19<!--/--> points | No measurement; sized so it adds to, rather than sets, the runaway share |
| Labor–compute elasticity 1/(1−ρ) | <!--=elasticity_sigma-->0.8<!--/--> in its log | ~90%: <!--=elasticity_lo-->0.22<!--/-->–<!--=elasticity_hi-->3.1<!--/--> around <!--=elasticity-->0.83<!--/--> | Erdil et al. 0.83 (chess), Davidson's −0.2; Whitfill & Wu ~0 (frontier experiments) to 2.6 (compute) |
| Software ceiling | uniform | <!--=d.ceiling_low_oom-->6<!--/-->–<!--=d.ceiling_high_oom-->16<!--/--> orders of magnitude above today's efficiency | Forethought: 6–16 above full automation, returns falling linearly to 0 there |

| Scale-dependent share of algorithmic gains | <!--=scale_sigma-->1.0<!--/--> in log-odds | 80%: ~<!--=scale_lo-->22<!--/-->–<!--=scale_hi-->78<!--/-->% around <!--=d.scale_dependent-->50<!--/-->% | Progress at a fixed small scale against the frontier's: ~45% (Gundlach et al. 2025), ~40% (Patel & Han), ~56% (OpenAI's ImageNet doubling, 16 months against Epoch's 9); the first two are lower bounds (Davidson 2026) |
| Compute such a gain waits for | <!--=scale_lag_sigma-->0.7<!--/--> in its log | 80%: ~<!--=scale_lag_lo-->1.3<!--/-->–<!--=scale_lag_hi-->5.4<!--/-->x around <!--=scale_lag_x-->2<!--/-->x | No measurement |
| Share of gains that skip the training wait | <!--=fast_sigma-->1.0<!--/--> in log-odds | 80%: ~<!--=fast_lo-->29<!--/-->–<!--=fast_hi-->84<!--/-->% around <!--=d.fast_share-->60<!--/-->% | No measurement |

A scale-dependent gain is worth something only once models train at larger compute, as
Transformers and Chinchilla scaling were (Gundlach et al. 2025: those two shifts are 88% of
the log-efficiency gains they reconstruct at 2023 compute levels (91% in the paper's first version), while most of the innovations they
tested are small and scale-invariant). Of the gains a model gets through training, that
share counts in full once models train at about <!--=scale_lag_x-->2<!--/-->x the compute the frontier had when the
gain was found (about <!--=scale_lag_months-->8<!--/--> months at today's compute growth); fast gains such as tooling and
kernels, the paper's scale-invariant kind, count at once. Nothing AI-frozen research would
have found waits, since history already balanced it with compute; gains AI finds faster
wait, then count in full. Before today the stock is taken as that balanced history, so until
compute has grown one wait past today the wait cancels: the share is held to history's ratio
of software to compute. The wait's size therefore matters only after that: at 3x, 10x and 100x the ultraintelligence median is
<!--=ab.lag_3x.ultra-->Aug 2028<!--/-->, <!--=ab.lag_10x.ultra-->Aug 2028<!--/--> and <!--=ab.lag_100x.ultra-->Sep 2028<!--/-->. This
is separate from ρ, which sets how fast gains are discovered. At the <!--=d.scale_dependent-->50<!--/-->% median the share moves
ultraintelligence from <!--=ab.no_scale.ultra-->Apr 2028<!--/--> to <!--=ultra-->Aug 2028<!--/--> and the share making 3 years of progress in RSI's
first year from <!--=ab.no_scale.s3-->90<!--/-->% to <!--=s3-->82<!--/-->%; the compute boost from RSI with no delay gives
<!--=ab.boost_now.ultra-->Aug 2028<!--/-->.

The ceiling raises difficulty so returns to research fall linearly to zero as a scenario's
algorithmic efficiency nears it; no scenario then runs away without bound. It moves
the share making 10 years of progress in RSI's first year from <!--=ab.no_ceiling.s10-->64<!--/-->% to <!--=s10-->42<!--/-->% and the
ultraintelligence median from <!--=ab.no_ceiling.ultra-->Jul 2028<!--/--> to <!--=ultra-->Aug 2028<!--/-->.

## Breakthroughs

`jump_share` of each step's software progress arrives as jumps of at least 10^`jump_min_oom` (<!--=jump_min_x-->10<!--/-->x) at random
times instead of smoothly. That share of the step's progress becomes hazard, each unit
1 / E[size] jumps, and a jump fires when the hazard passes its draw's next unit-exponential
threshold; so expected progress is unchanged (the trend is fitted to a history that
already holds its breakthroughs), and the jump rate follows research effort, AI help and
difficulty like everything else. The app calibrates today's pace on the latest half year
of the frontier (`tk_eci_today`), which holds no 10x jump (a 10x jump is <!--=eci_per_10x_algo-->19.4<!--/--> ECI points at the app's rate, <!--=eci_per_10x_algo_smooth-->29.9<!--/--> with breakthroughs off; the
largest four-month gain since 2024 is <!--=largest_4mo_gain-->10.8<!--/-->, and pre-2025 points get <!--=pre2025_weight_pct-->0.009<!--/-->% of the kernel weight). The app
adds jumps on top of that software pace, pace / (1 - `jump_share`), and fits the ECI rate per 10x to the total.
Sizes are Pareto above the smallest with exponent `jump_tail`
(<!--=d.jump_tail-->1.2<!--/-->), capped at 10^`jump_cap_oom` (<!--=jump_cap_x-->1,000<!--/-->x). 50% would give about <!--=jumps_per_year_at_half-->0.2<!--/--> jumps a year at
2012-2024's progress of ~0.5 OOM a year, the count of three 10x+ innovations (Transformer,
instruction tuning, reasoning RL), between Ho et al. 2024 (Transformer ~20% of gains) and
Gundlach et al. 2025 (two shifts 88%), but on top of today's pace it doubles expected
progress, and ECI shows no step that size since 2024; the app takes <!--=d.jump_share-->35<!--/-->% (<!--=jump_on_top-->1.54<!--/-->x; a <!--=jump2027-->46<!--/-->% chance of a 2027 jump), with the judgment power at <!--=d.jump_taste-->1<!--/--> after AI helped prove the Riemann hypothesis. The rate is also multiplied by AI research judgment
over today's to `jump_taste`, which adds expected progress. With chance
`reset_chance` (app <!--=d.reset_chance-->60<!--/-->%) a jump is a paradigm: `reset_min_oom`-`reset_max_oom` (<!--=d.reset_min_oom-->1<!--/-->-<!--=d.reset_max_oom-->3<!--/-->, uniform)
OOM of past progress stop counting toward difficulty and the ceiling rises as much. Of the
three 10x+ innovations, two (Transformer, reasoning RL) opened a new scaling curve; Laplace's rule
on that count gives 60%. A jump adds to software, so it pays off
at scale like any other gain.

At the app's defaults, building up from breakthroughs off (medians, 10th–90th percentiles in brackets):

| | RSI | Ultraintelligence | 2027 ECI gain (10th/50th/90th) | 2027 spark share |
|---|---|---|---|---|
| Off | <!--=ab.no_jumps.rsi-->Apr 2028<!--/--> (<!--=ab.no_jumps.rsi10-->Sep 2027<!--/-->–<!--=ab.no_jumps.rsi90-->Jul 2029<!--/-->) | <!--=ab.no_jumps.ultra-->Nov 2028<!--/--> (<!--=ab.no_jumps.ultra10-->Mar 2028<!--/-->–<!--=ab.no_jumps.ultra90-->Jul 2030<!--/-->) | <!--=ab.no_jumps.g10-->18<!--/--> / <!--=ab.no_jumps.g50-->25<!--/--> / <!--=ab.no_jumps.g90-->44<!--/--> | <!--=ab.no_jumps.spark-->13<!--/-->% |
| Jumps | <!--=ab.jumps_only.rsi-->Mar 2028<!--/--> (<!--=ab.jumps_only.rsi10-->Aug 2027<!--/-->–<!--=ab.jumps_only.rsi90-->Jun 2029<!--/-->) | <!--=ab.jumps_only.ultra-->Dec 2028<!--/--> (<!--=ab.jumps_only.ultra10-->Feb 2028<!--/-->–<!--=ab.jumps_only.ultra90-->Sep 2030<!--/-->) | <!--=ab.jumps_only.g10-->16<!--/--> / <!--=ab.jumps_only.g50-->25<!--/--> / <!--=ab.jumps_only.g90-->51<!--/--> | <!--=ab.jumps_only.spark-->22<!--/-->% |
| + resets | <!--=ab.jumps_resets.rsi-->Mar 2028<!--/--> (<!--=ab.jumps_resets.rsi10-->Jul 2027<!--/-->–<!--=ab.jumps_resets.rsi90-->May 2029<!--/-->) | <!--=ab.jumps_resets.ultra-->Oct 2028<!--/--> (<!--=ab.jumps_resets.ultra10-->Jan 2028<!--/-->–<!--=ab.jumps_resets.ultra90-->May 2030<!--/-->) | <!--=ab.jumps_resets.g10-->16<!--/--> / <!--=ab.jumps_resets.g50-->25<!--/--> / <!--=ab.jumps_resets.g90-->65<!--/--> | <!--=ab.jumps_resets.spark-->28<!--/-->% |
| + judgment (app) | <!--=rsi-->Mar 2028<!--/--> (<!--=rsi10-->Jul 2027<!--/-->–<!--=rsi90-->Apr 2029<!--/-->) | <!--=ultra-->Aug 2028<!--/--> (<!--=ultra10-->Nov 2027<!--/-->–<!--=ultra90-->Nov 2029<!--/-->) | <!--=g10-->16<!--/--> / <!--=g50-->26<!--/--> / <!--=g90-->85<!--/--> | <!--=spark-->33<!--/-->% |

The reset chance moves the tail more than the medians:

| Reset chance | RSI | Ultraintelligence | 2027 ECI gain, 90th | 2027 spark share |
|---|---|---|---|---|
| 0% | <!--=ab.reset_0.rsi-->Mar 2028<!--/--> | <!--=ab.reset_0.ultra-->Oct 2028<!--/--> | <!--=ab.reset_0.g90-->60<!--/--> | <!--=ab.reset_0.spark-->27<!--/-->% |
| 40% | <!--=ab.reset_40.rsi-->Mar 2028<!--/--> | <!--=ab.reset_40.ultra-->Aug 2028<!--/--> | <!--=ab.reset_40.g90-->81<!--/--> | <!--=ab.reset_40.spark-->32<!--/-->% |
| <!--=d.reset_chance-->60<!--/-->% (app) | <!--=rsi-->Mar 2028<!--/--> | <!--=ultra-->Aug 2028<!--/--> | <!--=g90-->85<!--/--> | <!--=spark-->33<!--/-->% |
| 80% | <!--=ab.reset_80.rsi-->Feb 2028<!--/--> | <!--=ab.reset_80.ultra-->Jul 2028<!--/--> | <!--=ab.reset_80.g90-->97<!--/--> | <!--=ab.reset_80.spark-->36<!--/-->% |

The ECI gain is the frontier's over 2027. A spark is a 3-month gain on it of at least <!--=eci_per_10x_algo-->19.4<!--/--> ECI (10x of algorithms at the
app's rate, in every row) starting in 2027. <!--=jump2027-->46<!--/-->% of scenarios
get a jump in 2027, so the tails widen more than the medians move.

China's takeoff gets its own breakthroughs at its own research's rate, drawn through a
Gaussian copula on its paired US scenario's at `jump_corr` (<!--=d.jump_corr-->0.3<!--/-->): at 1 the same ideas in
the same order, each found when China's research has done enough. US jumps already reach
China through the leak and theft channels, capped at the gap to the US trained frontier,
which China's own jumps close. Ideas are not tracked one by one, so a shared idea can come
both through China's own research and a leak; China's jumps replace its smooth research
rather than adding to it, so that overlap is the smooth model's, and
`jump_corr` only sets which scenarios are lucky together. Chinese jumps reach the US <!--=d.cn_jump_lag-->6<!--/--> months later at
`tk_cn_jump_leak` (<!--=d.cn_jump_leak-->100<!--/-->%) of their unshared part, 1 - `jump_corr`, through a second US run.
China gets a jump before its paired US scenario in <!--=cn_jump_first-->4<!--/-->% of scenarios. Without the leak back the US medians are
<!--=ab.no_leak_back.rsi-->Mar 2028<!--/--> for RSI and <!--=ab.no_leak_back.ultra-->Aug 2028<!--/--> for ultraintelligence (against <!--=rsi-->Mar 2028<!--/--> and <!--=ultra-->Aug 2028<!--/-->) and their 90th percentiles
<!--=ab.no_leak_back.rsi90-->May 2029<!--/--> and <!--=ab.no_leak_back.ultra90-->Jan 2030<!--/--> (against <!--=rsi90-->Apr 2029<!--/--> and <!--=ultra90-->Nov 2029<!--/-->). The leak back is one pass, adding a US and a China run to each Takeoff
rerun. Resets raise a scenario's ceiling by at most `reset_cap_oom` (<!--=d.reset_cap_oom-->3<!--/-->) in all: uncapped, a runaway
taking many jumps raised it without limit. With copied ideas counting toward China's
difficulty and the cap, China catches the US by 2031 (its ECI at or above its paired US scenario's in some month
before 2031, no pacing policy) in <!--=cn_catch_2031-->10<!--/-->% of scenarios
(<!--=ab.no_jumps.cn_catch_2031-->1<!--/-->% without breakthroughs, <!--=ab.copied_free.cn_catch_2031-->40<!--/-->% with copying a stock of its own), and China's
ultraintelligence is <!--=cn_ultra-->May 2029<!--/--> (<!--=ab.no_jumps.cn_ultra-->Jan 2030<!--/--> without breakthroughs). With fast gains not held to scale (`fast_at_scale` off) that share is <!--=ab.no_fast_at_scale.cn_catch_2031-->17<!--/-->%
and the US medians <!--=ab.no_fast_at_scale.rsi-->Feb 2028<!--/--> for RSI and <!--=ab.no_fast_at_scale.ultra-->May 2028<!--/--> for ultraintelligence.

The judgment elasticity is still calibrated once at the ρ setting, not per draw.

FOOM here means much progress fast after RSI, measured as the first-year progress card
does (years of 2025-level ECI progress in the year after RSI). Pace doubling after RSI is
the wrong measure: a scenario that runs to its software ceiling within months reads as
slowing a year later. At today's defaults <!--=s3-->82<!--/-->% of scenarios make 3+ years and <!--=s10-->42<!--/-->%
make 10+. Split by each scenario's returns to research r and labor-compute elasticity
sigma = 1/(1 - rho), the share making 10+ years is:

| | sigma < 0.5 | 0.5-1 | >= 1 | all |
|---|---|---|---|---|
| r < 1 | <!--=foom_r0s0-->6<!--/-->% | <!--=foom_r0s1-->17<!--/-->% | <!--=foom_r0s2-->48<!--/-->% | <!--=foom_r0s3-->27<!--/-->% |
| r 1-2 | <!--=foom_r1s0-->32<!--/-->% | <!--=foom_r1s1-->44<!--/-->% | <!--=foom_r1s2-->77<!--/-->% | <!--=foom_r1s3-->56<!--/-->% |
| r > 2 | <!--=foom_r2s0-->39<!--/-->% | <!--=foom_r2s1-->63<!--/-->% | <!--=foom_r2s2-->85<!--/-->% | <!--=foom_r2s3-->64<!--/-->% |
| all | <!--=foom_r3s0-->19<!--/-->% | <!--=foom_r3s1-->34<!--/-->% | <!--=foom_r3s2-->64<!--/-->% | <!--=foom_r3s3-->42<!--/-->% |

Substitution is the main gate: below sigma 1 a minority FOOMs whatever r is, because labor
alone can multiply research only so far against fixed experiment compute; at sigma >= 1
(<!--=sigma_ge1-->41<!--/-->% of scenarios at the default rho of <!--=d.substitution-->-0.2<!--/--> and its spread) FOOM is common, and r
scales it. The model's FOOM odds therefore rest mostly on the weight sigma >= 1 gets.

Forethought's own measure, years of progress made in the year after RSI, is counted in
2025-level ECI progress: the <!--=fy_unit-->13.3<!--/--> points the US frontier gained over <!--=first_year_base-->2025<!--/-->, about <!--=fy_x_per_year-->6.9<!--/-->x a year
of effective compute here. Read through the two ECI rates, under the software ceiling and
the scale-dependent share, its median is <!--=fy_median-->8.2<!--/-->; <!--=s3-->82<!--/-->% of scenarios make 3 years or more and
<!--=s10-->42<!--/-->% make 10, against Forethought's 57% and 18%, whose model has the ceiling but not the scale-dependent share. The yardsticks differ: Forethought counts about 10x a
year of effective compute as a year, holds compute fixed and starts at full automation of AI
R&D. Two features move the shares. From the defaults (<!--=s3-->82<!--/-->% and <!--=s10-->42<!--/-->%), letting every
gain skip the training-run wait on a one-week cycle (still held to scale) gives <!--=ab.fast_all.s3-->84<!--/-->% and <!--=ab.fast_all.s10-->46<!--/-->%; labor and compute as
substitutes (rho 0.5, no spread) gives <!--=ab.rho_half.s3-->91<!--/-->% and <!--=ab.rho_half.s10-->54<!--/-->%; both give <!--=ab.fast_rho.s3-->92<!--/-->% and <!--=ab.fast_rho.s10-->54<!--/-->%, and r at 1.2 on
top <!--=ab.fast_rho_r.s3-->93<!--/-->% and <!--=ab.fast_rho_r.s10-->57<!--/-->%. The model also has more AI
copies and autopilot, which Forethought's labor already stands for.

## Evidence calibration

Four priors come from the RSI tab. Research work splits into nine activities, each with
the human hours a task at each level still takes, as a share of an unassisted researcher's
total (the app's `_TK_ACTIVITIES`). The unassisted column is how researchers split their
time; no study measures it, so it triangulates Epoch's researcher interviews (2024:
direction takes little dedicated time but is crucial, engineering and debugging the
time-consuming part) and Microsoft's developer time study (about half the day
coordination). The level columns move time rather than only cut it: at AL3 people write no
code and spend more directing and reviewing AI's work (<!--=reviewing_al3-->13<!--/-->% of unassisted time, from 0).
The stages sum the activities: direction (high-level direction and coordination) <!--=weight_direction-->20<!--/-->%,
experiments (planning, code, debugging, directing AI, runs, analysis) <!--=weight_experiments-->70<!--/-->%, verification
<!--=weight_verification-->10<!--/-->%, which are the stage weights. Each stage's prior per level (AL0–AL5) is its activities'
sum over that weight, direction <!--=direction_prior-->100/100/100/97.5/85/0<!--/-->%, used as it stands: on today's
mix, split by type of work, that gives direction <!--=d.human_direction-->86.9<!--/-->%, experiments <!--=d.human_experiments-->31.6<!--/-->%, verification <!--=d.human_verification-->61.9<!--/-->%, people at <!--=human_speed-->2.19<!--/-->x
their unassisted speed. No speed-up setting rescales it. The order follows Anthropic's
level definitions and Epoch's and Anthropic's staff studies; no source gives the numbers,
so the priors are a judgment. On the index's projection people still do ~<!--=ladder_mid2027_pct-->35<!--/-->% of unassisted
hours in mid-2027, capping research near <!--=ladder_mid2027_cap-->3<!--/-->x however fast AI is, and fall under <!--=d.full_human-->5<!--/-->% as
AL5 arrives (<!--=ladder_under_bar-->Mar 2028<!--/-->). Stage halving times all
take that share's past-year halving. The research-quality prior is the geometric
mean of three readings: the next-step study's win-odds growth (a Bradley-Terry strength
ratio), and TasteVal's compute multiplier (P-Zero Research, 2026) before and after the break
its Chow scan finds at GPT-5.2: <!--=tasteval_pre-->15.7<!--/--> and <!--=tasteval_post-->4.6<!--/--> ECI points per doubling, read at today's ECI
climb. The multiplier saves serial experiment time, so it counts toward quality at the
experiment input's half share of the research CES, without the parallelization penalty.
Both of its regimes are kept because a steady trend in final scores reproduces the break:
near the expert's level each gain in score is worth more compute, so the post-break rate is
partly a property of the benchmark's own score curves (and it slows at shorter budgets).
The coding elasticity is the staff survey's output growth, read through the labor
equation at the uplift setting. Each is divided through the same transfer form by assumed
effective-capability growth.

`openai_experiment_velocity.csv` holds OpenAI's <!--=experiments_n-->46<!--/--> weekly points (Nov 2026 post, updated Dec 23), already used
by the RSI tab. OpenAI experiments per active researcher rise from <!--=experiments_first-->0.72<!--/-->× in the window ending
<!--=experiments_first_day-->January 11, 2026<!--/--> to <!--=experiments_last-->2.83<!--/-->× in the one ending <!--=experiments_last_day-->November 22<!--/-->: <!--=experiments_growth-->3.93<!--/-->× between these endpoints; the
August peak was <!--=experiments_august-->1.63<!--/-->×. Values are four-week averages and
use 2025 as the normalization baseline. The calibration uses that endpoint ratio; it is
not a causal regression, and overlapping observations do not become independent evidence.

The sidebar exposes assumed compute growth over the same period (<!--=d.cal_compute-->2.46<!--/-->×, the Data Centers
trend), effective capability growth (<!--=d.cal_capability-->10.48<!--/-->×, that compute times algorithms at today's pace),
and useful yield per experiment (unchanged). It removes compute's modeled
contribution, then coding's modeled contribution, before solving for the remaining quality
elasticity. The default gives that estimate <!--=d.cal_weight-->0<!--/-->% of the weight and the chosen elasticity prior the rest:
with yield held unchanged, a count of experiments cannot show better-chosen ones
(`test_present_day_feedback_and_evidence_calibration`). If the
residual would require declining quality, the fit stops at zero and reports the boundary.
Zero AI transfer disables this calibration. Historical gains estimate a forward elasticity;
they are not multiplied into today's starting productivity a second time.

A supplied ratio of independently validated fixed-quality efficiency gains per month replaces
the experiment proxy for historical calibration. The separate forward activity channel
reuses the RSI experiment fan's exact deterministic draws, shifted to today. Its level
is relative to 2025 experiment activity; today's validated-progress baseline remains 1×.
Only future growth affects dynamics, never a second multiplier for existing assistance.
The near-term projection and mechanistic research-effort estimates are blended in log space
(<!--=d.rsi_trend_weight-->50<!--/-->% initial weight, halving every <!--=d.rsi_trend_months-->12<!--/--> months by default). Compute growth is subtracted
before applying the adjustable useful-effort conversion and included once in the result.
This is a proxy-to-effort assumption, not measured discovery growth. Zero trend weight
restores the mechanistic model; zero AI transfer also disables this channel. The source
activity fan is displayed unchanged regardless of the chosen conversion or blending weight.

A supplied ratio of independently validated fixed-quality efficiency gains per month replaces
the experiment proxy. Zero means no such evidence was supplied. The baseline software
doubling-time control can separately be set from measured current validated progress.

OpenAI's zero-intervention success on research tasks a person would take 4–8 hours rose from
13% (Mar 2026) to 34% (Nov). That observation does not identify human hours per complete
project. Users can instead enter matched-project
baseline, earlier, and current human hours, including interventions, corrections, and rescue.
Fit buttons set a selected stage's current human share and halving time using the assumed
capability growth over the observation period. Empty inputs default to zero (unavailable),
and inconsistent or unsupported fits leave existing assumptions intact. Project scope,
quality standards, and capability comparison must be matched by the user.

Anthropic's <!--=code_latest_x-->124<!--/-->× code-per-contributor observation (<!--=code_latest_quarter-->2026Q4<!--/-->) is contextual evidence, not a <!--=code_latest_x-->124<!--/-->× research
multiplier. Whole-project success and independently validated gain series are not supplied
by these reports. Those parameters remain assumptions until measurements are provided.
RSI and calibration partly share evidence and are not independent confirmations.

Sources: OpenAI ([Sept](https://openai.com/index/research-acceleration-view-inside-openai/),
[Nov](https://openai.com/index/research-acceleration-jagged-frontier/)),
Anthropic ([RSI](https://www.anthropic.com/institute/recursive-self-improvement),
[Dec](https://www.anthropic.com/research/ai-changing-ai-research)).

## Followers: a country behind the frontier

`simulate(follower=...)` runs a country behind the leader (the app runs China behind the
US, scenario by scenario, every structural draw shared). Four things differ from a leader
run; everything else is the same equation.

- **Hours are read by ECI.** The follower's human hours at its ECI are the leader
  scenario's at the same ECI: its ECI is mapped to the leader's capability there (a table
  per draw, linear at the leader's growth rate today past either end) and read on the
  leader's clock. Below the leader's level today, each stage's hours run back up at its own
  halving time, to at most all of them (`workflow_state(backward=True)`). Coding is
  automated at the ECI the paired leader scenario automated it at, and its productivity
  ramp runs on capability rather than an inherited date. Its starting human share, not the
  leader's, normalizes the Amdahl and judgment terms, so today's pace stays its own.
- **Its own research runs at its own rate** (`software_scale`), calibrated to its measured
  innovation only, since copying is modeled separately. That rate counts its head count,
  which stops binding as AI takes research over: the multiple moves log-linearly to
  `automated_scale` (China: its installed compute over the US's today, to the
  `parallelization` power, ~<!--=cn_automated_scale-->0.38<!--/-->) as the human share of today's work falls to 0.
- **Experiment compute can grow apart from the frontier run**: `experiment_rates` against
  `historical_experiment_rate`, keeping the fitted steady-state share of that growth. For
  China, experiments run on all its installed compute (smuggled and rented chips included),
  training on the largest run it can mount, which export controls bound harder.
- **Copying is a separate stock.** Each step it gains `distill` of the ECI gap to the
  leader's released frontier a year, a `leak` share of the leader's algorithmic ECI gains
  `absorb` years late, and a `theft` share at once, together never more than the gap from
  where its own research stands (distillation on the released frontier, leaked and stolen
  ideas on the trained one, `trained`), each leaked idea arriving spread evenly over
  `absorb` years. Optional per-month scales (`distill_scale`, `leak_scale` by the month an
  idea left, `theft_scale`), a one-off `theft_jump` and `weight_theft` let policy act on
  each channel over time (`FOLLOWER_OPTIONAL`). The stock counts toward capability, AI help, copies and
  hours at once, but not into the research stock, so copied ideas do not wait on scale
  (its training scale did not make them). `copied_difficulty` (app <!--=d.copied_difficulty-->1<!--/-->) of it counts toward
  the follower's own difficulty and ceiling, since copied ideas come from the pool its own
  research draws on: at 0, China nearing its ceiling held its own research's full run plus
  everything copied, and passed the US late in a runaway (<!--=ab.copied_free_no_jumps.cn_catch_2031-->23<!--/-->% of scenarios by 2031 without
  breakthroughs; <!--=ab.no_jumps.cn_catch_2031-->1<!--/-->% at 1). Each channel's cumulative ECI is `follow_eci`.

`compute_path` / `experiment_path` replace constant compute growth with log paths, for
policy that bends a country's compute over time (the post-RSI boost then multiplies the
path's own rise, so a frozen path stays frozen); `draw_rows` runs a subset of a full run's
scenarios with their exact draws, so a follower can pair with every k-th leader scenario.

`compute_cut` is a log cut over time in the compute the run's R&D gets, off whichever
frontier the rates or `compute_path` give: training, agent and experiment compute each lose
it whole (experiments are measured off the uncut frontier, so their fitted share does not
soften it), as do the trend proxy's resource growth and the reported compute and budget. The
post-RSI boost multiplies only the uncut frontier's rise, so a cut that ends returns the
uncut level, not a boosted one
(`test_a_compute_cut_reaches_every_research_input_and_ends_without_a_boost`).

Given as a dict of one log path per use (`COMPUTE_USES`: training, experiments, agents), the
cut differs by use, and a negative entry is compute moved to that use. Training's cut sets
the run budget and a model's scale; the agents' and experiments' enter labor and experiments
inside the CES, after the labs' own agent/experiment re-split (a cap by use binds; the
re-split responds only to AI); the trend proxy takes their mean. Three equal paths are the
single-path cut exactly (`test_a_compute_cut_by_use_moves_only_that_use`).

Because distillation is proportional to the gap, the lag is held near the gap's time
constant: a racing leader pulls the follower along, a paused one dries it up. At the app's
defaults China's three milestones trail the US's by <!--=cn_trail_lo-->0.9<!--/-->–<!--=cn_trail_hi-->1.2<!--/--> years at the median; without distillation by
<!--=ab.no_distill.cn_trail_lo-->1.2<!--/-->–<!--=ab.no_distill.cn_trail_hi-->1.5<!--/--> years, and without distillation or the leak by <!--=ab.no_distill_leak.cn_trail_lo-->4.2<!--/-->–<!--=ab.no_distill_leak.cn_trail_hi-->5.1<!--/-->, its own takeoff being bound by its
small measured innovation rate. Its level today barely matters, since distillation closes
the difference.

## Reporting and limitations

All event times are years from today. Calendar CDFs use them directly; coding-relative
plots subtract each draw's coding date and retain unreached draws in the denominator.
Their follow-up ends with the simulation, at the end of `_TK_SIM_END_YEAR`, so late coding
dates have less follow-up.
Workflow plots show monthly medians and middle-80% intervals across scenarios. Marginal
medians meeting every target do not establish joint automation. Completed paths retain
last modeled workflow values and last measured rates. A draw whose research runs past
numerical range records nothing further; it has reached RSI, unless a human floor above
its bar rules RSI out for that draw.

Exports include the version, time origin, effective parameters, calibration assumptions,
evidence dates, inherited RSI samples, and calendar/coding-relative event times. The source
fingerprint reloads changed model code and invalidates Streamlit's result cache.

Human-hour curves are operational criteria, not a staffing or queueing model. Quality and
capability remain aggregate quantities. Project success is not an experiment-level failure
simulation. Hardware innovation, manufacturing and policy remain outside scope. Proxy calibration does not establish a causal
feedback coefficient or calibrated confidence intervals.
