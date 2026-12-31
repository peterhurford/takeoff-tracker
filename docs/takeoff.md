# Takeoff tab: design record

The Takeoff scenario explorer and its evidence half (the former RSI tab). Read before changing `render_takeoff`, `render_rsi`, `takeoff_model.py` wiring, or any `_tk_*` / `_rsi_*` / `_pc_*` milestone helper. Equations and calibration live in `TAKEOFF_MODEL.md`.

## Takeoff scenario explorer

`render_takeoff()` uses `takeoff_model.py`, currently `takeoff-v32-followers`.
See `TAKEOFF_MODEL.md` for the current equations, calibration, definitions, and caveats.
Simulation time now begins **today**. `onset` retains exact final RSI coding-date draws;
`events` are already years from today. Never add onset to event times. `after_coding`
subtracts finite coding dates, preserving censored draws without inf-minus-inf NaNs.
The simulation, and every card, interval and share, runs to December 31 of
`_TK_SIM_END_YEAR` (2040); `tk_end_year` (default 2030) only crops the charts, via
`_tk_clip` (`test_horizon_resets_and_rsi_settings_survive_reset` holds the cards fixed as
it moves). Gaps have less follow-up for late starters and say so.

`_pc_rsi_onset` preserves hidden RSI widgets, caches source components and the mixture,
and returns sorted exact final samples, including conditioning, penalty, and clock.
This remains shared with the RSI tab. The display horizon does not clip its tail.

`_pc_rsi_onset` mixes the same components as the RSI projection (`_pc_blend_parts`, AL5
left out). Takeoff simulates every `_TK_DRAW_STRIDE`th (2) of those sorted dates, half
`N_SAMPLES`, so its coding CDF is the projection's as shown to within one full-sample draw
(`test_coding_automation_inherits_the_exact_final_rsi_cdf`). `render_takeoff` then runs
twice: `_tk_pair_onset` reassigns those dates so later ones go with a later first-run
`direction_ready` (the month direction would be under the bar were coding no gate; ties by
slower capability) (`tk_coding_pairing`, copula correlation, default 0.9), which moves the
pairing only, never the CDF
(`test_coding_dates_pair_with_direction_without_changing_their_distribution`). The
first run stops a month past `_TK_PAIRING_YEARS`, all the pairing reads
(`test_the_pairing_run_stops_where_the_pairing_reads`). RSI is the first time research direction is at
or under its draw's bar of baseline human hours with the coding date arrived
(`test_capability_paths_span_the_grid_and_rsi_waits_for_coding`); until that date direction's
hours hold at the bar (`test_research_direction_waits_for_coding`). Row 22 draws each bar,
lognormal around `full_human` (the *Human work at RSI* widget, the median) with 90% within
÷/× `full_human_spread` (2, not a widget: `_TK_NOT_WIDGETS`), clipped to 1–25% but not raised
to the floor, so a draw whose bar sits under the floor never reaches RSI; the RSI event, the
coding hold, `rsi_possible`, `rsi0` and `direction_ready` all read the draw's own bar, and a
spread of 1 is master's fixed bar (`test_each_scenario_draws_its_own_rsi_bar`,
`test_persistent_human_floor_above_the_bar_prevents_rsi`).

Every factor is lognormal: `z` is fixed uniform draws mapped to normal scores. r,
the judgment elasticity, its drift and ρ each carry their own literature-sized spread
(`returns_spread`, `judgment_spread`, `drift_spread`, `substitution_spread`; sources in
`TAKEOFF_MODEL.md` *Parameter uncertainty*), so FOOM is possible but not certain
(`test_the_spreads_leave_a_runaway_possible_not_certain`). `POINT_ESTIMATE` zeroes every
spread; deterministic tests use it. The per-draw values come back as `result["draws"]`.
Append new factor rows to `z`, never insert, so earlier draws stay paired across versions.
Row 21 draws each scenario's `fast_share`, logit-normal around the setting with
`fast_share_spread` its 1σ in log-odds (80%: about 8–55% around 25%;
`test_fast_share_is_drawn_per_scenario_around_its_setting`).
Row 24 draws each scenario's agent share today (`agent0`), logit-normal within the
non-training pool around `100 − training_share − experiment_share` (6.3%, the geometric mean of
OpenAI's measured 2% and the earlier 20%) with `agent_share_spread` its 1σ in log-odds (110:
80% about 1.7–19%); experiments take the rest of the pool, training stays fixed. Labor and
experiment inputs are normalized at each draw's own split, never a fixed reference split, so
today's pace stays the ECI-calibrated one; a fixed reference split would scale today's research
by the split (0.59× at 2%) and move dates through that alone. Without re-splitting, 2% and 20%
run identically (`test_each_scenario_draws_its_own_agent_share`).
Row 23 draws each scenario's `human_uplift` (theta), logit-normal around the
*Human uplift from AI coding* widget (`tk_human_uplift`, default 0.75: a judgment, Peter,
Nov 18 2026, since lower uplift needs a steep coding slope to match the staff survey) with
`human_uplift_spread` its 1σ in log-odds (1.05, not a widget: 90% within 0.15–0.85 at 0.5,
0.35–0.94 at 0.75;
`_tk_uplift_band` prints that range in the help); a centre of 0 or 1, or spread 0, holds
every draw at the centre (`test_each_scenario_draws_its_own_human_uplift`). China's run
passes `draw_rows`, so each Chinese twin uses its US scenario's theta.
Rows 25 and 26 draw each scenario's AI speed slope (`speed_slope`, lognormal) and experiments' software share (`exp_software`, logit-normal); with `copies_compute` they are off at 0 and enter both step loops (`TAKEOFF_MODEL.md`, *Fast and slow feedback*). Their spreads are in `_TK_NOT_WIDGETS`.
Row 28 draws `general_speedup` (lognormal, `general_speedup_spread`): every research hour, people's included, speeds up as capability over today's to that power, in `labor_log` in both loops; 0 in the model and the app. One ECI point is about 0.05 of log capability, so 1 adds about 5% labor speed per point and about 3 matches Jones et al.'s uniform acceleration; at 3 ultraintelligence came 3 months earlier and a 3-month wait's paired delay rose only 2.45 to 2.69 months (Dec 12; `test_the_general_speedup_speeds_every_hour_as_capability_grows`).
The fast channel's first ship takes only the latest `fast_months` of today's `pipeline_months` backlog (`_fast_shipped`, both loops): today's model already carries the rest, and shipping it again made the first quarter run 18% above today's pace (`test_the_fast_channel_ships_todays_backlog_once`). The app ships RL-style gains monthly (`tk_fast_share` 60, the fast channel; software gains only, RL's own compute share unmodeled). 60 is the low end of ECI's own split: point releases on an existing base gave 53-68% of the US labs' frontier ECI gain since 2024 (68% if only a new integer generation is a new base, 53% if o1, o3, Claude 3.5 Sonnet and Gemini 2.5 are too), over software's 86% of the model's ECI growth, so 62-79; point releases also carry RL compute, which pulls the true share lower. The app also puts a finished run into internal use when training ends (`internal_validation` 0: validation gates only the public score, the ship lag); one model cycle is `_tk_cycle_years` (`test_internal_validation_sets_when_a_finished_run_goes_into_use`). `fast_at_scale` (app 1) holds the fast gains' scale-dependent share to the compute they ship on, as trained gains are: without it the fast channel exempts its gains from compute, so a compute-poor follower gained most from shipping often (China crossed in 2031 at 60, after 2031 at 25); with it China's cadence moves its crossing by a point (`test_fast_at_scale_holds_fast_gains_to_the_compute_they_ship_on`).

Breakthroughs (`jump_share`, `jump_tail`, `jump_min_oom`, `jump_cap_oom`, `jump_taste`, `reset_chance`, `reset_min_oom`/`reset_max_oom`; `TAKEOFF_MODEL.md`, *Breakthroughs*) are off at 0 in `takeoff.DEFAULTS` and on in `_TK_DEFAULTS` (35%, 1.0, 60%). `jump_draws` draws them from their own stream keyed on the seed, so turning them on moves no other draw (`test_breakthroughs_at_zero_share_are_todays_model`). The jump share comes out of each step's smooth progress as hazard (`test_breakthroughs_keep_expected_progress`), so within the model they keep expected progress; the app adds them on top of today's measured pace, dividing `software_months` by 1 - `jump_share` more in `_tk_run` (`pace_today`, the pace the tab shows, stays the measured one), since the half-year window that sets it holds no 10x jump (`test_breakthroughs_add_to_todays_measured_pace`). A reset forgives difficulty through `forgiven` and raises that draw's ceiling (`ceiling_now` / `ceil_now`); the frozen-AI reference keeps the drawn ceiling and smooth progress. Resets raise a draw's ceiling by at most `reset_cap_oom` in all (`raised`, `result["ceiling_raised_oom"]`; `test_resets_raise_the_ceiling_at_most_the_cap`). A follower's copied inflow counts toward its difficulty at `copied_difficulty` (app 1) through the same offset as resets, `off = forgiven - copied_difficulty x follow_log` (`test_copied_ideas_count_toward_a_followers_difficulty`). A follower draws its own jumps through a Gaussian copula on its paired US rows at `jump_corr` (`test_a_followers_breakthroughs_track_its_leaders_at_the_correlation`); its rate follows its own research. Breakthroughs leak back: when `jump_share` and `tk_cn_jump_leak` are on, `_tk_run` runs China on the first US run, puts `_tk_inbound(cn, …)` in `inputs["inbound"]` and runs the US again, so every `_tk_finish` on those inputs (Pacing's levers) takes the same arrivals. Each US scenario takes its China twin's jumps (an unpaired one its neighbour's below) `tk_cn_jump_lag` months later, at `tk_cn_jump_leak` x (1 - `jump_corr`) of their size (`TestTakeoffInbound`); `simulate(inbound=…)` adds them to the software stock on arrival (`test_inbound_ideas_add_when_they_arrive`). One pass each way: China is not rerun on the second US pass. `_tk_run_cut` repeats the pass on the slowed US, and a research pause holds arrivals, in `_tk_inbound(pause=…)` and in both loops (`test_a_research_pause_holds_china_breakthroughs_until_it_ends`, `test_a_research_pause_holds_the_software_stock_while_compute_grows`). Both step loops carry jumps and inbound ideas (`compiled_loop` cases `breakthroughs`, `breakthroughs_uncapped`, `follower_breakthroughs`, `inbound`); `result["jump_times"]` / `["jump_sizes"]` hold each draw's.
Row 18 draws each scenario's software ceiling (`ceiling_low_oom`–`ceiling_high_oom`, default
6–16 orders of magnitude above today's efficiency, Forethought's range): difficulty rises so
returns to research fall linearly to 0 there (penalty −βC·ln(1−S/C); `ceiling_step` is the
exact step, `reference_software` the same closed form), so with it no draw diverges
(`test_the_software_ceiling_holds_every_draw_below_its_limit`); a high end of 0 removes it,
which the runaway tests use. Row 19 draws `scale_dependent` (median 50%, logit spread
`scale_dependent_spread`; drawn with `compute_bound_corr`, default 0.5, against ρ's draw so a substitutable scenario has fewer scale-dependent gains, `test_elasticity_and_scale_dependence_share_one_factor`; it moved the share of scenarios whose pace doubles within a year of RSI from 16% to 17%, a measure that undercounts takeoffs exhausting their ceiling inside the year, so prefer the first-year progress card's shares), row 20 `scale_lag_oom` (median 0.3, 2×, lognormal
`scale_lag_spread`): of the gains a model gets through training, that share pays off only
once models train at that many orders of magnitude more compute than the frontier had when
the gain was found (Gundlach et al. 2025). Fast gains are exempt, as the paper's scale-invariant
kind, unless `fast_at_scale` (below). `pays_off` reads the research stock found by the month the
frontier (`compute_seen`, the highest compute so far, so a cut's fall keeps it sorted,
`test_a_compute_cut_run_stopped_early_is_the_longer_run_so_far`; `stock_seen`; one sorted
search across draws) stood a lag below
the frontier when the model's run began (`run_start_scale`), adds history's balanced pace
over one lag, and never holds a model below the frozen-AI reference's trained software, so
AI-frozen research never waits and AI-driven gains wait, then count in full
(`test_scale_dependent_gains_pay_off_only_as_compute_scales`,
`test_scale_dependent_gains_wait_on_compute_rather_than_vanish`). Before today the stock is
history's balanced path, so until compute has grown one lag past today the lag cancels and
the share is held to history's software-per-compute ratio
(`test_the_lag_cancels_until_compute_outgrows_it`); at 10× that was most of the years before
ultraintelligence, which is why 3× to 100× left its median alone. It is about when a
discovered gain pays off, not how fast gains are found (that is ρ). Successors are adopted,
and re-checked at deployment, by capability as it pays off, so `capability_log` never
falls; `software_realized_log` is its algorithmic part, which the ECI reading uses.

The model starts with partial automation, today's already-assisted software progress,
and an assumed existing undeployed backlog shared with the reference. Coding productivity
ramps to the inherited milestone; overlapping endogenous coding gains use a maximum rather
than multiplying the two. Fast and successor improvements partition discoveries and each
validate a start-of-cycle snapshot. A same-compute reference freezes today's AI skills.
RSI gates on coding plus research direction under the human-hours bar
(`test_rsi_turns_on_research_direction_alone`).
From each draw's RSI, `rsi_autopilot` (default on, *Autopilot from RSI*) zeroes every stage's human
hours in the dynamics and the humans chart; the RSI outcomes keep the pre-autopilot hours
(direction, experiments, verification), which the RSI card's hover quotes
(`test_autopilot_drops_every_human_hour_from_rsi`). `serial_speedup` (default on, *Cycles speed up with
AI*) shrinks each validation by the verification stage's people/AI mix against today's and
each new training run by today's capability growth over the current one (capped at 1), so
cycles shorten once research outpaces today; `reallocate_compute` (default on, *Labs
re-split compute as AI changes*) re-splits the non-training compute between agents and
experiments by the CES first-order condition, anchored at each draw's split today and driven
only by AI's change against the frozen-AI reference
(`test_reallocation_follows_what_ai_changes`); section 1's *How the compute is split*
(`_tk_split_fig`, from `agent_share_quantiles`) draws it, and the workforce chart scales its AI copies by each draw's `agent_share` (kept per draw, float32). It moves FOOM about a point, since
only 60% of compute is re-splittable. `ceiling_returns_corr` (default 0.5) ties each draw's
ceiling rank to its r (`test_a_nearer_ceiling_comes_with_lower_returns`). Today's first run is unchanged and fixed-cycle
tests set it to 0 (`test_serial_speedup_shortens_cycles_after_rsi_and_converges`). `ai_copies` (1 in the model file; 0 in the app, whose `speed_slope` of 0.7, Trammell & Carey's work per unit of inference compute, already includes it: both on count algorithms twice) multiplies AI's speed in that
Amdahl term by the deployed model's paid-off algorithmic efficiency to that power, as more
copies on the same compute (log space, so a runaway cannot overflow;
`test_more_copies_speed_only_the_work_ai_does`). `_tk_copies_yearly` nets faster and more AI's part of
today's labor growth (Amdahl at the ladder's share today; less on top of coding, passing the
draws and a year's K; both quoted in `TAKEOFF_MODEL.md`) out of the staff-survey coding
fit, and `_tk_automation_growth` credits
it over the evidence window before research judgment is fitted. Each draw's theta is
the share of the coding gain's log that multiplies labor directly, speeding people's hours
too; `1 - theta` of it instead multiplies AI's speed inside the Amdahl and headcount terms,
so 0 keeps the gain under Amdahl's h0/h bound. `coding_log` is computed before `log_speed`
for this; theta 1 is the old step bit for bit
(`test_human_uplift_one_is_the_old_labor_equation_and_zero_slows_milestones`, the
compiled-loop `human_uplift` case). It is not deliberate human review held for safety,
which is Pacing's ban scenario (`review=`), nor a ban on using AI for research at all
(`ai_limit=`, in both step loops: the compiled-loop `no_ai` and `ai_frozen*` cases), nor an
internal deployment lag (`deploy_lag=`: research reads the newest model's help from a weekly
record `months` back, held at the lag's start, while runs, milestones and the capability path
read the newest model; the trend proxy keeps its weight but its residual, experiment growth
beyond compute, reads the model in use's date, so it shifts with a lag and holds under one
for good (`test_a_deployment_lag_holds_the_trend_proxys_ai_residual`); an `ai_limit` then applies to the lagged model; the compiled-loop `deploy_lag*`
cases, `test_a_deployment_lag_delays_help_not_training`). Under no AI, coding falls to 1 - transfer of today's, inside the ban's labor floor too, since that floor (going without AI) binds and a coding term alone would never reach the run (`test_a_ban_on_ai_takes_todays_coding_help_too`); a banned lab still out-researches 2024-25, because `baseline_inputs` fits experiment compute and hiring to hold today's pace with AI frozen. The calibration reads theta through
`takeoff.uplift_draws` (`UPLIFT_GRID` quantiles of the same logit-normal, seed-free) and
`takeoff.coding_labor` (the window's K^theta (1 - T + T A), A with AI's share sped
K^(1 - theta)x): `_tk_survey_coding` solves the one coding slope whose window coding multiple,
averaged over the draws, matches the uplift-1 fit's 1 - T + T cap^e1 (e1 at uplift 1 exactly;
`_TK_CODING_FIT_MAX` 10 where unreachable, uplift 0), and `calibrate_feedback(uplift=,
amdahl=)` uses that average as its labor term, so judgment's residual is solved at the
same uplift (`test_coding_fit_follows_uplift`,
`test_calibration_reads_coding_through_the_uplift_draws`). Transfer, AI speed and copies
are read at their defaults, as the judgment fits read transfer. `_tk_follow_uplift`, before
the sidebar widgets, re-fits `tk_coding_slope` (`_tk_coding_fit`) at the session's uplift
unless it is off the last fit (hand-set), and makes the fit the URL's auto default;
`_tk_run` uses the fit when the slope is unset; the box's top rises past 2 to hold it
(`test_coding_slope_follows_human_uplift`). `judgment_cap` (default 0,
none) caps AI research judgment at a multiple of today's
(`test_a_judgment_cap_only_ever_slows_research`); AI Futures caps taste near 4× the best
human, which maps to a larger, unmeasured number here. Coding counts as automated at the
inherited date or once a deployed model reaches the ultraintelligence threshold (`coding_capability`, from
`_tk_eci_scale`), returned as `coding_at` (what the *Full coding automation* card and the chart markers date) with `onset` left exact
(`test_a_model_at_the_coding_capability_has_automated_coding`). Research acceleration
has its own chart and 2×/5× first-crossing events (internal; no card shows them). `_tk_eci` reads each draw's capability
path as ECI at `result["eci_rates"]` (`_tk_eci_rates`): the training-compute part
(`capability_log − validated_log`) at the CC tab's frontier-grade exchange rate
(`_cc_frontier_grade_algo`, margin 3 then 5 then pooled), the algorithmic part
(`validated_log`) at whatever makes the fitted line's growth come out right, which lands
near that tab's own fixed-compute fits (`TestTakeoffEciRates`); today's growth is then
`tk_eci_today`, reached by speeding software (below). One rate
for both also fits the history but credits the algorithm-driven takeoff less: it put
ultraintelligence 7 months later. The coding test uses the same reading
(`simulate(coding_weights=…)`). The path is floored for `_TK_ECI_FLOOR_YEARS` at today's trend sped up as research speeds up (`_tk_eci_floor`: compute's share plus algorithms' share times the median scenario's research pace relative to today's, read a training-plus-validation lag earlier; shared by every scenario, as the fixed trend was; `TestTakeoffEciFloor`). Inside a research pause or compute freeze (`result['floor_holds']`, from the cut) that share of the floor is zero, read the same lag late: a paused run's pace keeps rising while its stock is held, and China's follower races this drawn path, so a floor that kept climbing would understate China passing a paused US (`test_the_eci_floor_stops_for_a_pause`)
(the shipping lag), the lift then fading over `_TK_ECI_FLOOR_FADE_YEARS` so no line steps down. The floor is 6 months, until the first new model ships: the fade hands the lift back, so a longer floor reads as a slow following year, and a lift kept instead would move the ultraintelligence dates and hide a lever's first-year effect for good (`test_the_floor_ends_when_the_first_model_ships`); the chart's view stops `_TK_ECI_VIEW_PAST_ULTRA` above the threshold.
*Show single futures* (`tk_single_futures`, off) adds three thin scenarios at the 10th, 50th and 90th percentile of RSI date, each the middle end-of-chart ECI among the `_TK_FUTURE_NEIGHBORS` nearest in RSI rank (`_tk_single_futures`), hover naming its own coding and RSI dates: the median is smooth because scenarios take off on different dates. No dots or labels, so it stays readable. The key is in `_TK_VIEW_KEYS`, off `_tk_run_seeded`'s memo key, so toggling never reruns the model (`test_single_futures_draw_three_paths_inside_the_chart`).
v7 adds a CES labor-compute mean (`substitution`), Amdahl labor gains as the human share
falls (`ai_speed`), non-AI input growth holding the frozen-AI pace (`baseline_inputs`), a
steady-state pipeline, and an `r` control (`tk_returns`) from which the app sets
difficulty = 0.5 / r (`_TK_R_REF_PARALLEL`, the default exponent), so the parallelization
setting moves returns to inputs only, not difficulty
(`test_parallelization_does_not_move_difficulty`). It still moves dates through the
experiment calibration: a higher exponent lets compute and coding explain more of the
observed experiment growth, leaving a lower fitted judgment elasticity (only with `cal_weight` above
its default of 0, which leaves the fit out because an experiment count cannot see better-chosen
experiments). The pace-factor chart (`_tk_factors_fig`) is capped at
`_TK_FACTOR_VIEW`; `_tk_multiply_fig` restates it at the median RSI date (else the view's
end) as log-scale steps from today's pace, ending on the net pace's own median, not the
steps' product, since medians don't multiply. `_tk_flow_dot` (graphviz) draws evidence → measured rate → conversion →
setting → factor → net, every step's live number from `_tk_evidence_chain` (an expander, `_tk_evidence_math`, writes the same steps as formulas with the numbers filled in, each input shown as its fit, its source, or a prior named by its sidebar setting (`test_every_input_is_derived_or_named_as_a_prior`); with transfer 0 the readings are shown at full transfer; step 8, `_tk_pace_labor`, runs the research mean backwards to the labor and raw AI speedup today's pace implies, against the staff surveys, `test_the_labor_todays_pace_implies_runs_step_7_backwards`), coloured as the factor lines; the experiment series has its own
grey (`_TK_PACE_COLOR`) because it sets today's pace, not Compute, and its evidence panel
marks where its own trend stands today (`_add_today_diamond`), not Takeoff's set pace. Exact zero-feedback equalities in tests need `baseline_inputs=0`.
Non-AI inputs (all scaled by `baseline_inputs`): staff headcount (`hiring_growth`,
`staff_after_rsi`, on each draw's RSI clock when AI transfer is on) speeds the human share
inside the Amdahl term, and experiment compute grows at `exp_share` of the frontier's log
growth, fitted against `historical_compute_rate` so the frozen-AI pace stays steady
(`test_headcount_and_experiment_compute_hold_history_steady`), or with row 27 settles at
each draw's `frozen_pace_low`–`_high` share of today's (uniform; model 1–1;
`test_the_frozen_ai_pace_settles_at_its_drawn_share`). The app sets `frozen_from_history`:
`_tk_run` passes `_tk_frozen_then`'s 2024-25 share and acceleration (software terms, compute's
points taken off both paces) and each US draw's share is share + accel / (difficulty x software
rate), in `draws["frozen_pace"]` (`test_the_frozen_ai_pace_from_history_falls_as_returns_rise`);
a follower keeps the drawn range. At 0.46 throughout it moved the
ultraintelligence median 2 months and a 3-month wait's delay not at all; the fit floors at zero, so
a draw with a high enough r has an accelerating reference. Each r implies one share, which
moves with today's pace (`TAKEOFF_MODEL.md`). The frozen-AI reference is
integrated step by step alongside the actual path (`reference_gained`), not by the
closed-form `reference_software`, since its labor and experiments now grow differently. The
pace chart's factors split exactly: compute with neither AI help nor extra staff, staff's
addition at the share people still do (zero on autopilot), AI the rest.
The sidebar's first group, *Moves the dates most* (open; the groups after it start
collapsed), holds the three controls that moved the RSI or ultraintelligence median most in
a one-at-a-time sweep at Takeoff's seed and 5,000 samples: `ultra_eci`, `eci_today` and
`returns` (`test_the_sweeps_top_three_lead_the_sidebar`). Each control went from its
default to a low and a high: its documented range scaled to 80% where one exists
(`software_months`: Epoch's 95% CI), else default ∓ 25% of the widget span, clipped; ranked
by the larger absolute month move. `cal_capability` was left out: its large move comes only
from the clipped low end, the widget floor of 1.01×, which the measured window it is computed
from rules out. No sweep result is quoted in the app, since it would go stale silently;
`TAKEOFF_MODEL.md` quotes ablation results from the checked table (*Quoted numbers* below).
Rerun the sweep, and retarget the group, after a model or default change. The boost
(`rsi_compute_boost`) multiplies each draw's log compute growth after its own
RSI date (a supplied `compute_path`'s own rise, none where it is flat:
`test_a_flat_compute_path_stays_flat_under_the_rsi_boost`; a `compute_cut` ending is no rise
either), waiting `rsi_compute_delay` (18 months) then
ramping in over `rsi_compute_ramp` (12), never in the frozen-AI reference
(`test_compute_boost_starts_at_each_draws_rsi_and_spares_the_reference`,
`test_compute_boost_waits_its_delay_then_ramps_in`): delayed, it moves the
ultraintelligence median not at all; switched on at once, 2× brings it 2 months
sooner than 1× with no delay. The rest sit in one *Advanced* expander.
AI judgment is gated by the direction stage's human share, uncapped
(`test_ai_judgment_only_counts_where_ai_directs_research`), at `judgment_today` (default 1)
times people's, with quality normalized to 1 today (`quality0_log`) so the level moves only
what handing direction over buys (`test_judgment_today_only_changes_what_handing_direction_over_buys`);
the default deliberately ignores benchmark claims that AI already out-judges experts.
`direction_adoption` (k, default 0.5, *What decides RSI*) moves direction along its curve
J^k times as fast, J = `ai_judgment_log` (AI judgment over today's AI's, transfer and cap
included; pace clipped at e^30 for runaways), passed to `workflow_state` as
`direction_pace` (`test_delegation_follows_judgment`). Still a function of capability, so RSI
stays a capability threshold. At 0.5 it brings RSI ~3 months sooner and ultraintelligence
~half a month: the RSI date marks the takeoff more than it paces it. `judgment_drift` (default 0)
changes its elasticity by that fraction per 10× of capability (`judgment_gain_log`), so b
can fall or rise as AI improves; the b card's hover gives b at 100× when it is set. A draw
that runs away numerically counts as reaching RSI then (under a human floor above the bar,
never): its capability has passed any coding milestone
(`test_a_runaway_reaches_rsi_unless_the_floor_blocks_it`). Ultraintelligence is when a
draw's ECI first reaches `tk_ultra_eci`, interpolated inside the month (`_tk_first_reach`, as
Pacing's `_pc_cross_years` reads it; ECI at RSI and at coding is read the same way,
`_tk_path_at`) (*Ultraintelligence threshold*, default
`_TK_ULTRA_ECI` = 250, read by `_tk_ultra_eci`, which falls back to 250 below
`_tk_ultra_min()` or above `_TK_ULTRA_RANGE`'s top. The minimum is the first multiple of 5
above today's trained frontier plus a year of `tk_eci_today`'s climb, so the threshold can
never sit at or under a model that already exists
(`test_ultra_minimum_sits_a_year_past_the_trained_frontier`); the input's help gives 250 in
`_TK_ULTRA_JUMP`s past that frontier. *Today's ECI growth* sits beside it under *Moves the
dates most* and *transfer* under *What decides ultraintelligence*, neither under *Advanced*
(`test_pace_and_transfer_sit_with_the_threshold`), and the pace help quotes
`_tk_pace_base_parts()`, the 2024–25 compute and algorithmic split at the current compute
setting (`test_pace_help_quotes_the_live_base`); `_tk_run` passes it to `_tk_eci` as `ultra_level`, which every card,
chart and caption reads, and Pacing's milestone takes it from there). Raising it moves RSI's
late tail through the coding shortcut, not its median
(`test_ultraintelligence_threshold_moves_the_card_chart_and_explainer`). The explainer under
the cards (`_tk_ultra_explainer`) counts in GPT-4-to-GPT-6-Astra jumps (`_TK_ULTRA_JUMP`); its
METR comparison is a one-off fit of log p80 horizon on ECI over the models in both datasets
(~1,000 work-years at 250 using all 20, ~20 using the 13 at ECI 140+), static text to refit
when either dataset moves. ECI at RSI is fixed by construction:
human hours depend only on capability, so RSI is a capability threshold.
Under the three headline cards, a row gives coding → RSI and RSI → ultraintelligence
(`_tk_gap`, the FOOM readout) with 80%/90% intervals, over draws reaching the first by the
horizon, a second past it counting as longer. Beside them, *Progress in RSI's first year*
(`takeoff.progress_years`) is Forethought's readout: capability gained in the year after RSI
in years of 2025-level ECI progress, the yearly chart's unit (`_tk_year_gain`, ~5.8×/yr
effective compute through the ECI mapping), +inf for a runaway inside the window. Forethought counts ~10×/yr, holds compute fixed and starts
at full automation, so its hover says to compare loosely. The loop, brakes and these six cards lead
the tab, above the evidence: they render into a `st.container()` slot made before
`render_rsi`, since they need its settings first. The RSI definition under the header is
followed by `_tk_rsi_odds_text`, the RSI card's 10th and 50th percentiles as times from now
(`_tk_in_time`: "in nine months", "within 15 months"), each as "a 10% chance ... within",
with `_TK_ODDS_CAVEAT` (shares of simulated scenarios, not calibrated forecasts) as a
caption under it, drawn into a
slot filled once the scenarios run so it always matches the card
(`test_grounded_thresholds_and_workflow_floor`). The cards' dates (`_tk_date`) round to the
nearest month the same way, so 8.6 months from Nov 10 reads Aug, not Jul
(`test_takeoff_card_dates_round_to_the_nearest_month`). *Human work at RSI* starts at 1%, not 0,
and its help names the current floor: hours only approach the floor, so a bar at or under it
reads *Beyond horizon* (same test). `validate()` raises one message per setting group, so a
bad input names itself (`test_each_invalid_setting_names_itself`).
One seed, `tk_seed` (default 42, *Random seed* in the sidebar), fixes every draw on the tab:
`_render_takeoff` seeds numpy's global generator for the evidence fans, and the cached
`_pc_milestone_components` and `_pc_rsi_projection_samples` take it as an argument and
draw under `_seeded_rng`, which restores the global state afterward so a cache hit and a
miss leave the same stream. The simulator seeds its own local generator from it. The same
settings give the same cards and charts across processes and reruns.
Each evidence chart, the coder projection's and the research-pace chart is built inside a
`_build()` closure passed to `_fig_memo`, which keeps the figure per process keyed on the
closure's code, the values it closes over, today, the today-forward toggle, `_FIG_MEMO_STATE`
(the ship lags and ECI dating toggles, which the ECI helpers read) and numpy's global state, and on a hit restores the state the build left. Plotly's construction
was ~0.5s of a warm rerun. A builder reaches no other session state, even through a helper:
read the setting before it, as the METR and pace charts do with `tk_eci_today`, or a changed
setting serves a stale chart (`TestFigMemo` walks every builder's calls for it). Nor data: the
memo lives on `takeoff_model`, so it outlives a data push; build the series before the builder,
as the research-pace chart does (`test_a_data_push_shows_on_the_next_run_as_in_a_fresh_process`).
The static loop diagram and brakes line draw first, above the bar. A progress bar
(`_tk_loading`, `_TK_LOADING_STEPS`), styled to the cards' height so they replace it without
the page jumping, sits above that slot and steps through
evidence, simulation, re-pairing and drawing; `render_takeoff` clears it in a `finally`
once the last chart is drawn, so it outlasts every number. Each step also draws `_TK_FREEZE_CSS` into the bar's slot, so while the bar is up the page and sidebar dim and take no clicks (the main column still scrolls); clearing the slot lifts it. The cards' slot is `st.container(key="tk_headline")`; the
global `<style>` block enlarges metrics and captions under `.st-key-tk_headline` only. Each
90% CI line goes in its own `tk_ci90_*` container (`_tk_ci`), which that block dims.
App-wide, `_BOOT_BAR` (after the tab constants, before the data load, so it knows the
landing tab) shows a loading bar on a session's first run only (`_vp_booted`). Opening on
Takeoff it is this tall box, cleared by the dispatch before the tab draws so Takeoff's own
bar takes its place. On any other tab it is `_BOOT_PILL`, a small pill pinned over the page
(`.st-key-_boot_pill`, out of the flow so nothing moves), which the dispatch clears in a
`finally` after the tab has drawn
(`test_a_first_load_of_another_tab_clears_its_loading_pill`).
`tk_dc_compute` (default on) feeds compute growth from the Data Centers tab:
`_tk_dc_compute` samples the US largest-run projection (`_pc_projection`, as Pacing does)
and averages each path over a fixed `_TK_DC_AVG_YEARS` (not the chart horizon, which
must not move dates) into one rate per draw, passed as
`simulate(compute_rates=…)`. From the end of `_TK_COMPUTE_SLOW_YEAR` (2029) each rate keeps
`compute_slowdown`% of itself (`grown`/`log_level`, exact two-rate integrals;
`test_compute_slows_to_its_late_rate_from_the_slowdown_date`). The ECI scale then uses that series' historical fit as the
compute growth behind today's trend, so only a projected change in compute growth moves ECI
(`test_compute_follows_the_data_center_projection_unless_toggled_off`). With the projection
off it still does: the flat rate is the projection only, or a lower rate would credit today's
climb to algorithms and bring dates sooner (`test_flat_compute_reads_history_from_the_data_centers`).

`train_hold=` (Pacing's *Freeze training compute*) is not a third step-loop option: `simulate`'s
setup turns it into a per-draw training-only `compute_cut`, the frontier's rise since the start,
so both loops read it as a by-use cut (`test_a_training_hold_freezes_training_compute_alone`,
the compiled-loop `train_hold` case).
`compute_freeze=` (Pacing's *Freeze compute buildup*) is the same kind of setup-time cut on
every use: the frontier's rise from the start, capped at the end, so growth resumes from the
frozen level and never makes up the time lost; a `train_hold` inside it holds training at the
frozen level rather than cutting twice (`test_a_compute_freeze_holds_every_use_and_never_catches_up`).
`giveback_ref=` (start, years, stock) shares the give-back: from the policy's start, while a
draw's own stock is below the no-policy run's (`workflow_progress["difficulty_stock"]`, kept in
`_tk_simulate`'s result only when `giveback_active`), its difficulty penalty is its drawn give-back
kept of its own stock's and the rest the reference's; a draw ahead reads its own
(`test_a_lab_ahead_of_the_no_policy_run_keeps_its_own_difficulty`; Pacing's compute reallocation
puts a quarter of draws ahead, and sharing both ways moved its delay 0.3 months, `gb_speedup.py`).
`giveback_draws` draws the share per scenario from its own stream (1 / 0.4 / 0.2 at 50 / 30 / 20%,
`test_each_scenario_draws_its_give_back_kept_from_its_own_stream`), in both loops (compiled-loop
`giveback` case). `_tk_run_cut` hands every policy run the base run's stock (`_tk_giveback`); with
every level at 1 nothing changes bit for bit
(`test_a_lab_that_falls_behind_keeps_only_giveback_kept_of_the_easier_ideas`,
`test_giveback_kept_moves_policy_delays_not_the_headline`).

`research_pause=` (Pacing's *Pause algorithmic research*) is a step-loop option in both loops:
inside it the step's research advance is dropped, so the software stock holds while compute
grows and models train on the algorithms found (`test_a_research_pause_holds_the_software_stock_while_compute_grows`,
the compiled-loop `research_pause` case). Runs started inside it keep full length, as no
algorithms arrive to cut them short for (`test_training_runs_keep_full_length_through_a_research_pause`).
The app hands both over as marker spans in the cut
schedule (`_PC_FREEZE`, `_PC_RESEARCH`, read by `_tk_cut_hold(cut, marker)`), as `_PC_HOLD` is.

A capability cap (Pacing's *Cap capability*, `_tk_finish(cap=…)`) is no `simulate` option at
all. The run takes it as an `ai_limit` at the cap's level until `_tk_cap_lift` (a training
run and validation after the cap ends), merged with any AI ban by `_tk_merge_limits`; that
limit binds only once a model passes the level, so research goes on with the capped model's
help. `_tk_cap` then holds each draw's ECI path and model at the level over the same span and
moves automated coding, RSI and ultraintelligence to where the held path reaches the ECI the
run had at each, so the path jumps at the lift (or, with a lift rate, climbs at it from the
lift; the run's research is not held to the rising level, so that delay is a lower bound). China's hours-by-ECI table reads
`model_uncapped`. Not modeled: the cap's smaller training runs delaying scale-dependent gains,
and the RSI compute boost keyed to the run's own RSI date
(`test_a_capability_cap_holds_the_path_and_moves_milestones_past_it`,
`test_a_capability_cap_holds_the_us_then_it_jumps`).

Evidence calibration uses the endpoint growth in `openai_experiment_velocity.csv`, adjusts
for assumed historical compute and coding gains, and fits a quality elasticity blended with
the prior. A supplied validated-progress ratio overrides the experiment proxy. Matched-stage
human hours can set current shares/halving times; missing inputs are zero, not invented data.
The `tk_cal_` and `tk_measure_` inputs round-trip in URLs. *Reset takeoff assumptions* resets all
Takeoff inputs and preserves RSI's; *Reset evidence settings* resets the evidence half. Workflow fit callbacks validate before changing widgets.

The model's source digest is checked on app reruns, reloads stale imported model code, and
is an explicit argument to `_tk_simulate`'s Streamlit cache. Preserve this dependency when
changing the simulator schema. Local seeded RNG and common draws support paired scenarios.
A diverged draw records nothing further
(`test_a_runaway_reaches_rsi_unless_the_floor_blocks_it`); the pace chart's view stops
at `_TK_PACE_VIEW`, since a runaway's pace reaches ~1e300.

**Two copies of the step loop.** `simulate` runs its weekly loop compiled
(`_k_draw`, numba, one draw at a time, draws in parallel up to the cgroup CPU quota,
`_cpu_quota`) whenever numba is installed; the numpy loop in `simulate` stays as the
reference and runs only with `COMPILED = False`: `theft_jump` / `weight_theft` land per draw
in both (cases `follower_theft_once`, `follower_theft_ongoing`), since the lockstep numpy loop
takes as many steps as its busiest draw, and a runaway's day-long runs made it several times
slower. Any change to the step's equations goes into both;
`test_the_compiled_loop_matches_the_numpy_loop` runs its configurations through each and allows float reordering in at most 2% of draws (results do
not depend on the thread count). Everything before and after the loop is shared. The
compiled code caches to `__pycache__` keyed on the file's mtime, so the first call after
the file changes (each deploy) compiles for ~15s locally; later processes load in ~0.4s.
Pass `_k_simulate` C-ordered, writable arrays only: a read-only one is a different numba
type and costs a second compile. `conftest.py` sets `NUMBA_NUM_THREADS=1`, as xdist
already fills the cores.
Unit tests cover accounting, snapshots, fast feedback, calibration, ordering, censoring,
convergence, and RNG isolation. AppTests cover the layout, calibration, matched hours,
URL sharing, stale imports, and exact inheritance from RSI.

The tab reads as a story, top to bottom, under the one *Takeoff* header with no warning: the model (the loop
`_TK_LOOP_HTML`, its three brakes, the headline cards for coding automation, RSI and
ultraintelligence with 80%/90% CIs, the two gaps between them and the first-year progress),
*The evidence* (the former RSI tab), then *Inside the takeoff model*: the evidence row, then *What moves the pace* (the factor chart) and *The multiplication at …* (its slider and steps; the slider starts at the month nearest the median RSI and, while it sits there, `_url_auto_defaults` keeps `tk_mult_at` out of the URL, `test_bare_url_opens_on_takeoff`; the block is a fragment, so the slider reruns only it, its `on_change` writes the URL a fragment rerun would skip, and the changed-settings badge catches up on the next full rerun, `test_the_multiplication_slider_reruns_only_its_fragment`), which sit above **1. Research speeds
up** (`_tk_pace_fig` twice: *Capability relative to 2025* (`capability=True`,
`capability_2025_quantiles`: the pace with the labor, compute and difficulty factors held
at today's, so only AI and judgment move it, axis to `_TK_CAPABILITY_VIEW`;
`test_capability_pace_holds_headcount_compute_and_difficulty_at_todays`), then the net
pace; then the factor chart, whose labor-and-compute factor splits exactly into
human labor, AI capabilities and compute (`pace_factors` `labor`/`ai`/`compute`, summing to
`resources`; `test_pace_factors_multiply_back_to_the_pace`), then *Compute going in*
(`_tk_compute_fig`, each draw's `workflow_progress["compute_log"]`, post-RSI boost included,
with the milestone medians marked), then *Where the compute goes* (`_tk_compute_split_fig`: the median budget times the median split, stacked on a log axis so the top edge is *Compute going in*'s median; `TestTakeoffComputeSplit`), then *How the compute is split*), **2. People step out of the loop**
(`_tk_humans_fig`; each stage's past is faint, the index's monthly readings through `_TK_AL_HUMAN_HOURS`, solid where a reading exists, then dotted along the index's trend from the last one to the run's start today, both with the run's own `uncertainty` spread on starting hours as 80% bands; `_tk_add_eras` heads the chart Past measured / Past no data / Future projected and marks today, off in today-forward mode.), **Anthropic's research workforce** (`_tk_workforce_fig`: heads, humans from
`_TK_HUMAN_RESEARCHERS` (3,000: the S-1/A's "majority" of ~5,300 employees in research, engineering and product) growing `_TK_HIRING_GROWTH` a year to each draw's RSI and shrinking
by `_TK_POST_RSI_DECLINE` after, and AI copies from `_TK_AI_COPIES_TODAY` (45k, a reported
figure for Anthropic, unconfirmed; all four workforce assumptions are *Advanced* inputs, `tk_wf_*`, read by
`_tk_workforce_settings`), growing with agent compute and, where `ai_copies` is above 0, algorithms; and human FTEs, each copy worth today
the automation index's share of today's work spread over those copies (~0.13 people), rising
as effective training compute to the draw's own `speed_slope`, the research equations' rule (`test_workforce_worth_follows_the_models_own_slope`). Counts
read k/M/B/T (`_tk_count`, axis `exponentformat="B"`), carried in `text` so today-forward
can still relabel the dates. A readout, never an input), **3. What it does to capability (ECI)** (no ultraintelligence line: the milestone markers date it; the two trend lines carry light labels at their right ends; a dotted line continues the US frontier's 2024–25 average pace from the best model trained by the end of 2025, `_tk_eci_base_line`, `test_the_2024_25_pace_line_leaves_the_end_2025_frontier`; plus *How fast ECI climbs*, `_tk_eci_rate_fig`: each scenario's ECI change over a centred six-month window (`_TK_ECI_RATE_WINDOW`) per year, median and middle 80%, against today's setting and the 2024–25 average; and *2025-level ECI progress in each year* reads measured years, and this year up to today, off that trained frontier (`eci['trained']`), so the trained frontier's lead over public releases is counted; and *2025-level ECI progress in
each year*, `_tk_yearly_fig`: ECI gained per calendar year over what the frontier gained
in `_TK_YEARLY_BASE_YEAR` (`_tk_year_gain`, 13.5 points, below the 15.7-point fitted trend
the ECI chart uses, so these bars read ~1.16× that trend's), a different 2025 unit from
chart 1's experiments; last year is measured off
the frontier, this year measured to today then projected, each kind its own colour; a grid
clipped at Dec 31 may end a day before Jan 1 and still keeps that year's bar
(`test_a_grid_ending_on_dec_31_keeps_that_year`); and
its line labels are placed by hand since a log axis reads an annotation's y as the exponent; under it, *When the first 2× and 3× year begins* (`_tk_render_first_burst`, `_tk_first_burst`): the share of scenarios whose first 12 months, from any start date, gain at least 2× (3×) that unit begin before each of the next three year-ends, a runaway counting from its stop and a year-end whose stretches would end past the grid left out (`TestTakeoffFirstBurst`)) and **4. When it happens, and
how fast** (`_tk_dist_fig`: density and cumulative share of the RSI and ultraintelligence
dates and the gap between them), then **5. China's takeoff** (below).
`test_default_render_and_stable_rerun` pins the order.

Today's human share comes from the automation index's mix of AL levels, on its trend today, times the
human time each level still takes in each stage: `_TK_AL_STAGE_HOURS_PRIOR` (stages x
AL0–AL5; direction keeps 85% at AL4, experiments 24%), each stage's sum of
`_TK_ACTIVITIES` (nine activities, each people's hours per level as a share of an unassisted
researcher's total; AL0 sums are `takeoff.WORKFLOW_WEIGHTS`, 20/70/10,
`test_stages_are_their_activities`; at AL3 writing code goes to 0 and directing and
reviewing AI's work peaks, `test_al3_moves_time_from_writing_code_to_directing_ai`),
used as they stand (`_tk_al_hours`, AL5 at 0; `test_hours_are_the_priors_as_they_stand`):
no speed-up setting rescales them, so today's human share (~39% on Dec 21 2026, people at ~2.6×) is
what the index's mix on its trend today (`_tk_ladder_start_row`: the fit carried from the last reading to today, AL5 trailing by its median gap, so the start moves daily until a new reading lands, `test_the_start_is_the_index_trend_carried_to_today`) and the priors imply. The evidence cards and AL4 fan still start at the last reading (`_rsi_auto_start`).
Direction keeps the most hours at every level short of AL5
(`test_people_keep_directing_until_al5`). Each stage's starting share and halving time
come from them (`_tk_human_calibration`), and section 2's table shows the arithmetic
(`test_human_share_table_reads_the_priors_as_they_stand`). Under it, *Where people's time goes* (`_tk_activity_path`) is a readout the model
never reads: each stage's fitted hours split among its activities by their priors, on the
index's projection at the median AL5 gap, and the Amdahl
ceiling (one over the human share) in mid-2027, before AL5. Its last column sets OpenAI's zero-intervention success by O*NET category beside each activity (`_OPENAI_ONET_FOR_ACTIVITY`), a cross-check that runs against the priors' order and that nothing reads (`test_time_table_sets_openai_beside_its_activities`). Step 8 of the math likewise sets OpenAI's ~3× researcher survey (`_OPENAI_SURVEY_X`) beside Anthropic's against the implied raw speedup.
Four defaults are read off RSI data at import (`TestTakeoffRsiCalibration`). Today's human
share per stage is the R&D automation index's trend today read through that stage's row
of `_TK_AL_HUMAN_HOURS` (`_tk_stage_shares`). Research hours then follow the index's own projection, not an
exponential: `_tk_ladder_curve` builds the human share over the coming years from the
ladder (AL4 from its trend today at the "AL4 reaches 90%" card's median rate, AL5 as
AL4 shifted by an AL4→AL5 gap, AL2/AL3 on their own fits, nested), times the hours per
level, one curve per stage (`test_each_stage_follows_its_own_ladder_curve`). `_tk_ladder_curves` gives each scenario its own gap, the AL5 card's floored
lognormal (`_rsi_al5_gap_shape`) from a fixed seed, so RSI carries the unmeasured AL5 rung's uncertainty; one
curve per draw (rows on an even grid). Research direction, the stage RSI is defined on, also
reads the next-step study: `_tk_nextstep_curves` (the researcher's odds of the better step
in excess of the odds left at the study's ceiling, per-draw rate over the card's range),
averaged with the ladder in *dates*, not values (`_tk_blend_in_time`,
`_TK_NEXTSTEP_WEIGHT` 0.5), so RSI lies between the two sources' dates
(`TestTakeoffDirectionCurve`); `human_curve` is (years, weighted curve, direction,
experiments, verification), elements past the second overriding stages in order. The two agree
independently: a median ~1.6 years each to 5% of direction's start.
`simulate(human_curve=…)` moves each stage along that shape in
capability-equivalent years (`workflow_state`; `test_human_hours_can_follow_a_given_curve`).
`tk_stage_trend` splits AL4 by activity (default *weighing both speeds*, Peter, Dec 21; one trend for all is an option)
(`_tk_split_al4`, `_tk_split_shares`, lines per draw from `_tk_type_draws`), through the O*NET type each activity maps to
(`_OPENAI_ONET_FOR_ACTIVITY`); activities with no type stay on the index. *Scaled* is the reading to
trust for who trails, since every type in that dataset climbs more slowly than the index, so *own
rate* also carries the dataset's slower pace. `_tk_run` moves each stage's start with it unless set by
hand (`TestTakeoffStageTrend`). *Weighing both speeds* mixes per scenario at `_tk_index_speed_odds`. Each
speed's errors differ only by a constant across a reading's groups, so each reading (the split's tasks;
whole workstreams by fuzziness, the index's own unit) gives one number, its mean miss
(`_tk_speed_evidence`); treating the groups as independent would overstate it. Weighing the tasks alone
tests the split on itself and favors own rates (`test_the_mixture_draws_its_odds`). The two readings share a
dataset, so their separate shocks somewhat overstate the evidence.
The stage halving times only set each stage's pace along its curve, as the weighted
halving over its own; all default to the index's past-year halving, so pace is 1. The
judgment elasticity (`taste_slope`, `_tk_taste_default`) is the geometric mean of three
readings, ~0.38: the next-step study's yearly odds growth raised to `_TK_ODDS_TO_JUDGMENT`
(0.5: picking the better step more often is not proportionally more research; ~0.29), and
TasteVal's compute multiplier before and after its GPT-5.2 break (`_tk_tasteval_taste`,
`_TASTEVAL_ECI_PER_DOUBLING` 15.7 and 4.6 ECI per doubling, read at today's ECI climb and
taken to quality at `_TK_TASTEVAL_TO_QUALITY` 0.5, since it saves serial time on the
experiment half of the research CES; ~0.25 and ~0.76). Both regimes are carried because a
steady final-score trend reproduces the break (the paper's Table 2: the multiplier climbs
faster per unit of score near the expert's flattening curve), so the post-break rate gets a
third of the weight; `judgment_spread` (70) keeps all three inside its 80% band
(`TestTakeoffRsiCalibration`). The coding elasticity is the yearly growth of the staff survey's gain over no AI
(`_tk_survey_coding`: ln of that growth, less more copies' part, over ln of capability's,
the gain being transfer × (raw speedup − 1), so transfer cancels; then re-solved at the
uplift draws, above). The judgment fits go
through `_tk_elasticity` against capability growth over the experiment window, which
comes from evidence (`_tk_evidence_window_growth`: the data-center compute fit times the
software trend at today's pace, each rounded to the math section's digits so its product multiplies out, `test_the_yardstick_multiplies_out_as_shown`. The baseline software doubling sets that yardstick but ECI cannot identify it (only algorithms' points a year), so the math section sets the prior beside its compute-equivalent reading, and changing it, like ECI growth, re-reads the evidence (`_tk_reread_evidence`, `test_the_baseline_doubling_rereads_the_evidence`); TasteVal is likewise read at `_TK_ECI_TODAY`), never a free assumption: an elasticity measured against one
capability rate and applied at another is inflated by their ratio. The experiment fit
runs the model's own research equation over the window, crediting compute, coding help and
the automation index's falling human share (`_tk_automation_growth`) before judgment, and
lands near the next-step fit (~0.27) and below the three-way default.

`_rsi_experiment_draws` uses a local fixed seed so the RSI fan, threshold card, and Takeoff
reuse the same paths without perturbing global RNG. `_tk_rsi_activity` shifts these to today
and annualizes slopes. `_tk_simulate` caches by these arrays as well as model source and RSI
onsets. Forward activity and mechanistic effort are alternative estimates, blended with a
fading weight, not multiplied. Current activity normalization only affects the displayed
2025-baseline fan, not today's already-assisted productivity. `_tk_simulate` still returns
2025-unit quantiles of pace, the reference's own pace and cumulative deliveries.
Its cached result keeps per draw only `capability_log`, `software_realized_log` and
`compute_log` (the factor chart reads `factor_medians`; `_TK_UNREAD` lists what it drops):
each (draws x months) array is ~3.4 MB held in memory, and Community Cloud's floor is 690 MB.

**The transfer share is a prior METR's guess anchors.** `transfer` 60 makes AI most of the all-lab ECI acceleration
(`ai_accel_share` in `takeoff_numbers.json`: pace less the pace with AI barred, over pace less 2024-25's `ppy`), near METR's ~80% for Anthropic in Oct 2026. The dates barely respond to it
because today's pace is an input and `_tk_taste_default` re-reads the judgment evidence at it, so this is not evidence for
60; holding `taste_slope` fixed shows the difference it would make.

**Research pace has one definition** (`_tk_eci_today_pace`): the frontier's ECI growth
less compute's share, over the US frontier's 2024–25 average algorithmic growth
(`_TK_PACE_BASE`, ~16.3 points a year less ~3.4 for compute), so that average is 1×.
`tk_eci_today` sets it (default `_TK_ECI_TODAY`: the US frontier as trained,
`_tk_trained_frontier`, the running best of every US lab's public models at release and
METR's Anthropic rows on Epoch's scale at first internal use, its climb smoothed by
`_metr_local_slope`, a Gaussian-kernel local-linear slope over ~6 months, read at the latest
model: 26.5 → 1.79×). Both the baseline and the climb leave out inference tiers
(`_eci_pace_frontier`: OpenAI's Pro models, a released model on more inference compute), which
lift late 2025 and read every later model slow: with them the default was 25.5 → 1.60×, with
ultraintelligence's median unmoved (`TestInferenceTier`); its `on_change` re-reads the evidence at that pace
(`_tk_evidence_settings`); `_tk_run`
divides `software_months` by it and reports it as `pace_today`, where chart 1 starts. No
separate pace input exists to disagree with it
(`test_default_is_the_smoothed_frontier_climb_and_pace_is_derived`). Section 1 opens with
*Research pace so far* (`_tk_render_pace_so_far`), that smoothed pace for the trained
frontier and the two public lines, ending at the model's start. Each draw keeps its activity spread
around it. Rebase each draw before taking quantiles; never multiply quantile bands.
The simulator records ongoing production separately from delivery-window rates, which
remain available for internal diagnostics and the validated milestone definitions.

## 5. China's takeoff (`_tk_render_china`, `_cn_tk_*`)

The last section runs China through the same model as a **follower** of the US scenarios
(`TAKEOFF_MODEL.md`, *Followers*): `_cn_tk_run(today, run)` takes `_tk_run`'s result, so
draw *i* of every structural setting is the US's draw *i*, and the three cards' *Behind the
US* lines are paired per-draw gaps (`_tk_gap`, censored like the takeoff gaps). Load-bearing:

1. **China's level today is its measured frontier** (`_cn_tk_levels`): the scored
   frontier's blended anchor (`_cc_frontier_anchor`, uniform over its spread), carried to
   today on China's measured slope plus China's internal lead before release (`cn_ship_lag`,
   21 days, drawn in China's settings here and in Pacing's sidebar, one key;
   `test_chinas_internal_lead_is_one_setting_on_both_tabs`;
   `test_chinas_level_is_the_scored_anchor_carried_to_today`). No unscored or held-back model
   is assumed. `_cn_tk_lift` still splits any slope above the measured across own research,
   distillation and the leak in proportion to their measured rates, not all to own research,
   the one channel that survives a US pause
   (`test_a_higher_slope_lifts_every_copying_channel_in_proportion`).
2. **Every rate is the China tab's split** (`_cn_tk_calibration`, `_cc_cn_channels` at
   Pacing's default payoff): own research is the innovation residual (floored at
   `_CN_TK_INNOVATION_FLOOR`); distillation is calibrated as today's measured rate over
   today's gap to the US *released* frontier (the Takeoff path a ship lag back). The leak
   share is `_cn_tk_leak`, one definition for both tabs: China's diffusion over the US
   frontier's algorithmic climb on the *same* window (its slope since `_CC_CALIB_SINCE` less
   compute's share), ~33%, not over Takeoff's faster pace today, which mixed windows and read
   19%. Before today the US software path runs back at that window rate, so the leak today
   is the measured flow and grows as the US's faster climb arrives. Each leaked idea arrives
   spread evenly over `absorb` years (`takeoff.LEAK_POINTS`), so a cut fades rather than
   steps. The sliders scale those (`tk_cn_distill`, 75 by default for the labs' 2026 defenses, CHINA_COMPUTE_JUDGMENTS.md, 17; `tk_cn_leak`; % of the measured),
   theft is a share of US algorithmic progress (`tk_cn_theft`, default 0); weight theft is
   not modeled here (Pacing has it). Distillation closes on the released frontier, leaked
   and stolen ideas on the trained one.
3. **Training and experiments grow apart**: training on `_CN_TK_COMPUTE_OPTIONS`
   (`tk_cn_compute`, the export-control band by default) against ×2.12 history;
   experiments on China's total installed compute from `china_compute_sources.csv`
   (`_CN_TK_EXP_HIST_YEARS` history, `_CN_TK_EXP_FWD_YEARS` projection, lognormal
   `_CN_TK_EXP_SPREAD`). The fitted share of that growth is 0 in most of China's scenarios
   (its measured research pace is slow), so a policy cut to installed compute is taken
   whole instead of at that share, or no chip control would reach China's research
   (`test_a_cut_to_experiment_compute_slows_a_follower_whose_share_is_zero`). The
   export-control law (`cn_export_law`, on by default) enters the same way, as a path
   against the pre-law rate, and lowers the training band (CHINA_COMPUTE_JUDGMENTS.md, 16;
   `test_the_law_reaches_experiments_as_a_policy_path`).
4. **The ECI path is floored like the US's** (China's own slope for
   `_TK_ECI_FLOOR_YEARS`, fading), and the source table (`_cn_tk_source_rows`) quotes
   each source's median gain, which need not add to the median total.

China runs on every k-th US scenario only (`_cn_tk_rows`, at most `_CN_TK_DRAWS` = 625),
each with its twin's exact draws (`simulate(draw_rows=…)` draws for the full run and keeps
those rows): a run's cost is per loop iteration, set by the most event-dense scenario, so
this cuts it from ~14 s to ~5 s at production samples while the lags move by under a week.
The cards and lags are over those pairs. Headcount is not an input: China's ~10× fewer
researchers per lab (and its smaller experiment compute) are already in the measured
innovation rate it is calibrated to (`software_scale`, ~0.17 of the US's). AI labor runs on
compute, so as AI takes over today's human share of the work that multiple moves to
`_cn_tk_automated_scale`, China's installed compute over the US's today to the
`parallelization` power (~0.36); its slower compute growth is separate, in its rates
(`test_automation_moves_a_follower_to_its_automated_research_rate`). A weight theft lands
in each scenario at its own date, since scenarios step on their own clocks
(`test_weight_theft_lands_in_every_draw_on_its_date`). `_tk_run_seeded` computes the US run once per rerun for Pacing
and this section. `_cn_tk_simulate` caches the run (model digest in its key).

**How the section reads**, top to bottom: a bold takeaway (`_fn_line`: the median gap to
automated coding and ultraintelligence, and copying's share of China's ECI gain to
end-2028); *Where each side starts today* (`_cn_tk_start_rows`), which is where internal
models and release lags are explained. Each *How* cell is one clause; the full derivation
hangs off that row's label in the `_fn_caption` under the table
(`test_china_section_says_where_each_side_starts`). The table gives each side's best release, the
trained level the model starts from and how (both sides a range: the US's per scenario the
higher of its latest Anthropic internal model, projected from METR's AECI with that
projection's residual sd, and its release frontier's blended anchor plus the ship lag, each
carried at the pace (`_tk_start_draws`; every display quotes the 20,000-draw median,
`_tk_trained_now`, and each run's draws shift its paths and coding level as offsets from it;
`TestTkStartDraws`); China's its anchor plus its ship lag), and the pace both as the model uses it and like for like on releases. That last
column is the section's key caveat: on releases the two climb at nearly the same pace
(the column reads both live); the model's US starts faster because its
trained frontier counts Anthropic's internal models, which have no Chinese counterpart in
the data. Then the cards, the chart (US releases and the trained frontier with internal
models drawn in, and China's start as a marker with its range), and the sources table
(all-zero rows dropped). `test_china_section_says_where_each_side_starts`. The chart (`_cn_tk_fig`) gives each side Pacing's hue, the US blue and China red (`_TK_US`, `_TK_CN`, also section 3's; the ultraintelligence line neutral gray): measured lines thin, the US trained frontier (`eci['trained']`) a darker blue and its releases a lighter one, each joined by a dotted segment to where its projection starts today; hovers are per point. Under it, *Pace over time* (`_cn_tk_pace`, `_cn_tk_pace_fig`): the ECI each side gained in the year to each quarter end, Q1 2024 to Q4 2030, measured off Epoch's full-history step frontiers through the last quarter end, then each scenario's path less its level a year earlier (median, middle 80%), on a log axis because the takeoff's band reaches hundreds (`test_pace_over_time_is_quarterly_measured_then_projected`). The gap row's *How* quotes the Release Lag tab's measured Claude frontier lead. China's start is
measured models only, and the table says so.

Automated coding is dated no later than ultraintelligence, on both sides (`_tk_run` caps
`coding_at` at `eci["ultra"]`): the simulator checks the coding level on its own capability,
the ECI path adds the early-trend floor, so a low threshold reached it first
(`test_coding_is_never_dated_after_ultraintelligence`). Stolen weights top up China's
*deployed* model, not its research stock, so ongoing theft keeps it level. Tests that capture
`takeoff.simulate` keep only calls without `follower`, since China's run comes last.
Guarded by `TestChinaTakeoff` (unit), the follower tests in `test_takeoff_model.py`, and
`test_china_takeoff_lags_the_us_and_follows_its_settings` (integration).

## RSI tab (now the evidence half of Takeoff)

The RSI tab merged into Takeoff: `render_takeoff()` draws the shared *Project through*
(`tk_end_year`), the header, then `render_rsi(end_year)` under *The evidence*,
then *The takeoff model*. The evidence charts project through that year capped at
`_RSI_MAX_END_YEAR` (2031), on a weekly grid (`_fan_days`; a day is under a pixel). The rest of this
section still says "RSI tab" for that half; `_pc_rsi_onset` only reads its widget keys,
since a drawn widget's key cannot be reassigned in the same run. `test_default_render_and_
stable_rerun` pins the order; tests find Takeoff's own charts after the RSI projection's
CDF (`_tk_charts`).

Under the headline cards, `_tk_render_jump_bar()` links every section (`_TK_JUMP_ROWS`) by
its `?to=` id (`_heading_anchor`, Streamlit's own slug rule), scrolled in place by the
anchor script (`test_jump_bar_targets_every_heading`). Each evidence section but the
milestones and coder projection (the synthesis) and METR's assessment (read in full) is
`_evidence_section()`: its heading
(shrunk under `ev_head_*` by the style block),
then one collapsed expander labelled with the latest reading against its bar
(`_rsi_evidence_summary`); the section's charts sit inside
(`test_evidence_sections_fold_under_their_headings`).

Inside the takeoff model, detail sits in expanders under each heading, in this order: the
coder projection's milestone table (*Milestone weights and dates*, *Set your own weights*
nested); after the evidence-to-pace diagram, *The math, step by step*, then *Why this isn't
METR's ~2×* (`_tk_render_pace_vs_metr`), then *What moves the pace* with *The
multiplication at …* nested (labelled from `tk_mult_at`, keyed so a slider move keeps it
open); *Compute* (the three compute charts); the human-share tables; the workforce
(under section 2, an expander, not a heading, so the jump bar skips it); and the ECI pace
pair. `test_default_render_and_stable_rerun` lists them.

`render_rsi()` runs the R&D automation index, then CoBench,
then the staff survey, then
merged code per person, OpenAI experiment velocity, OpenAI's internal task horizon, research direction, then TasteVal
(`_render_rsi_tasteval()`), RSI Bench, base-model perplexity, Anthropic vs OpenAI on ECI, then *Capabilities Milestones* + *Automated coder projection* (`_pc_render_milestones()`,
moved here from the Pacing tab), then METR's assessment and the research pace it implies
(`_render_rsi_metr`), last; the pace it implies opens section 1 (`_tk_render_pace_so_far`).
Tests find the takeoff model's charts after that pace chart (`_evidence_end_index`). The CoBench section plots that eval — Anthropic's
internal AI R&D benchmark — against release
date, with a fitted trend, a projection fan and `_RSI_SUBSTITUTION_BAR` drawn as
its bar (Anthropic's own stated score for a model that could fully substitute for
its research staff — not a benchmark ceiling). Four things are load-bearing:

1. **The fit is logit-space**, like RLI: CoBench is a bounded success
   rate and a score-space line runs through 100%.
2. **Only a single OLS basis is offered.** Four frontier points cannot distinguish
   a line from a bend, so there is no piecewise or superexponential option and no
   backtest vantage-point selector. Don't add them by copying another tab.
3. **The default rate CI is widened, not the convention.** The segments disagree,
   so `_rsi_dt_ci()` takes the usual fit/2..fit×2 interval and widens it to
   span every segment rate **and** the slope's 80% t-interval (`_dt_t_interval`,
   `_DT_T80` multipliers by residual dof, decaying to the normal limit as points
   accumulate). A t-interval that cannot exclude a flat slope caps the slow edge at
   `_DT_CAP_DAYS` (flat at every horizon the app offers); the staff survey gets the
   same treatment via `_rsi_survey_dt_ci()`. Neither reaches the cap today (two
   residual dof each). It can only widen — `test_dt_ci_default_spans_both_segment_rates`
   and `test_small_sample_ci_widens_both_rsi_fits` hold that (the latter pins the
   live edges; retarget it when a new round moves the interval).
4. **`date_known` drives the "~" prefix** via `_rsi_date_label()`. Mythos Preview has
   no published release record (its date is read off AISI's narrow cyber
   figure) and Model 2 (internal) is unreleased with its name
   redacted; Mythos 5 ships with Fable 5 on 2026-06-09, which puts it *below* the
   running max and off the frontier. Opus 5 and Mythos 5.1 come from the Fable 5.1
   system card's larger problem set, carried onto the Risk Report's by Mythos 5's
   ratio across the two (`_RSI_SYSCARD_RESCALE`) — an assumption each hover states.

CoBench is filtered for difficulty (mostly problems Mythos Preview failed at least
once in three tries) and run at a 300k-token budget, so scores don't compare to
public AI R&D suites — the fine print has to keep saying so.

**The sections chart; the cards date.** Each of the four draws its bar and stops
there, with no per-section ETA or row of projected values under the fan: that would
restate what the milestone card below already says. Every bar is dated once, on its card
(`test_the_sections_chart_and_the_cards_date`); that each card still reproduces
its own section's fit is pinned unit-side, per section, by
`test_eta_reproduces_the_section_defaults`. Don't re-add an in-section ETA.

The tab's second section (`_render_rsi_automation()`) is the most direct of its
series: not a score or an output count but the share of Anthropic's own AI R&D
work a Claude judge rates at each rung of Epoch's automation scale, from
`anthropic_rd_automation.csv` (weekly) via `load_rsi_automation()`, which averages
each month's bars: the rule that reproduces the months the earlier edition published
(`test_monthly_means_reproduce_the_earlier_editions_months`). **One chart carries
all of it** — the three measured rungs (AL2+, AL3+, AL4+), the AL4 projection,
and AL5 projected off the rungs' spacing — with both fans dated against a single
bar, `_RSI_AUTO_TARGET` = `_RSI_AL5_TARGET` = 90%. A standalone AL5 section and a
ladder-collapse diagnostic were folded in here;
`test_the_rsi_tab_has_one_automation_chart` keeps them from drifting back apart.
Nine things are load-bearing.

1. **The columns are cumulative, not per-band.** `al3_plus` is “at AL3 or
   above”, i.e. a boundary of the stacked figure. Cumulative because that is
   the monotone bounded quantity a logit fit wants: a single band's height
   rises and then falls as work moves up past it, so the AL3 *band* is
   shrinking while AL3+ still climbs.
2. **Every value is digitized; the figure prints only its last (51%, Nov 28 2026).**
   `al4` is the figure's AL4+ line; `al4_dig` reads the same share off the AL4 band's
   edge and must match it within 0.4pt (`test_band_edges_reproduce_the_al4_line`) —
   the calibration guard on the method used for the other rungs.
3. **Saturated and floor months are dropped before fitting**
   (`_rsi_auto_points`, outside `_RSI_AUTO_FLOOR`..`_RSI_AUTO_SAT_HI`). AL2+
   passes 99% in May 2026 and AL1+ in December 2025; one pixel moves a share
   that close to the ceiling further in log-odds than a month of progress does.
   AL1+ is carried in the CSV for the nesting check only and is deliberately
   not in `_RSI_AUTO_LADDER` — every usable month of it is already above 92%.
4. **AL4's months under `_RSI_AUTO_FIT_FROM` (5%, so before May 2026) are charted and
   never fitted.** Near zero a point or two is most of the log-odds climb: with March and
   April in, the odds double every 44 days, the line runs 8pt above November, and refits
   on earlier months predicted the next one 12–18pt too high. From May the doubling is
   61–66 days over any of the last 3 to 7 months
   (`test_the_fit_tracks_the_readings_and_predicted_the_held_out_months`). Under
   `_RSI_AUTO_READ_FROM` (1%) there is no reading to quote; between the two a month
   draws hollow with its whisker.
5. **The position CI starts from the figure's own published interval**
   (`_rsi_auto_pos_sigma`, quoted at 90%, hence the 1.645), widened for a
   bend: `_rsi_auto_start` starts on the fit with an 80% band reaching the latest
   reading, and `_rsi_auto_dt_ci` stretches the slow edge to the last four months'
   (`_RSI_AUTO_RECENT_N`) own 80% t-interval. Widened, not refitted: four points can't
   tell a bend from noise. Neither moves much while those months climb at the fit's rate.
6. **AL5 has no observations at all.** It is absent in every rated month and the
   post says Claude “is not operating fully autonomously for any measured
   subset”. Its curve is the AL4 rung shifted, so the band carries the AL4
   fit's uncertainty and the lag's — *not* whether a ladder measured inside
   supervised work says anything about the step that removes the supervisor.
   That is the dominant uncertainty, it is structural rather than statistical,
   and it is stated in a visible `_fn_line` rather than a hover.
   `test_al5_has_no_column_at_all` fails the moment a refresh adds any AL5 data,
   at which point the section should be rebuilt on it.
7. **The lag is measured at a reference share, and the reference matters.**
   `_rsi_auto_lag` compares two rungs' fitted crossings of `_RSI_AUTO_LADDER_REF` (50%).
   AL2 and AL3 are parallel (odds doubling every ~40 days) but AL4 climbs slower (~66),
   so the AL3→AL4 gap runs 6 to 12 months over `_RSI_AUTO_REF_SWEEP`; the cards quote
   the sweep instead of implying one number, and AL5 is assumed to climb at AL4's rate.
   `test_al4_climbs_slower_than_the_parallel_rungs_below` pins it: past 2x apart, the
   shift model needs rethinking.
8. **The zeros censor the lag from below, off AL4's readings, not its line.**
   `_rsi_al5_lag` takes the larger of the ladder extrapolation (continue the measured
   step-to-step increment, 11.7 months live) and `censor`, the time since AL4's own
   readings left the figure's ~`_RSI_AUTO_FLOOR` floor (9.6). Read off the fitted line
   run back instead, the floor crossing lands in May 2025, months before AL4 left zero,
   and the lag reads 17.9 (Peter, Dec 27 2026: use the readings). The cost is that the
   drawn AL5 line, a copy of AL4's, passes ~2% in the last rated month, where AL5 read
   zero. `test_the_absent_al5_band_censors_the_lag_from_below`. The lag is drawn as a
   floored lognormal (`_rsi_al5_gap_shape`): its median is that lag,
   its floor the shortest rung-to-rung step measured over
   `_RSI_AUTO_REF_SWEEP` (`floor`, at most `_RSI_AL5_FLOOR_MAX_SHARE` of the
   median), and its 90th percentile `_RSI_AL5_TAU_HI_MULT`x the larger of the
   lag and `slow`, the same lag read off the recent AL4 months alone
   (`test_lag_slow_edge_reads_the_recent_al4_months`), but never under
   `_RSI_AL5_TAU_HI_MIN_DAYS` (4 years: a judgment, Peter, Nov 18 2026, not a fit;
   it binds today, `test_lag_tail_is_at_least_four_years`). A lag set by hand with
   no `slow` keeps 2x itself, so a zero lag still reproduces AL4
   (`test_al5_is_the_al4_curve_shifted`). A median at the
   measured spacing with the slow reading only in the tail; three pinned
   points leave the far tail no freedom, so
   move the 90th percentile to change it
   (`test_lag_band_is_a_long_tail_above_the_shortest_measured_step`).
   `rsi_al5_lag_mo` moves the chart's fan and the section's own card only. The AL5 *milestone*
   card is read off the simulation (`_tk_al5_at`): each scenario's gap along its own pace of
   progress, capped at its RSI date under *Autopilot from RSI*, so it cannot fall after RSI. It is
   an output: the run reads the gap, never the card, so nothing is circular. The run starts
   below the cards, so `_fill_al5_card` draws into a slot, the raw trend until then
   (`TestAl5FollowsTheRun`, `test_the_al5_card_follows_the_simulation`).
9. **Both fans come off the same sampled AL4 paths**, AL5's being those paths
   shifted per sample, so the two cannot tell different stories about the rung
   they share; `_pc_rsi_al5_eta` likewise calls `_pc_rsi_auto_eta` and shifts
   it, and a zero lag reproduces the AL4 card exactly
   (`test_al5_is_the_al4_curve_shifted`).

Two chart details are deliberate. The two fans share **one legend entry
each** rather than the app's usual three-per-fan: six keys for two objects
covered the fans they labelled, so the legend moved above the plot too. And
AL5's measured zeros are drawn as a **flat line, not markers** — AL4's own
pre-March zeros occupy the same seven points, and as markers the two were
indistinguishable rings sitting on each other. The y-axis is floored at -3 so
that line is not swallowed by the axis.

The caveats ride the caption's hovers rather than a paragraph: the workstreams carry a
frozen July 2026 staff-time weighting, and the levels come from a Claude judge that agreed
with staff about as often as staff agreed with each other (exactly 59% of the time against
35% between two humans in the earlier edition, the disagreement concentrated at the AL3/AL4
boundary this series is drawn at). Guarded by `TestRsiAutomation`,
`TestRsiAutomationLadder` and `TestRsiAl5`.

The tab's third section (`_render_rsi_survey()`) charts the report's other
substitution series, the internal staff survey (§3.4.2): self-reported output
multiple against no AI assistance, from `_RSI_SURVEY` via `load_rsi_survey()`,
fitted and projected on **log(multiple − 1)**, the gain over no AI, by the one
`_rsi_survey_fit` the chart, the milestone card and Takeoff's coding elasticity share
(`test_survey_fits_the_gain_over_no_ai`). A multiple has no ceiling to bound it
against, so its gain compounds the way METR's horizon does rather than saturating
like a percentage; log(multiple) looks the natural form but bends upward while the
gain is small, since 1× is no help. Three things are load-bearing. Rows marked `metr` are read off METR's
*Informal self-reported uplift* chart (Nov 2026): targeted surveys for Claude 3.7
Sonnet and Opus 4 (whose system-card round gave only a bound), and broad Slack polls
for Opus 4.6, Mythos 5 and Model 4 (12×); a METR reading of a round already listed is
not added twice. They are fitted like the rest (the gain grows ~12×/yr; METR's own
exponential fit, on the multiple itself, is 3.9×/yr). The carried-over Model 2 estimate is gone, superseded by
real later readings (`test_survey_eta_fits_every_round_metrs_included`). The rounds do not
report the same statistic on the same sample (medians on superusers, then on a
broader sample, then a geometric mean on an opt-in poll), so each point carries
its `note` on hover and the caption says the rounds differ.
The fan runs to the tab's *Project through* year like every chart, but the log axis
stops at `_RSI_MULTIPLE_VIEW`× the bar (the code chart likewise): at the fitted doubling
time the median runs orders of magnitude past the data by end-decade, which would squash
the measured points into the bottom decile. The chart draws
`_PC_RSI_SURVEY_TARGET_X` as its bar, the same one the milestone card dates.

The tab's fourth section (`_render_rsi_code()`) is the counted counterpart to
that survey: lines changed per active contributor per quarter, as a multiple of
the pre-2025 average, from `anthropic_code_per_contributor.csv` (weekly) via `load_rsi_code()`, fitted on
log(multiple) like the survey and dated against `_RSI_CODE_TARGET` = 30x. Four
things are load-bearing.

1. **Only the bars from `_RSI_CODE_FIT_FROM` are fitted.** The earlier ones are
   the baseline the multiple is taken against — they average to 1 by
   construction, so there is no trend in them to fit, and pooling them halves
   the slope (`test_fit_runs_on_the_2025_bars_only`). The ones the chart shows
   are drawn hollow; the x-axis opens at `_RSI_CODE_CHART_FROM` rather than at
   the first bar, since flat quarters only stretch the axis. All of them stay
   in the data either way — their mean is the calibration guard on the
   digitization.
2. **A quarter still running is fitted, at the middle of the days it covers**
   (`test_loader_dates_each_quarter_at_the_middle_of_its_days`): its quarter's
   midpoint would date it later than its data.
3. **The position CI starts at `_RSI_CODE_POS_FACTOR`**, not the survey's
   one-significant-figure allowance: this series is counted, not self-reported.
   Every fitted evidence fan starts on the fit (`_fan_start_on_trend`),
   widened so the 80% band reaches the latest reading, with the doubling time
   lognormal around the fit's own (`_lognormal_around`), so each fan's median
   continues its trend line (`TestFanFollowsTrend`). The rate CI is
   `_dt_ci_t_widened` like the other two.
4. **The target label is added by hand**, here and on the survey chart's
   `_PC_RSI_SURVEY_TARGET_X` bar. On a log axis plotly reads an annotation's y
   as the exponent, so `add_hline(annotation_text=…)` parks the label at 10^30
   and off the chart. This chart's axis is also `dtick=1`: three decades of
   minor tick labels bury the four that matter.

The S-1/A's Q3 2026 code per engineer ("over 45 times" the 2024 average) is not a row: this series covers the quarter on one definition.

OpenAI's lines changed per active contributor (`openai_code_per_contributor.csv`, `load_rsi_openai_code`) runs beside it in blue, everything of Anthropic's in orange: each lab against its own pre-2025 average, so the slopes compare and the levels do not (OpenAI's leaves tests out). It never enters Anthropic's fit; averaged by quarter (`load_rsi_openai_code_quarters`) it has its own, dotted on the chart and behind the `oai_code_30x` card, in the coder blend at equal weight since Anthropic's card has passed the bar (`test_eta_reproduces_the_section_defaults`). `_rsi_openai_code_shown` thins the daily 28-day average to one point a week from the chart's left edge, keeping the latest (`test_openai_line_sits_on_its_own_baseline_outside_the_fit`).

Lines changed is an output proxy a coding model inflates directly, so the caption
and the milestone card's hover both have to keep saying it measures how much code
ships, not how much research it settles. Guarded by `TestRsiCode`.

The tab's fifth section (`_render_rsi_direction()`) charts Anthropic's Claude
Code detour study from `_RSI_DIR_RAW` via `load_rsi_direction()`: `_RSI_DIR_N`
turns where one of its own researchers went the wrong way, replayed to each
model, with a judge that has seen the finished session picking the better next
step. Three things are load-bearing.

1. **The bar is the study's own annotated practical ceiling**, `_RSI_DIR_TARGET`
   = 90%: what an *oracle* — a model shown the resolved session — scores against
   the same researchers, and the only threshold the source names. The fit is
   plain logit space like CoBench's, so the bar is reachable; scaling the odds
   by the ceiling instead was tried and makes it asymptotic, which is a
   different claim than the one the card dates.
   `test_fit_is_logit_space_against_the_studys_own_ceiling` pins both.
2. **The dates decide the frontier, not the figure's row order.** That figure is
   not chronological (it prints Sonnet 4.6 above Opus 4.6, which shipped twelve
   days earlier), so Opus 4.7 — released after Mythos Preview and scoring under
   it — sits off the running max, as Mythos 5 does on CoBench. Mythos Preview
   carries the same unpublished date the CoBench series does, hence the "~".
3. **The level is not "how often Claude out-researches a human."** The turns
   were *selected* for having room for improvement, so what the series carries
   is the trend in that comparison, not its level; the caption's hovers say so,
   and the milestone card's does too. Only the frontier is labelled in the chart
   (`_rsi_dir_label_positions()`, which also drops a crowded frontier point's
   label below the line) — nine models inside twenty-five months collide at a
   fixed `top center`.

The rate CI is `_rsi_dir_dt_ci()`, and the survey's is `_rsi_survey_dt_ci()`;
both are `_dt_ci_t_widened()`, the shared [DT/2, DT×2]-widened-to-the-t-interval
rule.

The sixth section (`_render_rsi_tasteval()`) is TasteVal, outside the automated-coder
blend but feeding Takeoff's judgment elasticity: Table 2's compute multipliers on a log
axis with the paper's two fits split at GPT-5.2 (`_tasteval_fit`) against a 1× expert
line (the fits take the paper's frontier set plus the frontier models P-Zero's leaderboard scored since, Fable 5.2 and GPT-6.2 Astra, which P-Zero's own fits leave out; `test_fit_reproduces_the_papers_doubling_times` holds the paper set to its 14.0 and 3.0 months through `_TASTEVAL_PAPER_LAST`), plus `_TASTEVAL_ESTIMATE`'s unscored models (none now) as orange diamonds read off ECI (`_tasteval_eci_estimate`: log2 multiplier on ECI over the scored post-break models, 80% from its residual sd; outside every fit; drop the name once P-Zero's row lands, `test_unscored_models_are_estimated_from_eci`), then the prediction sigmoid (`_tasteval_predict_mase`) against the card's
90% bar: the paper's, refit with the models P-Zero scored since (`_TASTEVAL_PREDICT_HELDOUT`, Fable 5.2, drawn in orange), 1/CI-weighted over Figure 7's ten digitized models plus those; the same fit on the ten alone returns the paper's path (`test_refit_reproduces_the_paper_then_adds_the_later_models`). The multiplier runs on as a fan from the post-GPT-5.2 fit (80% from half to double its doubling time, widened to the t-interval) with today's diamond; no bar or ETA, since the expert line is already passed and the card dates the prediction curve (`test_tasteval_section_charts_without_dating`).

`_render_rsi_metr()` sets METR's AECI (`metr_aeci.csv`, `load_metr_aeci`) against
Epoch's ECI on one chart, Anthropic's models at their estimated end of training (`produced`, with its plausible window as a segment; METR dated by staff availability, which barely moves its 1.90×): Claude models on both indexes, internal models' projected ECI
(`_metr_on_eci`: AECI less Claude's AECI–ECI gap, which `_metr_gap_trend` fits as growing
~2.9 points a year since 2025, 80% bars from its residual sd; Model 3 Early is matched to
Fable 5.2, per its system card, and the models after it, Model 3 and Model 4, take Fable 5.2's
own gap (2.9) instead of the trend's (~4.4), since it sits under the line where Mythos 5 and
5.1 sit on it), other labs' record-setting
AECI points, METR's fit carried to today, and where the takeoff model's ECI starts. Its
caption says why the indexes differ (shape is the index, colour the models, grey diamonds today's estimates). `TestMetrAeci` holds the digitization to METR's printed slopes and Model 4.

Internal models newer than METR's assessment come from Anthropic's own AECI chart
(`anthropic_aeci.csv`, Kaplan, Dec 2026; Model 5 and Opus 5.6 ("Model 6" there), which Kaplan's chart lacks, from the
same 4 December scores in Jones et al.'s working paper, Figure 1, read off its vector markers;
Model 7 is the paper's name for Kaplan's Nov 2026 model, at the AI R&D Risk Update's 187.7
rather than Kaplan's 186.3, read off its figure): `_metr_on_eci()` called without rows appends them
(`_aeci_later_internal`), on Epoch's scale as AECI less that chart's gap for the newest Claude Epoch scores at their date, with
training finish `_AECI_FINISH_LEAD` (7 days, assumed) before internal release. So they reach the trained frontier, today's
pace (`_TK_ECI_TODAY`), the start draws, Release Lag and Pacing, but not METR's fits, which
pass METR's rows explicitly. METR's chart draws them apart from its fit, as orange triangles (that chart's AECI) and squares (projected ECI), training ending `_AECI_FINISH_LEAD` before internal release (`test_metr_chart_carries_the_internal_models_after_metrs`). The two charts put Model 4 within 0.2 ECI of each other this way
(`TestAnthropicAeci`). Model 7 takes Opus 5.6's gap (7.13 on Epoch's Dec 31 scores, 8.89 on Dec 23's), a central pick, not a fixed bias: recent
Claude gaps of 6.2-8.8 (Opus 5 to Opus 5.6) put it at ECI 178.9-181.5, Fable 5.2's 6.79 at 180.9. A model that ships leaves the internal points: Opus 5.6 is the papers' Model 6 (its system card), so it carries its public name and Epoch's score, and joins the trained frontier at its first internal use (`_tk_trained_frontier`); one Epoch has not scored yet joins the released frontier "(est. from AECI)" (`_aeci_estimates`, `TestAeciEstimates`). Claude's gap runs ~3
points above GPT's on Epoch's math, puzzle and game benchmarks, whose share of ECI keeps rising,
so recheck the gap when Epoch scores the next Claude model.

`_render_rsi_horizon()` (*How long a task AI finishes alone*) leads with each lab's success on 2-4
hour tasks by month, which needs no explaining, then charts both labs' 50% task horizons, the number
the forecast reads. One section, not two: the horizon sums up the success curve, so the pair read as
rival measures. Each month's
horizon is fitted here, an OLS of log-odds success on log2 duration across the bins at their
geometric midpoints (`_rsi_horizon_of`), the same fit for OpenAI (`openai_task_success.csv`,
`load_rsi_horizon`) and Anthropic (`anthropic_autonomous_completion.csv`,
`load_rsi_completion_horizon`). Only OpenAI's reaches the forecast: its 80% range and its 40h card
share `_rsi_horizon_draws`, on its own generator so the cards after it keep their draws, and the
card is in the coder blend at equal weight (`TestRsiHorizon`). Anthropic's is display only, since
the labs count tasks and help differently (`TestRsiCompletion`). OpenAI's slower trend since
`_RSI_HORIZON_RECENT_FROM` and METR's horizons for its models (`_rsi_horizon_vs_metr`) are caption
notes rather than lines, which crowded the chart.

`_render_rsi_perplexity()` charts OpenAI's base-model log-perplexity (`openai_perplexity.csv`,
`load_openai_perplexity`, the data Anthropic's redraw embeds) and the post's 0.68–0.70 window; the
capability lines OpenAI's chart draws stay in the CSV, undrawn. `_loss_piecewise` fits both labs' released
models (OpenAI's on loss, Anthropic's on log loss, as each axis is drawn); its last segment runs into the
window, and at the same slope from the internal model (`_ppl_window_dates`), each run ending where it
leaves the window. `_ppl_eci_rate` puts the window on ECI at
2026's exchange rate, which does not hold across eras (reasoning gains move ECI, not
perplexity), so nothing here feeds the model (`TestOpenAIPerplexity`).
`_render_anthropic_loss()` draws Anthropic's loss below it (`anthropic_pretraining_loss.csv`,
`load_anthropic_loss`, the data Kaplan's page embeds with Figure 1; dates are internal release). `_loss_eci_fit` fits
ECI on *log* loss, so a rate is ECI points per 1% drop and the two labs' datasets share a
unit; `_loss_eci_at` runs the 2026 rate to the newest internal model (`TestAnthropicLoss`).
The two charts never share an axis, and the intro and summary say the scales differ. Each lab
has one colour, orange for Anthropic and blue for OpenAI, its internal models hollow diamonds in it
(`test_both_charts_draw_their_fit_and_openai_names_every_model`).

`_render_lab_race()` (*Anthropic vs OpenAI on ECI*) draws each lab's released record-setters
on Epoch's ECI from 2024 (`_race_frontiers`). A release Epoch has not scored can be an estimate from OpenAI's own OECI
(`openai_oeci.csv`, `_oeci_estimates`: OECI plus the gap of the newest model Epoch also scores),
labelled "(est. from OECI)" until Epoch scores it (`TestOpenAIOeci`). OpenAI's Pro variants (`_eci_is_inference_tier`, the rule Takeoff's pace
uses) sit off the line as hollow markers: a separate higher-inference product with no Anthropic equivalent, none scored
after GPT-5.5, and left out of the loss fit too. Anthropic's internal models come from
`_metr_on_eci`, each bar (`_race_internal_bar`) spanning its AECI less every AECI-to-Epoch gap of the models both score in the 120 days before, on the same AECI chart, joined with 80% of the residual sd, OpenAI's seven
from `_oeci_internal_on_eci` (OECI less the gap of the newest model Epoch also scores) with the same bars. Every internal
point is an estimate; the caption cross-checks both labs' newest from loss (`openai_loss`, `_loss_eci_predict`). A lead is measured, not points over a pace:
`_race_leads` gives the months until the other lab's frontier reached each record, a score it
already had being no lead and an unmatched one counted to today. Guarded by
(`TestLabRace`).

`_render_index_map()` closes that section by mapping OECI, AECI and Epoch's ECI to each other (`tracker/models/index_map.py`)
on models released since 2025: one chart per pairing, `_idx_fit`'s single slope with a level per lab (one line for all labs hides
that each index favors its own lab's models), and each lab's best model on all three (`_idx_best`). `_idx_routes` checks AECI to OECI
directly against going through ECI, leaving each model out. OECI comes from `openai_oeci_public.csv` alone (v1.3.1) and AECI from
Anthropic's own chart alone. Display only: internal models still reach the forecast at the newest shared model's gap, which puts
Model 7 higher than this fit does (`TestIndexMap`).

Both TasteVal and RSI Bench note that Fable 5.2 is trained to be limited at LLM research (`_CLAUDE_LIMITED_NOTE`, `test_the_limited_claude_note_is_on_both_research_benchmarks`); it stays in both fits.
`_render_rsi_rsibench()` charts Scale's RSI Bench (`_RSIBENCH_RAW`, `load_rsibench`, joined to
Epoch's ECI) by release date, models in their lab's own agent only (the open-weight models ran
in the generic Terminus 2 and are left out). One route to 90: `_rsibench_eci_fit` fits logit
score on ECI across the models (80% t-interval on the slope), and `_rsibench_eta` runs it from
the internal frontier's ECI today (`_tk_trained_now`) at `_TK_ECI_TODAY`, so it dates a model in
hand, not a release. The leading models alone gain about a third as much score per ECI point
(90 near 2030); a footnote says so rather than drawing a second route. 100 is each task's
theoretical best, not a human level, so the section is display only and stays out of the coder
blend (`TestRsiBench`).

The RSI blend's *Capabilities Milestones* row dates the CoBench and next-step
bars through `_pc_rsi_eta()` and `_pc_nextstep_eta()`, which reuse this tab's own
fits and rate CIs rather than fitting their own. Guarded by `TestRsi`,
`TestRsiDirection` and `TestRsiTab`.

## Quoted numbers: `TAKEOFF_MODEL.md` and the help texts

`tracker/models/takeoff_numbers.py` computes, by name, every model number the two quote.
`live()` is the cheap tier no session setting moves (the app's defaults as `d.<key>`, the
model file's as `m.<key>`, spread ranges, the automation ladder, the hand-set tables) and
draws nothing. `fits()`, `evidence()`, `baseline()` (the default run, made as `_tk_run`
makes it) and `ablations()` (one run per `ABLATIONS` entry) are computed only by
`check_takeoff_numbers.py`, at production samples whatever `_VP_SAMPLES` says, into
`takeoff_numbers.json` with the day they were computed (`as_of`). The check holds the clock
at that day, so it fails on a code, default or data change and not on the date; `--write`
recomputes as of today and rewrites the table and the doc's tags.

- **`TAKEOFF_MODEL.md`** carries each number as `<!--=name-->value<!--/-->`. A model default,
  fit or output is tagged; an outside source's figure or fixed history is plain text. A
  claim no run reproduces is cut or rewritten without its number, not left typed. The
  words around a tag ("later", "more than") are not rewritten: read each changed tag's
  sentence after a `--write`.
- **A help text or caption** in `tracker/tabs/takeoff.py` types no model number: it reads
  the constant itself, the run's own result, or `num(name)`, which is `live()`'s value,
  else the table's, so rendering never runs the model. A table value is the defaults' as of
  `as_of`, not the session's; a number that must follow the session comes from the run's
  result. An outside source's figure, or what a setting's value means, stays typed and is
  listed in the test's `_TYPED_OK`.
- **`test_takeoff_numbers.py`**: every doc tag holds the table's value; the table matches
  the model with `_VP_SAMPLES=400` set, ablations aside
  (`test_table_matches_the_model_at_any_sample_count`, which runs the checker's `--quick`
  in a child process); no help text types a number outside the listed shapes and phrases
  (`test_help_texts_type_no_model_number`); every `num()` name is in the table. The
  ablation runs are checked by the tool (~30 s), or with `_TK_NUMBERS_FULL=1`.

## Out-of-sample check: METR's doubling time

METR never enters the model, so its horizons test it. Read Takeoff's ECI paths as METR p50
horizons through `_ECI_METR_FIT` on the release clock (trained path plus the US ship lag), and
the testable claim is the **doubling time**, not a crossing date: a date mostly tests the
assumed lead of unreleased models, which sets where every scenario starts. As of Nov 29, 2026,
at the defaults: METR's frontier p50 doubled every 2.7 months over 2026 (8 models; 22.4 ECI a
year at 5.1 per doubling, against `tk_eci_today`'s 23.5), and Takeoff's median horizon doubles
every 2.4 months over Feb–Jul 2027. If a log2-p50-on-release-date fit to METR's frontier from
Jan 2027 holds at 2.7 months or slower through mid-2027, Takeoff runs fast. Matching the
starting pace to the METR tab's slower trend since GPT-4o (16.5 a year) instead moves
ultraintelligence from Sep 2028 to Feb 2029.
