# Research feedback from today through takeoff

Version: `takeoff-v32-followers`. Checkpoint `6e22ad2` preserves the earlier explorer. These are scenario forecasts with
explicit proxy calibration, not statistically identified probabilities.

## Today, coding automation, and existing assistance

Every simulation starts today and runs to December 31 of `_TK_SIM_END_YEAR` (2040); the
calendar horizon (`tk_end_year`, default 2030) only crops the charts. The exact final RSI samples remain the coding-automation dates,
including weights, conditioning, penalty, clock, past dates, and the late tail — with
the AL5 card's weight set to zero, since full autonomy is not a coding milestone.
They no longer shift an otherwise identical post-coding simulation forward in time.

Research is partially automated today. Initial human-hour shares (calibrated below),
coding automation (70%), and the software progress rate behind the public ECI line
(one doubling per 8.4 months, Epoch's pretraining estimate, 95% CI 4.5–14.3, applied
to all of algorithms' share) are assumptions: ECI fixes only algorithms' points a year, not how many doublings they are.
Today's rate is that one sped up until modeled ECI growth equals `tk_eci_today`, by
default the trained US frontier's smoothed climb at its latest model (`_TK_ECI_TODAY`,
read live; the math section shows it and the doubling it implies); it already includes
existing AI assistance. One full cycle (training plus validation, four
months) of undeployed discoveries initializes both the actual and same-compute reference
pipelines, the steady state, so the next model ships at today's pace. Those discoveries must
still pass validation; the model does not invent a pre-today trajectory.

For future RSI dates, remaining coding hours decline smoothly from the assumed current
share to 5% at the coding milestone. This supplies an incremental coding-productivity
channel. Endogenous coding gains and this ramp overlap, so the model uses their maximum,
not their product. Past coding dates are already satisfied, with existing assistance
normalized into today's baseline. Never-arriving coding dates still have research paths.
RSI requires the coding date to have arrived, or a deployed model at ECI 250: a model at
ultraintelligence has automated coding whatever the inherited date says. This anchoring
constraint is not a joint statistical fit of coding and research capabilities.

The RSI tab's coding dates and this model's research-direction curves read the same
underlying progress, so a late coding date should go with a scenario slow to hand direction
over. The app runs the model once, ranks scenarios by the month direction would first be
under the RSI bar with coding no gate (`direction_ready`; never-ready ones by capability
four years out), reassigns the coding dates along that ranking through a Gaussian copula
(correlation 0.9 by default, a judgment), and runs again. Only the pairing changes; the dates' distribution is the RSI tab's exactly.

## Fast and slow feedback

Research combines labor and experiment compute through a CES mean (`substitution`, default
-0.2, elasticity 0.83 as in Erdil et al.'s chess estimate and Davidson's illustration, under
which unlimited labor at most multiplies output about 30x; -0.5 caps it at 4x, -1 at 2x),
multiplies by research quality, and discounts increasingly difficult discoveries. Agents,
experiments, and training have disjoint shares of one growing compute budget.

Better algorithms also run more AI researchers on the same compute: AI's speed on the
work it has taken over is multiplied by the deployed model's algorithmic efficiency (vs
today's) to the power `ai_copies` (default 1). Since only AI's share speeds up, this adds
1.6% a year to research labor today (people at 57% of the work, AI 30x faster, a year of
algorithms 2.7x the copies), 0.8% on top of coding at the default uplift and coding fit,
whose K^(1 - theta) already speeds AI's share; it counts in full once autopilot takes over
at RSI. The staff survey's coding fit is netted of it, and the experiment calibration
credits copies before research judgment. With it,
ultraintelligence comes about a month sooner (Nov against Dec 2028) and 54% of scenarios
make 3 years of progress in RSI's first year (46% without).

Labor speeds up as the human share h of research hours falls, by Amdahl's law:
(h0 + (1 - h0)/s) / (h + (1 - h)/s), with s = `ai_speed` (default 30x) and h0 today's
share, through the same transfer discount as coding and judgment. RSI is where h is
lowest, so it is where this term is largest.
AI coding's gain K is split by `human_uplift` theta (default 0.75, drawn per scenario,
logit-normal, 90% within 0.35-0.94; a judgment, Peter, Nov 18 2026: the staff survey needs a
steep coding slope at lower uplift, 1.59 at 0.5): K^theta multiplies labor directly, speeding the hours
people still do, and K^(1 - theta) multiplies s inside the Amdahl term. At 1 every hour
speeds up alike (the earlier model); at 0 the gain stays under Amdahl's bound
(`test_human_uplift_one_is_the_old_labor_equation_and_zero_slows_milestones`). The
calibration reads coding through the same split: the coding elasticity is the one slope at
which the evidence window's coding labor multiple, K^theta (1 - T + T A) over the same
without coding, averaged over quantiles of the theta draws, matches what the uplift-1 fit
gives (0.87; 1.13 at the default 0.75, `test_coding_fit_follows_uplift`), and the experiment
calibration's labor term is that average
(`test_calibration_reads_coding_through_the_uplift_draws`). Human review
held back deliberately for safety is a separate policy scenario (Pacing's ban), not this.

Compute growth comes from the Data Centers tab by default: each draw takes one sampled US
largest-training-run trajectory (recorded steps, catalogued plans under slip, then the
fitted trend) averaged over a fixed five years, whatever the chart horizon. Off, it is the
flat `compute_growth`, for the projection only: today's trend stays read at the Data Centers fit. From the end of 2029, when the largest site's cost on the projected
trend (about $340B in 2030) outruns what lab revenue (Revenue tab, about $0.46T a year) and
hyperscaler capex can fund, compute keeps `compute_slowdown`% (default 50) of its log growth,
about 3× a year becoming 1.7×. That is an assumption: no published estimate gives the later rate. From each scenario's own RSI
date, `rsi_compute_boost` (default 2) multiplies its log compute growth, standing in for AI
speeding chip design, fabs and spending: Forethought's chip-technology and chip-production
feedback loops. It waits 18 months (a chip generation, a fab's build) and ramps in over a
year; the frozen-AI reference never gets it. The size is an assumption. With the delay the
ultraintelligence median does not move (seed 42, November 2026 defaults); at once, 2x
brings it a month sooner than 1x (Oct against Nov 2028), since scale-dependent gains
then wait less. The
other research inputs keep their own growth, so research inputs slow by compute's share.

Research judgment is gated by who directs research: people still in the direction stage
keep today's judgment, and AI judgment (rising with capability, uncapped) applies to the
rest, so quality = h_dir + (1 - h_dir) x AI judgment. Ungated, judgment compounding with
capability drove takeoff whether or not people had left; gated, it takes over as
research direction is handed off, which is RSI.

Two settings tie that handoff to judgment. `judgment_today` (default 1) is AI judgment against
people's today, L, so quality = (h_dir + (1 - h_dir) L J) / (h_dir0 + (1 - h_dir0) L), with J
AI judgment over today's AI's: today's quality stays 1 and the calibrated pace is untouched,
and L only changes what each share handed over buys. The default counts AI and people alike;
benchmark readings that AI already out-judges experts (TasteVal's 4.9x compute multiplier)
are not taken as a level. `direction_adoption` (k, default 0.5) moves research direction
along its human-hours curve J^k times as fast, so labs delegate sooner as AI judgment grows:
at 4x today's judgment the stage halves twice as fast. J is a function of capability, so
RSI is still a capability threshold, only a lower one. Nothing measures k. At 0.5 it brings
RSI about 3 months sooner and ultraintelligence about half a month: handing direction over
buys research only as fast as AI judgment grows, so the RSI date is mostly a marker of the
takeoff, not what paces it. L of 0.75 or 1.5 moves ultraintelligence about a month either
way.

Difficulty is set from the returns to research r (the tab's control, default 1.0, held
there by the experiment-compute fit below): difficulty = 0.5 / r, the semi-endogenous relation
in which each doubling of cumulative effort buys r doublings of efficiency at the default
input exponent of 0.5. It is held there so the parallelization setting changes only how
much extra input buys, not how fast ideas get harder. Today's pace has held steady while
compute grew at its historical rate (the data-center series' own fit, 3.1x/yr). Two other
inputs are explicit. Human research staff grow 100% a year until a scenario's RSI (the app's
default, a research-staff reading of the S-1's ~170% headcount growth; the model file keeps 30%) (and
change -30% a year after); more staff finish the share of work people still do sooner, so
they matter until autopilot and not after. Experiment compute grows at a fixed share of the
frontier's log growth, fitted so labor and experiments together hold today's pace steady
with AI frozen, slowing in step after 2029. Each r implies one share, which moves with
today's measured pace: at r = 1.0 about 1.0 of it (3.3x a year), at 1.2 2.0x, at 1.5 1.2x,
and from about 1.6 none, where the fit floors at zero and the frozen-AI pace accelerates.
Measured growth is about 3x a year (OpenAI's disclosed compute, 0.2, 0.6 and 1.9 GW over
2023–25; Epoch puts final training runs near a tenth of its R&D compute). That growth fits
r = 1.0 at today's pace and 0.7 at the 2024–25 average pace (1.2 and 0.8 with staff growing
30% a year), so the default sits inside what history allows and nothing above about 1.2
does. Forethought's r counts researcher effort alone, so its figures (Eth & Davidson 1–4, or
0.5–2 with hardware fixed; Davidson & Houlden 1.2) do not transfer one-for-one.

Discoveries are measured in log fixed-quality algorithmic efficiency. By default, 25%
can be delivered through fast improvements (tooling, kernels, and small updates) and 75%
through successor training; each scenario draws its own share around that setting. The split is an assumption about deployable efficiency gains,
not a claim that all tooling improvements translate into compute savings. It sums to 100%,
and an improvement never appears in both channels.

Cycles speed up with AI (default on): a model's validation shrinks with the share of
verification AI does (to about a day on autopilot), and each new training run shortens when
capability grows faster than today, by today's growth rate over the current one, since a
run should not outlast the time better methods take to beat it. Shorter runs train on less
compute, which the adoption rule weighs. It moves ultraintelligence 2 months sooner (Nov 2028
against Jan 2029) and nearly doubles the share making 10 years of progress in RSI's first
year (20% against 11%).
Labs re-split the compute not used for training between running AI researchers and
experiments as AI changes what each is worth, following the labor-compute mean's
first-order condition from today's split (on by default). Today's agent share is 6.3% at the
median, the geometric mean of OpenAI's measured 2% of research compute (Nov 2026) and the
20% assumed before, drawn per scenario (logit-normal in the non-training pool, 80% about
1.7–19%). Each scenario's labor and experiment inputs are normalized at its own split, so
today's pace is the calibrated one at any split and the share acts only through re-splitting:
2% and 20% give the same ultraintelligence median. With AI labor abundant and the two
complements, the agents' share falls to about 1% by 2030 at the median. Re-splitting moves
little (the share making 10 years of progress in RSI's first year by about 1.4 points),
because experiments already hold most of the pool while training keeps its own. A scenario's software ceiling is also tied to its returns to research (correlation
0.5): a nearer ceiling comes with lower r. That leaves the median alone and makes the
high-r tail more explosive: among r > 2 scenarios where labor substitutes for compute, 87%
make 10+ years of progress in RSI's first year, against 76% unlinked.
The fast path validates its start-of-cycle discoveries over an assumed one month. The
slow path freezes discoveries at training start, accumulates physical training compute,
and deploys only after training plus validation (three plus one month by default).
The next cycle picks up later discoveries. Fast improvements enhance the available research
system without requiring a new frontier model. Breadth still depends on successor capability.
Training capacity remains reserved during validation; fast work uses the experiment/agent
budgets rather than creating additional resources.

Three further channels, each off at 0, today's model exactly there
(`test_speed_copies_and_experiment_settings_at_zero_are_todays_model`):
AI's speed on automated work grows as capability to `speed_slope` (drawn per
scenario, lognormal, row 25; METR's 50% horizon gives 0.88 per log of effective
compute, a ceiling since horizon is task length, not speed); copies also grow as
the compute running them (total compute, agent cuts and the agents' re-split share,
a step lagged) to `copies_compute`; and `exp_software` of the deployed model's
log algorithmic gain multiplies experiment compute in the CES (logit-normal per
scenario, row 26). `calibrate_feedback` sees all three over its window: AI's
speed-up through `_tk_window_speedup`, cheaper experiments through
`experiment_software`. At 0.5 the latter leaves OpenAI's 2.33x experiment growth
nothing for judgment, so the fitted judgment elasticity sits at its 0 floor.

## Acceleration and autonomy are different outcomes

All four acceleration panels use 2025 units. The first preserves the RSI experiment
activity fan. The second shows ongoing useful research production before validation,
including work still in training/validation queues. The fourth shows the same-compute
reference's own production pace, not the actual/reference ratio. These pace series use
the derivative of the simulated discovery process, with the same increasing-difficulty
penalty, sampled near monthly boundaries within the weekly integration resolution.
They start from today's already-assisted rate and can fall if difficulty outpaces gains.
No minimum of 1× is imposed.

The reporting anchor is today's research pace, by the model's one definition: ECI
growth less compute's share over the public 2024–26 line's algorithmic growth, set through
`tk_eci_today` (default 24.5 ECI a year, read live, a pace of 1.54×). Each draw keeps its RSI activity
multiple's spread around that median. The chart rescales each draw to it before taking
percentiles and never multiplies existing assistance in a second time; the dates move only
through the software pace the same setting gives the dynamics.
Both modeled pace series start at that level, rather than appearing near zero while
waiting for the first new successor.

The third panel counts additional validated deliveries after today, measured in months
of research at the 2025 pace. It starts at zero because it measures an additional amount,
not a pace multiplier. Gains still wait for validation; none are backfilled into the
cumulative series. Table crossings refer to 2×/5× 2025 production pace. The internal
three-month delivered-rate and actual/reference diagnostics remain available for model
analysis and validated milestone definitions; they are not the chart's ongoing pace.

**RSI** is the first time research direction (the stage that chooses what to try next)
needs at most a bar of its baseline human hours, with the coding date arrived. The bar is
uncertain, so each scenario draws its own: lognormal, median 5% (*Human work at RSI*), 90%
within 2.5–10% (`test_each_scenario_draws_its_own_rsi_bar`). AI cannot direct
research before it can code, so until a draw's coding date its direction hours hold at its
bar (`test_research_direction_waits_for_coding`). Human hours
feed back into research through the Amdahl labor term and through who directs research.
From RSI on, autopilot (the default) drops every stage's remaining human hours: at RSI
experiment design still needs about 5% of its hours and verification about 11%, and from
then on none do. That lifts research pace about 15% just after RSI (2.35x today's against
2.05x), a gain difficulty erases within a year; ultraintelligence does not move. Every draw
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
the measured spacing of the rungs below (7.4 months), a floor at the shortest measured step
(5.8) and a long slow tail (90th percentile 4 years, a judgment rather than a fit: twice
the slow reading of the ladder, 28 months, if that were longer). Research direction, the stage RSI is defined on, also reads an independent source,
the next-step study: direction needs people in proportion to the odds a researcher still
picks the better step, above the odds left at the study's own ceiling. Its dates and the
ladder's are averaged, half each. Alone, the ladder puts direction's 5% bar a median 1.0 years
out and the next-step study 1.5, so the weight moves RSI by about a month: at 0, 0.5 and 1
the median RSI is Jan 2028, Feb 2028 and Jan 2028 and its 90th percentile Sep 2029, Aug
2029 and Jul 2029. Halving or doubling the AL5 gap moves the median RSI
from Feb 2028 to Jan 2028 or May 2028. Each stage moves along its curve at the index's
past-year pace, in months of capability progress at today's rate, so faster progress
compresses it. A
persistent human-work floor (default 0) and the stage paces remain adjustable. The available research system includes validated fast gains.

**Capability as ECI.** Each draw's deployed model is read as ECI from its two parts, both
relative to today's model: today's US frontier score, plus 6.4 points per 10x of training
compute (the Compute/capabilities tab's frontier-grade exchange rate), plus 31 points per
10x of algorithmic efficiency, the rate that makes today's modeled growth equal the ECI
frontier's fitted 15.7 points a year. Both rates fit that history; algorithms earn more
because compute explains only about 3 of the 15.7 points (the tab's own pooled fit puts
algorithms at 12 points a year, close to the 12.6 left over). One rate for both, 17.6 points
per 10x, also fits the history but credits the mostly algorithmic takeoff less: it put
ultraintelligence 7 months later. Coding counts as automated once a model reaches the ultraintelligence threshold under the same reading.
Ultraintelligence is defined as an ECI level on this chart: 250 by default, adjustable in the sidebar.

## Parameter uncertainty

Every factor is lognormal around its setting, from one fixed set of uniform draws per
scenario mapped to normal scores, so paired comparisons survive any change of setting.
`uncertainty` (default 40%) is the 1σ of each log for rates, cycle times and workflow
hours. Four settings that decide whether takeoff runs away get their own spreads, sized
to the literature:

| Setting | 1σ | Range it gives | Source |
|---|---|---|---|
| Returns to research r | 0.65 in ln r | ~90%: 0.34–2.9× the setting | Davidson & Houlden 0.4–3.6 around 1.2; Eth & Davidson 0.5–2 with hardware fixed |
| Judgment elasticity | 0.7 in its log | 80%: 0.4–2.5× | Its three readings (next-step ~0.29, TasteVal before and after its break ~0.25 and ~0.76) disagree by ~3×; the band holds all of them |
| Judgment-rate change | 15 points per 10× | 80%: ±19 points | No measurement; sized so it adds to, rather than sets, the runaway share |
| Labor–compute elasticity 1/(1−ρ) | 0.8 in its log | ~90%: 0.22–3.1 around 0.83 | Erdil et al. 0.83 (chess), Davidson's −0.2; Whitfill & Wu ~0 (frontier experiments) to 2.6 (compute) |
| Software ceiling | uniform | 6–16 orders of magnitude above today's efficiency | Forethought: 6–16 above full automation, returns falling linearly to 0 there |

| Scale-dependent share of algorithmic gains | 1.0 in log-odds | 80%: ~22–78% around 50% | Progress at a fixed small scale against the frontier's: ~45% (Gundlach et al. 2025), ~40% (Patel & Han), ~56% (OpenAI's ImageNet doubling, 16 months against Epoch's 9); the first two are lower bounds (Davidson 2026) |
| Compute such a gain waits for | 0.7 in its log | 80%: ~1.3–5.4x around 2x | No measurement |
| Share of gains that skip the training wait | 1.0 in log-odds | 80%: ~8–55% around 25% | No measurement |

A scale-dependent gain is worth something only once models train at larger compute, as
Transformers and Chinchilla scaling were (Gundlach et al. 2025: those two shifts are 91% of
the efficiency gains they extrapolate to 2025's frontier, while most of the innovations they
tested are small and scale-invariant). Of the gains a model gets through training, that
share counts in full once models train at about 2x the compute the frontier had when the
gain was found (about seven months at today's growth); fast gains such as tooling and
kernels, the paper's scale-invariant kind, count at once. Nothing AI-frozen research would
have found waits, since history already balanced it with compute; gains AI finds faster
wait, then count in full. Before today the stock is taken as that balanced history, so until
compute has grown one wait past today the wait cancels: the share is held to history's ratio
of software to compute. The wait's size therefore matters only after that; at 10x it covered
nearly all the years before ultraintelligence, and 3x and 10x gave Nov 2028, 100x Dec 2028. This
is separate from ρ, which sets how fast gains are discovered. At the 50% median it moves
ultraintelligence from Sep to Nov 2028 and the share making 3 years of progress in RSI's
first year from 62% to 54%; 2x compute growth from RSI with no delay brings
ultraintelligence back to Oct 2028.

The ceiling raises difficulty so returns to research fall linearly to zero as a scenario's
algorithmic efficiency nears it; no scenario then runs away without bound. It moves
the share making 10 years of progress in RSI's first year from 31% to 20% and the
ultraintelligence median from Oct to Nov 2028.

## Breakthroughs

`jump_share` of each step's software progress arrives as jumps of at least 10^`jump_min_oom` (10x) at random
times instead of smoothly. That share of the step's progress becomes hazard, each unit
1 / E[size] jumps, and a jump fires when the hazard passes its draw's next unit-exponential
threshold; so expected progress is unchanged (the trend is fitted to a history that
already holds its breakthroughs), and the jump rate follows research effort, AI help and
difficulty like everything else. The app calibrates today's pace on the latest half year
of the frontier (`tk_eci_today`), which holds no 10x jump (a 10x jump is ~32 ECI points; the
largest four-month gain since 2024 is 11.3, o1's step 7.6; removing even a 32-point step at
o1 leaves the pace at 23.4, since pre-2025 points get 0.03% of the kernel weight). So that
pace is the smooth part, and the app adds jumps on top: pace / (1 - `jump_share`). Carving
them out instead made a jump-free future 3 months late to RSI and the median a month late.
Sizes are Pareto above the smallest with exponent `jump_tail`
(1.2), capped at 10^`jump_cap_oom` (1,000x). 50% would give about 0.2 jumps a year at
2012-2024's progress of ~0.5 OOM a year, the count of three 10x+ innovations (Transformer,
instruction tuning, reasoning RL), between Ho et al. 2024 (Transformer ~20% of gains) and
Gundlach et al. 2025 (two shifts 88%), but on top of today's pace it doubles expected
progress, and ECI shows no 32-point step since 2024; the app takes 35% (1.54x; a 48% chance of a 2027 jump, against 40% carved out at
50%), with the judgment power at 1.0 after AI helped prove the Riemann hypothesis. The rate is also multiplied by AI research judgment
over today's to `jump_taste` (app 1.0), which adds expected progress. With chance
`reset_chance` (app 60%) a jump is a paradigm: `reset_min_oom`-`reset_max_oom` (1-3, uniform)
OOM of past progress stop counting toward difficulty and the ceiling rises as much. Of the
three 10x+ innovations, two (Transformer, reasoning RL) opened a new scaling curve; 60% is
Laplace's rule on that count. A jump adds to software, so it pays off
at scale like any other gain.

At the app's defaults (seed 42, 1,000 scenarios), against breakthroughs off:

| | RSI | ECI 250 | 2027 ECI gain (10th/50th/90th) | 2027 spark share |
|---|---|---|---|---|
| Off | Mar 2028 (Aug 2027-Aug 2029) | Oct 2028 (Feb 2028-Apr 2030) | 17 / 27 / 56 | 15% |
| Jumps | Apr 2028 (Aug 2027-Oct 2029) | Oct 2028 (Feb 2028-May 2030) | 13 / 23 / 61 | 20% |
| + resets | Apr 2028 (Aug 2027-Aug 2029) | Sep 2028 (Dec 2027-Mar 2030) | 13 / 23 / 81 | 25% |
| + judgment | Apr 2028 (Aug 2027-Aug 2029) | Sep 2028 (Dec 2027-Feb 2030) | 13 / 23 / 86 | 27% |

The table is at a 40% reset chance and uncapped resets. At the cap of 3 OOM, the reset
chance moves the tail, not the medians (RSI Apr 2028 throughout):

| Reset chance | ECI 250 | 2027 ECI gain, 90th | 2027 spark share |
|---|---|---|---|
| 0% | Oct 2028 | 61 | 21% |
| 40% | Sep 2028 | 84 | 27% |
| 60% (app) | Aug 2028 (Dec 2027-Dec 2029) | 92 | 29% |
| 80% | Aug 2028 | 98 | 31% |

A spark is a 3-month ECI gain of at least 32.4 starting in 2027. 36-38% of scenarios
get a jump in 2027, since the model's progress then runs about twice history's. The median
scenario has none and progresses at half the smooth rate, so medians barely move and the
tails widen. Of the 2027 sparks, 4% flatten in the next six months (under half a year of
today's ECI pace): resets renew returns, so a spark rarely fizzles on its own.

China's takeoff gets its own breakthroughs at its own research's rate, drawn through a
Gaussian copula on its paired US scenario's at `jump_corr` (0.3): at 1 the same ideas in
the same order, each found when China's research has done enough. US jumps already reach
China through the leak and theft channels, capped at the gap to the US trained frontier,
which China's own jumps close. Ideas are not tracked one by one, so a shared idea can come
both through China's own research and a leak; China's jumps replace its smooth research
rather than adding to it, so that overlap is the smooth model's (over a year, own research
0.66 vs 0.71 in natural logs, copied 11.8 vs 11.9 ECI, without and with jumps), and
`jump_corr` only sets which scenarios are lucky together. Chinese jumps reach the US six months later at
`tk_cn_jump_leak` (100%) of their unshared part, 1 - `jump_corr`, through a second US run.
China gets a jump before its paired US scenario in 11% of scenarios. The leak back leaves the US medians where they were and
pulls the late ends of its ranges in (RSI's 90th percentile Aug to Jul 2029, ECI 250's Feb
2030 to Nov 2029). The leak back is one pass, adding a US and a China run to each Takeoff
rerun (3.6 to 4.1 s cold). Resets raise a scenario's ceiling by at most `reset_cap_oom` (3) in all: uncapped, a runaway
taking many jumps raised it without limit. With copied ideas counting toward China's
difficulty and the cap, 22-23% of scenarios see China catch the US by 2031 with no pacing
(10% without breakthroughs, 63% with copying a stock of its own; 23% at the 60% reset
chance too), and China's
ultraintelligence is Jun 2029 (Aug 2029 without breakthroughs). With master's monthly RL shipping held to scale (`fast_at_scale`), Pacing's card reads 16% (3% with
breakthroughs off) and the US RSI Apr 2028, ECI 250 Sep 2028 (Mar and Nov 2028 off). The cap leaves the US's
dates where they were (RSI Apr 2028, ECI 250 Sep 2028, 2027 spark share 27%).

The judgment elasticity is still calibrated once at the ρ setting, not per draw.

FOOM here means much progress fast after RSI, measured as the first-year progress card
does (years of 2025-level ECI progress in the year after RSI). Pace doubling after RSI is
the wrong measure: a scenario that runs to its software ceiling within months reads as
slowing a year later. At today's defaults (seed 42) 54% of scenarios make 3+ years and 20%
make 10+. Split by each scenario's returns to research r and labor-compute elasticity
sigma = 1/(1 - rho), the share making 10+ years is:

| | sigma < 0.5 | 0.5-1 | >= 1 | all |
|---|---|---|---|---|
| r < 1 | 1% | 0% | 12% | 5% |
| r 1-2 | 3% | 7% | 64% | 31% |
| r > 2 | 5% | 18% | 96% | 41% |
| all | 2% | 5% | 42% | 20% |

Substitution is the gate: below sigma 1 almost nothing FOOMs whatever r is, because labor
alone can multiply research only so far against fixed experiment compute; at sigma >= 1
(about 40% of scenarios at the default rho of -0.2 and its spread) FOOM is common, and r
scales it. The model's FOOM odds therefore rest mostly on the weight sigma >= 1 gets.

Forethought's own measure, years of progress made in the year after RSI, is counted in
2025-level ECI progress: the 16.1 points the US frontier gained over 2025, about 5.6x a year
of effective compute here. Read through the two ECI rates, under the software ceiling and
the scale-dependent share, its median is 3.3; 54% of scenarios make 3 years or more and
20% make 10, against Forethought's 57% and 18%, whose model has the ceiling but not the scale-dependent share. The yardsticks differ: Forethought counts about 10x a
year of effective compute as a year, holds compute fixed and starts at full automation of AI
R&D. Two features move the shares most. From the defaults (54% and 20%), letting every
gain skip the training-run wait on a one-week cycle gives 64% and 33%; labor and compute as
substitutes (rho 0.5, no spread) gives 85% and 43%; both give 94% and 70%, and r at 1.2 on
top 95% and 77%. Either alone overshoots Forethought, since the model also has more AI
copies and autopilot, which Forethought's labor already stands for.

## Evidence calibration

Four priors come from the RSI tab. Research work splits into nine activities, each with
the human hours a task at each level still takes, as a share of an unassisted researcher's
total (the app's `_TK_ACTIVITIES`). The unassisted column is how researchers split their
time; no study measures it, so it triangulates Epoch's researcher interviews (2024:
direction takes little dedicated time but is crucial, engineering and debugging the
time-consuming part) and Microsoft's developer time study (about half the day
coordination). The level columns move time rather than only cut it: at AL3 people write no
code and spend more directing and reviewing AI's work (13% of unassisted time, from 0).
The stages sum the activities: direction (high-level direction and coordination) 20%,
experiments (planning, code, debugging, directing AI, runs, analysis) 70%, verification
10%, which are the stage weights. Each stage's prior per level (AL0–AL5) is its activities'
sum over that weight, direction 100/100/100/97.5/85/0%, used as it stands: on the index's
mix today that gives direction 93%, experiments 43%, verification 76%, people at 1.76x
their unassisted speed. No speed-up setting rescales it. The order follows Anthropic's
level definitions and Epoch's and Anthropic's staff studies; no source gives the numbers,
so the priors are a judgment. On the index's projection people still do ~7% of unassisted
hours in mid-2027, capping research near 15x however fast AI is, and fall under 5% as
AL5 arrives (Jul 2027). The weights barely move
dates: 25/50/25 gave the same median RSI and ultraintelligence. Stage halving times all
take that share's past-year halving. The research-quality prior is the geometric
mean of three readings: the next-step study's win-odds growth (a Bradley-Terry strength
ratio), and TasteVal's compute multiplier (P-Zero Research, 2026) before and after the break
its Chow scan finds at GPT-5.2: 15.7 and 4.6 ECI points per doubling, read at today's ECI
climb. The multiplier saves serial experiment time, so it counts toward quality at the
experiment input's half share of the research CES, without the parallelization penalty.
Both of its regimes are kept because a steady trend in final scores reproduces the break:
near the expert's level each gain in score is worth more compute, so the post-break rate is
partly a property of the benchmark's own score curves (and it slows at shorter budgets).
The coding elasticity is the staff survey's output growth, read through the labor
equation at the uplift setting. Each is divided through the same transfer form by assumed
effective-capability growth.

`openai_experiment_velocity.csv` holds OpenAI's 41 weekly points (Nov 2026 post), already used
by the RSI tab. OpenAI experiments per active researcher rise from 0.72× in the window ending
January 11, 2026 to 1.68× in the one ending October 18: 2.33× between these endpoints, most of it
by August (1.63×). Values are four-week averages and
use 2025 as the normalization baseline. The calibration uses that endpoint ratio; it is
not a causal regression, and overlapping observations do not become independent evidence.

The sidebar exposes assumed compute growth over the same period (2×), effective capability
growth (2×), and useful yield per experiment (unchanged). It removes compute's modeled
contribution, then coding's modeled contribution, before solving for the remaining quality
elasticity. Defaults blend that estimate 50/50 with the chosen elasticity prior. If the
residual would require declining quality, the fit stops at zero and reports the boundary.
Zero AI transfer disables this calibration. Historical gains estimate a forward elasticity;
they are not multiplied into today's starting productivity a second time.

A supplied ratio of independently validated fixed-quality efficiency gains per month replaces
the experiment proxy for historical calibration. The separate forward activity channel
reuses the RSI experiment fan's exact deterministic draws, shifted to today. Its ~2× level
is relative to 2025 experiment activity; today's validated-progress baseline remains 1×.
Only future growth affects dynamics, never a second multiplier for existing assistance.
The near-term projection and mechanistic research-effort estimates are blended in log space
(50% initial weight, halving every 12 months by default). Compute growth is subtracted
before applying the adjustable useful-effort conversion and included once in the result.
This is a proxy-to-effort assumption, not measured discovery growth. Zero trend weight
restores the mechanistic model; zero AI transfer also disables this channel. The source
activity fan is displayed unchanged regardless of the chosen conversion or blending weight.

A supplied ratio of independently validated fixed-quality efficiency gains per month replaces
the experiment proxy. Zero means no such evidence was supplied. The baseline software
doubling-time control can separately be set from measured current validated progress.

OpenAI's zero-intervention success on research tasks a person would take 4–8 hours rose from
13% (Mar 2026) to 35% (Oct). That observation does not identify human hours per complete
project. Users can instead enter matched-project
baseline, earlier, and current human hours, including interventions, corrections, and rescue.
Fit buttons set a selected stage's current human share and halving time using the assumed
capability growth over the observation period. Empty inputs default to zero (unavailable),
and inconsistent or unsupported fits leave existing assumptions intact. Project scope,
quality standards, and capability comparison must be matched by the user.

Anthropic's 8× code-per-engineer observation is contextual evidence, not an 8× research
multiplier. Whole-project success and independently validated gain series are not supplied
by these reports. Those parameters remain assumptions until measurements are provided.
RSI and calibration partly share evidence and are not independent confirmations.

Sources: OpenAI ([Sept](https://openai.com/index/research-acceleration-view-inside-openai/),
[Nov](https://openai.com/index/research-acceleration-jagged-frontier/)),
[Anthropic](https://www.anthropic.com/institute/recursive-self-improvement).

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
  `parallelization` power, ~0.36 vs ~0.17) as the human share of today's work falls to 0.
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
  (its training scale did not make them). `copied_difficulty` (app 1) of it counts toward
  the follower's own difficulty and ceiling, since copied ideas come from the pool its own
  research draws on: at 0, China nearing its ceiling held its own research's full run plus
  everything copied, and passed the US late in a runaway (49% of scenarios by 2031 without
  breakthroughs; 10% at 1). Each channel's cumulative ECI is `follow_eci`.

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
defaults China's three milestones trail the US's by about a year; without distillation by
2–3 years, and without distillation or the leak by 5–8, its own takeoff being bound by its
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
