# Checkpoint: why waits barely slow the tracker, and the other models a lot (Dec 12 2026, updated)

Resume point for the open question: a 3-month wait before labs use new models delays
ultraintelligence ~2.5 months in the tracker, against 9.0 months to AECI 300 in Jones et al.
(Anthropic WP 2026-04) and 8-10 on AIFP's explorer paths. Nothing tested so far explains it.
All numbers: app defaults on master 53eeb3b, seeded, 2,000 samples unless noted.

## The gap

| | 3-month wait | Indefinite wait from Jan 2027 | No-policy milestone |
|---|---|---|---|
| Tracker (ultraintelligence, ECI 250) | +2.45 months (paired, interpolated) | +13 months (Jul 2028 to Aug 2029) | Jul 2028 |
| Jones et al. (AECI 300) | +9.0 months (median of 216 cases) | ~6 years (to 2034, one path) | Jun 2028 median; Jan 2028 on the Fig. 15 path |
| AIFP explorer, matched path (PONR model, 6-month lag) | +7.8 months | n/a | 2028.39 |

## What is established

- A wait costs research the growth of AI help over the wait. Tracker: a 3-month-old model trails
  7-8 ECI and costs 18-23% of the research rate (2.6-3.1% per point), equal to the growth of
  the AI factor along the path (3.2% per point H1 2027, 4.6% H2 2027, 6.6% H1 2028).
- Per ECI point, AI help grows 3-5% in the tracker in 2027; ~8% in Jones et al. (an assumed
  compute elasticity of 0.75, AI multiplying research compute); 8.1-11.3% on AIFP's default
  path (8% matched); Anthropic's survey rounds 6-7% (researcher speedup, self-reported; the
  tracker's coding slope is fitted to them). Same footing checked in AIFP's public code:
  their uplift is a ratio of research efforts, equal to progress rates at a fixed stock.
- But per-point growth is not the gap: with the new `general_speedup` at 3 (about Jones's
  uniform per-point acceleration) the 3-month wait still costs only 2.69 months.

## Ruled out (each tested; 3-month wait's delay, or cost per point, under the change)

| Candidate | Range tried | Result |
|---|---|---|
| Frozen-AI pace (`frozen_pace_low/high`) | 0.46 to 1 | 3-month wait 2.0 either way; indefinite 14 vs 11 months |
| Experiment bottleneck (`substitution`) | -2 to 0.5 | 3.0-3.1% per point |
| Coding slope | 0.44 to 1.76 (fit 1.14) | 2.8-3.0% |
| Human uplift (theta) | 0.25 to 1 | 2.9-3.2% |
| Handoff speed (ladder curve years scaled) | x0.5 to x2 | 2.5-2.7% |
| AI speed, copies' compute, re-splitting | off | no change |
| Experiments' software share | 0 to 0.95 | 2.4-3.4% |
| Calendar pin on coding automation | removed (capability-only) | ultraintelligence still +2.0 months |
| `transfer` | 30 to 100 | 2.9-3.4% |
| Staff growth | 0, 30, 100% a year | identical dates |
| General speedup of every hour | 0 to 3 | 2.45 to 2.69 months |
| Scale-dependent gains | 50% to 0 | 2.45 to 2.87 months; indefinite 13 to 14.5 |
| RSI trend blend | weight 0 | 2.0 months |
| Breakthroughs | off | 3.0 months |

Notes: the three halving-time settings are a no-op when moved together (the ladder curve sets
the handoff; they set relative pace). The rate-per-point measure breaks down at high
`general_speedup` as runs near the software ceiling; use the paired delay.

## The bridge (Dec 12, second session)

One reduced form holds all three models, in Epoch-ECI points:
ln y(t) = ln y_b(t) + a [E_use(t) - E_b(t)] - b [E(t) - E_b(t)], with y the ECI pace,
E_use the model in use (frontier as of max(t - lag, Jan 2027)), a help and b difficulty per point.

- **It reproduces each model.** Jones's ODE with a finite lag: 3-month wait 9.1 months over
  his 216 cases (paper 9.0), 1-month 3.5 (3.5), indefinite ~6.5 years; the constant case
  lambda .5, s_K .75, c 6 gives 8.9 in the reduced form exactly. Tracker (breakthroughs off,
  1,000 scenarios): per-scenario emulator 2.2-2.3 months against the model's 2.08, and 2.4-3.0
  against 2.38 at `general_speedup` 3; deployed ECI follows the research stock within ~1 month
  (0.73 of the gap shows), so training cycles and validation are not the missing dynamics.
  AIFP explorer (default scenario, US lag from 2027): its wait paths fit within ~1 ECI in 2027.
- **AIFP's own waits** (ASI, ECI 258.9): 1 month +4.0, 3 months +9.4, 12 months +24.6, 120
  months +110; TED +7.6 at 3 months. Indefinite: its pace falls from 23 to ~10 ECI/yr in two
  years, ~5 by 2037.
- **Measured per ECI point** (2027): help a: tracker 0.03-0.05, AIFP 0.077, Jones 0.082;
  difficulty b: tracker 0.053-0.086, AIFP 0.038, Jones 0.093. Help's share of 2027's
  research-rate growth: tracker 56% (69% with the trend proxy off), Jones 81%.
- **Help per point is not the cause, tested.** Doubling the tracker's help per point
  (`general_speedup` 3: a 0.067-0.078) moves the 3-month wait 2.08 -> 2.38 months; doubling it
  and lowering r so the no-policy path stays put (r 0.6 / 0.45 / 0.35, ultra 1.73-2.03 years)
  gives 2.31 / 2.27 / 2.16, while the indefinite wait rises to 21 / 24 / 27 months. Also no
  effect: r 1 / 2 / 3 at no spread (2.11 / 2.15 / 2.09), ceiling at 59-60 OOM (2.12), autopilot
  off (1.94). Holding each scenario's base path fixed, the emulator predicts 7.8 months for
  doubled help and 9.2 with no difficulty give-back: the model does not do that, so moving a
  setting changes something the fixed-path emulator holds constant.
- **The signature to explain:** the tracker's delay is ~0.7 x lag (1 month 0.73, 3 months 2.08)
  and tight across scenarios (3-month: 10th-90th percentile 0.5-3.4 months); Jones's is ~3x
  lag. In Jones the 3-month wait's rate loss holds at ~35% all the way to AECI 300; in the
  tracker (per scenario, `general_speedup` 3) it fades, 30% at 3 months to 10% at a year to 2%
  at 18 months. A year after RSI the lagging run's research rate is 1.5 log lower but its
  difficulty 1.6 lower, so its pace has caught up.
- **Trend proxy:** its AI residual now reads the model in use's date under a lag (it had kept
  growing while help was held back). At app defaults (breakthroughs on) that moves the 1-month
  wait 0.93 -> 0.97 months, the 3-month 2.45 -> 2.69 and the indefinite 12.4 -> 13.8. Numbers
  above this line predate it.

## The probe (one median scenario, `bridge/trace_one.py`)

Two ways the lagging run catches up, both seen month by month:
- **Help saturates.** `general_speedup` 3, r 1 without spread, frozen pace 0.46: the model-in-use
  gap grows 5 -> 34 ECI over 21 months, but the research-rate loss stops at -1.0 to -1.3 log
  from month 10 (0.16 lost per point at month 3, 0.03 at month 21); the give-back passes it by
  month 20.
- **Lost discoveries cut difficulty before they would have shown in ECI.** Elasticity 1.1 and
  `general_speedup` 3: in months 3-9 the research stock trails by up to 1.3 e-folds (~11
  ECI-equivalent) while the deployed model trails by 0.15 (~1 ECI), so difficulty falls back at
  once and net pace loss is ~0 by month 9. The pooled fit's ~1-month stock->ECI lag is set by
  large-gap scenarios; in a median one it is ~10 months.

Every lever tried moves the 3-month wait a little; none nears Jones's 9.0 (breakthroughs off,
paired median months): substitution elasticity 1 / 1.1 / 2: 2.30 / 2.53 / 2.71; ratio of
difficulty to help near 1 with slower inputs: 2.80-2.96; scale-dependent share 0: 2.92;
stacked with `general_speedup` 3 and elasticity 1.1: 3.63 (no-policy ultra then 0.94 years
out, against Jones's ~2 to AECI 300). Indefinite waits do grow, to 20-27 months.

Both follow-ups also fail (breakthroughs off, 3-month wait, paired median months):
- **Stacked, timing held:** scale-dependent share 0, `general_speedup` 3, elasticity 1.1, with r
  lowered to hold the no-policy date: r 0.4 / 0.25 / 0.15 gives ultra at 1.25 / 1.52 / 1.92
  years and 3.75 / 3.47 / 2.65 months. The stack's extra cost came from a faster path.
- **Difficulty on the deployed model** (a temporary patch in the compiled loop, not kept):
  2.88 months (ultra 1.73 years); 2.87 / 2.86 at r 0.6 / 0.4 (ultra 2.01 / 2.31). Indefinite
  21.5 / 26.5 / 29.6.

- **AI help on compute** (`exp_software` 0.95, no spread: experiment compute scales with the
  deployed model's algorithms): 2.55 months; 2.59 with elasticity 1.1; 2.26 / 1.78 with r
  0.5 / 0.3 (ultra 2.02 / 2.35 years).

Nothing tried takes the tracker's 3-month wait past ~3.8 months; it stays about 1x the lag
under every setting and the structural patches tried.

**From Jones's side** (`jones_cases.py`, his 108 constant cases, c 6): the 3-month wait's delay
tracks help per ECI point (lambda s_K / c), because the data pin difficulty to roughly match it:

| Help per ECI point | Cases | Delay, months (5x / 2.9x compute) | Difficulty / help | AECI 300 after Jan 2027 |
|---|---|---|---|---|
| under 0.02 | 6 | 2.8 / 2.7 | about 0 | 1.0 years |
| 0.02-0.035 | 12 | 4.6 / 4.6 | 0.4-0.5 | 1.1-1.2 |
| 0.035-0.05 | 10 | 6.2 / 6.4 | 0.7-0.85 | 1.3-1.4 |
| 0.05-0.08 | 25 | 7.6 / 8.7 | ~1 | 1.5-1.8 |
| 0.08 and up | 55 | 9.3 / 12.3 | 1.1-1.2 | 2.1-2.5 |

So within Jones's structure the tracker's 2 months needs help under 0.02 per point; at the
tracker's measured 0.03-0.05 he gives 4.6-6.2. The rest is the tracker's difficulty give-back.

**Give-back, tested** (`no_giveback.py`, numpy loop with `no_giveback.patch`): the waiting run
pays the no-wait run's difficulty step for step from Jan 2027, keeping a share of its own
give-back, nothing else changed; a run paying its own recorded difficulty reproduces itself
exactly (0.0 ECI). Breakthroughs off, the 3-month wait costs 2.30 months with full give-back,
3.60 / 4.32 / 5.76 keeping 50 / 35 / 20%, and 8.60 with none (Jones 9.0); the indefinite wait
16.7, 68 / 79 / 95, and 100 months. Keeping 20-40%, about Jones's difficulty-to-help ratio
against the tracker's (0.4-0.85 against ~2), gives 4.3-5.8, his 4.6-6.2 at the tracker's help.
App defaults: 2.69 -> 7.84 months with none; indefinite 13.8 -> 20.7 (breakthroughs still land
in the waiting run).

## Closed form, AIFP's parameters, a lower frozen-AI pace (Dec 13)

- **Closed form** (`bridge/closed_form.py`): in the reduced form at constant pace y, help a and
  difficulty b, a lag L settles at a delay of L a / (b - a), reached at rate y (b - a); at a >= b it
  grows without limit. a 0.04, b 0.07: 3.9 months at 6 years (predicted 4.0); a = b 0.082: 7.7 at
  2 years, 24 at 6; AIFP's a 0.077 > b 0.038: 12 at 2 years. So the wait's multiple of the lag is
  help over net difficulty, and b - a is what the acceleration data pin given input growth:
  d ln y/dt = (input term) - (b - a) y.
- **AIFP's exposed parameters** (`bridge/aifp_params.py`, the explorer's 12 sliders, one at a time,
  eli-adjusted): the 3-month wait's ASI delay stays 7.7-10.9 months (default 9.4) under 2024
  software rate 0.63-3.0, experiment-compute slowdown 1.42-2.93 and asymptote 58-1e5, uplift
  doubling time 1.9-6.0, present uplift 2-10, taste slope 1.56-3.38. Under the indefinite wait the
  pace falls 22 -> 16 -> 12.6 -> 7.8 ECI/yr (Jan 2027, +1, +2, +4 years), and 12-16 at +2 years
  under every setting but Beta change, which raises it (1.24: 15.7; 1.6 explodes at once, wait 3.4
  months). In its public code the pace is r_software x RS'/RS (research effort over cumulative
  stock), so the frozen-help fall and the give-back are one mechanism, not separately settable.
- **Frozen-AI pace pinned at 0.46** (the 2024-25 pace over today's on AECI; app default draws
  0.46-1), app defaults otherwise, 1,000 scenarios (`frozen_runs.py`, `frozen_sum.py`):

| | App default (0.46-1) | 0.46-0.63 | Pinned 0.46 |
|---|---|---|---|
| Ultraintelligence median / P(by end-2028) | Jul 2028 / 72% | Aug 2028 / 70% | Aug 2028 / 68% |
| 3-month wait | +2.7 months | +2.9 | +2.9 |
| Indefinite wait | +13.9 | +15.4 | +16.1 |
| Compute freeze | +7.7 | +9.5 | +10.4 |
| AI ban | +13.4 | +14.8 | +15.6 |

  The finite wait barely moves because the pinned pace lowers fitted experiment-compute growth,
  not b - a; in Jones and AIFP the same observed acceleration would force b - a down with it.

- **Help per point from the acceleration** (`accel_test.py`): smoothed pace (`_metr_local_slope`)
  went 19.8 -> 16.6 ECI/yr from Jul 2024 to Jul 2025 on the trained US frontier (-0.18/yr) and
  has risen at 0.25/yr since, to 26.3; AECI 0.12 then 0.27; Epoch's public US frontier -0.17
  then 0.02. With the same input term in both periods and a ~ 0 in 2024-25, help per point is
  a = [accel now - accel 2024-25 + b (y now - y then)] / y now. At b 0.053-0.086: trained
  frontier 0.034-0.045, AECI 0.027-0.039, Epoch public 0.011, against the tracker's 0.03-0.05
  and Jones's 0.082; a/(b - a) 1.1-1.75 / 0.8-1.0 / 0.2-0.3. With AI frozen today the pace
  falls at 0.64-0.92/yr (trained frontier) and settles at 0.54-0.59 of today's (AECI 0.70-0.74,
  Epoch 0.81-0.88), not at 2024-25's acceleration: difficulty grew with the pace since.
  The model's own median pace by quarter from today: 30, 29, 26, 29, 34, 40 ECI/yr.

## Prototype: calibration to the acceleration (Dec 12 night, branch `claude/accel-proto`, not for master)

`accel_proto.py` with `_PROTO` hooks in `takeoff_model.py`. Software part of the trained frontier's
pace (compute adds 3.3 of 26.3 ECI/yr): 2024-25 at 0.62 of today's, accelerating -0.22/yr then and
0.29/yr since 2025. **fz:** each scenario's frozen share = 0.62 - 0.22 / (beta x software rate), median
0.55 / 0.46 / 0.29 at r < 0.7 / 0.7-1.4 / > 1.4. **fzg:** plus a per-draw `general_speedup` (may be
negative) solved, breakthroughs off, so research pace accelerates 0.29/yr over the first year;
unfitted the model gives 0.46 (0.18 / 0.47 / 0.86 by r), fitted 0.33 (0.38 / 0.32 / 0.33), 39-50% of
draws still off by more than 0.1. App defaults otherwise, 1,000 scenarios, paired median months:

| | App default | fz | fzg |
|---|---|---|---|
| Ultraintelligence median / P(by end-2028) | Jul 2028 / 72% | Aug 2028 / 69% | Nov 2028 / 57% |
| 3-month wait | 2.7 | 2.9 | 2.4 |
| Indefinite wait | 13.9 | 15.7 | 11.8 |
| Compute freeze | 7.7 | 9.7 | 11.2 |
| AI ban | 13.4 | 15.4 | 11.3 |

By r (r < 0.7 / 0.7-1.4 / > 1.4), fzg's 3-month wait is 2.3 / 2.4 / 2.6: fitting help to the
acceleration lowers it for r > 0.7, and the model's wait stays ~1x the lag at high r where the
constant-help reduced form predicts 9-70 months. Matching the model's first year (2027) to 2025-26's
average acceleration understates help if acceleration itself rises.

**Weighting by the observed acceleration** (`accel_weight.py`, prototype I): weights exp(-(slope - target)^2 / 2 sd^2)
on each scenario's early slope with breakthroughs off (same draws), applied to the frozen-share runs (unweighted
Aug 2028, 69%). Research pace against 0.29: 1 year Oct-Nov 2028, 59-60% (freeze 13.6-14.2 months); half a year
Sep 2028, 66%. Deployed ECI pace against 0.25: 1 year May-Jun 2028, 86-89% (the model's ECI pace falls in its
first year, median -0.22, so weighting favors fast scenarios); 18 months Aug 2028, 76-80%. The direction
depends on the measure, so conditioning is not robust.

**Like for like** (`dip_check.py`): the app's kernel slope on history joined to each scenario's deployed ECI
(breakthroughs off): 31.7 ECI/yr at today against history alone's 26.7, then 32.2 / 34.6 / 40.9 at +0.5 / 1 /
1.5 years; acceleration over the first year median 0.02 (25-75% -0.25 to 0.49), 0.15 from +0.5 to +1.5, against
the data's 0.25. Raw quarterly deployed pace 31.2, 27.0, 25.8, 27.9, 30.9, 34.4: the first quarter overshoots
the calibrated 26.5 by 18%, then dips.

## Why high r accelerates fast in year one (`highr_accel.py`)

Frozen share from r in every run; medians of first-year research-pace slopes, per year, r < 0.7 / 0.7-1.4 /
> 1.4. Breakthroughs off: acceleration -0.04 / 0.35 / 0.86; inputs less difficulty -0.97 / -0.63 / -0.17;
help (AI + judgment) 0.93 / 0.92 / 1.00. Help grows the same at every r; the gradient is the frozen-AI drag.
Breakthroughs add ~0.1. No setting fixes it: direction adoption 0: 0.80; RSI trend weight 0: 0.91;
returns spread 30: 0.67 (Aug 2028, 69%); r fixed at 1: all 0.46 (Aug 2028, 67%). Research pace is not
what the data measure: see *Like for like* above.

## Start-up overshoot (K; fixed on master Dec 13, `_fast_shipped`)

Cause: `initial_stock` is `pipeline_months` (4) of undeployed discoveries, and the fast channel
(`fast_share` 25%, `fast_months` 1) deploys its share of the whole backlog at month 1 in every draw
(first model step 4.5 ECI, software pace 54 ECI/yr that month). In steady state fast gains ship within a
month, so today's model already carries the fast share of the older 3 months. Patch: `_fast_shipped`
(1 - fast_months / pipeline_months) of the backlog is taken as shipped, in both loops (`compiled_loop`
tests pass). `startup.py`, `FIX=0` restores the old deploy. Medians, 1,000 scenarios:

| | Old | Patched |
|---|---|---|
| Quarterly deployed pace, breakthroughs off | 31.2, 27.1, 25.8, 28.0, 30.9, 34.2 | 26.5, 26.4, 24.6, 26.0, 28.8, 33.9 |
| Same, breakthroughs on | 30.1, 28.2, 23.8, 26.5, 30.8, 36.3 | 26.5, 27.3, 20.3, 23.8, 26.8, 34.4 |
| First model step | 4.5 ECI | 1.2 |
| Like-for-like first-year acceleration, off / on | 0.02 / 0.25 | 0.07 / 0.28 |
| Ultraintelligence / P(by end-2028), app defaults | Aug 2028 / 69% | Sep 2028 / 64% |

Patched, the model's own first quarter is 16.9 and the ECI floor binds (77% of draws), so Q1 reads
26.5; the Q3 dip that remains is the floor's lift fading out (`_TK_ECI_FLOOR_FADE_YEARS`) and the compute
part running ~2 ECI/yr against the calibrated 3.3.

## Third-quarter dip, after the start-up fix (branch `claude/q3dip`)

`startup.py` with settings, breakthroughs off; model's own quarterly pace (ECI/yr) and its compute part.
Default: own 16.9, 28.0, 26.5, 28.4, 31.1; compute part 0, 2.2, 2.0, 1.9, 1.8 against the calibrated 3.3;
floor binds in 77% of draws; drawn path 26.5, 26.4, 24.6, 26.0, 28.8. Three parts:
- Q1 is release cadence: no successor ships before the first cycle ends, so Q1 carries only the fast
  channel (software 13.4 ECI/yr in months 1-2) and no compute. The floor covers it by design.
- The projection's compute grows 0.845 a year (`compute_rate.py`, Data Centers draws, median) against the
  1.045 today's split assumes. Flat compute at 2.84x: compute part 3.0, 2.7, 2.5; own path averages 26.55
  over the first year; drawn 26.5, 26.6, 26.2, 29.1 (no dip); ultra Oct 2028, 61% (breakthroughs off;
  default here Dec 2028, 54%). The DC projection off at its flat 2x, or re-splitting off: no change.
- Cycles speeding up with AI (`serial_speedup`) shorten runs, so each model carries less compute: with it
  off as well, compute part 3.1-3.3, the calibrated rate.
No bug: the dip is the projected compute slowdown and shorter runs handing back the floor's lift. Calibrating
today's split on the projection's compute rate would undo `test_flat_compute_reads_history_from_the_data_centers`.

## Live model, partial give-back, pace against AI (Dec 13, after the start-up fix)

`frozen_runs.py def` on 9730b66: Sep 2028 / 64%; paired delays wait3 3.0, waitinf 16.2, freeze 12.8,
abandon 15.9 months (freeze was 9.7 before the start-up fix; not traced). `no_giveback.py keep=...`
(patch in a worktree): wait3 8.1 / 7.2 / 6.0 / 4.7 / 3.0 months keeping 0 / 20 / 40 / 60 / 100% of the
give-back; waitinf 22.2 / 21.8 / 21.2 / 20.3 / 16.2. The base run is identical with the hook on.
`q_accel.py`: ln software pace on ECI vs time vs both fits equally (R2 within 0.06 on the trained, Epoch
public and AECI series); per-point term -0.06 to +0.07 by series and window; on the model's own paths
(true net negative) it returns +0.001. Pace-follows-AI is not identified by ~3 years of data.

## Shared give-back in the model (branch `claude/giveback`, `giveback_kept`)

`gb_menu.py` (app path, each policy run given the no-policy run's stock from Jan 2027). Headline Sep 2028 /
64% and China's catch-up by 2031 (9%) unchanged at every setting. Paired ultraintelligence delays, months,
kept 1 / 0.4 / 0.2: wait3 3.0 / 5.9 / 6.9; waitinf 16.2 / 21.7 / 22.4; freeze 12.8 / 20.9 / 21.6; abandon
15.9 / 21.3 / 21.9. China catches the US by 2031 under wait3 in 15 / 24 / 27% of scenarios, under waitinf
50 / 54 / 54%. A policy that speeds a lab up would get the same sharing in reverse (harder ideas than its
own stock implies); not checked which Pacing levers do.

## Meta-uncertainty packages (Dec 13, branch `claude/meta-unc`)

`meta_grid.py` (configs: app defaults; `tk_general_speedup` 3; `tk_returns_spread` 100; each at give-back kept
1 / 0.4 / 0.2) and `meta_mix.py` (per-scenario mixtures of the paired configs; 1,000 scenarios; acceleration is
dip_check's like-for-like 0-1 year, breakthroughs on, data 0.2-0.46):

| Package | Ultra median (10-90%) | P(by 2028) | 3-month wait (share >= 6 mo) | Indefinite (>= 5 yr) | Freeze | Accel |
|---|---|---|---|---|---|---|
| Current | Sep 2028 (Dec 2027-Mar 2030) | 64% | 3.0 (2%) | 16.2 (4%) | 12.8 | 0.23 |
| A: kept drawn 1 / 0.4 / 0.2 at 50 / 30 / 20% | same | 64% | 3.9 (26%) | 18.8 (10%) | 16.4 | 0.23 |
| B: A + 25% of scenarios at general_speedup 3 | Aug 2028 (Nov 2027-Mar 2030) | 67% | 3.9 (25%) | 18.0 (10%) | 14.3 | 0.28 |
| C: B with r spread 100 | Aug 2028 (Nov 2027-May 2030) | 66% | 3.8 (22%) | 16.8 (11%) | 13.6 | 0.30 |
| general_speedup 3 alone | May 2028 (Aug 2027-Oct 2029) | 77% | 3.3 (2%) | 14.9 (5%) | 6.8 | 0.52 |
| r spread 100 alone | Sep 2028 (Dec 2027-Jun 2030) | 63% | 2.9 (1%) | 15.2 (5%) | 11.3 | 0.21 |

Only give-back makes Jones/AIFP-like waits common. The r prior already spans their difficulty (Jones's
b 0.093 at the 67th percentile of drawn b per point, AIFP's 0.038 at the 19th, taking b = 0.068 / r), but
the 3-month wait is 2.8 / 3.0 / 3.2 months at r < 0.7 / 0.7-1.4 / > 1.4: help that shrinks as AI takes over
caps it whatever b is. general_speedup 3 speeds researchers ~15% a point on top of the survey's 6-7%, so
it breaks the survey fit, and alone pushes first-year acceleration to 0.52, above the data.

## Give-back drawn per scenario (Dec 13, branch `claude/gb-draws`)

Default now 1 / 0.4 / 0.2 kept in 50 / 30 / 20% of scenarios, shared only while a run is behind the
no-policy stock. Speed-up check (`gb_speedup.py`): Pacing's compute reallocation puts 24% of draws
ahead at +2 years; sharing both ways vs only while behind moves its delay 2.95 vs 3.17 months at
kept 0.4, so one-sided, by the setting's own reading. `gb_draws_menu.py`, all kept vs drawn: headline
Sep 2028 / 64% both; wait3 3.0 -> 3.9 mo (>= 6 mo in 2% -> 25%); waitinf 16.2 -> 18.4; freeze 12.8 ->
17.0; abandon 15.9 -> 17.9; China catches the US by 2031 under wait3 15% -> 19%, waitinf 50 -> 51%,
freeze 36 -> 39%, no policy 9% both.

## Scripts (`wait_gap/`, each takes the repo path first)

- `wait_probe.py <repo> <tk_key> <values...>`: paired 3-month wait delay and indefinite wait.
- `per_point.py <repo>`: research rate lost per ECI point behind (edit its case list).
- `coding_calendar.py <repo>`: coding automation pinned vs capability-only.
- `factors_along_path.py <repo>`: pace factors along the median path.

They import `run_takeoff.py` (one directory up) and need `cpu-slots --slots 2`.
- `bridge_runs.py <repo> <outdir> <policy>... [key=value ...]`: base / wait1 / wait3 / waitinf
  per-scenario pace, factors and ECI to `runs/bridge/<tag>_<policy>.npz`.
- `jones_wait.py <repo> [months ...]`: Jones's 216 cases under a finite lag.
- `accel_proto.py <repo> fit|policies|summary`: the prototype above (needs branch `claude/accel-proto`'s `_PROTO` hooks in `takeoff_model.py`).
- `startup.py <repo> [key=value ...]`: deployed and own pace by quarter (`FIX=0`: the old full-backlog fast deploy).
- `compute_rate.py <repo>`: the Data Centers draws' compute growth against today's split.
- `gb_menu.py <repo> [kept ...]`: shared give-back's delays and China's catch-up, app path.
- `q_accel.py <repo> [run .pkl]`: log software pace on ECI, time and both, data and model.
- `meta_grid.py <repo> <tag> kept=... [tk_key=value]`, `meta_mix.py <repo>`: meta-uncertainty packages.
- `gb_speedup.py <repo>` / `gb_draws_menu.py <repo>`: the speed-up check; all-kept vs drawn delays.
- `accel_weight.py <repo> run|report`: weighting by observed acceleration.
- `dip_check.py <repo>`: the model's early acceleration measured as the data are.
- `highr_accel.py <repo> name[:key=value,...]...`: first-year acceleration by r, split by factor.
- `accel_test.py <repo>`: observed acceleration by series and the help it implies.
- `frozen_runs.py <repo> def|f46|f4663`, `frozen_sum.py <repo>`: the frozen-pace table above.
- `jones_cases.py <repo> [compute x/yr]`: his constant cases one by one, delay against help per point.
- `bridge/`: `check.py <tag>` (paired delays), `split.py <tag>` (help vs inputs), `trace_one.py <tag>` (one median scenario by month), `emul.py <tag>`, `closed_form.py` (L a / (b - a)), `aifp_params.py` (explorer sliders)
  (per-scenario emulator), `swap.py` (shared reduced form, `TAG=` env), `aifp.py` (AIFP series).
  `jones_wait.py` and `swap.py` need a Python whose pandas parses dates (the `dev` env's
  pandas 2.2.3 segfaults in `to_datetime`; pyenv 3.14.0 works).
