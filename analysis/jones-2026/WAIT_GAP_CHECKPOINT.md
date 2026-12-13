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

## Next step

Find what closes the lagging run's pace gap in the model when a setting moves, which the
fixed-path emulator misses: log one median scenario's weekly loop (help_cap and its lagged
value, research_log, penalty, stock, deployed) in base and 3-month wait at `general_speedup` 3
and r 0.45, and compare with the emulator run on that scenario's own base path.

## Scripts (`wait_gap/`, each takes the repo path first)

- `wait_probe.py <repo> <tk_key> <values...>`: paired 3-month wait delay and indefinite wait.
- `per_point.py <repo>`: research rate lost per ECI point behind (edit its case list).
- `coding_calendar.py <repo>`: coding automation pinned vs capability-only.
- `factors_along_path.py <repo>`: pace factors along the median path.

They import `run_takeoff.py` (one directory up) and need `cpu-slots --slots 2`.
- `bridge_runs.py <repo> <outdir> <policy>... [key=value ...]`: base / wait1 / wait3 / waitinf
  per-scenario pace, factors and ECI to `runs/bridge/<tag>_<policy>.npz`.
- `jones_wait.py <repo> [months ...]`: Jones's 216 cases under a finite lag.
- `bridge/`: `check.py <tag>` (paired delays), `split.py <tag>` (help vs inputs), `emul.py <tag>`
  (per-scenario emulator), `swap.py` (shared reduced form, `TAG=` env), `aifp.py` (AIFP series).
  `jones_wait.py` and `swap.py` need a Python whose pandas parses dates (the `dev` env's
  pandas 2.2.3 segfaults in `to_datetime`; pyenv 3.14.0 works).
