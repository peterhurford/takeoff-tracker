# Checkpoint: why waits barely slow the tracker, and the other models a lot (Dec 12 2026)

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

## Open candidates (untested)

1. **How fast research slows once AI stops improving.** Tracker, frozen pace 0.46: the
   frozen-AI pace is 0.84 of today's after 1 year, 0.70 after 2, 0.61 after 3. Jones's
   d ln g/dt = lambda g_kappa - beta g_Q slows at the current (fast) pace times beta; not yet computed
   for their path.
2. **How explosive each no-policy baseline is.** Jones's Fig. 15 path reaches 300 13 months
   after Jan 2027; the tracker gains ~30 ECI in 2027 (187.6 to 217.9, median). Not compared
   on one scale.
3. **Model-structure lags the ODEs lack**: training cycles, validation, pipeline and the
   deployed-vs-found split mean research reaches ECI only through finished runs, which may
   turn a wait into a time shift rather than a compounding loss.

## Plan to resume: a bridge, not more knobs

Single-setting sweeps have all failed. Next session:

1. **Emulate the tracker in Jones's ODE.** Measure from the tracker the reduced-form
   quantities Jones's model needs: the pace's elasticity to the model in use (per point),
   to the frontier (difficulty), and input growth along the median path. Run Jones's ODE
   (eq. 19, `jones_constant.py` / `jones_rising.py`) with them under a 3-month and an
   indefinite wait. If the ODE reproduces 2.5 months, the gap is parameters: compare each
   with Jones's. If not, the tracker has dynamics the ODE lacks (candidate 3): find them by
   switching off training cycles and validation lags.
2. **Run Jones's own parameters through the same emulator** to confirm it gives their 9.0.
3. Then AIFP the same way, from the explorer's cached answer (IndexedDB `policy-explorer`,
   store `answers`; `answer.labs.o1.run.series` has `eci`, `rdSpeedup`; `answer.t` monthly
   from 2026.0).

## Scripts (`wait_gap/`, each takes the repo path first)

- `wait_probe.py <repo> <tk_key> <values...>`: paired 3-month wait delay and indefinite wait.
- `per_point.py <repo>`: research rate lost per ECI point behind (edit its case list).
- `coding_calendar.py <repo>`: coding automation pinned vs capability-only.
- `factors_along_path.py <repo>`: pace factors along the median path.

They import `run_takeoff.py` (one directory up) and need `cpu-slots --slots 2`.
