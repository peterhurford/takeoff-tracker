# My takeoff model vs Jones et al. (2026)

Jones, Hermle, Jones, Korinek, Tonetti & McCrory, *Recursive Self-Improvement and the Pace of
AI Progress*, Anthropic Institute Working Paper 2026-04, Dec 10 2026
([abstract](https://www.anthropic.com/research/working-papers/2026-04),
[post](https://www.anthropic.com/research/acceleration-in-ai-capabilities)).
Analysis of Dec 10–11 2026; my model at the app's defaults (seed 42, 1,000 draws) on that day.

## TL;DR

- **Headline odds nearly agree, for different reasons.** They: 69% of parameter cases reach
  AECI 300 by end-2028. Mine: **56–68%** at the Epoch-ECI equivalent; median Aug–Nov 2028 vs
  their Jun 2028.
- **The real disagreement is help per point against difficulty per point** (*How the three
  models differ*): theirs about equal, mine about half, and mine shrinks as AI takes over. So a
  wait compounds in theirs and costs about the lag in mine. Since Dec 13 mine's frozen-AI pace
  falls back to 2024-25's level, as theirs falls, which moves freezes but not finite waits.
  Since Dec 13 a lab that falls behind keeps all, 40% or 20% of the give-back (50 / 30 / 20% of
  scenarios), which takes the 3-month wait from 3.0 to 3.9 months, 6 or more in 25% of scenarios.
- **Their headline is fragile in ways the paper underplays**: whose frontier you fit (Epoch's
  public US frontier shows no acceleration; METR's all-developer AECI gives 8% with their own
  machinery) and assumed input growth (5×→2.9× compute moves their constant panel 44%→64%).
- **Structurally my model is their "uneven progress" panel plus a hard ceiling**: surge then
  flatten. Theirs has no upper bound.

## Reproduction

`jones_constant.py` refits their constant-elasticity model on `anthropic_aeci.csv`, which now
holds the paper's 18 frontier points. It matches the paper:

| | Paper | Here |
|---|---|---|
| One slope change | Oct 3 2025, 15.3 → 32.3 pts/yr, RMSE 1.36 | Oct 2 2025, 15.3 → 32.1, RMSE 1.38 |
| Free fit (a, b̃) | 0.57, slightly negative | 0.53, −0.002 |
| Table D1, s_K=0.75, b̃ for λ = .1/.25/.5/1 | .014 / .005 / −.009 / −.036 | .014 / .005 / −.009 / −.037 |
| Explosion dates (λ=.1, .25) | May 2028, Jul 2029 | May 2028, Aug 2029 |
| Long-run pace (λ=.5, 1) | 80, 38 pts/yr | 79, 38 |
| Constant grid (108 cases) reaching 300 by end-2028 | 44%, median Feb 2029 | **44%, median Feb 2029** |

`jones_rising.py` (rising elasticity, σ=1.1): λ=0.5, c=6 reaches 300 in Dec 2027 (paper's
Fig. 14: Jan 2028); an indefinite wait from Jan 2027 reaches it in 2034 (paper: 2034).

## Mapping the concepts

| Concept | Jones et al. | My model |
|---|---|---|
| Returns to research r = λ/β | backed out of data | prior median 1.0, 80% 0.42–2.26, P(r>1)=50% |
| Their data-implied r (rising, c=6) | λ=.25→1.72, .5→1.23, 1→1.08; λ=.1: β<0 | — |
| Feedback | Q multiplies **all** compute one-for-one (s_K=0.75 now) | algorithms → AI copies (^1), AI speed (capability^0.44), experiments (^0.5), behind Amdahl until RSI |
| Substitution | σ=1.1, effective compute vs people | σ=0.83 labor vs experiments (80% 0.3–2.3; P(σ≥1)=41%) |
| Weak link θ | 1, or 0.5 on 2–10% of tasks | experiments get efficiency^0.5 in a σ<1 complement ≈ θ 0.5 on a big input |
| Scale c (pts per log Q) | 4, 6, 8 | 8.5 ECI ≈ 11 AECI per log of algorithmic efficiency (slow end) |
| Inputs | compute 5×, researchers 2×, forever | compute 2.9×, 1.7× from 2029, doubled log growth after RSI; staff 2× to RSI then −30%/yr |
| Ceiling | none | 6–16 OOM software ceiling |
| Labor speedup today | implied 3–13× (self-reports 12×) | people at 1.76× unassisted |

Both get "AI ≈ doubles today's pace" (my 1.79× vs their 2.1× slope ratio), split very
differently between labor and compute.

## Same metrics

AECI→Epoch ECI: since 2025 Epoch ECI rises **0.76 per AECI point** (Claude's gap went ~0 →
6.5–9). AECI 300 ≈ Epoch ECI **263** (slope mapping) to **293.5** (constant 6.5 gap). My
ultraintelligence 250 ≈ AECI 257–282.

| | Theirs | Mine (ECI 263 / 293.5) |
|---|---|---|
| P(AECI 300 by end-2028) | 69% (constant 44%, rising 94%) | **68% / 56%** |
| Median date | Jun 2028 | Aug 2028 / Nov 2028 (10–90%: Nov 2027–Dec 2029 / Jan 2028–Aug 2030) |
| Gain 2027–28 | 144 AECI ("2% slow" example) | 111 ECI median ≈ 146 AECI |
| Forward acceleration | 0.48/yr historical | 0.66/yr (median slope mid-27→mid-28: 53 vs 26.5 today) |
| After 2028 | explodes, or settles ~2.1× 2025 pace | yearly gain medians 78 (2028), 68, 24, 4 (2031); plateau ~ECI 520 |

End-2028 ECI percentiles (mine): 10th 227, 25th 254, 50th 319, 75th 417, 90th 505.

## Pacing policies (from Jan 1 2027; paired median delay, months)

| Policy | Theirs: delay / % by end-28 | Mine: delay (263 / 293.5) | Mine: % by end-28 |
|---|---|---|---|
| Freeze inputs | 12.6 (explosive 3.4, transition 67) / 42 | **7.7 / 10.5** | 41 / 31 |
| 1-month wait to use new models | 3.5 / 57 | **1.0 / 1.2** | 65 / 50 |
| 3-month wait | 9.0 / 39 | **2.7 / 3.4** | 57 / 42 |
| Freeze + 3-month wait | 30.7 / 20 | 11.4 / 15.0 | 31 / 21 |
| 12-month wait | +27 (one case) | 8.2 / 10.5 | — |
| Indefinite wait | 300 in 2034 | Oct 2029 / Jul 2030 | 19 / 6 |

My freeze holds compute only (staff keep growing). Freezes bite more where r≤1 (9.8–16 mo)
than r>1 (6–8 mo): same direction as theirs, compressed.

## How the three models differ (Dec 12-13; tests in `WAIT_GAP_CHECKPOINT.md`)

One reduced form, in Epoch-ECI points, reproduces all three models' waits (Jones 9.1 months against
his 9.0, mine 2.2 against 2.1, AIFP's wait paths within 1 ECI):
ln y = ln y_b + a [E_use - E_b] - b [E - E_b], with y the pace, E_use the model in use, a the help
per point of the model in use and b the difficulty per point of research found. In it a lag L
settles at a delay of **L a / (b - a)**, or grows without limit when a >= b (`bridge/closed_form.py`).
Every difference below works through a, b, or how they move as AI takes over.

| | Jones et al. | AIFP | Mine |
|---|---|---|---|
| What AI help multiplies | all research compute (Q x K, compute share 0.75) | coding labor (uplift doubles every 2.9 progress-months) | the work AI takes over (Amdahl) and part of people's hours, inside a CES with experiment compute |
| Help per ECI point, 2027 (a) | 0.082, set by the assumed share | 0.077 | 0.03-0.05, the staff survey's 6-7% a point through lambda 0.5 |
| As AI takes over | constant per point | constant | shrinks: a 3-month lag's rate loss fades from 30% to 2% over 18 months |
| Difficulty per point (b) | 0.093, backed out of the AECI path given a | 0.038; pace = r x research effort / research stock | 0.053-0.086, from the r prior (0.5 / r) |
| b against a | about equal: the data pin only the net | a above b | b about 2a |
| 3-month wait from Jan 2027 | 9.0 months (AECI 300) | 9.4 (ASI, ECI 259); 7.7-10.9 under all 12 sliders | 3.9 (ultraintelligence, ECI 250; >= 6 months in 25% of scenarios; Dec 13, drawn give-back) |
| With AI frozen | falls to the input-driven rate | 22 -> 12.6 -> 7.8 ECI/yr at +2 / +4 years; one equation with the give-back | settles at 2024-25's level, per scenario (since 59464f6): 0.55 / 0.46 / 0.29 of today's at r < 0.7 / 0.7-1.4 / > 1.4 |
| Indefinite wait | ~6.5 years | ~9 years | 18.4 months |

What makes my waits short, each tested:
- **Help against difficulty.** Across Jones's own cases the 3-month wait tracks a: 2.8 months below
  0.02, 4.6-6.2 at mine, 9.3 at 0.08 and up. Making my waiting run pay the no-wait run's difficulty
  (no give-back) takes it from 3.0 (all kept) to 8.1 months; keeping 20 / 40 / 60%, 7.2 / 6.0 / 4.7.
  The default draws the share kept per scenario (above), so the median wait is 3.9 months, freeze 17.0
  and abandonment 17.9. The no-policy path is unchanged: give-back acts only on a run that falls behind.
- **Help that shrinks.** Doubling my help per point, with r lowered to hold the no-policy date,
  gives 2.2-2.4 months where the reduced form at constant help predicts 7.8. No setting raises my
  help without also speeding the no-policy path, and none takes the wait past ~3.8 months.
- **Not the frozen-AI pace.** At 0.46 in every scenario the wait is 2.9 months; with AI frozen the
  indefinite wait and freezes move (13.9 -> 15.7 and 7.7 -> 9.7 months), the finite wait does not.
- **The data cannot say whether pace follows the AI in use or time.** Fitting log software pace on
  ECI, time, or both gives the same fit on each series (R2 within 0.06), and the per-point term flips
  sign by series and window (-0.06 to +0.07; `q_accel.py`). The same fit on the model's own paths,
  where help less difficulty is known to be negative, returns +0.001 (25-75% -0.011 to +0.019).

What the evidence says, each piece checking only part:
- **Staff survey:** researcher speed rises 6-7% a point. My coding slope is fitted to it; Jones's
  17% a point of research input is 2.5x it, through compute, which the survey does not measure.
- **Acceleration is not constant.** The trained frontier's smoothed pace slowed at 0.13-0.25 a year
  through mid-2025, then sped up at 0.28-0.46 after the Oct 2025 break, easing to ~0.2 by late
  2026 (possibly the smoother's edge). Pre-break as the no-AI baseline, at my b the data imply help of
  0.034-0.045 a point; but at high r they imply help near difficulty, and waits of 9-70 months that my
  shrinking help never produces.
- **My early path:** measured as the data are, my first year accelerates 0.02 a year (0.15 from 6 to
  18 months), below the data's 0.2-0.46, and its first quarter overshoots today's pace by 18%.
  Fitting help or weighting scenarios to the acceleration moves the headline either way depending
  on the pace measured (Nov 2028 / 57-60% on research pace, May-Jun 2028 / 86-89% on deployed ECI),
  so neither is adopted.

## Where their identification is weak

1. **Whose frontier.** Epoch public ECI, break fixed Oct 2025: US frontier 16.8→16.9 (1.01×),
   Anthropic 13.9→21.5 (1.55×), OpenAI 19.2→15.2 (0.79×); AECI 2.1×. On METR's all-developer
   AECI their constant grid gives 0% (through Model 4), or 0% (1% at 2.9× compute) with Model 7
   added at ~183.8, its Kaplan-scale 186.3 less the 2–3 points METR's fit reads lower; 8% only at
   an unshifted 186.3 (`jones_alldev.py 183.8`). Their bootstrap (39–96%) holds the index method fixed.
2. **Input growth.** Faster inputs explain more of the acceleration, leaving less feedback. At
   my 2.9× compute their constant grid goes 44% → **64%** (median Feb 2029 → Oct 2028).
3. **A grid, not a distribution**: λ uniform on [0.1, 1], equal weight on c.
4. **No ceiling, no compute slowdown, no revenue limit.**

## Where mine looks weak beside theirs

1. Help per point is fitted to researchers' own speed, never to research output, and shrinks by
   construction; nothing yet tests that against data.
2. r prior: their rising case implies r ≳ 1.1 at every λ; half my prior is below 1.
3. No backcast against 2024–26 acceleration, which is their whole identification.
4. Labor automation may be conservative (1.76× vs 12× self-reports; direction 93% human), though
   Anthropic's AI R&D Risk Update calls the 12× "very poor ... likely a significant overestimate"
   and reads its interviews as "typical speedups of around 2× or more" in September.
5. Post-2031 ~3 ECI/yr plateau is an artifact of the hard ceiling's form.

They agree: AI already roughly doubles pace; 2027–28 brings 2–3× the last two years; the first
policy year is the lever; substitution elasticity gates runaway.

## Files

| Script | What |
|---|---|
| `run_takeoff.py <name>…` | my model at app defaults or a policy (`base`, `freeze`, `wait1/2/3/12`, `waitinf`, `aban`, `freeze_wait3`, `nojumps`, `*_nt` = trend proxy off); writes `runs/run_<name>.pkl` (~1.5 min each, gitignored) |
| `compare_base_policies.py`, `compare_delays_longrun.py`, `compare_no_trend.py`, `compare_indefinite_wait.py` | the tables above from those runs |
| `jones_constant.py` | their constant-s_K model, Table D1, the 108-case grid at 5× and 2.9×, AECI-vs-ECI mapping |
| `jones_rising.py` | rising-s_K case, freeze and indefinite wait |
| `jones_alldev.py [Model 7 AECI]` | constant grid on METR's all-developer AECI |
| `eci_break.py` | slope breaks on Epoch's public ECI |
| `paper_fig1.py`, `paper_fig4.py` | vector markers and labels read from the paper's PDF (`JONES_PDF=path`, or `paper.pdf` here, gitignored): the source of Models 5–6 in `anthropic_aeci.csv` |

Needs `scipy pandas pymupdf` beyond `requirements.txt`. Run from anywhere; scripts locate the
repo themselves.
