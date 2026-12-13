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
- **The real disagreement is what drives today's pace.** They read it as mostly AI feedback;
  freeze AI improvement and progress decays. Mine *assumes* frozen-AI pace holds (I calibrate
  experiment compute to make it so). Nearly every policy difference below follows from this.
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

Why waits barely work in mine (Dec 12-13; `WAIT_GAP_CHECKPOINT.md` has the tests): one reduced
form reproduces all three models' waits (Jones 9.1 against his 9.0, mine 2.2 against 2.1, AIFP's
paths within 1 ECI). Two parts, both tested:
- Help per ECI point of the model in use: mine 0.03-0.05, AIFP 0.077, Jones 0.082. Across
  Jones's own cases the 3-month wait's cost tracks it: 2.8 months below 0.02, 4.6-6.2 at mine,
  9.3 at 0.08 and up. His is assumed (s_K 0.75 on all compute), the data pinning only the net.
- At matched help, my difficulty falls back about twice as fast as help is lost (his 0.4-0.85x):
  a lab that discovers less finds the next ideas easier. Making the waiting run pay the no-wait
  run's difficulty, nothing else changed, takes the 3-month wait from 2.3 to 8.6 months (Jones
  9.0); keeping 20-40% of the give-back, his ratio, gives 4.3-5.8 (his 4.6-6.2 at my help).
  No setting raises my help per point alone: each one also speeds the no-policy path.

- Not the frozen-AI pace: at 0.46 in every scenario, the 3-month wait still delays
  ultraintelligence 2.0 months (1 to 1: 2.0).
- Mine: a 3-month-old model trails 7-8 ECI and costs 18-23% of the research rate, 2.6-3.1% per
  point. That is the growth of my AI help factor along the path: 3.2% per point in H1 2027,
  4.6% in H2, 6.6% in H1 2028, low while people still do half the work (47% in Jan 2027, 1% by
  Jan 2028). Of the 3.1%, experiments' software share gives 0.7, AI speed, copies' compute and
  re-splitting none; the rest, about 2.3, is coding automation, by elimination.
- Jones et al.: AI quality multiplies all research compute (Q*K), compute elasticity 0.75 from
  the start, so research input rises s_K/c = 12.5% per AECI point (~17% per ECI point) and the
  idea flow lambda*s_K/c, ~8% per ECI point at lambda 0.5. beta is then backed out of the AECI path
  (beta = 0.75*lambda - c*b0), so the data pin only the net; the gross is the 0.75 assumption.
- AIFP (v7 memo): coding uplift doubles every 2.9 progress-months from 4.3x, so a 6-month-old
  model gives about a third of the newest one's help.
- Anthropic's survey rounds (`_RSI_SURVEY` against each model's ECI): researcher uplift rises
  6.8% per ECI point on the broad polls (6.3% without Model 4's 12x; 4.2% with Model 4 at 4x,
  2.6% at the interviews' 2x). My coding slope is fitted to these rounds, so they test Jones and
  AIFP, not me: Jones's ~17% per point of research input is 2.5x the survey's fastest reading.
  Caveat: the survey measures researchers' own speed, and Jones's channel is compute.
- Untested in all three models: how a researcher's speedup becomes research speed (lambda,
  the work people still do, experiments' compute). The survey checks only the step my model
  is fitted to; the AECI path, the Risk Update's attribution and the survey all see the input
  or the net, with difficulty absorbing the rest.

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

1. Frozen-AI steady pace is imposed: make it an uncertain parameter or fit AECI curvature.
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
