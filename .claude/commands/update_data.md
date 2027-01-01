---
description: Bring every number the dashboard takes from an outside source up to date, and report what changed and what it means
argument-hint: "[optional: one source to update, and any papers to read]"
---

# Update the data

Scope: `$ARGUMENTS`. If it names a source (`eci`, `metr`, `datacenters`, `rli`, `revenue`, `cnrevenue`, `rsi`, `china`, `thresholds`), do that one; `revenue` covers both revenue tables, `cnrevenue` the Chinese labs alone. Empty means everything. Anything else in it (papers to read, a question) is added to the full run.

## Goal

Peter relies on this run to catch everything. When it ends, every outside number in the app is the newest its source supports, and he knows what moved, what it means for the forecasts, and what could not be checked.

**Done when:**
1. **Every source has a status backed by a look at the source today:** updated, already current, or not checked and why. "No new data" from a search or a subagent is not a look at the source.
2. **Every new paper has been checked against every metric we track**, not only the ones it was expected to carry (*The paper sweep*).
3. **Every number derived from the data has been recomputed** and the tests pass (*What the data feeds*).
4. **Every "revisit when" the new data triggers has been raised** (*Triggers*).
5. **The report** says what changed, before and after, and names every gap.

**Must not:**
- Invent, infer or round a value into existence. If a figure cannot be confirmed, the source stays as it is and the report says so.
- Lose a locally curated row. Diff by key before overwriting; if a local-only row would go, stop and ask.
- Mix scales or source classes in one series (*Standing rules*).
- Start charting a new metric. Report it and offer.
- Commit, push or run `warm_deploy.py` unless Peter asks.

**Ask Peter first** about a low-confidence or third-party figure that would visibly bend a projection, and a change to a model default or a judgment. Everything else: decide, do it, say so.

How you get there is up to you. The code is the authority on what the app reads: if it disagrees with this file, follow the code and fix this file. Fixing it is a rule change, so tell Peter.

## What to check

Today's date sets what "new" means: find each source's newest entry first. `docs/data-sources.md` has each file's provenance and refresh recipe; read a source's row before editing it.

| Tab or use | Data | Where to look |
|---|---|---|
| ECI | `epoch_capabilities_index.csv` | `epoch.ai/data/eci_scores.csv` + `all_ai_models.csv`, through `convert_eci.py` (it prints stale `ALIASES`) |
| ECI, unscored OpenAI models | `openai_oeci.csv` | OECI in each new OpenAI system card |
| OpenAI internal models and deployment dates, OECI for all labs | `openai_oeci_internal.csv`, `openai_internal_dates.csv`, `openai_oeci_public.csv` | the ECI chart in OpenAI's research-acceleration post |
| OpenAI forecasting scores (on file, drawn nowhere) | `openai_forecast_error.csv` | OpenAI's Voyager page and later posts; with more scored models, retest it as a guide to ECI |
| METR Horizon | `benchmark_results_1_1.yaml`; `metr_q4_2026_horizons.csv`, `metr_q4_2026_mci.csv` | `metr.org/assets/benchmark_results_1_1.yaml`; `metr.org/blog` and `metr.org/notes` for a newer capability update (chart JSON beside each figure) |
| Remote Labor Index, Employment | `_RLI_RAW` | `labs.scale.com/leaderboard/rli`, `dashboard.safe.ai/api/rli`, **and** every new system card |
| Data Centers | `data_centers.csv`, `data_center_timelines.csv` | `epoch.ai/data/data_centers/` |
| Revenue | `_OPENAI_REVENUE`, `_ANTHROPIC_REVENUE`, `_CN_REVENUE` | EDGAR (Anthropic, PBC, CIK 0002130357), TickerTrends (`blog.tickertrends.io/api/v1/archive`), results calls, press |
| Takeoff evidence, Anthropic | `_RSI_RAW`, `_RSI_SURVEY`, `_RSI_DIR_RAW`, `anthropic_code_per_contributor.csv`, `anthropic_rd_automation.csv`, `anthropic_automation_by_type.csv`, `anthropic_automation_by_fuzziness.csv`, `anthropic_autonomous_completion.csv`, `anthropic_aeci.csv`, `anthropic_pretraining_loss.csv` | System cards, risk reports and updates, Institute and research posts |
| Takeoff evidence, OpenAI | `openai_experiment_velocity.csv`, `openai_task_success.csv`, `openai_code_per_contributor.csv`, `openai_perplexity.csv` | The research-acceleration and perplexity posts, and any successor |
| Takeoff evidence, others | `metr_aeci.csv`, `_RSIBENCH_RAW`, `_TASTEVAL_*` | METR's acceleration assessment; `labs.scale.com/leaderboard/rsi-bench`; `pzeroresearch.com/work/tasteval/leaderboard/` (exact values in the page's data), its prediction figure and arXiv 2610.06824 |
| China, Pacing | `china_compute_sources.csv`, `company_compute.csv`, `cts_duv_production.csv` | Epoch chip owners, chip users and smuggling pages; `techstatecraft.org/compute/` and `/duv/` |
| World compute | the anchors in `tracker/models/world_compute.py` (`_WC_*`) | Epoch chip sales (`epoch.ai/data/ai_chip_sales.zip`) and chip imports (`epoch.ai/data/ai_chip_trade/ai_chip_trade_by_country.csv`), each with its changelog page |
| Frontier Thresholds | `frontier_thresholds.json`, `frontier_thresholds.py` | OpenAI, Anthropic and Google DeepMind system cards, risk reports and framework revisions |

Employment, the ECI company gap, Lab Acceleration and Release Lag have no feed of their own; they follow the ones above.

Confirm this list still covers the app: a data file in the repo root, a `_*_RAW` or `_*_REVENUE` table, or a source URL in `tracker/` that is missing here is drift. Fix it here.

## The paper sweep

A lab reports in its own papers scores that no leaderboard carries yet, so a leaderboard that lacks a model proves nothing.

- **Find them:** everything since the last refresh from Anthropic (news, research, Institute, system cards, risk reports), OpenAI (`openai.com/news/rss.xml`, `deploymentsafety.openai.com`), Google DeepMind model cards, METR and Epoch (including Data Insights), plus whatever Peter names.
- **Cross them:** search each paper's full text for every metric in the table above, under its full name and its abbreviation (Remote Labor Index and RLI), then read each hit in context. Read the AI R&D, self-improvement and capability-index sections in full.
- **Look for facts that change an assumption, not only scores:** a training run delayed or paused, a threshold crossed, a methodology revised, a lab's own estimate of its speedup.
- **Check that you have the text.** A saved page of a few words is a failed fetch. A paper you could not open or only searched is a gap to report.

## Standing rules

**Any source**
- Prefer the canonical file, then a page's embedded data, then its printed labels, then digitizing. Say which, with the error.
- One scale per series. When a source re-versions (CoBench 2.1, OECI v1.3), either move the whole series to the new version or leave the new score out. A rescale needs both versions to overlap on models already carried, and anchors that agree.
- When you leave a figure out for a reason that will come up again, put one short comment by the table. A check that found nothing goes in the report, not in the code.

**Feeds:** compare contents, not only keys, since Epoch re-scopes sites, fills blanks and re-scores models in place. Timeline sites without a metadata row must be an empty set.

**OECI:** a model Epoch has not scored joins the ECI frontier at OECI plus the ECI-OECI gap of the newest model with both. The gap recomputes on load, so there is nothing to refit. Fill `epoch_model` once Epoch scores the model.

**AECI:** Anthropic's values and METR's are different fits and stay in separate files. When Epoch scores a new Claude, recheck the AECI-ECI gap. An internal model that ships takes its public name, `kind` frontier, `released_as` and `released`, so it is no longer an internal point; it joins the ECI frontier as an estimate until Epoch scores it, then fill `epoch_model`.

**RLI:** a score needs Scale's or CAIS's own run, from either board or a system card that says so. Secondary reports stay out, and so do the rows below the table's floor (Manus 1.0, ChatGPT agent, GPT-5.2 at default).

**Revenue:** annualized run rate only. Forecasts, guidance and period revenue are never points.
- **Anthropic:** company-disclosed only, never a tracker's estimate.
- **OpenAI:** TickerTrends from 2025-12-31 on, never spliced with the lower press line. Its ChatGPT Ads, Codex and Claude Code series are product-level, not totals.
- **Chinese labs:** each point is `(as-of date, $B, basis, note)`, basis `company` or `press`, with the quoted phrase in the note. A month-only date goes at month end, capped at the report date. MiniMax and Zhipu: the ARR stated on the call; Zhipu's API/MaaS only, monthly-annualized. Alibaba: the model-and-application-services ARR, not "AI-related product revenue", at its own period-end RMB rate. Moonshot and DeepSeek: `press` unless they publish one.

**CoBench:** read the card's sentence on comparability before any number; the comment above `_RSI_RAW` has the current state.

**China compute:** CTS's no-new-controls path supplies 2026-30, Epoch the years before. Epoch's chip imports are a check on China's share, and set the US share of the rest. `CHINA_COMPUTE_JUDGMENTS.md` records each hand-set value; change it with the number. `techstatecraft.org` returns 406 without full browser headers and a trailing slash.

**Thresholds:** each event states the declaration in the lab's own terms, with its framework version, the primary source and a date. Never convert one lab's tiers to another's or infer a result from silence. Keep "treated as" apart from "assessed as", and a model's own result apart from the company's. A new event may also need the milestone labels, `CATEGORY_SUMMARIES`, `AS_OF`, the chart's date range and the interpretation text in `frontier_thresholds.py`.

## Triggers

Check whether the new data meets any "Revisit when" in `CHINA_COMPUTE_JUDGMENTS.md`, or any of these, and raise it if so:

- **Epoch Automation Reports:** a second round on the 2026-11-17 setup (new tasks, 1-4 rubric; Fable 5.2 82, Opus 5.5 78). Earlier scores are not comparable. Then pitch a chart.
- **InnovationEval:** a round on a new target method. A second round on SDPO is not a trend, since models memorized the paper.
- **Anthropic's pre-training compute multiplier slide:** a filed version with axis values, first in the next 10-Q. Until then Takeoff's 1.47× default stays. It is not the deck's ">4x compute efficiency", which is revenue per compute dollar.
- **METR on the pretraining-loss break** (2026-11-24 post, "roughly 4 to 10 times" faster): a METR consensus view or a per-model scaling-law fit.
- **METR's 2027 frontier models:** test them against the doubling-time prediction in `docs/takeoff.md` (*Out-of-sample check*).
- **Anthropic's next frontier pretraining run,** delayed from November 2026 to January 2027 (AI R&D Risk Update, 3.2.1): started, or delayed again. Takeoff does not model the delay.

## What the data feeds

Recompute what the change can reach, then test. Independent commands run at the same time, each under `job`.

| After | Run | Report |
|---|---|---|
| A METR or ECI change | `python refit_eci_metr.py --write` | The old and new fit, and any unmatched METR model |
| Anything that reaches Takeoff or Pacing | `job --cores 3 -- python scale_sens.py --write` (~10 min, in the background) | The old and new `_PC_SCALE_SENS_AT` |
| The same, once the inputs are final | `job --cores 2 -- python check_takeoff_numbers.py --write` (~30 s) | The numbers that changed. Read the sentence around each changed tag in `TAKEOFF_MODEL.md`; only the number is rewritten |
| Everything | The full test suite, split into unit, integration and the rest, run together | Pass counts |

A refresh is expected to break tests that name the newest model or a current value. Before retargeting one, establish that the data moved and the code did not break, and keep what the test guards. A timeout under load is rerun alone before it is believed.

Update the docs and comments that quote a changed source or value in the same change.

## Report

Follow Peter's reporting rules in `~/CLAUDE.md`. Include:
- **What it means, first:** the headline forecasts before and after (RSI, ultraintelligence, China's crossing), any assumption the new evidence challenges, and anything unusual.
- **What changed,** per source: the entry, its value, date and source.
- **What was left out and why,** and any trigger that fired.
- **What was not checked:** blocked, paywalled, empty, or searched but not read. Say it plainly even when it looks minor.
- **Decisions,** each with a recommendation.
