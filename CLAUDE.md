# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running the App

```bash
streamlit run visualize_projection.py    # http://localhost:8501
```

After every push to `master`, run `python warm_deploy.py` (background is fine): it waits
until the live page carries the pushed version (`tracker/deploy_version.py`; exit 1 if it never does) and runs the Takeoff tab once, so the first visitor does not
sit on "step 2 of 4" for a minute or more while numba compiles. `--now` warms without waiting.

## Random seed

Every tab's rerun draws its Monte Carlo inside `_seeded_rng(_APP_SEED)` (the dispatch), so
the same settings give the same numbers; Takeoff reseeds from its own `tk_seed`. No cached
function may draw unseeded, or a cache hit would shift the stream
(`test_toggling_a_box_back_restores_the_numbers`). A seeded block holds a process-wide lock,
since sessions run in threads sharing numpy's one global generator
(`test_concurrent_seeded_blocks_keep_their_streams`).

## Running Tests

```bash
pytest -v                                    # all tests
pytest test_visualize_projection.py -v       # unit tests (fake Streamlit)
pytest test_integration.py -v                # integration tests (AppTest)
pytest test_live_process.py -v               # visitors at once, and a data push, in one process
pytest test_visualize_projection.py::TestPacing::test_defaults_cover_reset_keys_and_url_tracking -v  # single test
pytest -v -n0                                # serial — needed for --pdb / live output
_VP_SAMPLES=2000 pytest -v                   # production sample count (see below)
```

Run only the tests that cover what you changed (`-k` on the tab's test class or the test
named in its `docs/` record); the full suite takes ~4 minutes on 6 workers, so run it only when a
change touches shared code (helpers, loaders, dispatch, session state) or Peter asks.

Test deps: `pip install -r requirements-dev.txt` (adds `pytest-xdist`). Unit tests use a fake Streamlit module (`_FakeStreamlit` / `_Noop`) so the app imports without a server; `_VP_TESTING=1` skips rendering at module level. Integration tests use Streamlit's `AppTest` headless runtime (60s timeout, a hang guard).

## Project Structure

- **`visualize_projection.py`** — the entry script Streamlit runs; it loads the **`tracker/`** package (*Package layout* below)
- **`test_visualize_projection.py`** / **`test_integration.py`** — unit tests (fake Streamlit) and integration tests (AppTest); **`test_live_process.py`** — the app in one long-lived process
- **`benchmark_results_1_1.yaml`** — METR-Horizon-v1.1 data
- **`epoch_capabilities_index.csv`** — Epoch ECI data, written by **`convert_eci.py`** from Epoch's `eci_scores.csv` + `all_ai_models.csv`
- **`data_centers.csv`** / **`data_center_timelines.csv`** — Epoch Frontier Data Centers: one metadata row per site, many dated capacity rows per site
- **`CHINA_COMPUTE_JUDGMENTS.md`** — the record behind every hand-set China/SEA compute pace and share: value, evidence, derivation, revisit triggers
- **`cts_duv_production.csv`** — CTS lithography report's Table 45: US AI chip output vs China's lithography-bounded ceiling, DUVi imports continuing or banned (see *China tab — lithography ceiling*)
- **`china_compute_sources.csv`** — China's AI compute by source (domestic, legal sales, smuggled, remote access), flow and stock in H100e: Epoch to 2025, CTS's no-new-controls path for 2026–30, which the export-control law bends by default (`tracker/export_law.py`, `_cn_src_under_law`) and `_cn_src_projection()` tilts under Pacing's growth sliders. Drawn by `_render_cc_compute_sources()` as 100% mixes with totals; derivations in the file's `#` header
- **`company_compute.csv`** — end-2025 AI compute by company: Epoch's chip users (US labs) and owners, plus published Chinese figures; the China tab's *Compute by company* (`_cc_companies`)
- **`refit_eci_metr.py`** — refits `_ECI_METR_FIT`, the ECI-to-METR horizon conversion, after a METR or ECI refresh (`--write`)
- **`check_takeoff_numbers.py`** — checks, or with `--write` refreshes, the model numbers `TAKEOFF_MODEL.md` and the Takeoff help texts quote (`takeoff_numbers.json`; `docs/takeoff.md`, *Quoted numbers*)
- **`.streamlit/config.toml`** — turns on websocket compression (~4× less chart JSON on the wire)
- **`openai_perplexity.csv`** — OpenAI's base-model log-perplexity by model (Pachocki, Nov 2026), values from Anthropic's redraw; display only, in Takeoff's evidence half
- **`anthropic_pretraining_loss.csv`** — Anthropic's base-model loss by model (Kaplan, Dec 2026), values embedded in the post's HTML; display only, beside OpenAI's
- **`anthropic_aeci.csv`** — Anthropic's own AECI per model (Kaplan, Dec 2026), exact from the page; its internal models newer than METR's join the internal models (`docs/takeoff.md`)
- **`anthropic_code_per_contributor.csv`** — Anthropic's weekly code merged per contributor, digitized; `load_rsi_code()` averages it by quarter
- **`anthropic_automation_by_type.csv`** / **`anthropic_autonomous_completion.csv`** — Anthropic's AL4+ share by task type (Takeoff's split trend) and autonomous completion by unit length (display only), both digitized
- **`anthropic_automation_by_fuzziness.csv`** — AL4+ share of whole workstreams, crispest to fuzziest fifth, digitized; evidence for how fast the split moves
- **`openai_forecast_error.csv`** — OpenAI's ForecastBench error reductions by model (Voyager page, Dec 2026); on file only, read by nothing (`docs/data-sources.md`)
- **`openai_oeci.csv`** — OpenAI's own ECI (OECI v1.3, GPT-Ada's system card addendum); a release Epoch has not scored yet joins the ECI frontier as an estimate (`docs/data-sources.md`)
- **`openai_oeci_internal.csv`** — OpenAI's seven internal models on OECI (Dec 23, 2026 update); they join Takeoff's trained frontier, ECI and Release Lag
- **`openai_oeci_public.csv`** — OECI v1.3.1 for every lab's public models (same page); maps OECI, AECI and ECI to each other, display only
- **`openai_internal_dates.csv`** — first internal deployment of OpenAI's public models (same page); dates their training finish on ECI and Release Lag
- **`metr_aeci.csv`** — METR's AECI points for Anthropic and the all-developer frontier, chart-digitized; read by Takeoff's *METR's acceleration assessment* section, beside Epoch's ECI

No build system, no CI/CD, no package manager beyond requirements.txt (`streamlit`, `numpy`, `plotly`, `pyyaml`, `numba`: it compiles the Takeoff step loop, `docs/takeoff.md`).

## Architecture

Twelve-tab Streamlit dashboard selected via sidebar radio (`active_tab`, `_TAB_OPTIONS`, ECI first, METR Horizon under *More*; `_DEFAULT_TAB`, Takeoff, opens when the URL has no `?tab=`; tabs from `_TAB_MAIN_N` on have their chips hidden by CSS and are picked by buttons under a *More* expander that set the same radio; `_TAB_LABEL` shows ECI as *Epoch ECI*) with URL deep-linking (`?tab=<slug>`, `?to=<section>`). Each tab has its own render function, sidebar controls, and (where applicable) projection engine. Slugs (`_SLUG_FOR_TAB`): `metr`, `eci`, `rli`, `takeoff`, `thresholds`, `revenue`, `datacenters`, `china`, `pacing`, `employment`, `releaselag`, `labs`. Retired slugs and settings get no special handling: an unknown `?tab=` opens the default tab, and any URL param that is not a tracked setting or one of `_URL_DIRECT_PARAMS` is dropped on the first run.

## Design records: open the right one before editing

This file is the index. The design records live in `docs/` and are **not loaded
automatically**: before changing code in an area below, read its file. Each records, for
every non-obvious choice, what it is, the wrong-looking alternative, and the test that holds
it, so most surprising-looking code is deliberate. Update the file in the same commit.

| If you touch… | Read first |
|---|---|
| `render_takeoff`, `takeoff_model.py` wiring, any `_tk_*`; China's takeoff (`_cn_tk_*`, `_tk_render_china`, `simulate(follower=…)`); `render_rsi` and every `_rsi_*`, `_render_rsi_*`, `_tasteval_*`, `load_rsi_*`; the *Capabilities Milestones* cards and *Automated coder projection* blend (`_pc_render_milestones`, `_pc_render_rsi_blend`, `_pc_rsi_*`, `_pc_*_eta`, `_pc_condition_on_today`, `_PC_RSI_WEIGHTS`) | `docs/takeoff.md` (equations: `TAKEOFF_MODEL.md`) |
| `load_data_centers`, any `_dc_*` (company aliases, tenant/operator, hidden companies, network clusters, by-country panel), the buildout-vs-release panel and Compute ⟷ ECI (`_cc_company_buildout`, `_cc_forward_match`, `_cc_lab_*`, `_cc_frontier_grade_algo`, `_cc_rate_calibration`, `_render_compute_eci`), world shares (`_wc_*`, `_WC_*`) | `docs/data-centers.md` |
| `render_compute_capabilities`, `_cc_companies`, `_duv_*`, `_cn_src_*`, `_cc_cn_*` (crossing sim, channels, pace band), `render_pacing` and the pause/race/lever code (`_pc_render_us_pause`, `_pc_projection`, `_pc_crossing_idx`, `_pc_capacity_at`, `_pc_render_why`, `_pc_render_compute_*`, every `pc_*` widget) | `docs/china-pacing.md` (judgments: `CHINA_COMPUTE_JUDGMENTS.md`) |
| `_ship_lag*`, `_anchor_slug`, `_render_anchor_links`, `?to=` links, `today_fwd` / `_tf` / `_today_forward`, `_fn_caption` / `_fn_line` / `_fn_span`, any caption or hover | `docs/conventions.md` |
| `render_eci` / `_eci_*` / `_ECI_COMPANIES` / `_best_per_date`, `frontier_thresholds.py`, `render_lab_accel` / `_la_*`; the full per-tab table | `docs/tabs.md` |
| any data file, loader or hardcoded `_*_RAW` / `_*_REVENUE` table | `docs/data-sources.md` (step by step: `.claude/commands/update_data.md`) |

Keep this file an index: new design detail goes in the matching `docs/` file, not here
(Claude Code caps all instruction files at 150k characters together).

## Rules that apply everywhere

- **Caveats go on the thing they qualify**: `help=` on a metric or widget, else
  `_fn_caption(text, (phrase, note))` anchored on a phrase in the visible line, else
  `_fn_line`. Legends stay visible (`docs/conventions.md`).
- **Today-forward** is a post-process, `_tf()` around `st.plotly_chart`; only projection
  charts opt in (`docs/conventions.md`).
- **Every ECI frontier goes through `_best_per_date()`**, and company matching on Epoch's
  `Organization` is by substring, never an exact key (`docs/tabs.md`).
- **Before overwriting a CSV wholesale, diff by key column** (`docs/data-sources.md`).
- **`takeoff_model.simulate`'s weekly step exists twice**: the numpy loop in `simulate`
  and the compiled `_k_draw`, which is what the app runs. A change to the step's equations
  or a new `simulate` option goes into both, then run
  `pytest test_takeoff_model.py -k compiled_loop` (`docs/takeoff.md`).
- **Editing these files or the app by script:** a naive paren-counter will not do (an
  f-string like `.split(' (')` carries an unbalanced paren). Tokenize, or edit by hand.

## Tabs

| Tab (slug) | Function | Data source |
|---|---|---|
| METR Horizon (`metr`) | `render_metr()` | `benchmark_results_1_1.yaml` → `load_frontier()` |
| ECI (`eci`) | `render_eci()` | `epoch_capabilities_index.csv` → `load_eci_frontier()` |
| Remote Labor Index (`rli`) | `render_rli()` | `_RLI_RAW` → `load_rli_data()` |
| Takeoff (`takeoff`) | `render_takeoff()`; evidence half `render_rsi(end_year)` | `takeoff_model.py`; the RSI tables and CSVs |
| Revenue (`revenue`) | `render_revenue()` | `_OPENAI_REVENUE`, `_ANTHROPIC_REVENUE`, `_CN_REVENUE` |
| Employment (`employment`) | `render_employment()` | RLI frontier + slider assumptions |
| Data Centers (`datacenters`) | `render_data_centers()` | `data_centers.csv` + timelines → `load_data_centers()` |
| China (`china`) | `render_compute_capabilities()` | `dc_all` + ECI, `china_compute_sources.csv`, `company_compute.csv`, `cts_duv_production.csv` |
| Pacing (`pacing`) | `render_pacing()` | `dc_all`, Takeoff's `_tk_run` |
| Frontier Thresholds (`thresholds`) | `frontier_thresholds.render(st)` | `frontier_thresholds.json` |
| Release Lag (`releaselag`) | `render_release_lag()` | `metr_aeci.csv`, `anthropic_aeci.csv`, the `openai_*internal*` files + ECI |
| Lab Acceleration (`labs`) | `render_lab_accel()` | ECI, inference tiers out |

Metrics, sections and guarding tests per tab: `docs/tabs.md`.

## Package layout

`tracker/` is layered; each module imports only from those above it in this list:

1. Shared helpers: `config` (`N_SAMPLES`, `data_path`), `deploy_version`, `run_state`, `dates`, `fmt`, `stats`,
   `captions`, `widgets`, `today_forward`, `fig_memo`, `backtest`, `tab_names`, `url_state`
2. `data/` — loaders and hardcoded tables (`_RLI_RAW` in `data/rli.py`, the revenue tables in
   `data/revenue.py`, the RSI tables in `data/rsi.py`); `datasets` — this run's loaded data
3. `models/` — computation, no rendering: ECI registry, data-center aggregation, China,
   Takeoff's inputs and seeded runs (`takeoff_runs`), Pacing
4. `projection.py` and `tabs/` — rendering, one module per tab (`tabs/shared.py`,
   `tabs/rli_projection.py` for pieces several tabs draw)
5. `tracked_settings` (every tab's defaults, for the URL) and `app.py` (shell and dispatch)

The one upward reference: `url_state._all_tracked` imports `tracked_settings` on first use.
A module-level name is bound in every module that imports it, so a test patches it with
`_patch_everywhere`, not on one module.

**Modules stay loaded** between reruns and between visitors, unlike the script. What one
run builds lives in `run_state` (`begin()` each run): its datasets, its loading pills,
Takeoff's once-per-rerun memos. Values built at import from the data or the clock (tab
defaults) are refreshed by the entry script, which reloads `tracker` when the code, a data
file or the date changes (`test_live_process.py`).

## Projection Engine

Three bases: **Linear** (single OLS), **Piecewise linear** (multi-segment OLS, last segment extrapolated), **Superexponential** (doubling time decays via `superexp_trajectory()` with a floor). All sample `N_SAMPLES` (2,000) trajectories into Plotly fan charts with 50%/80%/90% CI bands. The pieces the forecast tabs share live in `tracker/projection.py`; RLI and Employment run one RLI projection (`tabs/rli_projection.py`).

## Session State and Reset

Widget defaults live in per-tab `_<TAB>_DEFAULTS` (e.g. `_METR_DEFAULTS`); each tab's `_<TAB>_RESET_KEYS` lists its session state keys. The reset button sets the tab's reset flag, and `_init_tab_state` pops the keys and calls `st.rerun()`. Custom number inputs use `_ss_number_input()` to persist via session state.

## Backtesting

"Project as of" projects from a historical vantage point; `_backtest_stats()` compares actual later models against the projected trajectories, colored by which CI band they land in.

## Internal Units

- **METR**: log₂(minutes), displayed as hours. Work-time: 1d=8h, 1w=40h, 1mo=176h, 1y=2000h
- **ECI**: linear score. DPP = days per +1 ECI point
- **RLI**: 0-100, projected in logit space to respect the bounds
- **Revenue**: ARR in billions USD
- **Data Centers, "Capacity (time to GPT-5 / Mythos)"**: stored as *training runs per
  2-month window* (`gpt5s` / `mythos`), displayed as *time to train one model*
  (`kind='traintime'` → `_dc_fmt_value` → `_fmt_duration_days`; days = `_DAYS_2MO` / runs).
  Storing the count keeps every "largest site" aggregation a plain max and the
  networked-sites section a plain **sum** (two equal sites = two runs per window = half the
  time to train one model); inverting it breaks both. Don't invert it to make the axis read
  forward either — the axis is relabelled via `_dc_duration_ticks()` through
  `_dc_layout(kind=…)`, with a caption noting the labelled time shrinks as the line rises
- **Data-center axis labels**: every metric is stored, plotted, hovered and tabulated in
  raw units, and `_dc_axis_ticks(y_range, log_scale, kind)` is the single place a tick gets
  its text — `_dc_tick_label` (k/M suffixes for `h100`), `_dc_logop_ticks` (`flop`) or
  `_dc_duration_ticks` (`traintime`). Don't reintroduce a per-metric axis divisor: ticks
  would then disagree with `_dc_fmt_value`'s raw-unit bar text, hovers and table. And route the snapshot bar chart's
  x-axis through the same dispatcher — it builds its own axis instead of calling
  `_dc_layout()`, and when it hand-rolled the branching it silently lacked the `flop` case.
  `TestDcAxisTicks` guards both halves

## Why the test suite is fast (and how to not un-fast it)

Nearly all the suite's time is in the `AppTest` cases. Three things keep it down; the first
two live in `conftest.py`.

1. **One shared bytecode cache, and a package that stays imported.** Streamlit builds a
   fresh `ScriptCache` twice per `AppTest.run()` (in `AppTest._run()` and
   `LocalScriptRunner.__init__`); `conftest.py` patches **both** sites to one process-wide
   cache. The entry script is still exec'd fresh each run, but `tracker/` stays imported, as
   on the live server, so a run re-executes only the entry script.
2. **A smaller Monte Carlo.** `N_SAMPLES` reads `_VP_SAMPLES`; `conftest.py` sets it to 400.
   Nothing asserted depends on the count — the CI defaults the tests check come from the
   deterministic OLS fits, and every rerun is seeded (*Random seed* above). `_VP_SAMPLES=2000 pytest` runs
   at production fidelity as a check. The *default* (2,000) trades load time for smooth
   band edges, which are percentiles: look at a fan chart before lowering it further.
3. **Parallelism.** `pytest.ini` passes `-n auto`; the cases are independent, so a straight
   multiple. It costs the unit-test-only run a little worker startup, hence `-n0`.

China's takeoff (a second simulation behind every Takeoff and Pacing rerun) roughly doubles
each of those reruns; `_CN_TK_DRAWS` and Pacing's horizon-cut runs hold that cost down
(`docs/takeoff.md`, section 5).

Adding an `AppTest` case is cheap (~0.1s per `.run()`), so prefer one to skipping coverage.
What is *not* cheap is forcing a reload — a test that edits the app's code or data on disk
(`test_live_process.py` does it on a scratch copy, in a child process), or builds its own
runner from `streamlit.testing` internals.
