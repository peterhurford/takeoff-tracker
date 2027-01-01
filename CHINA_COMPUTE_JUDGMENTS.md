# China and SEA compute: judgment record

This file records the hand-set China and Southeast Asia compute assumptions: each value, the evidence behind it, how it was derived, and what should make us revisit it.
The code comments at each constant carry the short version; this is the long one. When a value changes, update its entry here with the new evidence rather than appending a history.

## Sources

- **SemiAnalysis, *The Chinese AI Infrastructure Boom: Introducing the SemiAnalysis China Datacenter Model*** (Everlyn, Dylan Patel, Patrick Schaabi; Sep 2026; paywalled). It is a bottom-up model of 1,000+ Chinese facilities.
  - Figures quoted in prose are exact. Figures marked *(chart)* were read off bar charts and are good to roughly ±0.1 GW.
  - It cannot be ingested as data, only cited.
- **Epoch Frontier Data Centers catalogue** (`data_centers.csv`, `data_center_timelines.csv`), pull of 2026-09-22.
- **BIS interim final rule on remote access** ([Federal Register 2026-23529](https://www.federalregister.gov/d/2026-23529), RIN 0694-AK50; effective Nov 19, 2026, comments to Jan 19, 2027). It adds EAR § 744.24.
  - A license is needed to export, reexport or transfer (in-country) advanced chips (ECCN 3A090 other than .c, 4A090 and related items) with knowledge that they go to a data center anywhere that gives more than 12,000,000 aggregate TPP (about 750 H100s), at one site or across linked sites, to or for companies headquartered in, or with an ultimate parent in, Macau or Country Group D:5 (China included). Review is case by case and no license exception applies.
  - A site already serving such companies must get a license within 90 days of the effective date (by Feb 17, 2027) "or face future export restrictions". A change to a covered use after delivery is itself a transfer needing a license.
  - Access used only for a commercial recommender system is excluded if reported to BIS; anything that generates text, images, audio, video or software is not.
  - The same rule requires a license for advanced chips to Indonesia, Malaysia, Singapore, Thailand and Brazil, and rescinds the Jan 2025 AI Diffusion rule.

- **CTS, *A US-China Net Assessment in AI Compute*** (Pilz & Khan, Dec 2026, [techstatecraft.org/compute](https://techstatecraft.org/compute)). China's compute by pathway and the US's at each year-end, 2023–2026 estimated and 2027–2030 projected under three policy cases, in 8-bit B300e (1 B300e = 2.5265 H100e).
  - "No new controls" holds US export controls as they stood in November 2026, the BIS remote-access rule above included. It is the tracker's baseline for 2026–30 (see 6).
  - Its result tables scale each part's median so the parts add to the total ("adjusted central estimates, not medians of the draws"): end-2026 in China is 3.69M H100e published, 3.52M as the median of its Appendix A draws (rerun Dec 2026, 1,000,000 draws). The 2027–30 model (Appendix G) has no public code.

## Principle

Coverage of China does not matter much for these tabs. What they plot and race is China's **largest single site** (or largest networkable group). Within the plan horizon (`_DC_CTY_PLAN_HORIZON_DAYS`, ~18 months) that comes from Epoch's catalogued plans. Past it, it comes from a pace. So the judgments that matter are:

- whether the catalogue holds China's largest sites;
- what pace to extrapolate on once the plans run out.

## Judgments

### 1. Mainland and domestic-only China pace past the plans: `_CC_CN_COMPUTE_LO/HI` = 0.15–0.30 OOM/yr (×1.4–2.0)

- **Where it's used:** the China tab's China band. Via `_dc_cty_pace` it is also the default extrapolation for `China` and `China (domestic only)` on the Data Centers by-country panel and in the Pausing race.
- **Why a band and not the borrowed US pace:** the US pace runs about ×3/yr in H100e. It carried China's largest site to about 3 GW by end-2029 and 7 GW by 2030, above every campus SemiAnalysis names:
  - ByteDance's Ulanqab and Horinger, about 1 GW planned each, approved to build over 2025–29, with 2–3 GW upside;
  - Shanxi and Wuhu, about 500 MW each;
  - Huawei Wuhu, a ~3 GW design with about a sixth of it built.
- **Why this band:** SemiAnalysis calls China "chip-gated" rather than power-gated: power, permitting and labor are abundant, and export controls set the limit. That is the band's premise: controls on leading-edge chips and on the networking needed to fuse them into one run.
- **Cross-check:**
  - The five hyperscalers' power goes from ~6 GW (end-2023) to ~13.5 GW (2026, chart) to ~21 GW (~2028), about ×1.3/yr.
  - Growth over the capex cycle (BATB, meaning ByteDance, Alibaba, Tencent and Baidu, went from $35B in 2024 to $50B in 2025, heading for ~$100B in 2026, about half on chips) sits inside the band.
- **Result, largest domestic site in facility power:**
  - end-2029: median ~1.9 GW (1.0–3.2);
  - end-2030: ~3.2 GW.
- **Guards:**
  - `test_china_extrapolates_on_the_export_control_band`;
  - `test_china_largest_site_stays_inside_the_named_plans` (1–3 GW at end-2029);
  - `TestCcCnComputeBand` (the band stays at or below the catalogue's paces).
- **Revisit when:** controls on chips or networking loosen or tighten materially, or domestic silicon supply steps up (Ascend output, HBM). Also revisit if newer reporting names a Chinese single campus running well past 3 GW by 2029.

### 2. China-accessible pace past the plans: `_DC_CTY_CN_ACCESS_PACE` = 0.20–0.35 OOM/yr (×1.6–2.2)

- **Where it's used:** the default extrapolation for `China-accessible` (China plus `_DC_CN_ACCESS_ABROAD`).
- **Why it differs from the domestic band:** in compute terms the accessible line's largest site is offshore. DayOne Nusajaya has ~584k H100e from Oct 2026, against ~388k for VNET Bayin Ulanqab in 2027. It runs Nvidia chips outside the controls, so the export-control band would understate it. SemiAnalysis: "Export controls cap what silicon can run onshore, so ByteDance's Nvidia fleet lives offshore". Renting GPUs to Chinese hyperscalers is "at present a legal and sizable business".
- **Derivation:**

  **Offshore power.** Chinese hyperscalers' leased power in APAC ex-China *(chart)* is ~0.85 GW (2025), ~1.45 (2026), ~2.45 (2027), ~2.8 (2028), ~2.9 (2029). That is ×1.39/yr over 2026–28 and ×1.26/yr over 2026–29. Most of it is in the Singapore–Johor–Batam hub.

  **Compute per watt, same chips as the US fleet.**
  - Low end: the catalogue's US sites go from 14.2 to 20.5 GW of IT power (×1.44) and from 16.7M to 30.2M H100e (×1.81) over end-2026→2027. That is ×1.26/W.
  - High end: the world-share US compute rate (2.3×) over that same ×1.44 power growth gives ×1.6/W.

  **Product:** ×1.26 × ×1.26 = ×1.6 and ×1.39 × ×1.6 = ×2.2, which gives the band.
- **Sanity check:**
  - Median largest accessible site at end-2029 is ~1.8M H100e. Total offshore leasing then (2.9 GW) at the densities above is roughly 3.5–6M H100e, so the largest site is 30–50% of the total. DayOne is ~45% of today's offshore leasing.
  - The band is capped below the US's own largest-site pace (`test_us_pace_is_above_the_offshore_band_on_live_data`). Chinese tenants abroad build on US-supplied chips in someone else's halls.
- **Result:**
  - China-accessible reaches the US's Jul-2027 largest run in Jan 2030 (median; 10th percentile Feb 2029, 90th past 2031);
  - the US lead at end-2029 is ~14×.
  - For comparison: the domestic band gives Jun 2030 (~17×), and the borrowed US pace gave Mar 2029 (5.8×).
- **What it omits:**
  - GPUs rented from Western clouds ("hundreds of thousands"). They are dispersed, so they don't form one site.
  - The BIS remote-access rule (Sources). Both Johor sites are far above its threshold (DayOne Nusajaya ~584k H100e against about 750) and in Malaysia, one of the five destinations it puts under license, so the offshore path now turns on licensing: whether the sites are licensed by Feb 17, 2027, and whether the "future export restrictions" on an unlicensed one stop the compute already installed or only its growth. SemiAnalysis's leasing path (Sep 2026) predates the rule. This band, for the largest single site, does not price it. The compute mix's remote row does (see 6), and Pacing's `pc_cut_remote` slider (0–100% of remote access lost, default 0) cuts on top of that.
- **Revisit when:** BIS grants or denies licenses for the Johor sites, the Feb 17, 2027 deadline passes, the final rule follows the comment period, a Chinese tenant is documented on a second large offshore campus (see 4), or SemiAnalysis revises the offshore leasing path.

### 3. World-share growth rates (`_WC_GROWTH`)

Rates are power growth times compute per watt (×1.3–1.6/yr, as in 2). They split the world outside China only; China's share is computed (the compute mix's in-China stock over the world identity, `_wc_stocks`), so it has no rate here.

- **US: 2.1× (1.65–2.75), lowered from 2.3× (1.8–3.0), below the other regions on purpose.** CTS's compute paper has the US taking 84% of the compute added outside China in 2026, 82% in 2027 and 76% from 2028 (SemiAnalysis: building outside the US gains share). At 2.1× the US's share of the world outside China goes from ~78% today to ~75% at end-2030, near CTS's 76% of additions. The US's end-2030 stock is 682M H100e against CTS's 632M; the rest of that gap is installation timing (CTS installs 65% of a year's sales by its year-end; `_wc_stocks` reads chips two months after they are made, Epoch's arrival assumption) and CTS's larger world total at end-2025.
- **SEA: 2.0× (1.5–3.2), lowered from 2.6× (1.8–4.0).** The offshore leasing path in 2 gives ×1.6–2.0 for the Chinese-tenant part. The top end stays wide because that series omits US hyperscalers in Johor.
  - Effect: SEA's share drifts from ~3.1% today to ~1.4% by 2031 instead of rising to ~5%. The difference goes mostly to the US.
  - Revisit with evidence on US-hyperscaler buildout in Johor and Batam.
- **UAE: 2.2× (1.5–3.5), Other's central rate, lowered from 3.5× (2.4–5.0); its level 0.6% (0.3–1.5), lowered from 2.0% (0.8–4.0).** At the old values it compounded to ~16% of world compute by 2031. Evidence (Nov 2026): Epoch's AI chip imports explorer, which lists the UAE since its Dec 9 2026 update, has it at 92k H100e cumulative to Jun 2026, 0.33% of the world: below our 0.6% and near the bottom of its range; Epoch's Stargate UAE page has 0 MW operational (two buildings reportedly entering commissioning, Dec 8 2026), 253k H100e / 200 MW projected Mar 2027 and 2.91M H100e / 1 GW as a best guess for end-2028, nothing sourced beyond; Reuters reports the 5 GW campus being redesigned as dispersed sites after Iranian strikes on Gulf data centers (Mar 2026). Peter's judgment: little more chip supply for the UAE given Iran, so its share roughly holds (`test_the_uae_share_holds_rather_than_compounding`: under 2% through 2035).
  - Revisit when Stargate UAE's first phase is confirmed operational.
- **China: no rate, computed.** Its share rises from ~7.5% today (chips counted on arrival, retired after five years) to ~9% at end-2030 and ~11.5% at end-2031: the world grows at CTS's output (3.2× in 2026, 1.4× by 2031) and China's in-China stock on CTS's no-new-controls path (×2.2/yr over 2026–30). On the IFP rows the mix held before Dec 2026 it fell to ~2.5% by 2031. The published estimates (9–15% at end-2025) check the computed share, and land above it.

### 4. Offshore sites counted as China-accessible (`_DC_CN_ACCESS_ABROAD` = DayOne Nusajaya and Bridge Data Centres MY06)

- **Supported:** SemiAnalysis names DayOne among ByteDance's core offshore landlords; MY06 is ByteDance's own site.
- **Not added:** Oracle Batam, though it sits in the hub SemiAnalysis names. No source ties a Chinese tenant to that specific site, and the tuple requires a site-level citation.

### 5. DUVi import and servicing levers (`pc_duv_ban`, `pc_duv_service`, `_duv_policy_cut`)

- **Source:** Brown & Khan, CTS, *DUV Immersion Lithography* (Sep 2026, revised 2026-11-16 to dense 8-bit H100e and the 910C at 0.76): Table 45 (in `cts_duv_production.csv`). China's output and its growth: CTS's compute paper (Sources).
- **The ceiling:** China's AI chips made per year if lithography were the only limit, imports continuing (the report's "Robust" path) or banned from 2027. Its levels assume every other bottleneck solved, so they are never China's path.
- **China's path:** the Chinese-designed chips CTS's compute paper installs in 2026, 0.63–1.09M H100e (`_DUV_CN_2026_H100E`, the stored 2026 domestic flow; IFP had 0.80–1.26M, Epoch measured 0.43M in H1 alone), growing at `_DUV_CN_OUTPUT_GROWTH` (median 2.5×/yr, 10th–90th 1.6–4.0×), capped at the ceiling. The cut is 1 − (growth under the policy ÷ growth with neither ban) over today → the Pausing horizon, averaged over a quantile grid of start level and rate, at the AI-push allocation.
- **Basis check:** IFP, CTS (since its revision) and Epoch's chip-sales total all count H100e in dense 8-bit, with the 910C at 0.76, and the world identity (`_wc_stocks`) adds CTS's US-and-allied output to Epoch's end-2025 total in one unit. **Level check:** CTS's 2026 output is TrendForce's October forecast, 17.2M GB300-equivalents (44M H100e), above Epoch's 2025 sales (>10M) at its 7-month doubling (~33M). Epoch's mid-2026 sales count (31.7M) is the knot that splits 2026, so the difference lands in H2: about 3× H1. Revisit if Epoch's next count of H2 2026 runs well short of that. As of Jan 1, 2027 Epoch's incomplete Q3 count points to about 9M against the 13.7M implied here; Peter's call: keep 44M until Epoch's H2 count is complete. **The 910C's rating:** CTS's compute paper counts "8-bit: FP8, or INT8 for chips without FP8", the 910C at 0.30 B300e (0.76 H100e), and notes it is unclear whether frontier training runs have used INT8. An IFP footnote values the 910C at 0.39 in 16-bit, unsourced. At half the level the import-ban cut is smaller. The half level is the 910C on its 16-bit rating alone, a question about that chip: the Ascend 950 line (950PR from Q1 2026, 950DT from Q4) adds FP8, MXFP8 and HiF8 ([Huawei Connect 2025 keynote](https://www.huawei.com/en/news/2025/9/hc-xu-keynote-speech)). What it could take off China's stock is sized in 6.
- **Why this growth rate:** it is the rate of CTS's no-new-controls path, the stored domestic flows (2.3M H100e installed in 2027 to 37.6M in 2030, ×2.53/yr; `test_the_default_rates_are_the_stored_paths`). CTS builds it from 7nm wafer starts (111k a month in 2028 to 177k in 2030, ×1.26/yr), the share used for AI chips (24% to 38%), die and packaging yields (45% × 83% to 65% × 96%) and compute per chip (0.35 to 0.95 B300e, ×1.65/yr). **It assumes HBM never limits chip count**: chips that cannot get HBM ship with lower-bandwidth memory at full 8-bit compute. CTS's own robustness row with HBM binding puts the 2030 production lead at 44× instead of 17×. It was 1.6× until Dec 2026, across IFP's ×1.3 for 2026→27 (HBM binds), Epoch's ×1.8 over 2025→26 and SemiAnalysis's ×1.3–2.7 for 2027 Ascend units.
- **Import ban result, and what it hinges on:** China's path starts under the banned ceiling, so the ban binds only once output grows into it. At the defaults: ~10% less growth to 2031, ~18% to 2035, and China's 2030 domestic stock 22% lower (CTS: about 26% for China-made chips with the tool ban alone). The cut is driven mostly by the growth rate (3% to 2031 at 1.6×, 18% at 4×), which the Pausing `pc_duv_growth` slider exposes; don't quote the cut without the rate.
- **Servicing ban:** advanced-fab DUVi capacity falls `pc_duv_decay` per year from 2027 (default 15%, 0–50%), lowering the ceiling. The wafer-bound share of China's output is limited by advanced-fab wafer capacity, so it shrinks with the fleet at once; an HBM-limited rest loses output only once the shrunken fleet falls below it. The share runs from 30% in mid-2026 (`_DUV_WAFER_SHARE_NOW`) to `pc_duv_wafer` in mid-2028 (default 100%), held after. Chip-output growth cut in 2028: ~7% with the share flat at 30%, ~12% rising to 50%, ~27% rising to 100%; ~2% with no wafer-bound share. To 2031: ~24% alone, ~34% with the import ban (10% and 23% with no wafer-bound share).
- **The wafer-bound share:** 100% by 2028 is CTS's compute paper (HBM never limits chip count, so all output is wafer-bound); 30% today is a judgment with no source, on CTS's DUV report calling HBM the binding constraint on HBM-based chips as of 2026 and naming the non-HBM Ascend 950PR as bound by 7nm wafer capacity. Lower the 2028 share for an HBM-bound world.
- **Check against CTS's targeted case** (tool and servicing bans together): CTS leaves output at 93%, 73%, 49% and 31% of no new controls in 2027–2030 and China-made stock 55% lower at end-2030. The levers at their defaults leave the domestic stock 61% lower (56.4M to 22.2M H100e; the row also holds ~1.5M of foreign-foundry chips the bans would not touch).
- **Effect on Pacing:** the cut lands on domestic chip *flow*. Both bans leave the in-China stock ~4% lower at end-2027 and ~37% lower at end-2030 (57M vs 92M H100e), and the US lead in installed compute at end-2031, remote access counted, goes 5.0× to 5.9× with the import ban and 8.0× with both (measured 2026-12-06, no pause); a domestic cut takes chips out of the world, so the US side does not move.
- **The decay rate is a judgment CTS now roughly matches.** The DUV report says servicing controls would degrade the fleet "though there is some uncertainty as to the magnitude"; the compute paper assumes capacity kept at 95%, 85%, 65% and 50% in 2027–2030 (85–100% to 30–70%), about 16% a year. Low values assume China self-services and cannibalizes its ~190 legacy-fab scanners for parts; high ones that lasers, stages and optics fail without foreign consumables. Not checked against any measured attrition rate.
- **Why AI push:** the Pausing panel's China is a state-directed catch-up, and CTS's compute paper raises the AI share of 7nm wafers from 24% to 38% over 2028–30.
- **Revisit when:** CTS re-versions either report or Epoch revises its mid-2026 sales count; realized 2027 output (IFP, Epoch, SemiAnalysis) shows whether HBM binds; any evidence on scanner attrition without servicing; or a ban or servicing control is enacted.

### 6. China's compute by source (`china_compute_sources.csv`, `_cn_src_projection`)

- **Sourced:** to 2025, Epoch's chip data (domestic, legal) and smuggling model (159k and 480k H100e in 2024 and 2025). For 2026–30, CTS's compute paper, Table G1, "No new controls": year-end stocks by pathway with 80% intervals, converted at 2.5265 H100e per B300e (the file's header has the mapping; Chinese designs made at foreign foundries, CTS's Pathway C, count in the domestic row). Pacing reads these rows, with its chip-growth sliders: the by-source panel (`_pc_render_compute_mix`), the channel levers (`_cn_src_with_policy`, `_cn_src_channel_cut`) and China's side of its US compute lead and total-installed chart (`_pc_cn_installed`). Both sides of the world identity read it too (`_wc_stocks`): domestic output adds to the world total, and the in-China stock (domestic, legal, smuggled) is China's share on Data Centers and what Pacing's US side (`_pc_us_installed`) subtracts from the world under the same levers. China's takeoff reads its total for experiment compute (`_cn_tk_calibration`).
- **Why CTS for the baseline:** it is the one published estimate that prices US policy as enacted, the November 2026 rule included, by channel to 2030; IFP's rows (Oct 2026), stored until Dec 2026, stopped at 2027 and predate the rule. End-2026 the two agree (in China 3.69M H100e against IFP's 3.58M); at end-2030 CTS has 93.5M in China against the 22.6M the tracker projected from IFP's rows.
- **What "no new controls" assumes, channel by channel:**
  - *Domestic:* the wafer-capacity path in 5, with HBM never limiting chip count. The largest term: 57.1M of the 93.5M at end-2030.
  - *Legal:* the last licensed H200s (about 600k waiting in Hong Kong in Nov 2026) arrive in 2027 and no more are approved; workstation cards just under the control thresholds (RTX PRO 5500) then double yearly in compute. End-2030 stock 10.9M (4.6–22.7M).
  - *Smuggled:* 1.4% of US-designed chips sold in 2027, rising half a point a year to 2.9% in 2030; the November 2026 rule's licences for five more countries reroute it without reducing it. CTS gives no source for the rise; its robustness row with the share falling to 0.5% lifts the 2030 installed lead from 6.8× to 9×. End-2030 stock 25.3M (10–43M).
  - *Remote access:* Chinese firms want 3.0% (1.9–4.5%) of the compute added outside China each year and end each year with 80% (55–95%) of it. About half of what they rent is at providers likely to comply with the rule; CTS has them lose most of that in early 2027 and make most of it up in US data centers, which the rule does not cover. End-2030 19.7M (10.6–32.3M); 10.1M in CTS's row where little is made up.
- **Remote access to 2025, a judgment:** through 2024, the two Johor sites in `_DC_CN_ACCESS_ABROAD`. In 2025, SemiAnalysis's leased offshore power (0.85 GW) at 727 H100e per leased MW (IFP's end-2026 ratio). CTS has 0.68M at end-2025 against our 0.62M, so the 2026 flow (1.07M) carries the change of source.
- **The growth sliders tilt the stored path:** `pc_legal_growth` / `pc_smug_growth` default to the chip-count growth CTS's flows amount to past 2027 at Epoch's 16-bit hardware trend (`_CN_SRC_CHIP_PERF_GROWTH`, 1.37×/yr): 25% and 45% (`_CN_SRC_LEGAL_COUNT_GROWTH`, `_CN_SRC_SMUGGLED_COUNT_GROWTH`; `test_the_default_rates_are_the_stored_paths`). Another value scales that channel's flow k years past 2027 by (rate ÷ default)^k, low and high with it (`test_tilted_channels_keep_the_stored_relative_range`). With the count held at 2027's the end-2030 stocks are 6.8M legal and 11.9M smuggled.
- **2031–2035, a judgment (`_cn_src_extended`):** CTS stops at 2030. Domestic output then grows with CTS's lithography ceiling on the AI-push allocation, keeping the share of it 2030 uses (43%); legal sales, smuggling and remote access grow with US-and-allied output, their share of it held. Carrying each stock on at its last year's growth would compound 2030's ×2.4 past the world's own chips. On this rule the installed lead keeps falling toward the ratio of the two sides' yearly additions, 5.8× at end-2031 and 3.9× at end-2035 (`test_the_mix_runs_on_past_2030_with_the_ceiling_and_us_output`). Growing domestic output at 2.5× until it reaches the ceiling gives 2.0× by 2035.
- **Retirement:** CTS nets none; the app retires each cohort five years on (`_CHIP_LIFE_YEARS`), so end-2030 reads 91.5M in China against CTS's 93.5M.
- **Scaled medians:** the stored rows are CTS's published ones, each part scaled so the parts add to its total (Sources). For end-2026 the published smuggled stock is 1.39M H100e and the median of CTS's draws 1.20M. The 2027–30 rows exist only as published.
- **Cross-check, not an input:** Epoch's [AI Chip Imports explorer](https://epoch.ai/latest/introducing-the-ai-chip-imports-explorer) ([methodology](https://epoch.ai/data/ai-chip-imports-documentation/methodology)) puts China, domestic production included, at 2.778M H100e at end-Jun 2026 (Dec 9 2026 update; at launch 2.637M, conditional 90% 2.26–2.96M), 10.08% of 27.55M arrived worldwide, and the US at 19.35M. The China tab's share chart prints both shares (`_WC_CHIP_IMPORTS_CHINA`; `test_china_share_is_near_epochs_chip_imports_reading` fails past 2 points). Epoch's GPU-clusters data is a sample of clusters, not a chip count: not a source.
- **Cross-check on smuggling, not an input:** WSJ (Nov 2026) reports shipment records of Megaspeed orders for ~$12B of top Nvidia chips, "several hundred thousand," to Chinese companies from Mar 2024 to Jun 2025; delivered volume and origin unknown. Epoch's smuggling model takes Megaspeed as 0-50k diverted chips (~111k H100e, ~$1.7B, mostly B200; its footnote 17). At $30-40k per GPU, $12B is ~300-400k chips, ~300-900k H100e by the Hopper/Blackwell mix: if mostly delivered into China (Epoch excludes offshore clusters, which would be our remote row), smuggling sits in the upper half of its range.
- **Exposure to the 910C's 8-bit rating (see 5):** the domestic row counts the 910B and 910C in dense 8-bit. Counted at half, and only for chips made before the 950 line, the row loses at most 0.37M H100e at end-2025, under 1% of the stock at end-2030. Upper bounds, since the row also holds Cambricon chips.
- **Cross-check on smuggling, not an input:** Epoch's customs-based [unlicensed imports](https://epoch.ai/data-insights/china-chip-smuggling-shrinking-share) (Dec 14 2026) read 220k, 645k and 337k H100e for 2024, 2025 and Jan-Sep 2026 (Q3 alone 55k): 1.20M in all, against the stored end-2026 stock of 1.39M. It gives no interval, assumes a price premium, and misses undeclared chips; 2026 Q3 is 0.8% of world arrivals, against the 1.4% of US-designed chips stored for 2027.
- **The stored 2026 smuggled flow (727k) is not CTS's yearly estimate:** it is CTS's end-2026 stock less Epoch's end-2025 one, so it carries the change of source. CTS's own 2026 figures are 556k arriving (278k–1.34M; 455k without gray-market RTX 5090s) and 606k installed. Compare a yearly estimate with those, and a stock with the stored stock.
- **IFP and CTS on smuggling, not independent of Epoch:** both take 2024 and 2025 from Epoch's April 2026 model (CTS adds RTX 5090s: 513k in 2025). For 2026 [IFP](https://ifp.org/how-to-increase-americas-ai-lead-over-china/) has 341k (87k–1.3M), the geometric mean of an 82% fall and a constant ~3% of US output; CTS doubles Epoch's first-half customs figure. They part in 2027: IFP adds 568k (87k–3.7M), the stored CTS path 1.64M, on the assumption that routes shift.
- **Revisit when:** CTS re-versions the paper or publishes its 2027–30 model; BIS's licensing of offshore sites under the remote-access rule becomes known (from Feb 17, 2027); realized 2027 domestic output shows whether HBM binds; Epoch's customs data for 2026 Q4 comes out (a second quarter near Q3's 55k would put the 2027–30 smuggled path in question); or US policy changes on H200 or workstation-card sales, HBM, or remote access to US data centers.

### 7. Share of the Johor campus usable for one Chinese run (`_DC_CN_USABLE`)

- **Value:** DayOne Nusajaya counts at a median 30% of its capacity in every China-accessible series; the Pacing tab draws each run's share logit-normally (`_DC_CN_USABLE_LOGIT_SD` 1.2, 80% range ~8–67%). Bridge MY06 counts in full.
- **Why:** the campus is multi-tenant, and the evidence is company-level (SemiAnalysis names DayOne among ByteDance's offshore landlords; the FT reports Alibaba and ByteDance training in Southeast Asia), not a lease of the whole site. One coherent run also needs one tenant's contiguous halls and networking. At the median, MY06 (~221k H100e) is China's largest offshore cluster.
- **Effect:** the remote-access setback falls from 0.66 OOM at the full campus to ~0.24 at the median.
- **Revisit when:** a source documents a Chinese tenant's share of Nusajaya, or a cluster built for one Chinese run.

### 8. China's compute growth over the calibration window (`_CC_CN_HIST_COMPUTE`)

- **Value:** ×2.12/yr since 2024, the compute share of China's observed ECI slope in the channel split (`_cc_cn_channels`). The forward band (`_CC_CN_COMPUTE_LO/HI`, ×1.4–2.0, mid ×1.68) is unchanged, so China's forward pace sits below its observed one by the slowdown.
- **Evidence (since 2024):** catalogue China-accessible largest site at the Johor usable share ×2.12; domestic-only ×2.84; full Johor campus ×2.64; largest actual runs ×3.05 (6 records), ×1.41 since 2025 (2 records). The domestic fit was ×2.08 until Epoch's Nov 2026 Huawei re-scope cut Wuhu's 2025 capacity ~3× while leaving today's level and the 2027 step: a lower start, not faster building (fitted from 2026 on it fell, ×1.91 → ×1.81). So the two catalogue fits no longer agree; the value rests on the accessible one, which the re-scope left unchanged. These fits run to the plan horizon, so they include planned sites; fitted to today on built sites only they are faster (×3.12 accessible at the Johor share; domestic ×2.30 before the re-scope, roughly double after), because the planned stretch is flat until a 2027 domestic step. ×2.12 is therefore the low end of the evidence, and the deceleration it implies a lower bound.
- **Outcome cross-check:** ×2.12 implies a forward pace of ~13.0 ECI/yr, matching China's frontier slope since mid-2025 (13.2), after DeepSeek-R1's jump. Higher past growth would imply slower: ×2.32 gives 12.6, ×3.05 gives 11.3. Compute grew faster than this in 2024 but slowed to ~×1.4 since 2025, while Chinese models gained ~5 ECI over US models at matched compute from 2025 (none through 2024): a level step, plausibly distillation or DeepSeek's reasoning training, that kept the slope up.
- **Effect (Pacing, no pacing, default payoff):** China's lag rises from 5.0 / 4.9 / 7.5 months (coder / RSI / ultraintelligence) at ×1.68 to ~6.5 / 6.8 / 10.2. At ×2.64: 8.1 / 9.0 / 13.4.
- **Revisit when:** new Chinese frontier runs are disclosed, a catalogue refresh moves the China fits, or late disclosure of 2025–26 runs changes the record.

### 9. Defenses that tighten over time (`pc_sec_sched`, `_pc_sec_keep`)

- **Value:** off by default. When on, from `pc_sec_when` a sprint removes `pc_sec_sprint` (default 50%) of distillation and US software reaching China (the leak and the share stolen) over six months, then what is left halves every `pc_sec_halve` (default 1 yr). It multiplies the step cuts, and `pc_sec_on` can restrict it to one channel.
- **Why these defaults:** the ambitious schedule in a draft pacing analysis we reviewed (Oct 2026), so its result can be reproduced here. Distillation defenses can't reach ideas that spread through papers and vendors, so the leak half is the more optimistic one.
- **The one measurement, and how far the schedule is past it:** Anthropic reports its classifiers cut the reasoning tokens distillers extract from its platform 10–100× (90–99%), in "recent months" to Oct 2026, for Anthropic only, with no sophisticated circumvention yet seen and no claim it lasts ([distillation-defenses](https://www.anthropic.com/news/distillation-defenses)). At IFP's ~25% of the channel per 10× of data, that is the one-off *Cut Chinese distillation* lever at 90–99%, keeping 75–50% of the channel. At defaults (Dec 15 2026) it lengthens China's coder / RSI / ultraintelligence lag from 15 / 12 / 12 months to 16 / 14 / 13 at 90% and 17 / 15 / 15 at 99%, and assumes every US lab matches Anthropic. This schedule on distillation alone gives 18 / 16 / 17; on both channels, 24 months / 2.2 / 2.8 yr. Nothing measured supports the yearly halving.
- **It is the same whatever the US does,** which flatters pacing if a racing US's more capable AIs would speed up security work.
- **Effect (2,000 draws, US at 45% pace from Jan 2027, through 2035):** at ultraintelligence China goes from 11 months ahead to 5 months behind (1 month behind at a 2-yr halving); with no pacing, from 11 months to 2.9 yr behind. With a US pause today, China reaches the paused frontier in Dec 2027 instead of Nov 2027.
- **Revisit when:** labs publish measured distillation-defense results over time, or a security standard (SL4/SL5) is adopted with a timetable.

### 10. Software and weight theft (`pc_theft_share`, `pc_theft_weights`)

- **Value:** both off by default; nothing measures China's current theft. Software theft compromises `pc_theft_share` (default 0%) of US research from `pc_theft_when`; it and the open leak are one channel, the leak running on the share not stolen. Weight theft takes the best US trained model at `pc_wt_when`, once or every month.
- **Software theft, three parts:**
  - a one-off jump of that share of the ECI gap compute does not explain (today's largest runs, US against all China can use, ~0.8 OOM at the catch-up's exchange rate, so the stealable gap is a few points);
  - a one-off lift for moving research compute into training (default 2.5x, all of Takeoff's 40/20/40 training/agents/experiments split; a draft pacing analysis assumes ~10x);
  - copying: on the stolen share China moves at the faster of its own algorithmic rate and the US's ECI/yr times the US software share of its growth (`b_algo` over the build-up rate), so copying a paused US never slows China.
- **Defenses:** with §9's schedule on and covering US software, the share compromised and the reallocation lift shrink on the same schedule. Racing with software theft, China at ultraintelligence goes from 1 month ahead to 1.3 yr behind; at 45% US pace from Jan 2027, 5 months ahead (2,000 draws). Weight theft is untouched.
- **Not covered:** the US does not respond by shifting its own compute to training.
- **Effect (2,000 draws, through 2035):** racing, China at ultraintelligence goes from 11 months behind to 1 month ahead with software theft today. With a US pause today, China reaches the frozen frontier in Apr 2027 instead of Nov 2027; a one-time weight theft, in Nov 2026. With no pacing, a one-time weight theft today narrows the ultraintelligence lag from 11 months to 6.
- **Revisit when:** evidence on Chinese exfiltration of US code or weights, or on Chinese labs' training share of compute.

### 11. China's level today and its takeoff inputs (`_cn_tk_*`, Takeoff section 5)

- **Value:** China's trained frontier today is the scored frontier's blended anchor, now
  led by Kimi K3.1 Pro (Epoch, 162.02, scored 2026-11-09), carried to today on China's
  slope plus China's internal lead before release (21 days, `cn_ship_lag`, one setting on
  both tabs): median ~162.4. The lead is the user's judgment.
- **Retired (2026-11-09):** an assumed 160–162 for the then-unscored Kimi K3.1 Pro, which
  Epoch's score confirmed at the top end, and an unseen DeepSeek internal model ~3 points
  over its top Flash release (V4 Pro had led V4 Flash by 2.9), which set China's start in
  ~82% of scenarios at a median ~163.4. The user judged the Kimi-led measured frontier
  enough, so China starts ~1 point lower.
- **Why:** Chinese labs mostly ship open weights within weeks of a run ending, hence the
  short internal lead; the US's is longer and its trained frontier counts Anthropic's
  internal models, an asymmetry the Takeoff section's starting table states.
- **Effect:** small. Distillation is proportional to the gap, so a higher start mostly
  means less distillation; the milestone lags move by about a week.
- **Other inputs:** experiments grow with China's total installed AI compute
  (×1.9 over 2025–26, projected ×1.55/yr to 2030, each year's chips retired after five years), training on the export-control band.
  The 2025–26 history is the judgment: from 2024 the stock (which counts no chips bought
  before 2022) grows ×2.45/yr, which would read today's pace as needing more input growth.
- **Leak share, one definition:** China's measured diffusion (4.0 ECI/yr) over the US
  frontier's algorithmic climb on the same window (~11.7 ECI/yr: its slope less compute's
  share at the default payoff), ~34%, on both the Takeoff and Pacing tabs (`_cn_tk_leak`). An earlier draft divided
  by Takeoff's pace today (~19 ECI/yr), mixing windows, and read 19%.
- **Headcount is not a separate input.** Moonshot has ~300 staff (401 credited on Kimi K3),
  DeepSeek ~160–420 and doubling, against ~3,000 in research, engineering and product at
  Anthropic alone. That gap, like experiment compute, is already in China's measured
  innovation rate (3.6 ECI/yr), which the model calibrates to; after automation AI labor
  runs on compute, not heads.
- **Revisit when:** a Chinese lab is shown to hold back a model well above its releases, or China's compute
  sources are revised.

### 12. China's own innovation rate (`_cc_cn_channels`'s residual, ~3.6 ECI/yr)

- **Value:** a residual, not a measurement. China's frontier slope since Jan 2024 (15.5
  ECI/yr) less compute (3.7: Pacing's default payoff, 11.4 ECI per 10×, × log10 of the
  ×2.12/yr largest-site growth), distillation (4.1: the pooled iso-compute rate, 15.1 ECI/yr,
  less the top band's, 11.0; the bands run 19.7 / 15.1 / 11.0 at 10^23.5 / 24.5 / 25.5 FLOP)
  and diffusion (4.0: the no-external-teacher band's midpoint, 10.7–11.0, less the
  pure-innovation band's, Epoch's 0.4 OOM/yr prior × 7.37 = 2.9 up to 10.7). China's takeoff calibrates its own
  research to it.
- **Why it is weak:** distillation and diffusion come from all labs pooled and from priors,
  not China's own models. A China-specific check: at each country's median compute,
  Chinese models improve no faster at fixed compute than US ones (13.5 vs 15.7 ECI/yr,
  `_cc_iso_compute_rate`), with China's edge a level (+5.3 ECI at matched compute and
  date, `_cc_cn_level_offset`), not a faster rate. (US small models distill too, so this
  is not decisive.) It moves with the payoff: 5.0 at our fit (7.4 per 10×), 3.6 at the
  average, 2.3 at IFP's (15.5); and with the fit window, which starts before DeepSeek-R1's
  Jan 2025 jump. Honest range ~2–5.
- **The US on the same arithmetic:** slope 17.2 less compute ~5.5 (11.4 per 10× × 0.48
  OOM/yr, the Data Centers tab's US largest-run fit) leaves ~11.7 ECI/yr algorithmic;
  distillation ~0 (it is the teacher), diffusion from China unmeasured (0–2), so own
  innovation ~10–12. The frontier-grade fixed-compute rate (10.7–11.0) agrees. China is ~3×
  below on the same window.
- **Cross-check:** ~10× fewer researchers per lab (Moonshot ~300, DeepSeek ~160–420,
  Anthropic ~3,000 in research, engineering and product) and maybe 5–10× less experiment
  compute predict ~a third of the US rate under the model's square-root returns, ~3–4
  ECI/yr: 3.6 is inside that range.
- **Revisit when:** a China-specific distillation measurement appears, or a refresh moves
  the iso-compute bands or China's slope.

### 13. Distillation grows with the gap, unsaturated (`FOLLOWER_KEYS["distill"]`)

- **Value:** China's takeoff gains a fixed share of the ECI gap to the US's released
  frontier a year (~63%, today's measured 4.4 ECI/yr over today's gap), with no cap. The
  channel sim it replaced capped the flow at today's rate (`min(1, gap/gap₀)`).
- **Evidence it has not saturated (Nov 2026, ECI records from 2024):** China's ECI gain
  over the next 12 months rises with the gap, 13.0 ECI/yr at gaps under 6, 14.0 at 6–9,
  21.5 at 9–12 (rate ≈ 8 + 1.1 × gap; the gap term holds controlling for the US's own
  climb). China's time lag held at ~8 months (sd 1.5) while the US pace ranged 14–20 ECI/yr:
  from mid-2025 to mid-2026 the US sped up ~36% and the gap widened ~42% (5.9 to 8.4), the
  proportional pattern. Saturation would have stalled China's rate and grown the lag.
- **What it cannot show:** monthly samples overlap (~4 independent years); release-step
  noise biases the slope up; and there is one observation above a 12-point gap, while the
  US takeoff opens gaps of 40+. The capacity-gap literature (Mirzadeh et al. 2019, students
  learn worse from much larger teachers; Li et al. 2025, small models gain less from strong
  reasoners) and access limits (IFP: ~25% less per 10× less data) suggest it eventually
  saturates; judgment ~70%, untested at frontier scale.
- **Effect of a cap (scratch run, defaults):** capping the flow at a 20-ECI gap moves the
  coder / RSI / ultraintelligence lags from 0.95 / 0.88 / 0.91 yr to 0.97 / 0.92 / 0.97; at
  the data's 13-ECI edge to 1.05 / 1.00 / 1.08, the gap at two years from 36 to 40, a Jul
  2027 US pause's crossing not at all. Small, because China reaches its ECI milestones
  before the gap opens, on its own AI speed-up; a cap mainly matters for how far behind it
  falls after the US's RSI. Left linear; a cap setting would be the place to put it.
- **Revisit when:** a Chinese model trails the US frontier by well over 12 points and its
  catch-up rate can be read, or a distillation study at frontier scale.

### 14. China's compute by company (`_CC_CN_CO_SHARES`, the China tab's *Best guess by company* view)

- **Value:** shares of China's end-2025 in-China stock (1.82M H100e) by the company that
  uses it, a cloud's chips rented to a lab counted under the lab, as p10 / central / p90:
  ByteDance 12 / 20 / 30%, Alibaba 11 / 18.5 / 26%, Tencent 7 / 11.5 / 17%, state telecoms
  (China Mobile, Telecom, Unicom) 8 / 10 / 15%, Huawei 3 / 7 / 12%, Baidu 3 / 6 / 10%,
  DeepSeek 1 / 2.5 / 4%, Zhipu 0.5 / 1.5 / 3%, Moonshot 0.6 / 1.2 / 2.5%, MiniMax
  0.3 / 0.8 / 2%; the rest (21%) goes to government computing centers, other firms and
  startups. Remote access abroad (0.62M) is split by the rentals reported per company (The
  Substrate: ByteDance 611k, Tencent 51k), so ByteDance gets 92% of it.
- **Evidence:** 2025 capex, used as relative weights only: ByteDance >150B yuan (~$20.6B,
  Reuters), about half planned abroad, so ~$10B at home; Alibaba RMB126B in the year to
  Mar 2026; Tencent RMB79B; Baidu far smaller (no full-year figure found). Goldman puts the
  four hyperscalers' 2025 AI capex at ~$57B. China Mobile discloses 92.5 EFLOPS FP16 at
  end-2025 (~94k H100e) and China Telecom 91 EFLOPS at Mar 2026, so the telecoms' ~10% is
  anchored on disclosure. Epoch's catalogue puts 55k H100e at Huawei's own sites and 123k at
  a ByteDance site; every central share sits above its sourced floor. Moonshot: Bloomberg
  reports a ~20k Nvidia-chip cluster rented from Alibaba, and Moonshot has put its total at
  about 20k "H-equivalents" (~1.1%), so its share comes out of Alibaba's. MiniMax (Alibaba-
  and Tencent-backed, H800s in its papers) is taken out of both; Zhipu (state-backed,
  domestic chips) out of the rest. DeepSeek, Zhipu and MiniMax have no published fleet
  figure; DeepSeek has training-run estimates of a few thousand H100e and press claims of
  ~50k Hopper-class chips.
- **What it cannot show:** capex buys buildings and networks as well as chips, and 2025's
  H20 ban stranded some of it. Alibaba's and Tencent's bars still hold the cloud customers
  not split out, so they lean owner-side where the US labs (Epoch's chip users) are
  user-side, which flatters the Chinese firms.
- **Revisit when:** a per-company estimate of Chinese fleets is published (Epoch's chip
  users adding Chinese labs would replace this outright), or a firm discloses its compute.

### 15. US data vendors' share of the leak (`pc_vendor_share`, 25%; `pc_vendor_replace`, 1.5 yr)

- **Value:** the *Stop US data vendors selling to Chinese labs* lever (off by default) removes 25% of the leak, for ideas leaving the US from its date, and China's own vendors restore that share linearly over 1.5 yr.
- **Why the leak and not distillation:** vendors sell China copies of what they build for US labs as they build it, so the flow follows US progress, not the gap. Some of it may sit in the measured distillation channel instead (fixed-compute gains are pooled); nothing separates the two.
- **Why 25%:** unmeasured. The range 10–50% brackets the view that papers and people carry most methods (10%) and the view that post-training data now drives most frontier gains (50%). The 1.5 yr is the 12–18 months micro1's brief ([Dec 2026](https://www.micro1.ai/blog/protecting-the-american-data-moat)) assumes, their own assumption; micro1 sells this data. Its ~$500M/yr of Chinese purchases traces to Forbes (Aug 2026, method unknown), and the claim that vendor RL environments drove Kimi K2 Thinking and GLM-4.6 to SemiAnalysis's stated belief.
- **Effect (defaults, Dec 15 2026):** coder / RSI / ultraintelligence lag 15 / 12 / 12 months moves at most 0.2 months at 25%, and to 16 / 14 / 14 at 50% with a 5-year replacement. Stopping the whole leak for good gives 18 / 16 / 17, so micro1's +3 to +5 months needs vendors to be the entire leak with no replacement.
- **Revisit when:** a measurement of Chinese labs' vendor purchases, or of a model's gain from bought RL environments, appears; or a sales restriction takes effect and Chinese capability at fixed compute can be read before and after.

### 16. The Export Controls Modernization Act, on by default (`cn_export_law`, `_CN_LAW_*`, `_cc_cn_band`)

- **Status (Jan 1, 2027):** law without the president's signature ([his Dec 27 statement](https://abcnews.com/Politics/trump-sign-chip-export-control-bill-become-law/story?id=139199507); [effective date](https://www.tradelawcounsel.com/insights-news/2026/12/30/export-controls-modernization-act-to-become-law-without-presidential-signature); public law number not checked, congress.gov blocks scripts), after S. 6088 passed the Senate by unanimous consent and the House 331-0 (Dec 20-21). Clocks from Jan 1: the remote-access rule by ~Mar 2, allies' tool controls by ~May 31 (~Aug 29 if extended). The sidebar switch on Takeoff, China and Pacing turns it off, back to CTS's no-new-controls path.
- **Source:** the [bill text](https://www.govinfo.gov/content/pkg/BILLS-119s6088es/xhtml/BILLS-119s6088es.html), mapped to CTS's options (compute paper, section 6 and Table G4). The path sits between CTS's no-new-controls and targeted cases.
- **Chipmaking tools (sec. 3), like CTS's options 1 and part of 2-3:** a presumption of denial China-wide on DUV immersion and other chokepoint tools, a ban on any item, spare parts included, going to advanced fabs, and licences for servicing. Allies get 150 days to match, extendable once by 90, before the US applies its own rules to their exports. CTS's targeted case keeps 93%, 73%, 49% and 31% of output in 2027-30 with the controls in force from early 2027; half a year later, averaging neighbouring years, is `_CN_LAW_DOMESTIC_KEEP`: 96.5%, 83%, 61%, 40%. Not counted: tools beyond DUV immersion. The section sunsets after five years; the banned ceiling is held to 2035.
- **Remote access (sec. 2(f)), CTS's option 16:** within 60 days, a licence for any person in or headquartered in a country of concern to use a covered chip over a network. It is not limited to data centers abroad and it covers the H20 and firms located in China, the three gaps option 16 closes. Commerce sets the compute threshold. `_CN_LAW_REMOTE_KEEP` is CTS's targeted over no-new-controls stock: 60%, 44%, 35%, 33%, which assumes the recommender exception survives.
- **Smuggling (sec. 4), option 11 only:** a mechanism to verify that exported chips were not diverted, due within a year, met by location pings, audits or attestations, on newly exported chips. Nothing stops a Chinese-owned firm buying chips inside the US (option 10). CTS cuts smuggling 50% (25-75%) for the two together and does not split them. **Judgment:** two-thirds of that, from 2028. Section 5's fourfold penalties, ten-year limitations period and 30 officers are inside it.
- **Legal sales (sec. 2(a)-(e)), unchanged:** the outright ban starts at 21,000 TPP or 6,500 GB/s of memory bandwidth. The H200 (15,832 TPP, 4.8 TB/s) is below it, so stays licensable with 15 days' notice to Congress and conditions, and chips not marketed for data centers (RTX PRO 5500) are excluded. CTS's path already has no H200 licences after 2027.
- **HBM:** already banned; the act has no approved-buyer rule (option 4). CTS holds that this moves memory bandwidth, not 8-bit compute.
- **Distillation (sec. 6), no effect:** it orders an assessment, a public list, an Entity List vote within 210 days and optional sanctions, and does not itself bar access. No source sizes it. Halving distillation adds more delay than the rest of the act (below).
- **Training pace:** the export-control band (1) keeps 85% of its growth, the share China's in-China stock keeps over 2026-30: x1.3-1.8/yr. China-accessible sites (2) lose their premium and take the same band. Compute already rented is not switched off; Pacing's remote-access slider does that.
- **Result (Dec 23, 2026):** end-2030 use 65M H100e against 113M (CTS targeted: 58M). China's median full RSI stays Dec 2028 with no US stop. If the US stops Apr 1, 2027, China passes it after 34 months against 32, and 39 with distillation also halved.
- **Pacing's levers act on top:** the two DUVi boxes are shut while the law is on, since it already holds both.
- **Guards:** `TestExportLaw`.
- **Revisit when:** Commerce misses or softens the remote-access rule; BIS sets the remote-access threshold or licenses the Johor sites; the Netherlands and Japan match the tool controls or not; CTS re-runs its paper with the act.

### 17. Distillation after the labs' 2026 defenses (`tk_cn_distill`)

- **Value:** 75% of the rate measured since 2024. Peter's call, Dec 23, 2026; 100% before.
- **Evidence:** Anthropic's classifiers cut the reasoning tokens distillers extract from its platform 10-100x ([Oct 2026](https://www.anthropic.com/news/distillation-defenses)). OpenAI's red-team extraction of protected reasoning fell from 54.0% to 0.2% (earlier request) and 22.9% to 0.9% (current one) between GPT-6 Astra and GPT-6.2 Astra ([Nov 2026](https://openai.com/index/combatting-adversarial-distillation/)). Google is rolling out similar changes.
- **Derivation:** IFP's ~25% of the channel per 10x less data, at the low end of Anthropic's range: a 90% cut keeps 75%; 99% would keep half.
- **Why the low end:** both results are self-reported, OpenAI's is a test and not observed theft, Anthropic has not faced a sophisticated persistent attempt and does not claim it lasts, other labs' models stay open to it, and visible answers still teach. OpenAI found exact reasoning traces did not always beat summaries.
- **Pacing's distillation cut stacks on it:** its 95% setting keeps 67% of this 75%.
- **Effect (Dec 23, 2026, export-control law on):** China passes a US stopped Apr 1, 2027 after 36 months, not 34; its median full RSI goes from Dec 2028 to Jan 2029. Section 16's results are at 100%.
- **Guard:** `test_the_default_distillation_is_the_labs_reported_cut`.
- **Revisit when:** a lab reports the cut holding or failing, or Chinese models released after the defenses give a new catch-up rate (then drop this and use the measured rate).

## Checked and deliberately left alone

- **Catalogue coverage.** It holds ~0.94 GW of IT power in China at end-2026, against SemiAnalysis's 24 GW national fleet (~4%; the US is ~25%). That is irrelevant to largest-site views as long as the largest sites are present.
  - Uncatalogued sites that could matter: ByteDance's own campuses (whose built sizes are unpublished), four of Alibaba Zhangbei's five campuses, Huawei Gui'an and Ulanqab, Tencent Shaoguan and Qingyuan.
  - Near term, the catalogue's largest Chinese site (~250 MW now, ~760 MW by end-2027) is the right order of magnitude. It could be low by up to ~2×; that is a guess, not verified.
- **Nearby clusters.** ByteDance's new campus shares the Bayin cluster with VNET Bayin Ulanqab. There is no point adding an Ulanqab cluster to `_DC_NETWORK_CLUSTERS` until Epoch catalogues a second site there.
- **Huawei Wuhu timing.** Epoch steps it to 419 MW (facility) on 2026-12-31. SemiAnalysis's undated chart shows ~0.2 GW IT built of a ~3 GW design. Left to the next Epoch refresh.
- **DayOne Nusajaya's owner.** Epoch's `Owner` is blank again as of the 2026-09-29 pull (it had read "ByteDance #likely, Oracle #likely"), so the site is back under the DayOne fallback label under both attributions. This is an upstream field; it is not overridden here.
- **DayOne Kempas (Johor), added upstream 2026-09-29.** ~480k H100e by Oct 2026, B300-only, no `Owner`/`Users`. Not added to `_DC_CN_ACCESS_ABROAD`: SemiAnalysis names DayOne as a ByteDance landlord at company level, but no source ties a Chinese tenant to this site. Revisit with a site-level citation.

## Known limitation

The bands are growth rates of *compute*. On the Data Centers tab's power and cost metrics the same pace overstates growth by roughly the compute-per-watt factor. For example, China-accessible's largest site reads ~2.4 GW of facility power at end-2029. The train-FLOP and H100e metrics, which Pausing uses, read it as intended.
