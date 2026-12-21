"""Annualized revenue run rates: OpenAI, Anthropic and Chinese labs (hardcoded tables)."""

from datetime import datetime


_OPENAI_REVENUE = [
    ("2022-12-31", 0.028),
    ("2023-03-01", 0.2),
    ("2023-12-31", 2.0),
    ("2024-08-01", 3.7),
    ("2024-12-31", 5.5),
    ("2025-03-01", 8.0),
    ("2025-06-01", 10.0),
    ("2025-07-01", 12.0),
    ("2025-08-01", 13.0),
    # From here on, one series: TickerTrends' alt-data estimates of the company-wide
    # run rate, dated to the read date a post states, else to its publication. It runs
    # well above press reports, so a press figure is never spliced in.
    ("2025-12-31", 21.4),
    ("2026-02-01", 25.0),
    ("2026-03-31", 26.0),
    ("2026-04-30", 28.0),
    ("2026-05-15", 30.0),
    ("2026-05-27", 33.0),
    ("2026-06-25", 37.3),
    ("2026-07-02", 38.5),
    ("2026-07-09", 40.3),
    ("2026-07-23", 41.3),
    ("2026-07-29", 42.6),
    ("2026-08-12", 44.3),
    # 08-27 to 11-25: "TickerTrends Tracked a Slowdown in OpenAI's ARR Growth" (12-04),
    # which dates the $50.44B (first posted 09-28) to 09-24.
    ("2026-08-27", 44.50),
    ("2026-09-24", 50.44),
    ("2026-10-02", 55.20),
    ("2026-11-25", 56.25),
    # Excluded: press run rates (Bloomberg's $40B as of 07-31; the FT's ~$50B for
    # September and ~$30B for July, on OpenAI's own basis; the WSJ's ~$50B for end of
    # November, via TechCrunch 12-04), the ~$70B year-end target
    # (a forecast), and product-level ARR (Codex, ChatGPT Ads).
]

_ANTHROPIC_REVENUE = [
    ("2022-12-31", 0.01),
    ("2023-12-31", 0.1),
    ("2024-12-31", 1.0),
    ("2025-01-01", 1.0),
    ("2025-05-01", 3.0),
    ("2025-06-01", 4.0),
    ("2025-08-01", 5.0),
    ("2025-10-01", 7.0),
    ("2025-12-31", 9.0),
    ("2026-02-01", 14.0),
    ("2026-03-01", 19.0),
    ("2026-04-01", 30.0),
    # The Series H post (05-28): the run rate "crossed $47 billion earlier this month".
    ("2026-05-15", 47.0),
    # The series' one press-reported point, admitted with Peter's sign-off: Bloomberg
    # (2026-08-17) on a private investor update, dated to its as-of, end of July.
    ("2026-07-31", 65.0),
    # S-1/A No. 2 (EDGAR CIK 0002130357, filed 2026-11-10): "Run-Rate Revenue was
    # approximately $81 billion as of October 31, 2026, up $10 billion from September 30,
    # 2026" (trailing 28-day consumption fees x13 + monthly subscription fees x12).
    ("2026-09-30", 71.0),
    ("2026-10-31", 81.0),
    # Excluded: tracker estimates (TickerTrends, YipitData, SemiAnalysis), period revenue
    # (quarterly or half-year, and press annualizations of it), and guidance or year-end
    # targets. This series counts sales through cloud partners; OpenAI's does not (FT, 10-08).
]

# Chinese labs: annualized run rate in $B, like the two series above, and only
# where the number covers selling models and AI products. Each point is
# (as-of date, $B, basis, source note); basis 'company' = stated by the company
# (filing or results call, even when read via press), 'press' = press-reported
# from people familiar or investors. A month-only as-of is dated to month end,
# capped at the report date. Audited period revenue is deliberately not
# annualized into this series: it is a different unit, and at these growth rates
# it reads well below exit ARR. RMB converts at Alibaba's own balance-sheet
# rates, 6.8980 (2026-03-31), 6.7851 (2026-06-30) and 6.7045 (2026-09-30).
_CN_REVENUE = {
    "MiniMax": {
        "color": "#e4572e",
        "scope": "Whole company: open platform/API (63% of H1 2026 revenue) and "
                 "AI apps (Talkie, Hailuo). Pure-play, no hardware.",
        "comparable": "Yes",
        "points": [
            ("2025-12-31", 0.10, "press",
             "“roughly $100 million at the end of 2025” (Startup Fortune). "
             "Consistent with the audited FY2025 total of $79.0M, whose second half "
             "($48.6M) annualizes to ~$97M."),
            ("2026-02-28", 0.15, "company",
             "CEO Yan Junjie told investors ARR had crossed $150M by February "
             "(Startup Fortune)."),
            # Excluded: an unattributed "near $400 million" for April (Startup
            # Fortune), contradicted by the company's own filing a month later.
            # Excluded (checked 2026-12-12): Edgen's ARR "doubled to exceed $1.5B in 60
            # days" (page now 410), unsourced and ~10x the company's own Feb and Aug figures.
            ("2026-05-29", 0.30, "company",
             "A-share IPO filing: “current ARR exceeds $300 million” "
             "(KuCoin/MarsBit, 2026-05-30)."),
            ("2026-08-26", 0.80, "company",
             "CEO on the H1 2026 results call: ARR “surpassed $800 million in "
             "August”. The H1 press release itself states no ARR; H1 revenue "
             "was $116.6M. SCMP (2026-09-03, one person familiar) reports the "
             "CEO later said it was one August week × 52, which would make it "
             "weekly-annualized, unlike Zhipu's monthly $1.6B."),
            ("2026-10-18", 1.0, "press",
             "Management to broker analysts: ARR “had already reached its original "
             "year-end 2026 target of 1 billion dollars” before M3.1 Flash launched "
             "(10-19), per Goldman (10-30, via UnHideA 11-01); Jefferies (11-02) and "
             "Citi (via Xueqiu 11-18) say “ARR超10亿美元” / “已突破10亿美元”. A floor. "
             "Weekly-annualized like August's (SPDBI, 11-11). Added with user sign-off "
             "2026-11-25; Goldman's ~$1.2B end-2026 is a forecast."),
        ],
    },
    "Zhipu (Z.ai)": {
        "color": "#3a86ff",
        "scope": "MaaS/API only. Excludes on-premise deployments for government and "
                 "SOEs, which were 74% of FY2025 revenue but had fallen to 13% "
                 "(RMB 128.7M, ~$38M annualized) by H1 2026.",
        "comparable": "Yes, API line (on-prem excluded, small now)",
        "points": [
            ("2026-03-31", 0.25, "company",
             "FY2025 results: MaaS API ARR “about 1.7 billion yuan, equivalent "
             "to about US$250 million” as of March 2026 (36Kr, 2026-05-29)."),
            ("2026-07-17", 1.0, "press",
             "$1B ARR, 36Kr exclusive citing multiple independent sources "
             "(2026-07-17)."),
            ("2026-08-31", 1.6, "company",
             "H1 2026 results call: open-platform ARR “reached USD 1.6 billion, "
             "calculated on a monthly annualized basis” as of end-August "
             "(36Kr, 2026-09-02). The weekly-annualized >$2B is not used."),
            # Excluded (checked 2026-09-29): the 2026-09-16 investor call's "全业务口径ARR"
            # of $1.8B is all-business ARR, with no MaaS split or annualization basis, so it
            # does not continue this API line; the raised $3.0B year-end figure is guidance;
            # 36Kr's passing "$2 billion in August" (09-23) is unsourced and contradicts the $1.6B.
        ],
    },
    "Alibaba (Qwen MaaS)": {
        "color": "#ff9f1c",
        "scope": "Model and application services only: API calls on Bailian/Model "
                 "Studio and AI software subscriptions, mostly Qwen. Not "
                 "“AI-related product revenue” (RMB 12.4B in the June 2026 "
                 "quarter), which includes GPU rental. No Qwen app revenue is "
                 "disclosed.",
        "comparable": "Only the MaaS ARR (four points). The headline AI revenue is not",
        "points": [
            ("2026-05-13", 8.0 / 6.8980, "company",
             "Q4 FY26 call: “ARR on the Bailian platform was already above RMB "
             "8 billion”. A floor, converted at 6.8980."),
            # Dated to the call, 2026-08-20 per the 6-K (Ex. 99.1).
            ("2026-08-20", 16.0 / 6.7851, "company",
             "CFO Toby Xu, Q1 FY27 call: “ARR of our model and application "
             "services…surpassed RMB 16 billion”. A floor, converted at "
             "6.7851."),
            ("2026-09-22", 20.0 / 6.7851, "company",
             "Disclosed at the Yunqi conference (09-22), per Zhongtai Securities "
             "(2026-10-01): Bailian platform ARR “近期突破200亿元（2026年8月为160亿）” "
             "(recently passed RMB 20B; RMB 16B in August). Converted at 6.7851. "
             "Supersedes a Goldman note (~09-24) dating RMB 20B to end of August, "
             "which contradicts the company's own RMB 16B for August."),
            ("2026-12-17", 30.0 / 6.7045, "company",
             "Stated by Alibaba to reporters (12-17, via 券中社 and Xinhua Finance): "
             "“阿里巴巴MaaS ARR（AI模型与应用服务年化经常性收入）已超300亿元” (MaaS ARR has "
             "passed RMB 30B). A floor, converted at 6.7045 (2026-09-30). The "
             "annualization basis is not stated, and it came about a week after the "
             "HappyWan video model's launch lifted usage."),
            # Excluded (checked 2026-10-08): Rhodium's ~$2.4B for August (via ifeng,
            # 2026-09-21), a third-party estimate for a month already carried.
            # Checked 2026-11-23: the September-quarter release, 6-K and slides (11-19) state no
            # MaaS ARR. On the call "RMB 20B in August" is the Jefferies analyst's premise, not
            # Wu's (official transcript; 21jingji, 11-20, misattributes it), and contradicts the
            # CFO's RMB 16B for August, so the 09-22 point stands; the RMB 30B
            # fiscal-year-end target is guidance. AI-related product revenue (RMB 17.9B, run rate
            # RMB 71.7B) includes GPU rental. Next call ~late Feb; that release's rate, not 6.7045.
        ],
    },
    "Moonshot (Kimi)": {
        "color": "#8338ec",
        "scope": "Whole company, API >70% of revenue (mid-June). Private: every "
                 "figure is press-reported.",
        "comparable": "Yes, but press-reported only",
        "points": [
            ("2026-03-31", 0.10, "press",
             ">$100M ARR in March, people close to Kimi (China Entrepreneur via 36Kr, "
             "2026-06-29)."),
            ("2026-04-30", 0.20, "press", "$200M ARR in April, same report."),
            ("2026-06-15", 0.30, "press",
             ">$300M ARR in mid-June, API >70% of revenue (STAR Market Daily, "
             "sources close to investors)."),
            ("2026-08-31", 1.0, "press",
             "Bloomberg (2026-09-11): a $2B year-end target is “double the "
             "company's reported revenue run rate for August”."),
            # Not added (checked 2026-10-16): Bloomberg (2026-10-06) calls $1B the "current"
            # ARR, people familiar -- no new level or as-of, likely the August figure restated.
            # Excluded (checked 2026-10-24): Nomura's ~$1.2B ARR for September (via ChainCatcher,
            # 2026-10-10), a broker's estimate, not the company or people familiar.
        ],
    },
    "DeepSeek": {
        "color": "#2a9d8f",
        "scope": "Whole company (API and app). Nothing has been disclosed; the "
                 "prospectus for its planned Shanghai IPO would be the first.",
        "comparable": "Yes, but press-reported only",
        "points": [
            # Excluded: DeepSeek's March 2025 "theoretical" $562k/day, which its own
            # post says is not actual revenue.
            ("2026-07-15", 0.45, "press",
             "“annualized revenue recently reached between $400 million and $500 "
             "million”, The Information citing three sources (via PYMNTS, "
             "2026-07-15). Midpoint plotted."),
            ("2026-09-23", 1.0, "press",
             "$1B run rate that CEO Liang Wenfeng shared with investors, per The "
             "Information (2026-09-23), after an August price rise of 2.3–4.5×."),
        ],
    },
}


def _parse_revenue(data):
    dates = [datetime.strptime(d, "%Y-%m-%d") for d, _ in data]
    values = [v for _, v in data]
    return dates, values
