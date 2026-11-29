"""Number and label formatting shared by every tab."""

import numpy as np


def _fmt_jobs(m):
    """Format a jobs number (in millions) readably: <1M shows as K, ≥1M shows as M."""
    if abs(m) < 1.0:
        return f"{m * 1000:.0f}K"
    return f"{m:.1f}M"


_NAMES = {
    'gpt2': 'GPT-2', 'davinci_002': 'davinci-002',
    'gpt_3_5_turbo_instruct': 'GPT-3.5T', 'gpt_4': 'GPT-4',
    'gpt_4_1106_inspect': 'GPT-4 Nov23', 'gpt_4o_inspect': 'GPT-4o',
    'claude_3_5_sonnet_20240620_inspect': 'Claude 3.5S (old)',
    'o1_preview': 'o1-pre', 'claude_3_5_sonnet_20241022_inspect': 'Claude 3.5S (new)',
    'o1_inspect': 'o1', 'claude_3_7_sonnet_inspect': 'Claude 3.7S',
    'o3_inspect': 'o3', 'gpt_5_2025_08_07_inspect': 'GPT-5',
    'gemini_3_pro': 'Gemini 3 Pro',
    'gpt_5_1_codex_max_inspect': 'GPT-5.1 Codex',
    'claude_opus_4_5_inspect': 'Claude 4.5 Opus', 'gpt_5_2': 'GPT-5.2',
    'claude_3_opus_inspect': 'Claude 3 Opus', 'gpt_4_turbo_inspect': 'GPT-4T',
    'claude_4_opus_inspect': 'Claude 4 Opus',
    'claude_opus_4_6_inspect': 'Claude 4.6 Opus',
    'gpt_5_3_codex': 'GPT-5.3 Codex',
    'gpt_5_4_xhigh': 'GPT-5.4 (xhigh)',
    'claude_mythos_preview_early_inspect': 'Claude Mythos',
    'claude_4_1_opus_inspect': 'Claude 4.1 Opus', 'gemini_3_1_pro': 'Gemini 3.1 Pro',
    'gpt_5_4': 'GPT-5.4',
    'Claude Opus 4.7': 'Claude 4.7 Opus', 'GPT-5.5': 'GPT-5.5',
    'Claude Opus 4.8': 'Claude 4.8 Opus', 'Claude Fable 5': 'Claude Fable 5',
    'GPT-5.6 Sol': 'GPT-5.6 Sol', 'Claude Opus 5': 'Claude Opus 5',
    'Claude Fable 5.1': 'Claude Fable 5.1', 'GPT-6 Astra': 'GPT-6 Astra',
    'Claude Opus 5.5': 'Claude Opus 5.5',
}


def pretty(name):
    return _NAMES.get(name, name)


_FRAC_WORDS = ((0.1, "a tenth"), (0.2, "a fifth"), (0.25, "a quarter"),
               (1 / 3, "a third"), (0.4, "two-fifths"), (0.5, "a half"),
               (0.6, "three-fifths"), (2 / 3, "two-thirds"), (0.75, "three-quarters"),
               (0.9, "nine-tenths"))


def _frac_words(x):
    """The nearest everyday fraction to share `x`, in words ("a third")."""
    return min(_FRAC_WORDS, key=lambda fw: abs(fw[0] - x))[1]


def log2min_to_label(val, hours_only=False):
    """Convert log2(minutes) to human-readable string."""
    minutes = 2 ** val
    if minutes < 1:
        return f"{minutes*60:.0f}s"
    if minutes < 60:
        return f"{minutes:.0f}m"
    hrs = minutes / 60
    return fmt_hrs(hrs, hours_only=hours_only)


def fmt_hrs(h, hours_only=False):
    """Format hours for display: hours and minutes below 100h (e.g. 99h, 13h20m),
    then work-time units (40h/w, 176h/mo, 2000h/y) with one sub-unit remainder
    (e.g. 2w2d, 1y1mo, where 1d = 8h). No decimals. Days never lead: 100h is
    already 2w2d. When hours_only=True, output is always in hours (or minutes
    for h<1)."""
    minutes = h * 60
    # Branch on the rounded minutes, so 59.9m reads "1h", not "60m".
    if hours_only:
        if round(minutes) < 60:
            return f"{int(round(minutes))}m"
        return f"{int(round(h)):,}h"
    if round(minutes) < 60:
        return f"{int(round(minutes))}m"
    if h < 100:
        hrs = int(h)
        mins = int(round((h - hrs) * 60))
        if mins == 60:
            hrs += 1
            mins = 0
        if mins == 0:
            return f"{hrs}h"
        return f"{hrs}h{mins}m"
    weeks = h / 40
    if weeks < 4.4:
        w = int(weeks)
        rem_d = int(round((h - w * 40) / 8))
        if rem_d == 5:
            w += 1
            rem_d = 0
        if rem_d == 0:
            return f"{w}w"
        return f"{w}w{rem_d}d"
    months = h / 176
    if h < 2000:
        mo = int(months)
        rem_w = int(round((h - mo * 176) / 40))
        if rem_w == 4:
            mo += 1
            rem_w = 0
        if rem_w == 0:
            return f"{mo}mo"
        return f"{mo}mo{rem_w}w"
    years = h / 2000
    y = int(years)
    rem_mo = int(round((h - y * 2000) / 176))
    if rem_mo == 11:
        y += 1
        rem_mo = 0
    if rem_mo == 0:
        return f"{y}y"
    return f"{y}y{rem_mo}mo"


def _fmt_duration_days(days):
    """A duration in days as a rough human-readable span ("~3 weeks").

    Deliberately coarse — these come from order-of-magnitude FLOP estimates, so
    the unit is picked to keep the number small and the "~" is always shown.
    """
    if days is None or not np.isfinite(days) or days <= 0:
        return "—"

    def _u(v, unit):
        s = f"{v:.1f}".rstrip('0').rstrip('.') if v < 10 else f"{v:,.0f}"
        return f"~{s} {unit}{'' if s == '1' else 's'}"

    if days < 1 / 24:
        mins = days * 24 * 60
        return f"~{mins:.0f} min" if mins >= 1 else "<1 min"
    if days < 1:
        return _u(days * 24, "hour")
    if days < 7:
        return _u(days, "day")
    # Each unit switches only at a whole 1 of the next one up, so a value is
    # never reported as a fraction ("~0.9 months").
    if days < 30.4375:
        return _u(days / 7, "week")
    if days < 365.25:
        return _u(days / 30.4375, "month")
    return _u(days / 365.25, "year")


def _logop_num(lf):
    """A log₁₀ operation count to one decimal, integers kept bare: 28.0 → "28"."""
    if lf is None or not np.isfinite(lf):
        return "—"
    return f"{lf:.1f}".rstrip('0').rstrip('.')


def _logop_lbl(lf):
    """A log₁₀ operation count with its unit, for prose and hovers."""
    n = _logop_num(lf)
    return n if n == "—" else f"{n} log OP"


def _log_op(v):
    """log₁₀ of a raw operation count, to one decimal with a bare integer kept
    bare: 1e28 → "28", 2e28 → "28.3"."""
    if v is None or not np.isfinite(v) or v <= 0:
        return "—"
    return _logop_num(np.log10(v))


def _and_list(items):
    """['a','b','c'] → "a, b and c" — for naming companies in prose captions."""
    items = list(items)
    if len(items) <= 1:
        return items[0] if items else ""
    return f"{', '.join(items[:-1])} and {items[-1]}"


def _pc_span(months, prec=1, sign=False):
    """The app's one duration format for cards and tables: months below 24,
    years with one decimal from there ("15.5 mo", "2.5 yr")."""
    v, unit, prec = ((months / 12, "yr", 1) if abs(round(months, prec)) >= 24
                     else (months, "mo", prec))
    return f"{v:{'+' if sign else ''}.{prec}f} {unit}"
