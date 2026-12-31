"""The ECI company registry: entities, their model lists, internal models and training dates,
and the release-lag rows built from them."""

import re
from datetime import datetime, timedelta

import numpy as np
import streamlit as st

from tracker import datasets
from tracker.stats import fit_line
from tracker.widgets import _default_end_year
from tracker.data.eci import _eci_mtime, _eci_rows_by_version, _mark_eci_frontier, load_eci_frontier
from tracker.data.aeci import (
    load_anthropic_aeci, load_metr_aeci, load_openai_internal_dates, load_openai_oeci,
    load_openai_oeci_internal,
)
from tracker.ship_lag import _ship_lag


def _eci_tab_reset_keys(p):
    return [
        f"{p}_custom_ppy_lo", f"{p}_custom_ppy_hi",
        f"{p}_custom_pos_lo", f"{p}_custom_pos_hi",
        f"{p}_piecewise_n_seg", f"{p}_bp1_select",
        f"{p}_bp2_select", f"{p}_custom_dpp_dist",
        f"{p}_custom_pos_dist",
        f"{p}_superexp_halflife",
        f"{p}_superexp_ppy_ceiling", f"{p}_superexp_ppy_ci_lo",
        f"{p}_superexp_ppy_ci_hi", f"{p}_superexp_pos_lo",
        f"{p}_superexp_pos_hi",
        f"{p}_proj_basis", f"{p}_milestones", f"{p}_labels",
        f"{p}_eci_metr_proj", f"{p}_internal", f"{p}_trained",
        f"_{p}_proj_as_of", f"{p}_end_year",
        f"_{p}_seg_config",
    ]


_ECI_MIN_GAIN_WINDOWS = 6

_ECI_PPY_HELP = ("80% interval on the yearly gain; the projection's median stays the fit's "
                 "rate, held inside it. Default: the slowest and fastest "
                 "yearly ECI gain on record, release to release (half to twice "
                 "the fit when fewer than six year-long windows are on record, or on a "
                 "piecewise fit's last segment).")


def _eci_yearly_gain_range(frontier):
    """The slowest and fastest yearly ECI gain on record: the linear rate CI's
    default. One window from each frontier model a year or more before the last,
    running to the first frontier release at least a year on and scaled to a
    year, so no window ends partway between releases and reads the wait for the
    next one as a slow year. None under `_ECI_MIN_GAIN_WINDOWS`, where a few
    overlapping years pin the band too tight."""
    pts = [(m['date'], m['eci_score']) for m in frontier]
    if len(pts) < 2:
        return None
    gains = []
    for d, sc in pts:
        end = next(((de, se) for de, se in pts if de >= d + timedelta(days=365)), None)
        if end is not None:
            gains.append((end[1] - sc) * 365.25 / (end[0] - d).days)
    if len(gains) < _ECI_MIN_GAIN_WINDOWS or min(gains) <= 0 or min(gains) == max(gains):
        return None
    return max(0.5, round(min(gains), 1)), round(max(gains), 1)


# Where the ECI piecewise fit breaks by default, per entity, the first named
# model present: Mythos Preview (internal) starts the 2026 speed-up on the
# whole-US frontiers, Claude Fable 5 with internal models off; GLM-5.1 on
# China's. Other entities, or a frontier with none of them, take their own best fit.
_ECI_DEFAULT_BREAK = ("Mythos Preview (internal)", "Claude Fable 5")
_ECI_DEFAULT_BREAKS = {"US best": _ECI_DEFAULT_BREAK,
                       "Frontier (any lab)": _ECI_DEFAULT_BREAK,
                       "China best": "GLM-5.1"}


def _eci_default_break_idx(frontier, named=_ECI_DEFAULT_BREAK, min_side=3,
                           min_days=90):
    """Index of the default breakpoint in `frontier`: the first model in
    `named` (a name or a tuple of them) present that leaves `min_side` models on
    each side; else the split with the least two-segment squared error whose
    last segment, the projection's slope, spans `min_days`; else the middle model."""
    names = [m['display_name'] for m in frontier]
    n = len(names)
    for name in ((named,) if isinstance(named, str) else named or ()):
        if name in names and min_side - 1 <= names.index(name) <= n - min_side:
            return names.index(name)
    if n < 2 * min_side - 1:
        return n // 2
    base = frontier[0]['date']
    d = np.array([(m['date'] - base).days for m in frontier], dtype=float)
    y = np.array([m['eci_score'] for m in frontier], dtype=float)

    def sse(lo, hi):
        b, k = fit_line(d[lo:hi], y[lo:hi])
        return float(np.sum((y[lo:hi] - (b + k * d[lo:hi])) ** 2))
    splits = range(min_side - 1, n - min_side + 1)
    return min([i for i in splits if d[-1] - d[i] >= min_days] or splits,
               key=lambda i: sse(0, i + 1) + sse(i, n))


def _eci_tab_defaults(p):
    return {
        f"{p}_proj_basis": "Piecewise linear",
        f"{p}_piecewise_n_seg": 2,
        f"{p}_custom_dpp_dist": "Lognormal",
        f"{p}_custom_pos_dist": "Normal",
        f"{p}_milestones": True,
        f"{p}_labels": True,
        f"{p}_eci_metr_proj": False,
        f"{p}_internal": True,
        f"{p}_trained": True,
        f"{p}_end_year": _default_end_year([m['date'] for m in datasets.eci_frontier_all()]),
    }


# Which of Epoch's `Organization` strings belong to which company. Every
# per-company view on the ECI tab (projection, leaderboard, months behind) reads
# it through `load_eci_frontier(orgs=…)`, so they cannot disagree.
#
#   orgs    -- substrings matched case-insensitively against `Organization`,
#              which handles Epoch's comma-joined multi-org spellings. Keep them
#              MINIMAL: substring matching makes longer variants redundant
#              ("Google" already catches "Google DeepMind,Google"). Adding a
#              redundant variant is harmless but adds a thing to keep in sync.
#   country -- key into _ECG_FLAG.
#   color   -- months-behind chart colour.
#   slug    -- ?a= / ?b= deep-link slug on the ECI tab.
#
# Insertion order is the ECI tab's dropdown order and is load-bearing: the
# country entities must come first so `US best` stays the index-0 default.
#
# Substring matching is only unambiguous while no `Organization` string contains
# two different companies. `TestEciOrgMatching` asserts that across every
# distinct string in the CSV, so a future Epoch pull that breaks it fails loudly
# rather than silently misattributing models.
_ECI_COMPANIES = {
    "Anthropic":         {"orgs": ["Anthropic"], "country": "US", "color": "#d4a574", "slug": "anthropic"},
    "OpenAI":            {"orgs": ["OpenAI"],    "country": "US", "color": "#10a37f", "slug": "openai"},
    "SpaceXSI":          {"orgs": ["xAI", "SpaceXSI"], "country": "US", "color": "#555555", "slug": "xai"},
    "Google":            {"orgs": ["Google"],    "country": "US", "color": "#4285F4", "slug": "google"},
    "Meta":              {"orgs": ["Meta AI"],   "country": "US", "color": "#0668E1", "slug": "meta"},
    "Alibaba":           {"orgs": ["Alibaba"],   "country": "CN", "color": "#E74C3C", "slug": "alibaba"},
    "Zhipu AI":          {"orgs": ["Zhipu"],     "country": "CN", "color": "#2ECC71", "slug": "zhipu"},
    "Moonshot":          {"orgs": ["Moonshot"],  "country": "CN", "color": "#9B59B6", "slug": "moonshot"},
    "DeepSeek":          {"orgs": ["DeepSeek"],  "country": "CN", "color": "#1e90ff", "slug": "deepseek"},
    "Mistral":           {"orgs": ["Mistral"],   "country": "FR", "color": "#FF7000", "slug": "mistral"},
    "MiniMax":           {"orgs": ["MiniMax"],   "country": "CN", "color": "#16A085", "slug": "minimax"},
    "Thinking Machines": {"orgs": ["Thinking Machines"], "country": "US", "color": "#C0392B",
                          "slug": "thinkingmachines"},
}

# The "best" aggregates are country filters, not companies, so they stay explicit.
# `country` here is the full CSV value, unlike _ECI_COMPANIES' two-letter flag key.
_ECI_COUNTRY_ENTITIES = {
    "US best":    {"country": "United States of America", "slug": "us"},
    "China best": {"country": "China", "slug": "china"},
    # No filter: every lab. As the reference it measures gaps to the frontier.
    "Frontier (any lab)": {"country": None, "slug": "frontier"},
}

# Entities selectable in the two ECI comparison dropdowns. Each label maps to a
# filter over the ECI model list: a country for the "best" aggregates, or a list
# of Organization substrings for an individual lab.
_ECI_ENTITY_SPECS = {
    **{n: {"country": c["country"]} for n, c in _ECI_COUNTRY_ENTITIES.items()},
    **{n: {"orgs": c["orgs"]} for n, c in _ECI_COMPANIES.items()},
}
_ECI_ENTITY_OPTIONS = list(_ECI_ENTITY_SPECS.keys())
_ECI_FRONTIER_LABEL = "Frontier (any lab)"
_ECI_NONE_LABEL = "—"  # em-dash: "no comparison" for the second dropdown

# Milestone lines for the default US-best frontier: the next round scores
# above its record, so none is already passed.
_ECI_MILESTONE_STEP = 5
_ECI_MILESTONE_COLORS = ('#888888', '#666666', '#c0392b', '#8e44ad')


def _eci_next_milestones(record, step=_ECI_MILESTONE_STEP, colors=_ECI_MILESTONE_COLORS):
    """[(score, label, color)] for the len(colors) multiples of `step` above `record`."""
    first = (int(record // step) + 1) * step
    return [(first + i * step, f"ECI {first + i * step}", c) for i, c in enumerate(colors)]


# Deep-link slugs for ?a= / ?b= URL params, derived from the registry above.
_ECI_ENTITY_SLUG = {
    **{n: c["slug"] for n, c in _ECI_COUNTRY_ENTITIES.items()},
    **{n: c["slug"] for n, c in _ECI_COMPANIES.items()},
}
_ECI_ENTITY_FOR_SLUG = {v: k for k, v in _ECI_ENTITY_SLUG.items()}


def _eci_entity_short(label):
    """'US best' → 'US', so composed labels don't read 'US best best 148.3'."""
    if label == _ECI_FRONTIER_LABEL:
        return "Frontier"
    return label[:-len(" best")] if label.endswith(" best") else label


# The METR chart's plot area at a typical desktop width, in pixels.
_METR_PLOT_PX = (860, 560)


def _clear_label_positions(points, names, char_px=5.4, line_px=12, gap_px=6):
    """A Plotly `textposition` per point, chosen so names overlap as little as
    possible. `points` are (x, y) pixels, y up, oldest first.

    Each name takes, in order, the side that overlaps least with the names
    already placed and with every marker. Above-left and below-right come first:
    on a rising trend those are off the line, and the other two sides carry a
    penalty for sitting on it. Ties go to the side opposite the previous name.
    """
    def box(i, side):
        x, y = points[i]
        w = len(names[i]) * char_px
        x0 = x + gap_px if side.endswith('right') else x - gap_px - w
        y0 = y + gap_px if side.startswith('top') else y - gap_px - line_px
        return x0, y0, x0 + w, y0 + line_px

    def overlap(a, b):
        return (max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
                * max(0.0, min(a[3], b[3]) - max(a[1], b[1])))

    marks = [(x - gap_px, y - gap_px, x + gap_px, y + gap_px) for x, y in points]
    placed, out = [], []
    for i in range(len(points)):
        prev = out[-1] if out else 'top left'
        order = (['bottom right', 'top left'] if prev == 'top left'
                 else ['top left', 'bottom right']) + ['top right', 'bottom left']
        cost = {}
        for rank, side in enumerate(order):
            b = box(i, side)
            cost[side] = (sum(overlap(b, p) for p in placed)
                          + sum(overlap(b, mk) for j, mk in enumerate(marks) if j != i)
                          + (b[0] < 0) * 1e6 + (rank >= 2) * 40 + rank * 0.01)
        side = min(order, key=cost.get)
        out.append(side)
        placed.append(box(i, side))
    return out


def _eci_label_positions(frontier, edge_days=120, close_days=30):
    """Frontier names alternate above-left and below-right of their points: the
    trend rises, so those sides are empty and two neighbours' names point away
    from each other. A model within `close_days` of the one before always goes
    above it and that one below, or each name lands beside the other's point.
    Points within `edge_days` of the first stay right of it, off the plot's
    left edge."""
    above = [i % 2 == 1 for i in range(len(frontier))]
    for i in range(1, len(frontier)):
        if (above[i - 1] and not above[i]
                and (frontier[i]['date'] - frontier[i - 1]['date']).days < close_days):
            above[i - 1], above[i] = False, True
    return [('top ' if up else 'bottom ')
            + ('right' if not up or (m['date'] - frontier[0]['date']).days < edge_days
               else 'left')
            for up, m in zip(above, frontier)]


def _eci_edge_label_groups(labels, min_gap):
    """Right-edge labels as (y, text), any within `min_gap` of the next stacked
    into one annotation at their mean, highest first, each keeping its colour."""
    groups = []
    for y, text, color in sorted(labels, key=lambda t: -t[0]):
        if groups and groups[-1][-1][0] - y < min_gap:
            groups[-1].append((y, text, color))
        else:
            groups.append([(y, text, color)])
    return [(sum(g[0] for g in grp) / len(grp),
             "<br>".join(f'  <span style="color:{c}">{t}</span>' for _, t, c in grp))
            for grp in groups]


def _eci_same_frontier(a, b):
    """True when two entities' full-window frontiers are the same models, as US
    best's and Frontier (any lab)'s are while no other country has led."""
    names = lambda e: [m['display_name'] for m in _eci_entity_models(e, full_window=True)
                       if m['is_frontier']]
    return names(a) == names(b)


def _eci_entity_models(label, full_window=False, internal=None, trained=None):
    """Every model of a comparison entity, its frontier marked. With `internal`
    (default: the ECI tab's *Known internal models* toggle, set only while
    that tab renders), Anthropic's and OpenAI's internal models join any entity
    that has their lab, at their projected ECI (`_eci_internal_models`)."""
    spec = _ECI_ENTITY_SPECS[label]
    models = load_eci_frontier(
        mtime=_eci_mtime(), country=spec.get("country"),
        orgs=tuple(spec["orgs"]) if spec.get("orgs") else None,
        full_window=full_window)
    if internal is None:
        internal = bool(st.session_state.get(_ECI_INTERNAL_ON, False))
    if trained is None:
        trained = bool(st.session_state.get(_ECI_TRAINED_ON, False))
    extra = [m for m in (_eci_internal_models() if internal else [])
             if (m['organization'] in spec["orgs"] if "orgs" in spec
                 else spec.get("country") in (None, m['country']))
             and (full_window or m['date'] >= datetime(2024, 2, 29))]
    if extra:
        # Copies: the loader is cached, and re-marking the frontier mutates.
        models = _mark_eci_frontier(sorted([dict(m) for m in models] + extra,
                                           key=lambda m: m['date']), 'eci_score')
    return _eci_redate_trained(models) if trained else models


def _eci_redate_trained(models):
    """Copies of `models` dated at estimated training finish, the release kept
    as 'released': its own finish where one is known (`_eci_training_finish`),
    an inference tier's the finish of the model it runs (GPT-5.5 Pro's is
    GPT-5.5's), else the release less the labs' median (`_eci_snapshot_lag_days`:
    US) or China's lag; the frontier re-marked on the new dates."""
    fin = _eci_training_finish()
    lag = {'China': _ship_lag("cn")}
    out = []
    for m in models:
        m = dict(m, released=m['date'])
        key = m['display_name'] if m.get('internal') else m['version']
        if key not in fin and _eci_is_inference_tier(m):
            key = _INFERENCE_TIER.sub('', key).strip()
        m['date'] = fin.get(key) or m['date'] - timedelta(
            days=lag.get(m.get('country'), _eci_snapshot_lag_days()))
        out.append(m)
    return _mark_eci_frontier(sorted(out, key=lambda m: m['date']), 'eci_score')


def _eci_training_finish():
    """{Epoch version or internal display name: METR's estimated finish}; the
    internal models after METR's assessment (`_aeci_later_internal`) finish
    `_AECI_FINISH_LEAD` before their internal release, our assumed lead, and
    a release that was one of them takes its date (`released_as`), and OpenAI's
    models finish as long before their first internal deployment (an internal
    one without it, its first recorded evaluation)."""
    out = {f"{r['model']} (internal)": r['date'] - _AECI_FINISH_LEAD
           for r in _aeci_later_internal(0.0)}
    out.update({r['released_as']: r['date'] - _AECI_FINISH_LEAD
                for r in load_anthropic_aeci() if r['released_as']})
    out.update({r['epoch_model']: r['date'] - _AECI_FINISH_LEAD
                for r in load_openai_internal_dates() if r['epoch_model']})
    out.update({f"{r['model']} (internal)": r['date'] - _AECI_FINISH_LEAD
                for r in load_openai_oeci_internal()})
    for r in load_metr_aeci():
        if r['chart'] != 'anthropic' or r['produced'] is None:
            continue
        if r['epoch_model']:
            out[r['epoch_model']] = r['produced']
        if r['kind'] == 'internal':
            out[f"{r['model']} (internal)"] = r['produced']
    return out


def _rl_snapshot_rows():
    """Anthropic's released models in METR's assessment: estimated training
    finish (`produced`) to Epoch's release date, in days."""
    rel = {m['version']: m['date'] for m in _eci_rows_by_version()}
    return [{'model': r['model'], 'epoch_model': r['epoch_model'],
             'produced': r['produced'], 'available': r['date'],
             'released': rel[r['epoch_model']],
             'days': (rel[r['epoch_model']] - r['produced']).days,
             'internal_first': r['kind'] == 'internal'}
            for r in load_metr_aeci()
            if r['chart'] == 'anthropic' and r['produced'] is not None
            and r['epoch_model'] in rel]


def _rl_release_rows():
    """Every release with a published first internal use ('available'), oldest
    first: OpenAI's own dates, Anthropic's from METR's chart ('source') and its
    own (`released_as`). 'days_use' is that use to release, with no assumption
    in it; 'days' runs from the estimated training finish ('finished').
    'internal_names' are those its lab has tied to it (`_rl_named_rows`)."""
    rel = {m['version']: m['date'] for m in _eci_rows_by_version()}
    fin, names = _eci_training_finish(), {}
    for r in _rl_named_rows():
        names.setdefault(r['epoch_model'], []).append(r['model'])
    got = [('OpenAI', r['epoch_model'], r['date'], rel[r['epoch_model']], 'OpenAI')
           for r in load_openai_internal_dates() if r['epoch_model'] in rel]
    got += [('Anthropic', r['epoch_model'], r['available'], r['released'], 'METR')
            for r in _rl_snapshot_rows()]
    got += [('Anthropic', r['released_as'], r['date'], r['released'], 'Anthropic')
            for r in load_anthropic_aeci() if r['released_as']]
    return [{'lab': lab, 'epoch_model': k, 'internal_names': names.get(k, []),
             'source': src, 'finished': fin[k], 'available': a, 'released': d,
             'days_use': (d - a).days, 'days': (d - fin[k]).days}
            for lab, k, a, d, src in sorted(got, key=lambda x: (x[3], x[2]))]


def _rl_model_days(model):
    """Days from one METR snapshot's training finish to its release."""
    return next(r['days'] for r in _rl_snapshot_rows() if r['model'] == model)


def _eci_snapshot_lag_days():
    """Median days from estimated training finish to release over both labs'
    dated releases (`_rl_release_rows`): how far a US release with no finish of
    its own is moved back."""
    return float(round(np.median([r['days'] for r in _rl_release_rows()])))


# Session key the ECI tab sets while it renders: its internal-models toggle.
# Other tabs never see it on, so the Takeoff tab's public frontier is unchanged.
_ECI_INTERNAL_ON = "_eci_internal_on"

# Likewise its *Date at training finish* toggle (`_eci_redate_trained`).
_ECI_TRAINED_ON = "_eci_trained_on"


def _eci_internal_models(lab=None):
    """Anthropic's and OpenAI's internal models (or one `lab`'s) on Epoch's
    scale (`_metr_on_eci`, `_oeci_internal_on_eci`), dated at first internal
    use, in `load_eci_frontier`'s shape with 'internal' True."""
    return [{'version': r['model'], 'name': r['model'],
             'display_name': f"{r['model']} (internal)", 'date': r['date'],
             'eci_score': float(r['eci']), 'organization': org,
             'country': 'United States of America', 'internal': True}
            for org, rows in (('Anthropic', _metr_on_eci()),
                              ('OpenAI', _oeci_internal_on_eci()))
            if lab in (None, org)
            for r in rows if r['kind'] == 'internal']


def _eci_internal_ranges(trained):
    """{display name: {'eci': (lo, hi), 'date': (lo, hi) or None}} for
    the internal models: the ECI range Takeoff's lab race draws
    (`_race_internal_bar`) and, dated at training finish, METR's plausible
    window, 0-28 days before first internal use for models METR does not date. First
    internal use itself is known, so it has no window."""
    from tracker.models.rsi_evidence import _race_internal_bar   # imports this module
    window = {r['model']: (r['produced_lo'], r['produced_hi']) for r in load_metr_aeci()
              if r['chart'] == 'anthropic' and r['produced_lo'] and r['produced_hi']}
    return {f"{r['model']} (internal)": {
                'eci': _race_internal_bar(r),
                'date': (window.get(r['model'], (r['date'] - _AECI_FINISH_MAX, r['date']))
                         if trained else None)}
            for r in _metr_on_eci() + _oeci_internal_on_eci() if r['kind'] == 'internal'}


def _eci_entity_data(label):
    """Return (all, frontier_all, frontier_names) for a comparison entity."""
    all_ = _eci_entity_models(label)
    fr = [m for m in all_ if m['is_frontier']]
    return all_, fr, [m['display_name'] for m in fr]


def _eci_best_score(label, internal):
    return max((m['eci_score'] for m in
                _eci_entity_models(label, full_window=True, internal=internal)),
               default=float('-inf'))


def _eci_leader_first(a, b, internal):
    """(a, b) with the entity whose best scores higher first, so Entity is
    always the reference ahead and Compare to the one projected behind it."""
    if b in (_ECI_NONE_LABEL, a, None):
        return a, b
    return (b, a) if _eci_best_score(b, internal) > _eci_best_score(a, internal) else (a, b)


def _eci_order_entities():
    """on_change for Entity, Compare to and the internal-models toggle: swap the
    two when Compare to now leads, noting it for the sidebar."""
    ss = st.session_state
    a, b = ss.get("eci_entity_a"), ss.get("eci_entity_b")
    if a is None or b is None:
        return
    a2, b2 = _eci_leader_first(a, b, ss.get(
        "eci_internal", _eci_tab_defaults("eci")["eci_internal"]))
    if (a2, b2) != (a, b):
        ss["eci_entity_a"], ss["eci_entity_b"] = a2, b2
        ss["_eci_swapped"] = (a2, b2)


# An inference tier: OpenAI's Pro models (o3-pro, GPT-5 Pro, ...) are a released
# model run with more inference compute, so they lift a frontier for a few months
# and every later model is measured against that lift. Paces and acceleration
# leave them out; charts of scores keep them. Gemini's "Pro" is Google's main
# tier and stays (`TestInferenceTier`).
_INFERENCE_TIER = re.compile(r"(?:\bPro|-pro)$", re.I)
_INFERENCE_TIER_ORGS = ("OpenAI",)


def _eci_is_inference_tier(m):
    org = str(m.get('organization') or m.get('org') or '')
    name = m.get('version') or m.get('name') or m.get('display_name') or ''
    return any(o in org for o in _INFERENCE_TIER_ORGS) and bool(_INFERENCE_TIER.search(name))


def _eci_pace_models(label, **kw):
    """`_eci_entity_models(label, **kw)` without inference tiers, the frontier
    re-marked: the models every pace and acceleration is read from."""
    return _mark_eci_frontier([dict(m) for m in _eci_entity_models(label, **kw)
                               if not _eci_is_inference_tier(m)], 'eci_score')


def _eci_pace_frontier(label="US best", **kw):
    """`_eci_pace_models`' frontier."""
    return [m for m in _eci_pace_models(label, **kw) if m['is_frontier']]


_METR_BREAK = datetime(2025, 10, 7)      # METR's fitted slope change


def _metr_offsets(rows=None):
    """AECI minus Epoch's ECI for each model in both: [{'model', 'date' (Epoch's
    release), 'offset', 'anthropic'}], each model once."""
    eci = {m['version']: m for m in _eci_rows_by_version()}
    out, seen = [], set()
    for r in rows or load_metr_aeci():
        name = r['epoch_model']
        if not name or name in seen or name not in eci:
            continue
        seen.add(name)
        out.append({'model': r['model'], 'date': eci[name]['date'],
                    'offset': r['aeci'] - eci[name]['eci'],
                    'anthropic': 'Claude' in name})
    return sorted(out, key=lambda o: o['date'])


# Claude's AECI-minus-ECI gap is fitted from here on, where it starts to grow.
_METR_GAP_FROM = datetime(2025, 1, 1)


def _metr_gap_trend(rows=None):
    """AECI minus ECI on Claude models since `_METR_GAP_FROM`, as a line in
    time: (gap at `_METR_BREAK`, points a year, residual sd)."""
    offs = [o for o in _metr_offsets(rows)
            if o['anthropic'] and o['date'] >= _METR_GAP_FROM]
    t = np.array([(o['date'] - _METR_BREAK).days / 365.25 for o in offs])
    y = np.array([o['offset'] for o in offs])
    slope, icpt = np.polyfit(t, y, 1)
    sd = float(np.sqrt(((y - (icpt + slope * t)) ** 2).sum() / (len(t) - 2)))
    return float(icpt), float(slope), sd


# Training finish to first internal use: our assumption, in a 0-28 day window.
# No lab publishes it. Bounds: Model 2 6-36 days and Model 4 at most 24 (METR's finish
# months), GPT-5.5 under 16, Model 8 about 1 (`tabs/release_lag.py`). `metr_aeci.csv`'s
# `produced` dates hold the same lead (`test_metr_finish_dates_use_the_same_lead`).
_AECI_FINISH_LEAD = timedelta(days=7)
_AECI_FINISH_MAX = timedelta(days=28)


def _aeci_later_internal(sd):
    """Anthropic's internal models from its own AECI chart (`anthropic_aeci.csv`)
    dated after every Anthropic row of METR's, in `_metr_on_eci`'s shape: AECI
    less the gap of the newest model, at its date, that chart and Epoch both
    score, as `_metr_on_eci` treats METR's newest, with residual sd `sd`."""
    rows = [r for r in load_anthropic_aeci() if r['lab'] == 'Anthropic']
    eci = {m['version']: m['eci'] for m in _eci_rows_by_version()}
    scored = [r for r in rows if r['epoch_model'] in eci]
    if not scored:
        return []

    def gap(date):
        anchor = max((r for r in scored if r['date'] <= date), key=lambda r: (r['date'], r['aeci']))
        return anchor['aeci'] - eci[anchor['epoch_model']], anchor['epoch_model']
    newest = max(r['date'] for r in load_metr_aeci() if r['chart'] == 'anthropic')
    return [{'model': r['model'], 'date': r['date'], 'kind': 'internal',
             'eci': r['aeci'] - gap(r['date'])[0], 'projected': True, 'sd': sd,
             'index': r['aeci'], 'gap_from': gap(r['date'])[1], 'refit': True}
            for r in rows if r['kind'] == 'internal' and r['date'] > newest]


def _metr_on_eci(rows=None):
    """METR's Anthropic rows on Epoch's scale: [{'model', 'date' (METR's),
    'eci', 'projected', 'sd', 'kind'}]. A model Epoch scores keeps its score;
    the rest are its AECI ('index') less Claude's gap trend at their date
    (`_metr_gap_trend`), or, after the newest scored Claude model, less that
    model's own gap ('gap_from', None on the trend); either way with the
    trend's residual sd. Called without
    `rows`, it appends the internal models newer than METR's assessment
    (`_aeci_later_internal`); with `rows`, METR's rows alone, for METR's fits."""
    later = rows is None
    rows = rows or load_metr_aeci()
    eci = {m['version']: m['eci'] for m in _eci_rows_by_version()}
    icpt, slope, sd = _metr_gap_trend(rows)
    # Models after the newest Claude model Epoch scores take that model's own
    # gap, not the trend's: Fable 5.2 (Model 3 Early) sits ~2 points under the
    # line, and its successors are read as the same line of models.
    scored = [r for r in rows if r['chart'] == 'anthropic' and r['epoch_model'] in eci]
    # Ties on date go to the higher AECI: Opus 5.5 shares Model 3 Early's day.
    anchor = max(scored, key=lambda r: (r['date'], r['aeci'])) if scored else None
    out = []
    for r in rows:
        if r['chart'] != 'anthropic':
            continue
        known = r['epoch_model'] in eci
        after = anchor and r['date'] > anchor['date']
        gap = (anchor['aeci'] - eci[anchor['epoch_model']] if after else
               icpt + slope * (r['date'] - _METR_BREAK).days / 365.25)
        out.append({'model': r['model'], 'date': r['date'], 'kind': r['kind'],
                    'eci': eci[r['epoch_model']] if known else r['aeci'] - gap,
                    'projected': not known, 'sd': 0.0 if known else sd, 'index': r['aeci'],
                    'gap_from': (r['epoch_model'] if known else
                                 anchor['epoch_model'] if after else None)})
    return out + (_aeci_later_internal(sd) if later else [])


def _oeci_internal_on_eci():
    """OpenAI's internal models on Epoch's scale, in `_metr_on_eci`'s shape: OECI
    less the gap of the newest model, at its date, that OECI and Epoch both
    score, with the sd of those gaps since 2026 (`TestOpenAIOeciInternal`)."""
    eci = {m['version']: m['eci'] for m in _eci_rows_by_version()}
    gaps = sorted((r['date'], r['oeci'], r['oeci'] - eci[r['epoch_model']], r['epoch_model'])
                  for r in load_openai_oeci() if r['epoch_model'] in eci)
    recent = [g for d, _, g, _ in gaps if d >= datetime(2026, 1, 1)]
    if len(recent) < 2:
        return []
    sd = float(np.std(recent, ddof=1))
    out = []
    for r in load_openai_oeci_internal():
        *_, gap, anchor = [g for g in gaps if g[0] <= r['date']][-1]
        out.append({'model': r['model'], 'date': r['date'], 'kind': 'internal',
                    'eci': r['oeci'] - gap, 'projected': True, 'sd': sd,
                    'index': r['oeci'], 'gap_from': anchor})
    return out


def _rl_named_rows():
    """The internal models whose lab has said which release they became, oldest
    first: METR's internal rows with a public name and Anthropic's
    `internal_name`s. [{'model', 'epoch_model', 'available', 'released', 'days_use'}],
    first internal use to release."""
    rel = {m['version']: m['date'] for m in _eci_rows_by_version()}
    metr = {r['model']: r for r in load_metr_aeci() if r['chart'] == 'anthropic'}
    got = {r['model']: (r['epoch_model'], r['date']) for r in metr.values()
           if r['kind'] == 'internal' and r['epoch_model']}
    got.update({r['internal_name']: (r['epoch_model'], metr.get(r['internal_name'], r)['date'])
                for r in load_anthropic_aeci() if r['internal_name']})
    return sorted(({'model': k, 'epoch_model': e, 'available': d, 'released': rel[e],
                    'days_use': (rel[e] - d).days} for k, (e, d) in got.items() if e in rel),
                  key=lambda r: r['available'])


def _tk_trained_frontier(since=datetime(2023, 6, 1)):
    """The US frontier as trained, on Epoch's scale: the running best of every
    US lab's public models (at release, or at first internal use where
    Anthropic's chart dates it, `released_as`), METR's Anthropic rows and
    OpenAI's internal models, internal ones projected (`_metr_on_eci`,
    `_oeci_internal_on_eci`, at first internal use), inference
    tiers left out (`_eci_pace_models`). [{'date', 'eci_score', 'name'}]; any
    lab can set the record."""
    used = {r['released_as']: r['date'] for r in load_anthropic_aeci() if r['released_as']}
    pub = [(used.get(m['version'], m['date']), m['eci_score'],
            m.get('name') or m.get('display_name', ''))
           for m in _eci_pace_models("US best")]
    trained = [(r['date'], r['eci'], r['model']) for r in _metr_on_eci() + _oeci_internal_on_eci()
               if r['kind'] != 'not_frontier']
    out, best = [], -np.inf
    for d, v, n in sorted(pub + trained, key=lambda x: (x[0], x[1])):
        if v > best and d >= since:
            out.append({'date': d, 'eci_score': v, 'name': n})
            best = v
    return out


def _rl_leads(lab, rows=None, days='days'):
    """Days from each of `lab`'s internal models to its release, or the lab's
    first as good, where there is one: from training finish ('days') or first
    internal use ('days_use')."""
    return [r[days] for r in rows or _rl_lead_rows()
            if r['state'] == 'matched' and r['lab'] == lab]


# In use inside its lab but with no score published, so nothing can match it yet:
# (lab, model, first use). Model 8 finished training Dec 3, 2026, and Anthropic's
# waiting-period policy covers its output from that day. Drop it here once
# `anthropic_aeci.csv` has a score.
_RL_UNSCORED = (("Anthropic", "Model 8", datetime(2026, 12, 3)),)


def _rl_lead_rows(today=None):
    """Each known internal model and what its own lab released, by first internal
    use. 'state' is 'matched' by the release its lab says it became
    (`_rl_named_rows`, 'same' True), else by the lab's first at or above its ECI; 'open' while there is none, days so far; 'behind'
    if one was already out. 'index' less 'gap' is an estimated ECI, the gap
    being `gap_from`'s (None: Claude's trend). 'eci' is None in `_RL_UNSCORED`."""
    today = today or datetime.now()
    fin, named = _eci_training_finish(), {r['model']: r for r in _rl_named_rows()}
    how = {r['model']: r for r in _metr_on_eci() + _oeci_internal_on_eci()}
    pool = {k: _eci_entity_models(k, full_window=True, internal=False, trained=False)
            for k in ("Anthropic", "OpenAI")}
    epoch = {m['version']: m['eci'] for m in _eci_rows_by_version()}

    def row(lab, name, use, t, release, end, same=False, **kw):
        behind = end < use
        return dict(kw, lab=lab, model=name, available=use, trained=t, release=release, same=same,
                    released=end if release else None,
                    state='open' if release is None else 'behind' if behind else 'matched',
                    days=None if behind else (end - t).days,
                    days_use=None if behind else (end - use).days)
    rows = [row('Anthropic', k, r['available'], fin.get(f"{k} (internal)", fin[r['epoch_model']]),
                r['epoch_model'], r['released'], same=True,
                eci=how[k]['eci'] if k in how else epoch[r['epoch_model']],
                release_eci=epoch[r['epoch_model']]) for k, r in named.items()]
    rows += [row(lab, k, use, use, None, today, eci=None, release_eci=None)
             for lab, k, use in _RL_UNSCORED]
    for m in _eci_internal_models():
        if m['name'] in named:
            continue
        first = min((p for p in pool[m['organization']] if p['eci_score'] >= m['eci_score']),
                    key=lambda p: p['date'], default=None)
        h = how[m['name']]
        rows.append(row(
            m['organization'], m['name'], m['date'], fin[m['display_name']],
            first and first['display_name'], first['date'] if first else today,
            eci=m['eci_score'], release_eci=first and first['eci_score'], index=h['index'],
            gap=h['index'] - h['eci'], gap_from=h['gap_from'], refit=h.get('refit', False)))
    return sorted(rows, key=lambda r: r['available'])


def _rl_release_leads(since):
    """For each US release since `since` that set a new best ECI, how long before it
    a US lab had finished training a model as good: [(name, days)]. What
    `us_ship_lag` sets, which the forecasts add to the days since the release, so
    this stops at the release day."""
    trained = _eci_entity_models("US best", full_window=True, internal=True, trained=True)
    out, best = [], float('-inf')
    for m in sorted(_eci_entity_models("US best", full_window=True, internal=False,
                                       trained=False), key=lambda m: m['date']):
        if m['eci_score'] <= best:
            continue
        best = m['eci_score']
        if m['date'] >= since:
            first = min((t['date'] for t in trained if t['eci_score'] >= best - 1e-6
                         and t['date'] <= m['date']), default=m['date'])
            out.append((m['display_name'], (m['date'] - first).days))
    return out


def _rl_level_leads(since):
    """The same lag by capability: days from the first US model trained to the first
    released at each 0.1 ECI between the best release at `since` and the best now."""
    trained = _eci_entity_models("US best", full_window=True, internal=True, trained=True)
    released = _eci_entity_models("US best", full_window=True, internal=False, trained=False)
    lo = max(m['eci_score'] for m in released if m['date'] <= since)
    hi = max(m['eci_score'] for m in released)

    def first(models, x):
        return min(m['date'] for m in models if m['eci_score'] >= x)
    return [(first(released, x) - first(trained, x)).days for x in np.arange(lo + 0.1, hi, 0.1)]


def _rl_median(days):
    return float(np.median(days)) if days else float('nan')
