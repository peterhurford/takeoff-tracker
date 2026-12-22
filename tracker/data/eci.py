"""Epoch's ECI data (`epoch_capabilities_index.csv`), and `_best_per_date`, the one frontier rule."""

from datetime import datetime
import csv
import os

import numpy as np
import streamlit as st

from tracker.config import data_path
from tracker.data.aeci import load_anthropic_aeci, load_openai_oeci


def _eci_mtime():
    csv_path = data_path('epoch_capabilities_index.csv')
    return os.path.getmtime(csv_path)


def _best_per_date(items, score, date=lambda m: m['date']):
    """One entry per date — the best-scoring — from a date-sorted sequence.

    Same-day releases are one release event for frontier purposes: two that both
    clear the running max would put a vertical pair in the fit, its membership
    set by CSV row order.
    """
    items = list(items)
    out = []
    i = 0
    while i < len(items):
        j = i
        while j < len(items) and date(items[j]) == date(items[i]):
            j += 1
        out.append(max(items[i:j], key=score))
        i = j
    return out


def _mark_eci_frontier(models, score_key, flag='is_frontier'):
    """Flag the running max over date-sorted `models`, one release per date."""
    for m in models:
        m[flag] = False
    max_score = -float('inf')
    for m in _best_per_date(models, lambda m: m[score_key]):
        if m[score_key] > max_score:
            max_score = m[score_key]
            m[flag] = True
    return models


_OECI_EST = " (est. from OECI)"


def _oeci_estimates(valid):
    """OpenAI models Epoch has not scored, dated after every OECI model it has, on
    Epoch's scale: OECI plus the gap (ECI - OECI) of the newest model both score, as
    `_aeci_later_internal` maps AECI. Each drops out once Epoch scores it. Rows in
    `load_eci_frontier`'s shape, named with `_OECI_EST` so every display says so."""
    eci = {m['version']: m['eci_score'] for m in valid}
    rows = load_openai_oeci()
    scored = [r for r in rows if r['epoch_model'] in eci]
    if not scored:
        return []
    anchor = max(scored, key=lambda r: (r['date'], r['oeci']))
    gap = eci[anchor['epoch_model']] - anchor['oeci']
    return [{'version': r['model'], 'name': r['model'],
             'display_name': r['model'] + _OECI_EST, 'date': r['date'],
             'eci_score': round(r['oeci'] + gap, 2), 'organization': 'OpenAI',
             'country': 'United States of America', 'estimated': True}
            for r in rows
            if r['date'] > anchor['date'] and r['model'] not in eci and not r['epoch_model']]


_AECI_EST = " (est. from AECI)"


def _aeci_estimates(valid):
    """Shipped Claude models Epoch has not scored (`released_as` in
    `anthropic_aeci.csv`), on Epoch's scale: the internal snapshot's AECI less the
    newest scored Claude's gap, as `_aeci_later_internal` maps the same row. Each
    drops out once Epoch scores it (`TestAeciEstimates`)."""
    eci = {m['version']: m['eci_score'] for m in valid}
    rows = [r for r in load_anthropic_aeci() if r['lab'] == 'Anthropic']
    scored = [r for r in rows if r['epoch_model'] in eci]
    if not scored:
        return []
    anchor = max(scored, key=lambda r: (r['date'], r['aeci']))
    gap = anchor['aeci'] - eci[anchor['epoch_model']]
    return [{'version': r['released_as'], 'name': r['released_as'],
             'display_name': r['released_as'] + _AECI_EST, 'date': r['released'],
             'eci_score': r['aeci'] - gap, 'organization': 'Anthropic',
             'country': 'United States of America', 'estimated': True}
            for r in rows if r['released_as'] and r['released_as'] not in eci]


@st.cache_data
def load_eci_frontier(mtime=None, country=None, orgs=None, full_window=False):
    csv_path = data_path('epoch_capabilities_index.csv')
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    valid = []
    for r in rows:
        score_str = r.get('ECI Score', '').strip()
        date_str = r.get('Release date', '').strip()
        if not score_str or not date_str:
            continue
        try:
            score = float(score_str)
            date = datetime.strptime(date_str, '%Y-%m-%d')
        except (ValueError, TypeError):
            continue
        valid.append({
            'version': r.get('Model version', ''),
            'name': r.get('Model name', ''),
            'display_name': (r.get('Display name', '') or '').strip() or r.get('Model name', ''),
            'date': date,
            'eci_score': score,
            'organization': r.get('Organization', ''),
            'country': r.get('Country', ''),
            'eci_range': ((float(r['ECI low']), float(r['ECI high']))
                          if r.get('ECI low') and r.get('ECI high') else None),
        })

    valid.extend(_oeci_estimates(valid) + _aeci_estimates(valid))

    # Dedup: keep highest-scoring variant per model name
    best_by_name = {}
    for m in valid:
        name = m['name']
        if name not in best_by_name or m['eci_score'] > best_by_name[name]['eci_score']:
            best_by_name[name] = m
    deduped = sorted(best_by_name.values(), key=lambda m: m['date'])

    # Filter to Claude 3 Opus era onward (Feb 2024+). full_window=True skips
    # the cutoff — required wherever the running frontier is compared against
    # earlier models (the frontier-grade refit), where the cutoff would leave
    # them with no frontier at all.
    if not full_window:
        _cutoff_date = datetime(2024, 2, 29)
        deduped = [m for m in deduped if m['date'] >= _cutoff_date]

    # Optional country filter
    if country:
        deduped = [m for m in deduped if m.get('country') == country]

    # Optional organization filter: keep models whose Organization field
    # contains any of the given substrings (case-insensitive). Handles the
    # comma-joined multi-org strings in the CSV (e.g. "Google DeepMind,Google").
    if orgs:
        _orgs_l = [o.lower() for o in orgs]
        deduped = [m for m in deduped
                   if any(o in m.get('organization', '').lower() for o in _orgs_l)]

    # Frontier detection: running max, one release per date
    _mark_eci_frontier(deduped, 'eci_score')

    return deduped


@st.cache_data
def load_eci_compute(mtime=None):
    """Models that have BOTH an ECI score and a training-compute (FLOP) figure.

    Used by the Data Centers tab's Compute ⟷ ECI section and the China tab to
    regress ECI on log10(training FLOP) and time. Returns a list of dicts sorted by date:
    {date, eci, log10_flop, name, organization, country, is_eci_frontier}.
    The frontier flag is the running-max ECI within this compute-having subset,
    one release per date (`_mark_eci_frontier`).
    No date cutoff — we want every model with both fields for the fit.
    """
    csv_path = data_path('epoch_capabilities_index.csv')
    with open(csv_path, 'r') as f:
        rows = list(csv.DictReader(f))

    out = []
    for r in rows:
        score_str = r.get('ECI Score', '').strip()
        flop_str = (r.get('Training compute (FLOP)', '') or '').strip().replace(',', '')
        date_str = r.get('Release date', '').strip()
        if not score_str or not flop_str or not date_str:
            continue
        try:
            score = float(score_str)
            flop = float(flop_str)
            date = datetime.strptime(date_str, '%Y-%m-%d')
        except (ValueError, TypeError):
            continue
        if flop <= 0:
            continue
        out.append({
            'date': date,
            'eci': score,
            'log10_flop': float(np.log10(flop)),
            'name': (r.get('Display name', '') or '').strip() or r.get('Model name', ''),
            'organization': r.get('Organization', ''),
            'country': r.get('Country', ''),
        })
    out.sort(key=lambda m: m['date'])
    _mark_eci_frontier(out, 'eci', flag='is_eci_frontier')
    return out


def _eci_rows_by_version():
    """Epoch's ECI file as [{'version', 'eci', 'date', 'org'}]."""
    with data_path('epoch_capabilities_index.csv').open() as f:
        return [{'version': r['Model version'], 'eci': float(r['ECI Score']),
                 'date': datetime.strptime(r['Release date'], '%Y-%m-%d'),
                 'org': r['Organization']}
                for r in csv.DictReader(f) if r['ECI Score'] and r['Release date']]
