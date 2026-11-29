"""METR-Horizon-v1.1 data (`benchmark_results_1_1.yaml`)."""

from datetime import datetime
import csv
import os

import numpy as np
import streamlit as st
import yaml

from tracker.config import DATA_DIR, data_path


def _yaml_mtime():
    """Cache key for `load_metr_all`: both files it reads."""
    here = DATA_DIR
    return tuple(os.path.getmtime(os.path.join(here, f))
                 for f in ('benchmark_results_1_1.yaml', _METR_COMBINED_FILE))


# METR's Q4 2026 update reran 15 models, GPT-4o on, on TH1.1 pooled with the
# longer TH2 suite. Those models take the pooled values; the rest keep TH1.1's.
_METR_COMBINED_FILE = 'metr_q4_2026_horizons.csv'

# The pooled file's model name -> the yaml key it replaces.
_METR_COMBINED_KEYS = {
    'GPT-4o': 'gpt_4o_inspect', 'o1': 'o1_inspect',
    'GPT-5': 'gpt_5_2025_08_07_inspect',
    'Claude Opus 4.5': 'claude_opus_4_5_inspect',
    'Claude Opus 4.6': 'claude_opus_4_6_inspect', 'GPT-5.4': 'gpt_5_4',
}

# TH1.1's longest task is 30 h, so a model first measured from this date on and
# not rerun on the pooled suite sits at the old suite's ceiling: charted, never
# frontier.
_METR_TH11_TRUSTED_BEFORE = datetime(2026, 1, 1)


def _metr_combined_rows():
    """The pooled-suite models as `load_metr_all` rows (minutes).

    `p50_lo`/`p50_hi` are METR's 95% bounds, as the yaml's are; `*_lo80`/`*_hi80`
    its 80% bounds, which is what a position prior wants (`_metr_pos_ci`). The
    post has no pooled 80%-success series: p80 is p50 scaled by each model's own
    logistic slope (the file's figure 15 rows).
    """
    with data_path(_METR_COMBINED_FILE).open() as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith('#')))
    slope = {r['model']: float(r['logit_slope']) for r in rows if r['figure'] == '15'}
    out = []
    for r in rows:
        if r['figure'] != '10':
            continue
        ratio = np.exp(np.log(4) / slope[r['model']])
        m = {'name': _METR_COMBINED_KEYS.get(r['model'], r['model']),
             'date': datetime.strptime(r['released'], '%Y-%m-%d'),
             'is_sota': r['frontier'] == '1', 'suite': 'combined'}
        for k, col in (('_min', 'horizon_minutes'), ('_lo', 'low_95'), ('_hi', 'high_95'),
                       ('_lo80', 'low_80'), ('_hi80', 'high_80')):
            m['p50' + k] = float(r[col])
            m['p80' + k] = float(r[col]) * ratio
        out.append(m)
    return out


def _metr_pos_ci(m, val_key):
    """(lo, hi) minutes for a position prior on model `m`: METR's 80% bounds
    where the row has them, else its published interval, else the value."""
    stem = val_key[:-4]
    return (m.get(stem + '_lo80') or m.get(stem + '_lo') or m[val_key],
            m.get(stem + '_hi80') or m.get(stem + '_hi') or m[val_key])


@st.cache_data
def load_metr_all(mtime=None):
    """Every METR model, oldest first: the pooled TH1.1 + TH2 values for the
    models METR reran (`suite` 'combined'), TH1.1's for the rest ('th11'), and
    'th11_only' for those past TH1.1's range (`_METR_TH11_TRUSTED_BEFORE`)."""
    yaml_path = data_path('benchmark_results_1_1.yaml')
    with open(yaml_path, 'r') as f:
        raw = yaml.safe_load(f)

    models = []
    for key, result in raw['results'].items():
        metrics = result['metrics']
        p50 = metrics.get('p50_horizon_length', {}).get('estimate')
        p50_lo = metrics.get('p50_horizon_length', {}).get('ci_low')
        p50_hi = metrics.get('p50_horizon_length', {}).get('ci_high')
        p80 = metrics.get('p80_horizon_length', {}).get('estimate')
        p80_lo = metrics.get('p80_horizon_length', {}).get('ci_low')
        p80_hi = metrics.get('p80_horizon_length', {}).get('ci_high')
        is_sota = metrics.get('is_sota', False)
        if p50 is not None:
            rd = result['release_date']
            if isinstance(rd, str):
                rd = datetime.strptime(rd, '%Y-%m-%d')
            else:
                rd = datetime(rd.year, rd.month, rd.day)
            models.append({
                'name': key, 'date': rd,
                'p50_min': p50, 'p50_lo': p50_lo, 'p50_hi': p50_hi,
                'p80_min': p80, 'p80_lo': p80_lo, 'p80_hi': p80_hi,
                'is_sota': is_sota, 'suite': 'th11',
            })

    combined = _metr_combined_rows()
    rerun = {m['name'] for m in combined}
    models = [m for m in models if m['name'] not in rerun] + combined
    for m in models:
        if m['suite'] == 'th11' and m['date'] >= _METR_TH11_TRUSTED_BEFORE:
            m['suite'], m['is_sota'] = 'th11_only', False
    models.sort(key=lambda m: m['date'])
    return models


@st.cache_data
def load_frontier(mtime=None):
    return [m for m in load_metr_all(mtime=mtime) if m['is_sota']]
