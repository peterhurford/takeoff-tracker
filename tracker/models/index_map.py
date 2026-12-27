"""Epoch's ECI, OpenAI's OECI and Anthropic's AECI mapped to each other on the models they share.
Display only: internal models reach the forecast through `_metr_on_eci` and `_oeci_internal_on_eci`."""

from datetime import datetime

import numpy as np

from tracker.data.aeci import (
    load_anthropic_aeci, load_openai_oeci_internal, load_openai_oeci_public,
)
from tracker.data.eci import _eci_rows_by_version
from tracker.models.rsi_evidence import _t80


# The indexes agree on older models and spread from 2025, as `_METR_GAP_FROM`.
_IDX_FROM = datetime(2025, 1, 1)
_IDX_NAMES = {'eci': "Epoch's ECI", 'oeci': "OpenAI's OECI", 'aeci': "Anthropic's AECI"}
# (x, y), the direct pairing first.
_IDX_PAIRS = (('aeci', 'oeci'), ('aeci', 'eci'), ('oeci', 'eci'))


def _idx_models():
    """The models Epoch scores, released from `_IDX_FROM`, that OECI or AECI
    also scores: [{'model', 'lab', 'date', 'eci', 'oeci', 'aeci'}], a missing
    index None. AECI is Anthropic's own chart, never METR's older fit."""
    oeci = {r['epoch_model']: r for r in load_openai_oeci_public() if r['epoch_model']}
    aeci = {r['epoch_model']: r for r in load_anthropic_aeci() if r['epoch_model']}
    out = []
    for m in _eci_rows_by_version():
        o, a = oeci.get(m['version']), aeci.get(m['version'])
        if m['date'] >= _IDX_FROM and (o or a):
            out.append({'model': m['version'], 'lab': (o or a)['lab'], 'date': m['date'],
                        'eci': m['eci'], 'oeci': o and o['oeci'], 'aeci': a and a['aeci']})
    return sorted(out, key=lambda r: r['date'])


def _idx_fit(models, x, y):
    """`y` on `x` over the models with both: one slope and a level for each
    lab, since each index rates its own lab's models higher. {'slope',
    'level' {lab: intercept}, 'sd' (residual), 'n' {lab: count}, 'offset'
    (OpenAI's level less Anthropic's), 'offset_half' (80%), 'cov', 'dof'}."""
    pts = [m for m in models if m[x] is not None and m[y] is not None]
    labs = sorted({m['lab'] for m in pts})
    design = np.array([[m[x]] + [float(m['lab'] == lab) for lab in labs] for m in pts])
    obs = np.array([m[y] for m in pts])
    beta = np.linalg.lstsq(design, obs, rcond=None)[0]
    dof = len(pts) - len(beta)
    sd = float(np.sqrt(((obs - design @ beta) ** 2).sum() / dof))
    cov = sd ** 2 * np.linalg.inv(design.T @ design)
    d = np.array([0.0] + [(lab == 'OpenAI') - float(lab == 'Anthropic') for lab in labs])
    return {'x': x, 'y': y, 'slope': float(beta[0]),
            'level': {lab: float(b) for lab, b in zip(labs, beta[1:])}, 'sd': sd,
            'n': {lab: sum(m['lab'] == lab for m in pts) for lab in labs},
            'offset': float(d @ beta), 'offset_half': float(_t80(dof) * np.sqrt(d @ cov @ d)),
            'cov': cov, 'dof': dof}


def _idx_predict(fit, lab, value):
    """(estimate, 80% half-width) for a new model of `lab` scoring `value`."""
    v = np.array([value] + [float(k == lab) for k in fit['level']])
    return (fit['slope'] * value + fit['level'][lab],
            float(_t80(fit['dof']) * np.sqrt(fit['sd'] ** 2 + v @ fit['cov'] @ v)))


def _idx_routes(models):
    """AECI to OECI two ways, each model predicted by fits that leave it out:
    [(model, OECI, direct, through Epoch's ECI)]."""
    out = []
    for m in models:
        if m['aeci'] is None or m['oeci'] is None:
            continue
        rest = [r for r in models if r is not m]
        direct = _idx_predict(_idx_fit(rest, 'aeci', 'oeci'), m['lab'], m['aeci'])[0]
        eci = _idx_predict(_idx_fit(rest, 'aeci', 'eci'), m['lab'], m['aeci'])[0]
        out.append((m['model'], m['oeci'], direct,
                    _idx_predict(_idx_fit(rest, 'eci', 'oeci'), m['lab'], eci)[0]))
    return out


def _idx_best(models):
    """Each lab's highest-scoring model on its own index, internal or not, on
    all three: [{'lab', 'model', 'eci', 'oeci', 'aeci'}], each score a
    (value, 80% half-width), half-width None where the index scores it."""
    own = {
        'Anthropic': ('aeci', [(r['aeci'], r['model'], r['epoch_model'])
                               for r in load_anthropic_aeci() if r['lab'] == 'Anthropic']),
        'OpenAI': ('oeci', [(r['oeci'], r['model'], r['epoch_model'])
                            for r in load_openai_oeci_public() if r['lab'] == 'OpenAI']
                   + [(r['oeci'], r['model'], None) for r in load_openai_oeci_internal()]),
    }
    out = []
    for lab, (x, rows) in own.items():
        score, name, epoch = max(rows, key=lambda r: r[0])
        known = next((m for m in models if m['model'] == epoch), {})
        out.append({'lab': lab, 'model': name, **{
            y: (score, None) if y == x else (known[y], None) if known.get(y) is not None
            else _idx_predict(_idx_fit(models, x, y), lab, score) for y in _IDX_NAMES}})
    return out
