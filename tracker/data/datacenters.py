"""Epoch Frontier Data Centers (`data_centers.csv`, `data_center_timelines.csv`)."""

from datetime import datetime
import csv
import os

import streamlit as st

from tracker.config import DATA_DIR, data_path


# 2-month training run (2 × 30-day months), used to turn a site's 8-bit OP/s
# throughput into total operations over a two-month run. The 6-month variant
# backs the longer-run capacity metric; it is the same arithmetic with a 3×
# longer window, so its FLOP numbers are exactly 3× the 2-month ones.
_DAYS_2MO = 2 * 30
_SECONDS_2MO = _DAYS_2MO * 24 * 3600
_DAYS_6MO = 6 * 30
_SECONDS_6MO = _DAYS_6MO * 24 * 3600

# Fraction of peak throughput actually realized over a real training run.
_DC_UTILIZATION = 0.3


def _dc_mtime():
    p = data_path('data_center_timelines.csv')
    return os.path.getmtime(p)


def _dc_clean_owner(s):
    """Strip Epoch '#confident'/'#speculative' confidence tags from an owner field."""
    return (s or '').split('#')[0].strip()


# Distinct Epoch labels that are one company for presentation. Applied to the
# derived company label, never to the CSVs.
#
# Google is the load-bearing case: every Google site is Owner="Google", but only
# some also carry Users="Google DeepMind #speculative" and the rest leave Users
# blank, so company_for() (user-first, owner-fallback) split one fleet in two on
# but whether Epoch filled an optional, self-tagged-speculative cell — Lancaster,
# with Users blank, lists the same TPU v5e/v5p/v6e/v7 as the tagged sites. The
# split put Google blue on the smaller of two lines, made the pooled Columbus
# cluster depend on both its Google sites happening to share a tag, and had the
# quarterly table reporting the minority series (2.6x low by 2027Q4). The rest of
# the app already merges them: _cc_lab_for_site() maps owner "Google*" to Google,
# and the ECI tabs substring-match "Google" for the same reason.
_DC_COMPANY_ALIASES = {
    "Google DeepMind": "Google",
}


@st.cache_data
def load_data_centers(mtime=None):
    """Load Epoch's per-data-center capacity timelines plus an owner→company map.

    Returns a list of dicts: {name, company, attributed, country, points:[{date,
    status, h100, it_power, power, perf, cost}, ...]} with points sorted by date. Metric
    values are floats or None when missing. `attributed` is False when the
    company label came from the site-name fallback rather than a recorded user
    or owner.
    """
    base = DATA_DIR

    # Operator (primary user) and owner maps from the data_centers metadata file.
    # We attribute each site to the AI lab operating it (its primary listed user),
    # falling back to the facility owner, then to the site-name token.
    user_by_dc = {}
    users_by_dc = {}
    owner_by_dc = {}
    country_by_dc = {}
    dc_meta_path = os.path.join(base, 'data_centers.csv')
    if os.path.exists(dc_meta_path):
        with open(dc_meta_path, 'r') as f:
            for r in csv.DictReader(f):
                name = (r.get('Name') or '').strip()
                if not name:
                    continue
                owner_by_dc[name] = _dc_clean_owner(r.get('Owner', ''))
                # Users may be a comma-separated list; keep them all (for
                # shared-tenancy attribution) and the primary (first) for the
                # site's single label.
                users = [u for u in (_dc_clean_owner(x) for x in
                                     (r.get('Users', '') or '').split(','))
                         if u]
                users_by_dc[name] = users
                user_by_dc[name] = users[0] if users else ''
                country_by_dc[name] = (r.get('Country') or '').strip()

    def company_for(dc_name):
        label = (user_by_dc.get(dc_name, '')
                 or owner_by_dc.get(dc_name, '')
                 # Fallback for colocation sites with no listed user/owner:
                 # use the first token of the site name (QTS, DayOne, EdgeCore…).
                 or (dc_name.split()[0] if dc_name.split() else dc_name))
        return _DC_COMPANY_ALIASES.get(label, label)

    def attributed_for(dc_name):
        """True when Epoch actually records who uses or owns the site.

        False means company_for() fell through to the site-name token, so the
        label is a landlord read off the building's name and the tenant actually
        training on the hardware is unknown. The charts mark those companies —
        see _dc_unattributed_companies().
        """
        return bool(user_by_dc.get(dc_name, '') or owner_by_dc.get(dc_name, ''))

    def _num(r, key):
        v = (r.get(key, '') or '').strip().replace(',', '')
        if not v:
            return None
        try:
            return float(v)
        except (ValueError, TypeError):
            return None

    series = {}
    with open(os.path.join(base, 'data_center_timelines.csv'), 'r') as f:
        for r in csv.DictReader(f):
            dname = (r.get('Data center') or '').strip()
            ds = (r.get('Date') or '').strip()
            if not dname or not ds:
                continue
            try:
                d = datetime.strptime(ds, '%Y-%m-%d')
            except (ValueError, TypeError):
                continue
            perf = _num(r, 'Performance (8-bit OP/s)')
            # Total 8-bit OPs from a 2-month run at this throughput, derated by
            # realized utilization.
            train_flop = (perf * _SECONDS_2MO * _DC_UTILIZATION
                          if perf is not None else None)
            train_flop_6mo = (perf * _SECONDS_6MO * _DC_UTILIZATION
                              if perf is not None else None)
            series.setdefault(dname, []).append({
                'date': d,
                'status': r.get('Construction status', ''),
                'h100': _num(r, 'H100 equivalents'),
                'it_power': _num(r, 'IT power (MW)'),
                'power': _num(r, 'Power (MW)'),
                'perf': perf,
                'train_flop': train_flop,
                'train_flop_6mo': train_flop_6mo,
                # How many GPT-5-scale (2e25 FLOP) / Mythos-scale (1e27 FLOP)
                # training runs the site's 2-month capacity could produce.
                # Displayed as *time to train one* (kind 'traintime',
                # days = _DAYS_2MO / runs), but stored as runs-per-2mo so that
                # every "largest data center" aggregation in the tab — envelope,
                # per-company max, ranking — stays a plain max. Bigger number =
                # faster site, so the ordering is identical either way.
                'gpt5s': train_flop / 2e25 if train_flop is not None else None,
                'mythos': train_flop / 1e27 if train_flop is not None else None,
                'cost': _num(r, 'Total capital cost (2025 USD billions)'),
            })

    dcs = []
    for name, pts in series.items():
        pts.sort(key=lambda p: p['date'])
        token = name.split()[0] if name.split() else name
        # Raw attribution, for tabs that show who owns the building separately
        # from who trains in it. Both fall through to the site-name token like
        # company_for(); 'tenant' is exactly company_for()'s label.
        operator = owner_by_dc.get(name, '') or token
        # Every listed user, aliased and deduped in Epoch's order — the
        # shared-tenancy attribution ('users' empty when Epoch names none).
        users = []
        for u in users_by_dc.get(name, ()):
            u = _DC_COMPANY_ALIASES.get(u, u)
            if u not in users:
                users.append(u)
        dcs.append({'name': name, 'company': company_for(name),
                    'attributed': attributed_for(name), 'points': pts,
                    'operator': _DC_COMPANY_ALIASES.get(operator, operator),
                    'tenant': company_for(name), 'users': users,
                    'country': country_by_dc.get(name, '')})
    dcs.sort(key=lambda dc: dc['name'])
    return dcs
