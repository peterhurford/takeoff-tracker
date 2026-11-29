"""METR's AECI points (`metr_aeci.csv`)."""

from datetime import datetime
import csv

from tracker.config import data_path


def load_metr_aeci():
    """METR's AECI points, digitized (`metr_aeci.csv`; method in its header)."""
    with data_path('metr_aeci.csv').open() as f:
        def day(v):
            return datetime.strptime(v, '%Y-%m-%d') if v else None
        return [{'chart': r['chart'], 'model': r['model'],
                 'date': datetime.strptime(r['date'], '%Y-%m-%d'),
                 'aeci': float(r['aeci']), 'kind': r['kind'],
                 'epoch_model': r['epoch_model'] or None,
                 'produced': day(r.get('produced')), 'produced_lo': day(r.get('produced_lo')),
                 'produced_hi': day(r.get('produced_hi'))}
                for r in csv.DictReader(line for line in f if not line.startswith('#'))]
