"""AECI points: METR's (`metr_aeci.csv`) and Anthropic's own (`anthropic_aeci.csv`); and
OpenAI's OECI (`openai_oeci.csv`)."""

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


def load_anthropic_aeci():
    """Anthropic's AECI points, exact (`anthropic_aeci.csv`; source in its header)."""
    with data_path('anthropic_aeci.csv').open() as f:
        return [{'lab': r['lab'], 'model': r['model'],
                 'date': datetime.strptime(r['date'], '%Y-%m-%d'),
                 'aeci': float(r['aeci']), 'kind': r['kind'],
                 'epoch_model': r['epoch_model'] or None, 'metr_model': r['metr_model'] or None,
                 'released_as': r['released_as'] or None,
                 'internal_name': r['internal_name'] or None,
                 'released': (datetime.strptime(r['released'], '%Y-%m-%d')
                              if r['released'] else None)}
                for r in csv.DictReader(line for line in f if not line.startswith('#'))]


def load_openai_oeci():
    """OpenAI's OECI v1.3 points (`openai_oeci.csv`; source in its header)."""
    with data_path('openai_oeci.csv').open() as f:
        return [{'model': r['model'], 'date': datetime.strptime(r['date'], '%Y-%m-%d'),
                 'oeci': float(r['oeci']), 'source': r['source'],
                 'epoch_model': r['epoch_model'] or None}
                for r in csv.DictReader(line for line in f if not line.startswith('#'))]


def load_openai_oeci_internal():
    """OpenAI's seven internal models on OECI (`openai_oeci_internal.csv`; source in its header)."""
    with data_path('openai_oeci_internal.csv').open() as f:
        return [{'model': r['model'], 'date': datetime.strptime(r['date'], '%Y-%m-%d'),
                 'oeci': float(r['oeci'])}
                for r in csv.DictReader(line for line in f if not line.startswith('#'))]


def load_openai_internal_dates():
    """First internal deployment of OpenAI's public models (`openai_internal_dates.csv`)."""
    with data_path('openai_internal_dates.csv').open() as f:
        return [{'model': r['model'], 'date': datetime.strptime(r['date'], '%Y-%m-%d'),
                 'epoch_model': r['epoch_model'] or None}
                for r in csv.DictReader(line for line in f if not line.startswith('#'))]


def load_openai_oeci_public():
    """Every lab's public models on OECI v1.3.1 (`openai_oeci_public.csv`; source in its header)."""
    with data_path('openai_oeci_public.csv').open() as f:
        return [{'lab': r['lab'], 'model': r['model'],
                 'date': datetime.strptime(r['date'], '%Y-%m-%d'),
                 'oeci': float(r['oeci']), 'epoch_model': r['epoch_model'] or None}
                for r in csv.DictReader(line for line in f if not line.startswith('#'))]
