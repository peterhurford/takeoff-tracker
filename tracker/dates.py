"""Date helpers: today at midnight, month arithmetic, short date labels."""

from datetime import datetime, timedelta

import numpy as np


def _fmt_day(d):
    return f"{d:%b} {d.day}, {d.year}"


def _today():
    return datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)


_MONTHS = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec"


def _as_datetime(x):
    if isinstance(x, datetime):
        return x
    if isinstance(x, np.datetime64):
        return x.astype('datetime64[s]').astype(datetime)
    if isinstance(x, str):
        for fmt in ('%Y-%m-%d', '%Y-%m-%dT%H:%M:%S', '%Y-%m-%d %H:%M:%S'):
            try:
                return datetime.strptime(x[:19], fmt)
            except ValueError:
                continue
    return None


def _pc_add_months(d, months):
    """`d` plus whole calendar months, day clamped to the target month.

    The phase date boxes label their positions with the resulting date, so the
    steps have to be exactly one month apart and never repeat a label — a
    30.44-day step cannot promise that.
    """
    m = d.month - 1 + int(months)
    y, m = d.year + m // 12, m % 12 + 1
    last = (datetime(y + m // 12, m % 12 + 1, 1) - timedelta(days=1)).day
    return d.replace(year=y, month=m, day=min(d.day, last))
