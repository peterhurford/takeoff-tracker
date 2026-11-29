"""This run's own state: what one script run builds and only that run may read.

Streamlit serves every visitor from one process and keeps the app's modules loaded
between runs, so a module global would be shared by visitors and outlive its run.
What belongs to a run (its datasets, its loading pills, Takeoff's once-per-rerun
memos) lives here instead: `begin()` opens a fresh store at the top of every run,
and the store is per thread, the thread a run executes on
(`test_visitors_at_once_see_what_each_sees_alone`). Code called outside a run, as
the unit tests do, gets a store that lasts until the next `begin()` on its thread.
"""

import threading

_local = threading.local()


def begin():
    """Open a fresh store for the run starting on this thread."""
    _local.store = {}


def get():
    """This run's store, a dict."""
    store = getattr(_local, "store", None)
    if store is None:
        store = _local.store = {}
    return store


def memo(name):
    """This run's dict for the memo `name`."""
    return get().setdefault(("memo", name), {})
