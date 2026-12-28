"""A process-wide memo of built figures, keyed on the code and inputs that built them."""

import hashlib
import pickle
import threading

import numpy as np
import streamlit as st

import takeoff_model as takeoff

from tracker.dates import _today
from tracker.today_forward import _today_fwd_on


# Built figures by input, shared across reruns and sessions (module globals
# reset every rerun, so the store lives on `takeoff_model`, like the RNG lock).
_FIG_MEMO = takeoff.__dict__.setdefault("_vp_fig_memo", {})
_FIG_MEMO_LOCK = takeoff.__dict__.setdefault("_vp_fig_memo_lock", threading.Lock())
_FIG_MEMO_MAX = 64

# Settings a builder reaches through shared helpers (the ECI dating), keyed.
_FIG_MEMO_STATE = ("us_ship_lag", "cn_ship_lag", "dc_us_model_lag", "_eci_internal_on", "_eci_trained_on",
                   "cn_export_law")


def _code_key(code):
    """A code object's bytecode, names and constants, nested code included:
    the same source gives the same key on every rerun."""
    return (code.co_code, code.co_names, tuple(
        _code_key(c) if hasattr(c, "co_code") else c for c in code.co_consts))


def _closure_parts(fn, seen=None):
    """`fn`'s code and the values it closes over, a nested function's own
    parts spliced in."""
    seen = seen if seen is not None else set()
    seen.add(id(fn))
    parts = [_code_key(fn.__code__)]
    for cell in fn.__closure__ or ():
        v = cell.cell_contents
        if hasattr(v, "__code__"):
            if id(v) not in seen:
                parts += _closure_parts(v, seen)
        else:
            parts.append(v)
    return parts


def _fig_memo(build):
    """`build()`'s figure, built once per input. Plotly's construction is most
    of a warm rerun's evidence half. The key is `build`'s code, every value
    it closes over, today, the today-forward toggle, `_FIG_MEMO_STATE` and
    numpy's global state, so `build` may reach no other session state, even
    through a helper; a draw inside it is replayed by
    restoring the state it left (`TestFigMemo`). Callers must not change the
    returned figure."""
    # Each value pickled on its own: one pickle of them all would encode
    # which of them share objects, which differs between a cache hit and miss.
    try:
        key = hashlib.sha1(b"".join(
            hashlib.sha1(pickle.dumps(part, protocol=5)).digest()
            for part in [_today(), _today_fwd_on(), np.random.get_state(),
                         [st.session_state.get(k) for k in _FIG_MEMO_STATE],
                         *_closure_parts(build)])).digest()
    except (pickle.PicklingError, TypeError, AttributeError):
        return build()
    with _FIG_MEMO_LOCK:
        hit = _FIG_MEMO.get(key)
    if hit is not None:
        np.random.set_state(hit[1])
        return hit[0]
    fig = build()
    with _FIG_MEMO_LOCK:
        if len(_FIG_MEMO) >= _FIG_MEMO_MAX:
            _FIG_MEMO.pop(next(iter(_FIG_MEMO)))
        _FIG_MEMO[key] = (fig, np.random.get_state())
    return fig
