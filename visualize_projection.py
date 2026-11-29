"""AI Capability Projections, a Streamlit app: `streamlit run visualize_projection.py`.

Streamlit re-executes this file on every rerun; the app itself is the `tracker`
package (`tracker/app.py`). Imported modules stay loaded between runs and between
visitors, and some of what they build at import comes from the data files and
today's date (the tabs' defaults), so the package is reloaded whenever the code, a
data file or the date changes (`test_live_process.py`).
"""

import datetime
import hashlib
import importlib
import os
import sys
import threading
import types
import warnings
from pathlib import Path

# Imported eagerly, under the import lock: plotly reads pandas from sys.modules
# without importing it, so it can see another session thread's half-finished import.
import pandas  # noqa: F401

import takeoff_model

warnings.filterwarnings('ignore')

_HERE = Path(__file__).resolve().parent
_DATA_FILES = ("*.csv", "*.yaml", "*.json")

# Survives reloads: the inputs the loaded package was built from, the code digest
# the caches were built under, and the lock one reload at a time holds.
_PROCESS = sys.modules.setdefault("_vp_process", types.ModuleType("_vp_process"))
_RELOAD_LOCK = _PROCESS.__dict__.setdefault("reload_lock", threading.Lock())


def _code_digest():
    """A fingerprint of every source file the app runs."""
    files = [_HERE / "visualize_projection.py", _HERE / "takeoff_model.py",
             _HERE / "frontier_thresholds.py", *sorted((_HERE / "tracker").rglob("*.py"))]
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()


def _inputs(code):
    """What the package's import-time values depend on: code, data files, the date."""
    data = tuple((p.name, p.stat().st_mtime_ns)
                 for pattern in _DATA_FILES for p in sorted(_HERE.glob(pattern)))
    return code, data, datetime.date.today()


# Under the lock, so a visitor never imports half of a package another is
# replacing. A run already under way keeps the modules it started with.
with _RELOAD_LOCK:
    _code = _code_digest()
    # Streamlit may keep an older takeoff_model imported; reloading it in place
    # keeps the module object every importer holds.
    if takeoff_model.SOURCE_DIGEST != hashlib.sha256(
            Path(takeoff_model.__file__).read_bytes()).hexdigest():
        importlib.reload(takeoff_model)
    _now = _inputs(_code)
    if getattr(_PROCESS, "inputs", _now) != _now:
        for _name in [m for m in sys.modules if m == "tracker" or m.startswith("tracker.")]:
            del sys.modules[_name]
    _PROCESS.inputs = _now
    import tracker.app

if not os.environ.get("_VP_TESTING"):
    tracker.app.run(_code, _PROCESS)
