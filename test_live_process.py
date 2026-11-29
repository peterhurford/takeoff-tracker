"""The app in a long-lived server process: visitors at once, and a data push.

Streamlit serves every visitor from one process, so what one run leaves in
memory must not leak into another run or outlive the data it came from.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parent
SCRIPT = str(APP_DIR / "visualize_projection.py")
TIMEOUT = 600
_CLOCK = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6}")


def _norm(x):
    """`x` without element ids and wall-clock timestamps, with chart specs parsed."""
    if isinstance(x, str):
        if x[:1] in "{[":
            try:
                return _norm(json.loads(x))
            except ValueError:
                pass
        return _CLOCK.sub("<clock>", x)
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, float)) and x > 1e12 and x % 1000:
        return "<clock-ms>"       # epoch ms from the clock, not a dated point
    if isinstance(x, dict):
        return {k: _norm(v) for k, v in x.items() if k not in ("id", "uuid")}
    if isinstance(x, list):
        return [_norm(v) for v in x]
    return x


def _page(at):
    """Every rendered element of `at`, normalised."""
    from google.protobuf.json_format import MessageToDict
    out = []

    def walk(node):
        if getattr(node, "proto", None) is not None:
            out.append([type(node).__name__, MessageToDict(node.proto)])
        for ch in (getattr(node, "children", {}) or {}).values():
            walk(ch)
    walk(at._tree)
    return _norm(out)


def _run(script, params):
    at = AppTest.from_file(script, default_timeout=TIMEOUT)
    for k, v in params.items():
        at.query_params[k] = v
    at.run()
    assert not list(at.exception), (params, list(at.exception)[0])
    return _page(at)


def test_visitors_at_once_see_what_each_sees_alone():
    """Four sessions on tabs that share Takeoff's runs, two of them on the same
    tab with different seeds, drawn at once, each match their solo page."""
    visits = [{"tab": "takeoff"}, {"tab": "takeoff", "tk_seed": "7"},
              {"tab": "pacing"}, {"tab": "china"}]
    alone = [_run(SCRIPT, v) for v in visits]
    together = [None] * len(visits)
    errors = []

    def visit(i):
        try:
            together[i] = _run(SCRIPT, visits[i])
        except BaseException as e:       # surfaced below, not lost in the thread
            errors.append((visits[i], e))
    threads = [threading.Thread(target=visit, args=(i,)) for i in range(len(visits))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    for v, a, b in zip(visits, alone, together):
        assert a == b, v


# ── A data push: the CSV changes under a running process ────────────────

_PUSH_TABS = ({"tab": "eci"}, {"tab": "takeoff"})


def _edit_eci(app_dir):
    """Raise the top non-Anthropic model's ECI score a point, moving the CSV's mtime on."""
    import csv
    import io
    path = app_dir / "epoch_capabilities_index.csv"
    lines = path.read_text().splitlines(keepends=True)
    rows = list(csv.DictReader(io.StringIO("".join(lines))))
    top = max((i for i, r in enumerate(rows) if r["Organization"] != "Anthropic"),
              key=lambda i: float(rows[i]["ECI Score"] or 0))
    old = rows[top]["ECI Score"]       # one line per row: no field spans lines
    lines[top + 1] = lines[top + 1].replace(f",{old},", f",{float(old) + 1:.2f},", 1)
    path.write_text("".join(lines))
    st = path.stat()
    os.utime(path, (st.st_atime + 10, st.st_mtime + 10))


def _child(app_dir, mode, out):
    """Run in a fresh process: `mode` 'push' draws the tabs, changes the data,
    then draws them again in the same process; 'fresh' only draws them."""
    os.environ.setdefault("_VP_SAMPLES", "400")
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    script = str(Path(app_dir) / "visualize_projection.py")
    pages = {}
    if mode == "push":
        pages["before"] = [_run(script, t) for t in _PUSH_TABS]
        _edit_eci(Path(app_dir))
    pages["after"] = [_run(script, t) for t in _PUSH_TABS]
    Path(out).write_text(json.dumps(pages))


def _copy_app(dest):
    for p in APP_DIR.iterdir():
        if p.name.startswith((".git", "__pycache__", ".claude", ".pytest")) or p.name == "checkpoints":
            continue
        if p.is_dir():
            shutil.copytree(p, dest / p.name, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(p, dest / p.name)


def _in_child(app_dir, mode, out):
    subprocess.run([sys.executable, __file__, str(app_dir), mode, str(out)],
                   check=True, cwd=app_dir, timeout=TIMEOUT)
    return json.loads(Path(out).read_text())


def test_a_data_push_shows_on_the_next_run_as_in_a_fresh_process(tmp_path):
    """After the ECI CSV changes under a running process, the next run draws
    exactly what a process started on the new data draws, defaults included."""
    pushed, fresh = tmp_path / "pushed", tmp_path / "fresh"
    pushed.mkdir()
    fresh.mkdir()
    _copy_app(pushed)
    _copy_app(fresh)
    _edit_eci(fresh)
    a = _in_child(pushed, "push", tmp_path / "push.json")
    b = _in_child(fresh, "fresh", tmp_path / "fresh.json")
    assert a["before"] != a["after"]       # the edit reaches the page at all
    for tab, x, y in zip(_PUSH_TABS, a["after"], b["after"]):
        assert x == y, tab


if __name__ == "__main__":
    os.chdir(sys.argv[1])
    sys.path.insert(0, sys.argv[1])
    _child(*sys.argv[1:4])
