"""The numbers `TAKEOFF_MODEL.md` quotes from the model match what the model computes
(`check_takeoff_numbers.py`, `tracker/models/takeoff_numbers.py`).

    pytest test_takeoff_numbers.py -v -n0
    _TK_NUMBERS_FULL=1 pytest test_takeoff_numbers.py -k ablation -n0   # also the 33 ablation runs, over a minute
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from check_takeoff_numbers import DOC, TABLE, doc_stale, doc_tags

HERE = Path(__file__).resolve().parent


def _table():
    return json.loads(Path(TABLE).read_text())["numbers"]


def _check(*args):
    """Run the checker in its own process, at the suite's sample count: the table's
    numbers are computed at production samples whatever `_VP_SAMPLES` says."""
    env = {**os.environ, "_VP_SAMPLES": "400", "NUMBA_NUM_THREADS": "1"}
    return subprocess.run([sys.executable, str(HERE / "check_takeoff_numbers.py"), *args],
                          capture_output=True, text=True, env=env, cwd=HERE)


# ── TAKEOFF_MODEL.md ─────────────────────────────────────────────────────────────

def test_every_doc_tag_holds_the_tables_value():
    stale = doc_stale(Path(DOC).read_text(), _table())
    assert not stale, (
        "TAKEOFF_MODEL.md disagrees with takeoff_numbers.json (name, doc, table): "
        f"{stale}. Refresh with: python check_takeoff_numbers.py --write")


def test_doc_tags_are_found_and_rewritten_in_place():
    from check_takeoff_numbers import doc_rewrite
    text = "r is <!--=d.returns-->9<!--/--> and <!--=nope-->7<!--/-->, <!--=cut"
    assert doc_tags(text) == [("d.returns", "9"), ("nope", "7")]
    assert doc_stale(text, {"d.returns": "1"}) == [
        ("d.returns", "9", "1"), ("nope", "7", None), ("<!--=", "1 unclosed", None)]
    assert doc_rewrite(text, {"d.returns": "1"}) == (
        "r is <!--=d.returns-->1<!--/--> and <!--=nope-->7<!--/-->, <!--=cut")


def test_table_matches_the_model_at_any_sample_count():
    """Defaults, fits, evidence and the default run, recomputed as of the table's day
    with `_VP_SAMPLES=400` in the environment; also that `live()` draws nothing."""
    run = _check("--quick")
    assert run.returncode == 0, run.stdout + run.stderr


@pytest.mark.skipif(not os.environ.get("_TK_NUMBERS_FULL"),
                    reason="33 ablation runs, over a minute: set _TK_NUMBERS_FULL=1")
def test_ablation_numbers_match_the_model():
    run = _check()
    assert run.returncode == 0, run.stdout + run.stderr
