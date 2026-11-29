"""Measure how China's crossing (Pacing, no pacing) moves with the Takeoff
scale-dependent share at its median and 80% edges, and with --write rewrite
`_PC_SCALE_SENS_AT` in tracker/models/pacing.py. About 10 minutes at production
samples: run as `cpu-slots --slots 3 -- python scale_sens.py --write`.
"""
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(HERE, "visualize_projection.py")
SRC = os.path.join(HERE, "tracker", "models", "pacing.py")
SHARES = (22, 50, 78)
LINE = re.compile(r"^_PC_SCALE_SENS_AT = \{.*\}$", re.M)


def phrase(value, delta):
    """The card's value and delta as the help text's phrase."""
    if value.startswith("After "):
        share, year = re.match(r"(\d+%) of samples by (\d{4})", delta).groups()
        return f"by end-{year} in {share} of samples"
    return f"at a median of {value}"


def card(share):
    os.environ.setdefault("_VP_SAMPLES", "2000")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=900)
    at.query_params["tab"] = "pacing"
    at.session_state["tk_scale_dependent"] = float(share)
    at.run()
    if at.exception:
        raise RuntimeError(f"share {share}: {at.exception[0].value}")
    m = next(m for m in at.metric if "(no pacing)" in str(m.label))
    return phrase(str(m.value), str(m.delta))


def line(found, when):
    at = {"measured": when, **found}
    return "_PC_SCALE_SENS_AT = {" + ", ".join(
        f"{k!r}: {v!r}" if isinstance(k, str) else f"{k}: {v!r}" for k, v in at.items()) + "}"


def main():
    with ProcessPoolExecutor(len(SHARES)) as pool:
        found = dict(zip(SHARES, pool.map(card, SHARES)))
    new = line(found, f"{datetime.now():%b %Y}").replace("'", '"')
    print(new)
    if "--write" in sys.argv:
        src = open(SRC).read()
        assert len(LINE.findall(src)) == 1, "expected one _PC_SCALE_SENS_AT line"
        open(SRC, "w").write(LINE.sub(new, src))
        print("wrote", SRC)


if __name__ == "__main__":
    main()
