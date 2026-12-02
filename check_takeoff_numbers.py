"""Check, or with --write refresh, the numbers `TAKEOFF_MODEL.md` and the Takeoff
tab's help texts quote from the model.

`tracker/models/takeoff_numbers.py` computes each number by name; `takeoff_numbers.json`
holds them as of the day they were computed; the doc carries each as
`<!--=name-->value<!--/-->`. The check recomputes at production samples with the clock held
at that day and fails on any difference, in the table or the doc. About half a minute:

    cpu-slots --slots 2 -- python check_takeoff_numbers.py          # check
    cpu-slots --slots 2 -- python check_takeoff_numbers.py --write  # recompute at today, rewrite both
    python check_takeoff_numbers.py --quick                         # skip the ablation runs (~3 s)
    python check_takeoff_numbers.py --doc                           # fill the doc's tags from the table, no run
"""
import copyreg
import datetime as _dt
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DOC = os.path.join(HERE, "TAKEOFF_MODEL.md")
TABLE = os.path.join(HERE, "takeoff_numbers.json")
TAG = re.compile(r"<!--=([\w.]+)-->([^<]*)<!--/-->")


def doc_tags(text):
    """[(name, value)] for every tagged number in the doc's text."""
    return TAG.findall(text)


def doc_stale(text, numbers):
    """[(name, the doc's value, the table's or None)] where the doc disagrees, and
    one ("<!--=", count, None) entry when an opening mark is not a whole tag."""
    stale = [(name, value, numbers.get(name)) for name, value in doc_tags(text)
             if numbers.get(name) != value]
    broken = text.count("<!--=") - len(doc_tags(text))
    return stale + ([("<!--=", f"{broken} unclosed", None)] if broken else [])


def doc_rewrite(text, numbers):
    """The doc with every tag's value replaced by the table's; an unknown name stays."""
    return TAG.sub(lambda m: f"<!--={m[1]}-->{numbers.get(m[1], m[2])}<!--/-->", text)


_DATETIME = _dt.datetime


def _plain_datetime(*args):
    return _DATETIME(*args)


def hold_clock(day):
    """Make `datetime.now()` read noon of `day` in every module imported after this.
    The stand-in builds plain datetimes, pickled through `_plain_datetime` since
    pickle would look the class up by name and find the stand-in."""
    real = _DATETIME
    copyreg.pickle(real, lambda d: (_plain_datetime, (
        d.year, d.month, d.day, d.hour, d.minute, d.second, d.microsecond, d.tzinfo)))

    class _Meta(type):
        def __instancecheck__(cls, obj):
            return isinstance(obj, real)

    class Held(real, metaclass=_Meta):
        def __new__(cls, *args, **kwargs):
            return real(*args, **kwargs)

        @classmethod
        def now(cls, tz=None):
            return real(day.year, day.month, day.day, 12, tzinfo=tz)

        @classmethod
        def today(cls):
            return cls.now()

    _dt.datetime = Held


def compute(day, quick):
    """{name: text} at production samples as of `day`. Sets up the process, so
    call it once, before anything imports `tracker`."""
    assert "tracker" not in sys.modules
    os.environ.pop("_VP_SAMPLES", None)      # config's production default
    os.environ["_VP_TESTING"] = "1"
    import streamlit  # noqa: F401  (imported on the real clock)
    import logging
    import warnings
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    hold_clock(day)
    sys.path.insert(0, HERE)
    from tracker import run_state
    from tracker.dates import _today
    from tracker.models import takeoff_numbers as tn
    run_state.begin()
    today = _today()
    assert today.date() == day, (today, day)
    import numpy as np
    stream = np.random.get_state()[1].tobytes()
    tn.live()
    assert np.random.get_state()[1].tobytes() == stream, "live() drew a random number"
    out = {"as_of": day.isoformat(), **tn.quick(today)}
    if not quick:
        out.update(tn.ablations(today))
    return out


def main(argv):
    write, quick = "--write" in argv, "--quick" in argv
    if write and quick:
        sys.exit("--write recomputes everything; drop --quick")
    table = {}
    if os.path.exists(TABLE):
        with open(TABLE) as f:
            table = json.load(f)["numbers"]
    if "--doc" in argv:
        with open(DOC) as f:
            doc = doc_rewrite(f.read(), table)
        with open(DOC, "w") as f:
            f.write(doc)
        left = doc_stale(doc, table)
        if left:
            sys.exit("TAKEOFF_MODEL.md tags the table lacks: " + ", ".join(n for n, _v, _t in left))
        print(f"{len(doc_tags(doc))} doc tags filled from the table of {table['as_of']}")
        return
    day = (_dt.date.today() if write or not table
           else _dt.date.fromisoformat(table["as_of"]))
    got = compute(day, quick)
    with open(DOC) as f:
        doc = f.read()
    if write:
        with open(TABLE, "w") as f:
            json.dump({"numbers": dict(sorted(got.items()))}, f, indent=1)
            f.write("\n")
        with open(DOC, "w") as f:
            f.write(doc_rewrite(doc, got))
        missing = sorted({n for n, _v in doc_tags(doc) if n not in got})
        changed = sorted(n for n in got if table.get(n) != got[n])
        print(f"wrote {len(got)} numbers as of {day}; {len(changed)} changed: "
              + ", ".join(f"{n} {table.get(n)} -> {got[n]}" for n in changed))
        if missing:
            sys.exit("TAKEOFF_MODEL.md tags names nothing computes: " + ", ".join(missing))
        return
    stale = [f"{n}: table {table.get(n)}, model {v}" for n, v in sorted(got.items())
             if table.get(n) != v]
    if not quick:
        stale += [f"{n}: in the table, no longer computed" for n in sorted(set(table) - set(got))]
    stale += [f"TAKEOFF_MODEL.md {n}: doc {v}, table {t}" for n, v, t in doc_stale(doc, table)]
    if stale:
        print("\n".join(stale))
        sys.exit(f"{len(stale)} stale; refresh with: python check_takeoff_numbers.py --write")
    print(f"{len(got)} numbers match the table of {day}; "
          f"{len(doc_tags(doc))} doc tags match")


if __name__ == "__main__":
    main(sys.argv[1:])
