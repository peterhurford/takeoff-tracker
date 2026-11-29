"""Refit the ECI -> METR horizon conversion (`_ECI_METR_FIT` in
tracker/models/eci_metr.py) on the models both sources score. Prints the old and
new fit; `--write` rewrites the line. Run after a METR or ECI refresh."""
import logging
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "tracker", "models", "eci_metr.py")
LINE = re.compile(r"^_ECI_METR_FIT = \{.*\}$", re.M)


def main():
    os.environ["_VP_TESTING"] = "1"
    logging.disable(logging.WARNING)
    sys.path.insert(0, HERE)
    import visualize_projection  # noqa: F401  (loads the app's package)
    from tracker import datasets
    from tracker.models import eci_metr
    new = eci_metr._eci_metr_fit()
    print("old:", eci_metr._ECI_METR_FIT)
    print("new:", new)
    for level, (a, b, sd, n) in new.items():
        print(f"  {level}: {1 / b:.2f} ECI points per doubling, residual {sd:.2f} doublings, "
              f"{n} models; 174h at ECI {(math.log2(174 * 60) - a) / b:.1f}")
    unmatched = [m["name"] for m in datasets.metr_all() if m["suite"] != "th11_only"
                 and m["name"] not in {p[0]["name"] for p in eci_metr._eci_metr_pairs()}
                 and m["name"] not in eci_metr._METR_ECI_UNSCORED]
    if unmatched:
        print("METR models with no ECI match (add to _METR_ECI_ALIASES, or to _METR_ECI_UNSCORED if Epoch has no score):",
              ", ".join(unmatched))
    if "--write" in sys.argv:
        with open(SRC) as f:
            src = f.read()
        src, n = LINE.subn(f"_ECI_METR_FIT = {new!r}", src)
        assert n == 1, "expected one _ECI_METR_FIT line"
        with open(SRC, "w") as f:
            f.write(src)
        print("wrote", SRC)


if __name__ == "__main__":
    main()
