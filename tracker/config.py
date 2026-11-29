"""App-wide constants: the Monte Carlo sample count, the projection disclaimer, the rerun seed."""

import os
from pathlib import Path


# The data files sit at the repo root, beside visualize_projection.py.
DATA_DIR = Path(__file__).resolve().parent.parent


def data_path(name):
    """The path of the data file `name`."""
    return DATA_DIR / name


PROJ_DISCLAIMER = " These are projections assuming current progress continues, they are not forecasts - forecasts would involve some chance of larger-scale trend changes."

# Trajectories drawn per fan chart. Every tab samples this many paths, and that
# sampling is most of what a render costs — so the test suite turns it down via
# _VP_SAMPLES. Nothing the tests assert on depends on the count (the CI defaults
# they check come from the OLS fits, which are deterministic), so a smaller
# seeded sample is only a noisier version of the same picture. The default
# trades load time for smooth band edges, which are percentiles: look at a fan
# chart before lowering it further.
N_SAMPLES = int(os.environ.get("_VP_SAMPLES", "2000"))


# Every rerun draws its Monte Carlo from this seed, so the same settings give
# the same numbers (toggle a box off and on and nothing moves). Takeoff then
# reseeds from its own *Random seed*. No cached function draws unseeded, so a
# cache hit cannot shift the stream.
_APP_SEED = 0
