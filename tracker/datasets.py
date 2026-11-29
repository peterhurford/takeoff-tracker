"""This run's datasets: every loader read once per run, the way the tabs see them.

Each loader is `st.cache_data`, which hands every call its own copy, so a run may
edit the rows it was given without reaching another run. The copy is taken on a
run's first read and kept in its store (`run_state`).
"""

from tracker import run_state
from tracker.data.datacenters import _dc_mtime, load_data_centers
from tracker.data.eci import _eci_mtime, load_eci_frontier
from tracker.data.metr import _yaml_mtime, load_metr_all
from tracker.data.rli import load_rli_data
from tracker.data.rsi import load_rsi_data, load_rsi_direction
from tracker.data.ukcyber import _ukc_mtime, load_ukcyber
from tracker.fmt import pretty


def _load():
    d = {}
    d["metr_all"] = load_metr_all(mtime=_yaml_mtime())
    d["frontier_all"] = [m for m in d["metr_all"] if m['is_sota']]
    d["gpt4o_idx"] = next((i for i, m in enumerate(d["frontier_all"])
                           if m['name'] == 'gpt_4o_inspect'), 0)
    d["frontier_names"] = [pretty(m['name']) for m in d["frontier_all"]]
    d["eci_all"] = load_eci_frontier(mtime=_eci_mtime())
    d["eci_frontier_all"] = [m for m in d["eci_all"] if m['is_frontier']]
    d["rli_all"] = load_rli_data()
    d["rli_frontier_all"] = [m for m in d["rli_all"] if m['is_frontier']]
    d["rli_frontier_names"] = [m['name'] for m in d["rli_frontier_all"]]
    d["rsi_all"] = load_rsi_data()
    d["rsi_frontier_all"] = [m for m in d["rsi_all"] if m['is_frontier']]
    d["rsi_dir_all"] = load_rsi_direction()
    d["rsi_dir_frontier_all"] = [r for r in d["rsi_dir_all"] if r['is_frontier']]
    d["dc_all"] = load_data_centers(mtime=_dc_mtime())
    d["ukc_all"] = load_ukcyber(mtime=_ukc_mtime())
    d["ukc_frontier_all"] = [m for m in d["ukc_all"] if m['is_frontier']]
    d["ukc_frontier_names"] = [m['name'] for m in d["ukc_frontier_all"]]
    return d


def load():
    """Read every dataset for this run, if it has not already."""
    store = run_state.get()
    if "datasets" not in store:
        store["datasets"] = _load()
    return store["datasets"]


def metr_all(): return load()["metr_all"]
def frontier_all(): return load()["frontier_all"]
def gpt4o_idx(): return load()["gpt4o_idx"]
def frontier_names(): return load()["frontier_names"]
def eci_all(): return load()["eci_all"]
def eci_frontier_all(): return load()["eci_frontier_all"]
def rli_all(): return load()["rli_all"]
def rli_frontier_all(): return load()["rli_frontier_all"]
def rli_frontier_names(): return load()["rli_frontier_names"]
def rsi_all(): return load()["rsi_all"]
def rsi_frontier_all(): return load()["rsi_frontier_all"]
def rsi_dir_all(): return load()["rsi_dir_all"]
def rsi_dir_frontier_all(): return load()["rsi_dir_frontier_all"]
def dc_all(): return load()["dc_all"]
def ukc_all(): return load()["ukc_all"]
def ukc_frontier_all(): return load()["ukc_frontier_all"]
def ukc_frontier_names(): return load()["ukc_frontier_names"]
