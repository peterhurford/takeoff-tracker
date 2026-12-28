"""`warm_deploy.py` knows a push is live by the version the page carries."""

import asyncio
import shutil
from pathlib import Path

from streamlit.testing.v1 import AppTest

import warm_deploy
from tracker.deploy_version import deploy_version, read_version, version_mark

APP_DIR = Path(__file__).resolve().parent


def _wait(versions, wanted="new", wait=5):
    """`_await_version` over scripted loads; an exception is a failed load."""
    loads = iter(versions)

    async def load():
        v = next(loads, versions[-1])
        if isinstance(v, Exception):
            raise v
        return v
    return asyncio.run(warm_deploy._await_version(load, lambda: wanted, wait, every=0.01))


def test_waits_through_the_old_version_and_a_restart():
    assert _wait([None, "old", ConnectionError("restarting"), "new"])


def test_a_push_live_before_the_first_load_is_seen():
    assert _wait(["new"])


def test_a_push_that_never_lands_is_reported():
    assert _wait(["old"], wait=0.2) is False


def test_every_page_carries_the_version_of_the_files_it_runs():
    at = AppTest.from_file(str(APP_DIR / "visualize_projection.py"), default_timeout=60)
    at.query_params["tab"] = warm_deploy.POLL_TAB
    at.run()
    assert not at.exception
    marks = {read_version(m.value) for m in at.markdown} - {None}
    assert marks == {deploy_version(APP_DIR)}


def test_code_and_data_edits_move_the_version(tmp_path):
    for p in APP_DIR.iterdir():
        if p.suffix in (".py", ".csv", ".yaml", ".json"):
            shutil.copy2(p, tmp_path)
    shutil.copytree(APP_DIR / "tracker", tmp_path / "tracker",
                    ignore=shutil.ignore_patterns("__pycache__"))
    seen = [deploy_version(tmp_path)]
    assert seen == [deploy_version(APP_DIR)]
    for name in ("tracker/fmt.py", "data_centers.csv"):
        with (tmp_path / name).open("a") as f:
            f.write("\n")
        seen.append(deploy_version(tmp_path))
    assert len(set(seen)) == 3
    assert read_version(f"<style>{version_mark(seen[0])}") == seen[0]
