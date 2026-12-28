"""Warm the deployed app after a push, so the first real visitor does not pay
for numba compiling the step loop and empty caches (a minute or more on Cloud).

    git push && python warm_deploy.py     # waits for the push to go live, then warms
    python warm_deploy.py --now           # one warm run, no waiting

Every page carries a fingerprint of the code and data it runs
(`tracker/deploy_version.py`). The warmer reloads a light tab until that matches
the pushed commit (`--ref`, origin/master), then runs the Takeoff tab. Exits 0 when
the push is live and that run finishes with no exception on the page, 1 otherwise;
a push still not live after `--wait` is warmed anyway and reported.
"""
import argparse
import asyncio
import http.cookiejar
import io
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets
from streamlit.proto import BackMsg_pb2, ForwardMsg_pb2

from tracker.deploy_version import deploy_version, read_version

APP_URL = "https://takeoff-tracker.streamlit.app/"
POLL_TAB = "rli"      # a light tab, reloaded until the push is live
POLL_EVERY = 10       # seconds between reloads


def _cookies(url):
    """Cookies from Streamlit Cloud's redirect handshake, which the websocket
    needs; without them every request bounces to /-/login."""
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    opener.open(url, timeout=120).read()
    return "; ".join(f"{c.name}={c.value}" for c in jar)


async def _connect(url):
    host = url.split("://", 1)[1].rstrip("/")
    return await websockets.connect(
        f"wss://{host}/~/+/_stcore/stream", subprotocols=["streamlit"],
        max_size=None, open_timeout=120,
        additional_headers={"Cookie": _cookies(url), "Origin": url.rstrip("/")})


async def _run(ws, tab, timeout):
    """Rerun `tab` on `ws` until its script finishes:
    (status, exceptions, seconds, the version its page carries)."""
    started = time.time()
    msg = BackMsg_pb2.BackMsg()
    msg.rerun_script.query_string = f"tab={tab}"
    await ws.send(msg.SerializeToString())
    errors, version = [], None
    while True:
        fwd = ForwardMsg_pb2.ForwardMsg()
        fwd.ParseFromString(await asyncio.wait_for(ws.recv(), timeout=timeout))
        kind = fwd.WhichOneof("type")
        if kind == "delta":
            element = fwd.delta.new_element
            if element.WhichOneof("type") == "exception":
                errors.append(element.exception.message)
            elif element.WhichOneof("type") in ("markdown", "html"):
                body = (element.markdown if element.HasField("markdown") else element.html).body
                version = version or read_version(body)
        elif kind == "script_finished":
            status = ForwardMsg_pb2.ForwardMsg.ScriptFinishedStatus.Name(
                fwd.script_finished)
            if status != "FINISHED_FRAGMENT_RUN_SUCCESSFULLY":
                return status, errors, time.time() - started, version


def _pushed_version(ref):
    """The version the app shows once `ref` is live, from the commit itself, so
    uncommitted edits here do not count."""
    repo = Path(__file__).resolve().parent
    tar = subprocess.run(["git", "archive", ref], cwd=repo, check=True,
                         capture_output=True).stdout
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(tar)) as t:
            t.extractall(tmp, filter="data")
        return deploy_version(tmp)


async def _live_version(url, timeout):
    """The version the live app shows a new visitor; None if it shows none."""
    async with await _connect(url) as ws:
        return (await _run(ws, POLL_TAB, timeout))[3]


async def _await_version(live_version, wanted, wait, every=POLL_EVERY):
    """Reload with `live_version()` until it gives `wanted()`, at most `wait`
    seconds: True once it does. A failed load (the app restarting) counts as
    not yet, and `wanted` is read each time, since another push may land."""
    last = "the app has not loaded"
    try:
        async with asyncio.timeout(wait):
            while True:
                try:
                    version = await live_version()
                    if version == wanted():
                        return True
                    last = f"live version {(version or 'unmarked')[:12]}"
                except (OSError, TimeoutError, websockets.WebSocketException) as e:
                    last = f"last load failed: {e!r}"
                await asyncio.sleep(every)
    except TimeoutError:
        print(f"  {last}, wanted {wanted()[:12]}", flush=True)
        return False


async def _warm(args):
    live = True
    if not args.now:
        print(f"waiting up to {args.wait:.0f}s for {args.ref} to go live...", flush=True)
        started = time.time()
        live = await _await_version(lambda: _live_version(args.url, args.timeout),
                                    lambda: _pushed_version(args.ref), args.wait)
        print(f"live after {time.time() - started:.0f}s; warming" if live else
              f"{args.ref} is NOT live after {args.wait:.0f}s; warming what is", flush=True)
    async with await _connect(args.url) as ws:
        status, errors, secs, _ = await _run(ws, args.tab, args.timeout)
    print(f"{args.tab}: {status} in {secs:.0f}s"
          + "".join(f"\n  exception: {e}" for e in errors))
    return 0 if live and status == "FINISHED_SUCCESSFULLY" and not errors else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default=APP_URL)
    ap.add_argument("--tab", default="takeoff")
    ap.add_argument("--now", action="store_true", help="warm once without waiting")
    ap.add_argument("--ref", default="origin/master", help="the pushed commit to wait for")
    ap.add_argument("--wait", type=float, default=600,
                    help="seconds to wait for the push to go live")
    ap.add_argument("--timeout", type=float, default=600,
                    help="seconds to wait between messages of one run")
    sys.exit(asyncio.run(_warm(ap.parse_args())))


if __name__ == "__main__":
    main()
