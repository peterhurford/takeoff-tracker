"""Which code and data the app is running, so `warm_deploy.py` can tell when a push is live."""

import hashlib
from pathlib import Path

_CODE = ("visualize_projection.py", "takeoff_model.py", "frontier_thresholds.py")
_DATA = ("*.csv", "*.yaml", "*.json")
_MARK = "deployed-version:"


def deploy_version(root):
    """A fingerprint of the app's source and data files under `root`, by content."""
    root = Path(root)
    files = [root / name for name in _CODE] + sorted((root / "tracker").rglob("*.py"))
    files += sorted(p for pattern in _DATA for p in root.glob(pattern))
    h = hashlib.sha256()
    for f in files:
        h.update(f"{f.relative_to(root).as_posix()}\0".encode())
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def version_mark(version):
    """The CSS comment every page carries `version` in."""
    return f"/* {_MARK}{version} */"


def read_version(text):
    """The version marked in `text`, or None."""
    _, found, rest = text.partition(_MARK)
    return rest.split(" ", 1)[0] if found else None
