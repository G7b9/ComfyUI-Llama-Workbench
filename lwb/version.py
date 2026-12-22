"""Read public build identification once during API registration."""

from importlib import metadata
import os
from pathlib import Path
import re
import subprocess


API_VERSION = "1"
_REVISION = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
_VERSION = re.compile(r"[A-Za-z0-9_.!+-]{1,80}")


def _plugin_version(root):
    try:
        pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        pyproject = ""
    # ComfyUI usually imports the source tree directly. Read the project's
    # declarative version without adding a TOML dependency for Python 3.10.
    project = re.search(r"^\s*\[project\][ \t]*(?:#[^\n]*)?\n(.*?)(?=^\s*\[|\Z)",
                        pyproject, re.M | re.S)
    if project:
        version = re.search(r"^\s*version\s*=\s*(['\"])([^\r\n]+?)\1[ \t]*(?:#.*)?$",
                            project[1], re.M)
        if version and _VERSION.fullmatch(version[2]):
            return version[2]
    try:
        version = metadata.version("comfyui-llama-workbench")
    except (metadata.PackageNotFoundError, OSError, ValueError):
        return None
    return version if isinstance(version, str) and _VERSION.fullmatch(version) else None


def _git_status(root):
    try:
        result = subprocess.run(
            ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", "-C", str(root),
             "status", "--porcelain=v2", "--branch", "--untracked-files=no"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=True, timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None
    lines = result.stdout.splitlines()
    for line in lines:
        if line.startswith("# branch.oid "):
            revision = line.removeprefix("# branch.oid ")
            if _REVISION.fullmatch(revision):
                return revision, any(not entry.startswith("# ") for entry in lines)
            break
    return None, None


def build_version(root=None):
    root = Path(__file__).resolve().parents[1] if root is None else Path(root)
    checkout = (root / ".git").exists()
    # An exported plugin may sit inside a different Git repository (ComfyUI).
    # Never borrow its enclosing project's commit for the plugin.
    revision, dirty = _git_status(root) if checkout else (None, None)
    if revision is None:
        stamp = os.environ.get("LWB_BUILD_REVISION", "").lower()
        if _REVISION.fullmatch(stamp):
            revision = stamp
    return {
        "api_version": API_VERSION,
        "plugin_version": _plugin_version(root),
        "git_revision": revision,
        "build": "local" if checkout else "exported",
        "working_tree_dirty": dirty,
    }
