"""Provenance for generated files: the git SHA of the code, tool versions, timestamps."""

from __future__ import annotations

import datetime as dt
import platform
import re
import subprocess
from importlib.metadata import version
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
START, END = "<!-- results:start -->", "<!-- results:end -->"
# Files written by `make results` and `make export`. Changes to them do not make the code
# "dirty": the SHA names the code the numbers were computed from.
GENERATED = ("RESULTS.md", "results/", "site/", "exports/", "data/SYNTHETIC/")
TOOLS = ("asofkit", "duckdb", "pandas", "numpy", "pyarrow", "pydantic", "jinja2")


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout


def strip_block(text: str) -> str:
    return re.sub(re.escape(START) + r".*?" + re.escape(END), "", text, flags=re.S)


def git_sha() -> str:
    """HEAD, with -dirty if tracked code (not generated output) differs from HEAD."""
    try:
        sha = _git("rev-parse", "HEAD").strip()
        changed = [
            ln[3:].strip()
            for ln in _git("status", "--porcelain", "--untracked-files=no").splitlines()
            if ln.strip()
        ]
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    dirty = [p for p in changed if not p.startswith(GENERATED) and p != "README.md"]
    if "README.md" in changed:
        try:
            head = _git("show", "HEAD:README.md")
        except subprocess.CalledProcessError:
            head = ""
        if strip_block(head) != strip_block((REPO / "README.md").read_text("utf-8")):
            dirty.append("README.md")
    return sha + ("-dirty" if dirty else "")


def tool_versions() -> str:
    return ", ".join(
        [
            f"python {platform.python_version()}",
            *(f"{n} {version(n)}" for n in TOOLS),
            f"platform {platform.system()} {platform.machine()}",
        ]
    )


SIG_DIGITS = 12


def round_floats(obj: object, sig: int = SIG_DIGITS) -> object:
    """Every float in a nested structure rounded to `sig` significant digits.

    Floating-point results can differ in the last bit between platforms (macOS and Linux
    builds of the same libraries). Rounding before writing keeps the committed bytes the same.
    """
    if isinstance(obj, float):
        return float(f"{obj:.{sig}g}") if obj == obj and abs(obj) != float("inf") else obj
    if isinstance(obj, dict):
        return {k: round_floats(v, sig) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_floats(v, sig) for v in obj]
    return obj


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
