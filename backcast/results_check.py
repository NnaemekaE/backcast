"""`make results-check`: recompute every number from the code and compare with the commit.

The drift tests check that RESULTS.md, the README block, and site/index.html are rendered
from the committed results/metrics.json. This check closes the loop: it reruns the pipeline
in memory (nothing is written) and compares the fresh numbers and export files with the
committed results/metrics.json and exports/. Provenance fields (git SHA, generation time,
tool versions, platform) are ignored, and floats compare with a relative tolerance of 1e-9,
so a run on another platform passes when only the last bits differ.

Exit status 0 when everything matches, 1 with a list of differences otherwise.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RTOL, ATOL = 1e-9, 1e-12
# Keys whose values name when, where, or from which commit a file was made.
IGNORED_KEYS = {"provenance", "generator_git_sha"}


def diff(a: object, b: object, path: str = "", out: list[str] | None = None) -> list[str]:
    """Paths where two JSON values differ (floats within tolerance count as equal)."""
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in IGNORED_KEYS:
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'committed' if k in a else 'fresh'}")
            else:
                diff(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} committed, {len(b)} fresh")
        else:
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                diff(x, y, f"{path}[{i}]", out)
    elif isinstance(a, bool) or isinstance(b, bool):
        if a is not b:
            out.append(f"{path}: {a!r} committed, {b!r} fresh")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (
            (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))
            or math.isclose(a, b, rel_tol=RTOL, abs_tol=ATOL)
        ):
            out.append(f"{path}: {a!r} committed, {b!r} fresh")
    elif a != b:
        out.append(f"{path}: {str(a)[:60]!r} committed, {str(b)[:60]!r} fresh")
    return out


def parse(rel: str, text: str) -> object:
    if rel.endswith(".jsonl"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def check(repo: Path = REPO) -> list[str]:
    from backcast.results import build

    fresh, files = build(repo, write_files=False)
    committed = json.loads((repo / "results" / "metrics.json").read_text("utf-8"))
    problems = [f"results/metrics.json{p}" for p in diff(committed, fresh)]
    for rel, text in files.items():
        path = repo / "exports" / rel
        if not path.exists():
            problems.append(f"exports/{rel}: missing")
            continue
        problems += [
            f"exports/{rel}{p}" for p in diff(parse(rel, path.read_text("utf-8")), parse(rel, text))
        ]
    return problems


def main() -> int:
    problems = check()
    if problems:
        print(f"results-check: {len(problems)} differences; run `make results` and commit.")
        for p in problems[:40]:
            print("  " + p)
        return 1
    print("results-check: committed numbers and exports match a fresh run of the code.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
