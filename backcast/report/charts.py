"""Inline SVG charts for the scorecard. No JavaScript: the page opens offline from a file.

Colors are CSS custom properties set in the page (light and dark steps of a validated
two-slot categorical palette plus neutral inks), so the charts follow the page theme.
Every mark carries a <title> for a native hover tooltip; every chart has a table view in
the page.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date

from markupsafe import escape

from backcast.taxonomy import LOSS_REASONS

FONT = 'font-family="system-ui, -apple-system, Segoe UI, sans-serif"'
SERIES = {"rules": "var(--series-1)", "naive": "var(--series-2)"}


def _t(x: float) -> str:
    return f"{x:.1f}"


def pct(v: float | None) -> str:
    return "n/a" if v is None else f"{100 * v:.0f}%"


def signed(v: float | None, digits: int = 3) -> str:
    """Signed fixed-point text; a value that rounds to zero prints as 0.000, never -0.000."""
    if v is None:
        return "n/a"
    text = f"{v:+.{digits}f}"
    return text[1:] if float(text) == 0 else text


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    span = hi - lo
    raw = span / max(n - 1, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    start = math.floor(lo / step) * step
    ticks, v = [], start
    while v <= hi + 1e-12:
        ticks.append(round(v, 10))
        v += step
    if ticks[-1] < hi - 1e-12:
        ticks.append(round(v, 10))
    return ticks


def warning_chart(
    panel: dict, metric: str, title: str, policies: Sequence[str], labels: dict[str, str]
) -> str:
    """Dot-and-interval rows by forecast category for one metric at 60 days."""
    cats = ["Commit", "Best Case", "Pipeline", "All"]
    w, row_h, top, left, right = 360, 42, 34, 92, 16
    h = top + row_h * len(cats) + 30
    x0, x1 = left, w - right

    def x(v: float) -> float:
        return x0 + (x1 - x0) * v

    out = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" '
        f'aria-label="{escape(title)}" {FONT} font-size="11">',
        f'<text x="0" y="14" fill="var(--text-primary)" font-size="12" '
        f'font-weight="600">{escape(title)}</text>',
    ]
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        out.append(
            f'<line x1="{_t(x(v))}" x2="{_t(x(v))}" y1="{top - 6}" y2="{h - 26}" '
            f'stroke="var(--grid)" stroke-width="1"/>'
            f'<text x="{_t(x(v))}" y="{h - 12}" text-anchor="middle" '
            f'fill="var(--text-secondary)">{int(v * 100)}%</text>'
        )
    for i, cat in enumerate(cats):
        cy = top + row_h * i + row_h / 2
        weight = ' font-weight="600"' if cat == "All" else ""
        out.append(
            f'<text x="0" y="{_t(cy + 4)}" fill="var(--text-primary)"{weight}>{escape(cat)}</text>'
        )
        rates = [panel[p]["warning"][metric]["60"][cat] for p in policies]
        if all(r["n"] == 0 for r in rates):
            out.append(
                f'<text x="{_t(x(0) + 6)}" y="{_t(cy + 4)}" fill="var(--text-secondary)">'
                "no eligible deals</text>"
                f'<text x="0" y="{_t(cy + 17)}" fill="var(--text-secondary)" font-size="10">'
                "n = 0</text>"
            )
            continue
        for j, (p, r) in enumerate(zip(policies, rates, strict=True)):
            cyj = cy + (j - (len(policies) - 1) / 2) * 12
            tip = (
                f"{labels[p]}, {cat}: {pct(r['est'])} "
                f"[{pct(r['lo'])}, {pct(r['hi'])}], {r['k']} of {r['n']} deals"
            )
            out.append(f"<g><title>{escape(tip)}</title>")
            out.append(
                f'<rect x="{_t(x(0))}" y="{_t(cyj - 6)}" width="{_t(x1 - x0)}" height="12" '
                'fill="transparent"/>'
            )
            out.append(
                f'<line x1="{_t(x(r["lo"]))}" x2="{_t(x(r["hi"]))}" y1="{_t(cyj)}" '
                f'y2="{_t(cyj)}" stroke="{SERIES[p]}" stroke-width="2" '
                'stroke-linecap="round"/>'
            )
            out.append(
                f'<circle cx="{_t(x(r["est"]))}" cy="{_t(cyj)}" r="4.5" fill="{SERIES[p]}" '
                'stroke="var(--surface-1)" stroke-width="2"/>'
            )
            out.append("</g>")
        # Both policies are scored on the same deals, so one n per category.
        out.append(
            f'<text x="0" y="{_t(cy + 17)}" fill="var(--text-secondary)" font-size="10">'
            f"n = {rates[0]['n']} deals</text>"
        )
    out.append("</svg>")
    return "".join(out)


def dial_chart(dials: dict, policy: str = "rules") -> str:
    """Naive, DR, and simulator truth for the act-versus-no-action lift, by dial."""
    keys = sorted(dials, key=float)
    w, h, top, left, right, bottom = 400, 266, 36, 52, 108, 40
    x0, x1, y0, y1 = left, w - right, h - bottom, top
    pad = 18  # keeps the offset series clear of the y tick labels
    lows, highs = [0.0], [0.0]
    for k in keys:
        c = dials[k][policy]["contrast"]
        t = dials[k][policy]["contrast_truth"]
        for s in ("naive", "dr"):
            lows.append(c[s]["lo"])
            highs.append(c[s]["hi"])
        lows.append(t["est"])
        highs.append(t["est"])
    ticks = nice_ticks(min(lows), max(highs), 6)
    lo, hi = ticks[0], ticks[-1]

    def x(i: int) -> float:
        return x0 + pad + (x1 - x0 - 2 * pad) * i / max(len(keys) - 1, 1)

    def y(v: float) -> float:
        return y0 - (y0 - y1) * (v - lo) / (hi - lo)

    title = "Lift of the recommended action by confounding dial (SYNTHETIC)"
    out = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{title}" {FONT} '
        'font-size="11">',
        f'<text x="0" y="14" fill="var(--text-primary)" font-size="12" '
        f'font-weight="600">{title}</text>',
    ]
    for v in ticks:
        stroke = "var(--axis)" if abs(v) < 1e-12 else "var(--grid)"
        out.append(
            f'<line x1="{x0}" x2="{x1}" y1="{_t(y(v))}" y2="{_t(y(v))}" stroke="{stroke}" '
            f'stroke-width="1"/><text x="{x0 - 6}" y="{_t(y(v) + 4)}" text-anchor="end" '
            f'fill="var(--text-secondary)">{v:+.2f}</text>'.replace("+0.00", "0")
        )
    for i, k in enumerate(keys):
        out.append(
            f'<text x="{_t(x(i))}" y="{y0 + 16}" text-anchor="middle" '
            f'fill="var(--text-secondary)">{float(k):g}</text>'
        )
    out.append(
        f'<text x="{_t((x0 + x1) / 2)}" y="{h - 4}" text-anchor="middle" '
        'fill="var(--text-secondary)">confounding dial</text>'
    )
    series = [
        ("truth", "Simulator truth", "var(--text-primary)", 0),
        ("dr", "Doubly robust", "var(--series-1)", -7),
        ("naive", "Naive (touched vs untouched)", "var(--series-2)", 7),
    ]
    ends = {}
    for key, label, color, dx in series:
        pts = []
        for i, k in enumerate(keys):
            d = dials[k][policy]
            if key == "truth":
                est, lo_, hi_ = d["contrast_truth"]["est"], None, None
            else:
                c = d["contrast"][key]
                est, lo_, hi_ = c["est"], c["lo"], c["hi"]
            pts.append((x(i) + dx, est, lo_, hi_, k, d["contrast"]))
        path = " ".join(
            f"{'M' if j == 0 else 'L'}{_t(px)},{_t(y(v))}" for j, (px, v, *_r) in enumerate(pts)
        )
        out.append(
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )
        for px, v, lo_, hi_, k, con in pts:
            if key != "truth" and con["inconclusive"]:
                tip = f"{label}, dial {float(k):g}: inconclusive (ESS {con['ess']:.0f})"
            elif lo_ is None:
                tip = f"{label}, dial {float(k):g}: {signed(v)}"
            else:
                tip = f"{label}, dial {float(k):g}: {signed(v)} [{signed(lo_)}, {signed(hi_)}]"
            out.append(f"<g><title>{escape(tip)}</title>")
            if lo_ is not None:
                out.append(
                    f'<line x1="{_t(px)}" x2="{_t(px)}" y1="{_t(y(lo_))}" y2="{_t(y(hi_))}" '
                    f'stroke="{color}" stroke-width="2" stroke-linecap="round" opacity="0.55"/>'
                )
            out.append(
                f'<circle cx="{_t(px)}" cy="{_t(y(v))}" r="4.5" fill="{color}" '
                'stroke="var(--surface-1)" stroke-width="2"/></g>'
            )
        ends[key] = (pts[-1][0], y(pts[-1][1]))
    # Direct label for the naive line only (DR and truth converge; the legend names them).
    nx, ny = ends["naive"]
    out.append(f'<text x="{_t(nx + 10)}" y="{_t(ny + 4)}" fill="var(--text-primary)">Naive</text>')
    out.append("</svg>")
    return "".join(out)


def strip_chart(strip: list[dict], outcome_label: str, cutoff: str | None = None) -> str:
    """Timeline of the deal's Monday decision points; flagged points filled. A tick marks the
    warning cutoff (60 days before the outcome) when it falls inside the strip."""
    n = len(strip)
    w, h, left, right = 300, 56, 8, 100
    x0, x1 = left, w - right
    line_y = 28

    def x(i: float) -> float:
        return x0 + (x1 - x0) * (i / max(n - 1, 1))

    out = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" '
        f'aria-label="Decision timeline (SYNTHETIC deal)" {FONT} font-size="10">',
        f'<line x1="{x0}" x2="{x1 + 14}" y1="{line_y}" y2="{line_y}" stroke="var(--axis)" '
        'stroke-width="1"/>',
    ]
    if cutoff is not None and n > 1:
        first = date.fromisoformat(strip[0]["t"])
        pos = (date.fromisoformat(cutoff) - first).days / 7.0
        if 0 <= pos <= n - 1:
            cx = x(pos)
            anchor = "end" if cx > (x0 + x1) / 2 else "start"
            out.append(
                f"<g><title>{escape(f'Warning cutoff: {cutoff}, 60 days before the outcome')}"
                f'</title><line x1="{_t(cx)}" x2="{_t(cx)}" y1="12" y2="{line_y + 10}" '
                'stroke="var(--critical)" stroke-width="1.5" stroke-dasharray="3 2"/>'
                f'<text x="{_t(cx)}" y="9" text-anchor="{anchor}" '
                'fill="var(--text-secondary)">60 days before outcome</text></g>'
            )
    for i, s in enumerate(strip):
        flagged = bool(s["flags"])
        names = ", ".join(LOSS_REASONS.get(c, c) for c in s["flags"])
        tip = f"{s['t']}: " + (names if flagged else "no flag")
        fill = "var(--series-1)" if flagged else "var(--surface-1)"
        stroke = "var(--series-1)" if flagged else "var(--axis)"
        r = 4 if not s["selected"] else 5
        out.append(f"<g><title>{escape(tip)}</title>")
        if s["selected"]:
            out.append(
                f'<circle cx="{_t(x(i))}" cy="{line_y}" r="9" fill="none" '
                'stroke="var(--text-primary)" stroke-width="1.5"/>'
            )
        out.append(
            f'<circle cx="{_t(x(i))}" cy="{line_y}" r="{r}" fill="{fill}" stroke="{stroke}" '
            'stroke-width="1.5"/></g>'
        )
    out.append(
        f'<rect x="{x1 + 14}" y="{line_y - 5}" width="10" height="10" rx="2" '
        'fill="var(--text-primary)"/>'
        f'<text x="{x1 + 30}" y="{line_y + 4}" fill="var(--text-primary)">'
        f"{escape(outcome_label)}</text>"
        f'<text x="{x0}" y="{h - 4}" fill="var(--text-secondary)">{escape(strip[0]["t"])}</text>'
        f'<text x="{x1}" y="{h - 4}" text-anchor="end" fill="var(--text-secondary)">'
        f"{escape(strip[-1]['t'])}</text>"
    )
    out.append("</svg>")
    return "".join(out)
