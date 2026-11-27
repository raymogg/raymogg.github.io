"""Generate the cover images for the Projects page.

Each cover is a 1600x1000 (16:10) SVG drawn from the project's own idea, in a
shared palette so the grid reads as one set. Output is deterministic: every
random draw is seeded, and the foragers cover uses a real recorded episode.

    python3 tools/make_covers.py

writes projects/covers/<slug>.svg. To add a project, write a function that
returns the SVG body and register it in COVERS.
"""

import base64
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "projects" / "covers"

W, H = 1600, 1000
BG = "#f3f2ee"
INK = "#222222"
MUTED = "#9a9890"
FAINT = "#dddbd3"
ACCENT = "#c2562f"  # one warm accent across every cover
GREEN = "#6f8f5a"


def svg(body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
        f'width="{W}" height="{H}">\n'
        f'<rect width="{W}" height="{H}" fill="{BG}"/>\n{body}\n</svg>\n'
    )


def polyline(points, **attrs) -> str:
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    extra = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in attrs.items())
    return f'<polyline points="{pts}" fill="none" {extra}/>'


# --- foragers world: a real frame from a recorded episode, plus its population trace

def foragers() -> str:
    run = json.loads((ROOT / "projects/foragers-world/runs/stable.json").read_text())
    n = run["grid"]
    frame = run["frames"][100]
    food = base64.b64decode(frame["f"])
    max_food = run["maxFood"]

    parts = []
    size = 760
    x0, y0 = 120, (H - size) / 2
    cell = size / n
    for i, amount in enumerate(food[: n * n]):
        if amount == 0:
            continue
        r, c = divmod(i, n)
        op = 0.18 + 0.62 * amount / max_food
        parts.append(
            f'<rect x="{x0 + c * cell + 1:.1f}" y="{y0 + r * cell + 1:.1f}" '
            f'width="{cell - 2:.1f}" height="{cell - 2:.1f}" fill="{GREEN}" opacity="{op:.2f}"/>'
        )
    for p in sorted(set(frame["p"])):
        r, c = divmod(p, n)
        parts.append(
            f'<circle cx="{x0 + (c + 0.5) * cell:.1f}" cy="{y0 + (r + 0.5) * cell:.1f}" '
            f'r="{cell * 0.3:.1f}" fill="{INK}"/>'
        )
    parts.append(
        f'<rect x="{x0}" y="{y0}" width="{size}" height="{size}" fill="none" stroke="{FAINT}" stroke-width="2"/>'
    )

    # population trace with the target band
    lo, hi = run["band"]
    pops = [f["n"] for f in run["frames"]]
    cx0, cx1 = 980, 1480
    cy0, cy1 = y0 + 80, y0 + size - 80
    top = max(max(pops), hi) * 1.15

    def py(v):
        return cy1 - (cy1 - cy0) * v / top

    parts.append(
        f'<rect x="{cx0}" y="{py(hi):.1f}" width="{cx1 - cx0}" height="{py(lo) - py(hi):.1f}" '
        f'fill="{ACCENT}" opacity="0.12"/>'
    )
    parts.append(f'<line x1="{cx0}" y1="{cy1}" x2="{cx1}" y2="{cy1}" stroke="{FAINT}" stroke-width="2"/>')
    step = (cx1 - cx0) / (len(pops) - 1)
    parts.append(
        polyline(
            [(cx0 + i * step, py(v)) for i, v in enumerate(pops)],
            stroke=INK, stroke_width=4, stroke_linejoin="round",
        )
    )
    return svg("\n".join(parts))


# --- tailbench: a latency histogram with the p99 tail called out

def tailbench() -> str:
    rng = random.Random(7)
    samples = [rng.lognormvariate(0, 0.45) for _ in range(40000)]
    samples += [rng.lognormvariate(1.5, 0.35) for _ in range(900)]  # slow path
    samples.sort()
    p99 = samples[int(len(samples) * 0.99)]

    bins = 64
    lo, hi = 0.0, 8.0
    counts = [0] * bins
    for s in samples:
        if lo <= s < hi:
            counts[int((s - lo) / (hi - lo) * bins)] += 1

    x0, x1, base, top = 140, 1460, 820, 180
    bw = (x1 - x0) / bins
    peak = math.log1p(max(counts))
    parts = []
    for i, c in enumerate(counts):
        if not c:
            continue
        h = (base - top) * math.log1p(c) / peak
        left = lo + i * (hi - lo) / bins
        fill = ACCENT if left >= p99 else INK
        parts.append(
            f'<rect x="{x0 + i * bw + 3:.1f}" y="{base - h:.1f}" width="{bw - 6:.1f}" '
            f'height="{h:.1f}" fill="{fill}"/>'
        )
    xp = x0 + (p99 - lo) / (hi - lo) * (x1 - x0)
    parts.append(f'<line x1="{x0}" y1="{base}" x2="{x1}" y2="{base}" stroke="{FAINT}" stroke-width="2"/>')
    parts.append(
        f'<line x1="{xp:.1f}" y1="{top - 40}" x2="{xp:.1f}" y2="{base + 30}" '
        f'stroke="{ACCENT}" stroke-width="3" stroke-dasharray="10 8"/>'
    )
    parts.append(
        f'<text x="{xp + 16:.1f}" y="{top - 10}" font-family="ui-monospace, Menlo, monospace" '
        f'font-size="40" fill="{ACCENT}">p99</text>'
    )
    return svg("\n".join(parts))


# --- autoresearch: a search tree of experiments, rejected branches hollow, best line in accent

def autoresearch() -> str:
    rng = random.Random(11)
    depth = 6
    x0, x1 = 150, 1450
    levels = [[(0, None, True)]]  # (score, parent index, kept)
    for d in range(1, depth + 1):
        nxt = []
        for pi, (score, _, kept) in enumerate(levels[-1]):
            if not kept:
                continue
            for _ in range(rng.choice([2, 3, 3])):
                s = score + rng.gauss(0.15, 0.6)
                nxt.append((s, pi, s > score))
        # keep the frontier readable
        if len(nxt) > 9:
            nxt.sort(key=lambda t: -t[0])
            nxt = nxt[:9]
            nxt.sort(key=lambda t: t[1])
        if not any(k for _, _, k in nxt):
            nxt[0] = (nxt[0][0], nxt[0][1], True)
        levels.append(nxt)

    pos = []
    for d, lvl in enumerate(levels):
        x = x0 + (x1 - x0) * d / depth
        span = 720
        ys = [H / 2] if len(lvl) == 1 else [
            H / 2 - span / 2 + span * i / (len(lvl) - 1) for i in range(len(lvl))
        ]
        pos.append([(x, y) for y in ys])

    # best path: walk back from the highest-scoring kept leaf
    last = max(
        (d for d in range(len(levels)) if any(k for _, _, k in levels[d])), default=0
    )
    best = max(
        (i for i, t in enumerate(levels[last]) if t[2]), key=lambda i: levels[last][i][0]
    )
    on_best = set()
    d, i = last, best
    while d >= 0:
        on_best.add((d, i))
        parent = levels[d][i][1]
        d, i = d - 1, parent if parent is not None else 0

    edges, nodes = [], []
    for d in range(1, len(levels)):
        for i, (_, pi, _) in enumerate(levels[d]):
            (xa, ya), (xb, yb) = pos[d - 1][pi], pos[d][i]
            mx = (xa + xb) / 2
            hot = (d, i) in on_best
            edges.append(
                f'<path d="M{xa:.1f},{ya:.1f} C{mx:.1f},{ya:.1f} {mx:.1f},{yb:.1f} {xb:.1f},{yb:.1f}" '
                f'fill="none" stroke="{ACCENT if hot else MUTED}" stroke-width="{5 if hot else 2.5}"/>'
            )
    for d, lvl in enumerate(levels):
        for i, (_, _, kept) in enumerate(lvl):
            x, y = pos[d][i]
            if (d, i) in on_best:
                nodes.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="16" fill="{ACCENT}"/>')
            elif kept:
                nodes.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="13" fill="{INK}"/>')
            else:
                nodes.append(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="{BG}" stroke="{MUTED}" stroke-width="3"/>'
                )
    return svg("\n".join(edges + nodes))


# --- perpetual pools: one price path splitting into a leveraged long and short pool

def perpetual_pools() -> str:
    rng = random.Random(3)
    steps = 140
    lev = 3
    price, long_v, short_v = [1.0], [1.0], [1.0]
    for _ in range(steps):
        r = rng.gauss(0.002, 0.03)
        price.append(price[-1] * (1 + r))
        long_v.append(long_v[-1] * max(0.05, 1 + lev * r))
        short_v.append(short_v[-1] * max(0.05, 1 - lev * r))

    x0, x1, y_mid = 140, 1460, H / 2
    allv = [math.log(v) for v in long_v + short_v + price]
    scale = 380 / max(abs(min(allv)), abs(max(allv)))

    def pts(series):
        dx = (x1 - x0) / steps
        return [(x0 + i * dx, y_mid - math.log(v) * scale) for i, v in enumerate(series)]

    long_p, short_p = pts(long_v), pts(short_v)
    band = long_p + short_p[::-1]
    parts = [
        f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in band)}" fill="{ACCENT}" opacity="0.08"/>',
        f'<line x1="{x0}" y1="{y_mid}" x2="{x1}" y2="{y_mid}" stroke="{FAINT}" stroke-width="2"/>',
        polyline(long_p, stroke=INK, stroke_width=5, stroke_linejoin="round"),
        polyline(short_p, stroke=ACCENT, stroke_width=5, stroke_linejoin="round"),
        polyline(pts(price), stroke=MUTED, stroke_width=3, stroke_dasharray="8 8"),
    ]
    return svg("\n".join(parts))


COVERS = {
    "foragers-world": foragers,
    "tailbench": tailbench,
    "autoresearch": autoresearch,
    "perpetual-pools": perpetual_pools,
}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for slug, fn in COVERS.items():
        path = OUT / f"{slug}.svg"
        path.write_text(fn())
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size // 1024} KB)")
