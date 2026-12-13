"""Turn a run's log.txt into a standalone HTML page of training curves (no plotting libraries needed;
matplotlib is broken in this Python install). Reads the `step key value` lines of log.txt.

Usage:  python tools/plot_log.py runs/medium        -> writes runs/medium/curves.html
"""
import html
import math
import os
import sys
from collections import defaultdict

COLORS = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#4b5563"]


def read_log(path):
    streams = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 3:
                streams[parts[1]][int(parts[0])] = float(parts[2])  # a resumed step overwrites the old value
    return {k: sorted(v.items()) for k, v in streams.items()}


def ema(points, alpha=None):
    """Centred moving average (no lag, unlike an EMA). Window ~1% of the run; raw for short runs."""
    w = max(1, len(points) // 100)
    out = []
    for i, (x, _) in enumerate(points):
        window = points[max(0, i - w):i + w + 1]
        out.append((x, sum(y for _, y in window) / len(window)))
    return out


def chart(title, series, log_y=False, fmt="{:.3g}", width=560, height=300):
    series = [(label, pts, c) for label, pts, c in series if pts]
    if not series:
        return ""
    L, R, T, B = 60, 15, 30, 40
    xs = [x for _, pts, _ in series for x, _ in pts]
    ys = [y for _, pts, _ in series for _, y in pts if not log_y or y > 0]
    x0, x1 = min(xs), max(xs) or 1
    tf = (lambda v: math.log10(v)) if log_y else (lambda v: v)
    y0, y1 = tf(min(ys)), tf(max(ys))
    if y1 - y0 < 1e-9:
        y0, y1 = y0 - 1, y1 + 1
    pad = (y1 - y0) * 0.05
    y0, y1 = y0 - pad, y1 + pad

    def px(x):
        return L + (x - x0) / max(x1 - x0, 1e-9) * (width - L - R)

    def py(y):
        return T + (1 - (tf(y) - y0) / (y1 - y0)) * (height - T - B)

    out = [f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg" '
           f'style="font:11px sans-serif;background:#fff;border:1px solid #e5e7eb;border-radius:6px">',
           f'<text x="{L}" y="18" font-weight="bold" font-size="13">{html.escape(title)}</text>']
    for i in range(5):  # horizontal grid + y labels
        v = y0 + (y1 - y0) * i / 4
        val = 10 ** v if log_y else v
        y = py(val)
        out.append(f'<line x1="{L}" x2="{width - R}" y1="{y:.1f}" y2="{y:.1f}" stroke="#f1f5f9"/>')
        out.append(f'<text x="{L - 6}" y="{y + 4:.1f}" text-anchor="end" fill="#64748b">{fmt.format(val)}</text>')
    for i in range(5):  # x labels
        v = x0 + (x1 - x0) * i / 4
        out.append(f'<text x="{px(v):.1f}" y="{height - B + 16}" text-anchor="middle" fill="#64748b">{v:,.0f}</text>')
    out.append(f'<text x="{(L + width - R) / 2}" y="{height - 6}" text-anchor="middle" fill="#64748b">step</text>')
    for j, (label, pts, color) in enumerate(series):
        d = " ".join(f"{'M' if k == 0 else 'L'}{px(x):.1f},{py(y):.1f}" for k, (x, y) in enumerate(pts)
                     if not log_y or y > 0)
        out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.6"/>')
        lx = L + 8 + j * 120
        out.append(f'<rect x="{lx}" y="{T + 2}" width="10" height="3" fill="{color}"/>'
                   f'<text x="{lx + 14}" y="{T + 7}" fill="#334155">{html.escape(label)}</text>')
    out.append("</svg>")
    return "".join(out)


def main():
    run_dir = sys.argv[1] if len(sys.argv) > 1 else "runs/medium"
    s = read_log(os.path.join(run_dir, "log.txt"))
    get = lambda k: s.get(k, [])  # noqa: E731
    val_sources = [k for k in s if k.startswith("val_")]
    charts = [
        chart("Loss (log scale)", [("train (smoothed)", ema(get("train")), COLORS[0]),
                                   ("val (mixed)", get("val"), COLORS[1])], log_y=True),
        chart("Validation loss by source", [(k[4:], get(k), COLORS[2 + i]) for i, k in enumerate(val_sources)]),
        chart("BLiMP grammar accuracy (chance = 50%)", [("BLiMP", get("blimp"), COLORS[3])], fmt="{:.0%}"),
        chart("Learning rate", [("lr", get("lr"), COLORS[4])], fmt="{:.1e}"),
        chart("Throughput (tokens/s)", [("tok/s", ema(get("tok_s"), 0.1), COLORS[5])], fmt="{:,.0f}"),
        chart("GPU temperature (C) and clock (MHz / 20)",
              [("temp C", get("gpu_temp"), COLORS[1]),
               ("clock / 20", [(x, y / 20) for x, y in get("gpu_clock")], COLORS[0])], fmt="{:.0f}"),
    ]
    last = {k: v[-1] for k, v in s.items() if v}
    summary = ", ".join(f"{k} {last[k][1]:.4g} @ step {last[k][0]}" for k in ("train", "val", "blimp") if k in last)
    page = (f"<!doctype html><meta charset='utf-8'><title>{html.escape(run_dir)}</title>"
            f"<body style='font-family:sans-serif;background:#f8fafc;margin:20px'>"
            f"<h2 style='margin:0 0 4px'>{html.escape(run_dir)}</h2><p style='color:#475569;margin:0 0 12px'>"
            f"{html.escape(summary)}</p><div style='display:flex;flex-wrap:wrap;gap:12px'>"
            + "".join(charts) + "</div></body>")
    out = os.path.join(run_dir, "curves.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
