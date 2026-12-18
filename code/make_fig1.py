"""Dependency-free Figure 1: 1.5B and 7B fixed-foil curves."""
from __future__ import annotations

import json
import os
from pathlib import Path

A = Path("out/e39_pi_sweep_delta_analysis.json")
B = Path("out/e40_d37n_v11_7b.json")
OUT = Path(os.environ.get("ACRA_FIG_DIR", "figures")) / "fig1_pi_curve.svg"
FONT = "Microsoft YaHei, SimHei, Arial, sans-serif"


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    a = json.loads(A.read_text(encoding="utf-8"))
    b = json.loads(B.read_text(encoding="utf-8"))
    xs = [0.0, 0.25, 0.5, 0.75, 1.0]
    a_y = [a["pi"][str(x)]["delta"] for x in xs]
    a_fit = a["fit_delta"]
    b_y = [b["pi"]["pi"][str(x)]["acc"] - b["pi"]["base"]["M2"]["acc"] for x in xs]
    b_fit = b["pi"]["fit"]
    W, H = 980, 620
    L, R, T, Bm = 100, 50, 70, 90
    xmin, xmax = -0.03, 1.03
    ymin, ymax = -0.68, 0.45

    def sx(x): return L + (x - xmin) / (xmax - xmin) * (W - L - R)
    def sy(y): return T + (ymax - y) / (ymax - ymin) * (H - T - Bm)

    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
         '<rect width="100%" height="100%" fill="white"/>',
         f'<text x="{W/2}" y="34" text-anchor="middle" font-family="{FONT}" font-size="19" font-weight="bold">'
         '固定 foil 混合线：1.5B 与 7B</text>']
    for gy in [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4]:
        y = sy(gy)
        p.append(f'<line x1="{L}" y1="{y:.1f}" x2="{W-R}" y2="{y:.1f}" stroke="#e8e8e8" stroke-width="1"/>')
        p.append(f'<text x="{L-12}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="12" fill="#444">{gy:+.1f}</text>')
    for gx in xs:
        x = sx(gx)
        p.append(f'<line x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{H-Bm}" stroke="#f2f2f2" stroke-width="1"/>')
        p.append(f'<text x="{x:.1f}" y="{H-Bm+22}" text-anchor="middle" font-family="Arial" font-size="12" fill="#444">{gx:.2f}</text>')
    p.append(f'<line x1="{L}" y1="{sy(0):.1f}" x2="{W-R}" y2="{sy(0):.1f}" stroke="#666" stroke-width="1.4" stroke-dasharray="6 4"/>')
    p.append(f'<text x="{W-R-4}" y="{sy(0)-7:.1f}" text-anchor="end" font-family="{FONT}" font-size="11" fill="#666">BM25 基线（Δ=0）</text>')

    # fits
    p.append(f'<line x1="{sx(0):.1f}" y1="{sy(a_fit["intercept"]):.1f}" x2="{sx(1):.1f}" y2="{sy(a_fit["intercept"]+a_fit["slope"]):.1f}" stroke="#1f4e79" stroke-width="2.6"/>')
    p.append(f'<line x1="{sx(0):.1f}" y1="{sy(b_fit["intercept"]):.1f}" x2="{sx(1):.1f}" y2="{sy(b_fit["intercept"]+b_fit["slope"]):.1f}" stroke="#c55a11" stroke-width="2.6" stroke-dasharray="7 3"/>')
    # points
    for x, y in zip(xs, a_y):
        p.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="6.5" fill="#1f4e79" stroke="white" stroke-width="1.5"/>')
    for x, y in zip(xs, b_y):
        p.append(f'<rect x="{sx(x)-5.5:.1f}" y="{sy(y)-5.5:.1f}" width="11" height="11" fill="#c55a11" stroke="white" stroke-width="1.5"/>')
    # pi stars
    for fit, color, label, dy in ((a_fit, "#1f4e79", "1.5B", 0), (b_fit, "#c55a11", "7B", 34)):
        ps = fit["pi_star"]
        p.append(f'<line x1="{sx(ps):.1f}" y1="{T}" x2="{sx(ps):.1f}" y2="{H-Bm}" stroke="{color}" stroke-width="1" stroke-dasharray="3 3"/>')
        p.append(f'<text x="{sx(ps)+6:.1f}" y="{T+18+dy}" font-family="Arial" font-size="12" fill="{color}" font-weight="bold">π*({label})={ps:.3f}</text>')
    # legend
    lx, ly = L + 14, T + 20
    p.append(f'<circle cx="{lx}" cy="{ly}" r="6" fill="#1f4e79"/><text x="{lx+12}" y="{ly+4}" font-family="{FONT}" font-size="12">1.5B：Δ={a_fit["intercept"]:.3f}+{a_fit["slope"]:.3f}π</text>')
    p.append(f'<rect x="{lx-6}" y="{ly+22}" width="12" height="12" fill="#c55a11"/><text x="{lx+12}" y="{ly+32}" font-family="{FONT}" font-size="12">7B：Δ={b_fit["intercept"]:.3f}+{b_fit["slope"]:.3f}π</text>')
    # axis labels
    p.append(f'<text x="{(L+W-R)/2:.1f}" y="{H-30}" text-anchor="middle" font-family="{FONT}" font-size="14">π = P(将 document 分配给 gold turn)</text>')
    p.append(f'<text x="26" y="{(T+H-Bm)/2:.1f}" text-anchor="middle" font-family="Arial" font-size="14" transform="rotate(-90 26 {(T+H-Bm)/2:.1f})">Δ = acc_source(π) − acc_BM25</text>')
    p.append('</svg>')
    OUT.write_text("\n".join(p), encoding="utf-8")
    print(f"[saved] {OUT}")


if __name__ == "__main__":
    main()
