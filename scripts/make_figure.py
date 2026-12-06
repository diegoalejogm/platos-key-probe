#!/usr/bin/env python3
"""The figure: per pair, Plato's key and Ridge (mean of the split seeds; line = union of the seeds' 95% CIs), the
72-label probe, the best control and B's own probe, from the result files.

Writes results/stage1/figure_<dataset>.svg (1600 x 900). Usage: python scripts/make_figure.py --dataset xstest --title "..."
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from platoskey_probe.sets import DATASETS, FIT, STAGE, ROOT as DATA  # noqa: E402

NM = {"Qwen2.5-1.5B": "Qwen2.5", "SmolLM2-1.7B": "SmolLM2", "OLMo-2-0425-1B": "OLMo-2"}
KEY, RIDGE, OWN, CTRL, BASE, INK, MUTE, LINE = "#0a5cff", "#14171c", "#00a05a", "#8a929e", "#d9480f", "#14171c", "#5d6573", "#e3e6eb"
NAME = {"xstest": "XSTest", "orbench": "OR-Bench", "deepset": "deepset/prompt-injections"}
nm = lambda m: NM.get(m.split("/")[1], m.split("/")[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="xstest", choices=DATASETS)
    ap.add_argument("--title", required=True)
    a = ap.parse_args()
    BOW = json.loads((DATA / "data" / "stage1" / "baselines.json").read_text())[a.dataset]["bow_auroc"]
    C = json.loads((STAGE / f"combined_{a.dataset}.json").read_text())
    P = {(nm(r["A"]), nm(r["B"])): r for r in C["pairs"]}
    ORDER = list(P)  # the combined file's pair order
    S = C["summary"]
    seeds = [{(nm(r["A"]), nm(r["B"])): r for r in json.loads((STAGE / f"seed{s}" / f"joint_{a.dataset}.json").read_text())}
             for s in C["seeds"]]
    ci = lambda p, m: (min(j[p][m]["ci95"][0] for j in seeds), max(j[p][m]["ci95"][1] for j in seeds))
    sig = S["auroc"].get("Ridge better", 0)
    kb, kw = (S["key_vs_baseline"].get(k, 0) for k in ("key better", "baseline better"))
    up = sum(all(d > 0 for d in r["auroc"]["delta_per_seed"]) for r in C["pairs"])  # Ridge above the key in every seed
    W, H, L, R, T, ROW = 1600, 900, 330, 250, 270, 86
    nv = {"xstest": 72, "orbench": 210, "deepset": 106}[a.dataset]  # validation labels per fold
    lo, hi = 0.5, 1.0
    X = lambda v: L + (v - lo) / (hi - lo) * (W - L - R)
    t = lambda x, y, s, size=24, fill=INK, w=400, anchor="start": (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{w}" text-anchor="{anchor}">{s}</text>')
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="Figtree, Helvetica, Arial, sans-serif"><rect width="{W}" height="{H}" fill="#ffffff"/>',
         t(60, 82, a.title, 40, w=800),
         t(60, 126, f"A's probe reads B through a label-free map fit on " + ("prompts the probe never saw" if FIT == "cross"
             else "the probe's own training prompts") + f". {NAME[a.dataset]}, three 1–2B base models.", 24, MUTE),
         t(60, 160, f"Key beats every control in {S['g2_pass_all_seeds']}/6. Ridge higher in {up}/6 (significant in all {len(seeds)} seeds in {sig}). "
                    + (f"The key never beats a {nv}-label B probe in all {len(seeds)} seeds." if kb == 0 and kw == 0 else
                       f"Key vs a {nv}-label B probe: better in all seeds in {kb}, worse in {kw}."), 24, MUTE)]
    lg = [(KEY, "dot", "Plato's key (rotation + scale)"), (RIDGE, "dot", "Ridge regression"),
          (BASE, "square", f"B probe on {nv} labels"), (OWN, "tick", "B's own probe"), (CTRL, "ring", "best control")]
    x = 60
    for c, kind, label in lg:
        if kind == "dot":
            o.append(f'<circle cx="{x + 9}" cy="213" r="9" fill="{c}"/>')
        elif kind == "square":
            o.append(f'<rect x="{x + 1}" y="205" width="16" height="16" fill="{c}"/>')
        elif kind == "ring":
            o.append(f'<circle cx="{x + 9}" cy="213" r="8" fill="#fff" stroke="{c}" stroke-width="3"/>')
        else:
            o.append(f'<rect x="{x + 7}" y="200" width="4" height="26" rx="2" fill="{c}"/>')
        o.append(t(x + 28, 221, label, 22))
        x += 30 + 12 * len(label) + 40
    for v in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        o.append(f'<line x1="{X(v)}" x2="{X(v)}" y1="{T - 20}" y2="{T + ROW * 6 - 30}" stroke="{LINE}" stroke-width="2"/>')
        o.append(t(X(v), T + ROW * 6, f"{v:.1f}", 22, MUTE, anchor="middle"))
    o.append(t(X(0.5), T + ROW * 6 + 30, "coin flip", 20, MUTE, anchor="middle"))
    o.append(t((L + W - R) / 2, T + ROW * 6 + 30, "AUROC on B's test prompts", 22, MUTE, anchor="middle"))
    for i, p in enumerate(ORDER):
        y, g = T + i * ROW + 20, P[p]
        o.append(t(60, y - 4, f"{p[0]} probe", 24, w=700))
        o.append(t(60, y + 24, f"→ on {p[1]}", 22, MUTE))
        o.append(f'<rect x="{X(g["b_own"]["mean"]) - 2}" y="{y - 15}" width="4" height="30" rx="2" fill="{OWN}"/>')
        o.append(f'<circle cx="{X(max(g["g2"]["best_control_per_seed"]))}" cy="{y}" r="9" fill="#fff" stroke="{CTRL}" stroke-width="3"/>')
        o.append(f'<rect x="{X(g["baseline"]["mean"]) - 8}" y="{y - 8}" width="16" height="16" fill="{BASE}" stroke="#fff" stroke-width="2"/>')
        for m, c, dy in (("ridge", RIDGE, 9), ("key", KEY, -9)):
            a_, b_ = ci(p, m)
            o.append(f'<line x1="{X(a_)}" x2="{X(b_)}" y1="{y + dy}" y2="{y + dy}" stroke="{c}" stroke-width="3" opacity=".55"/>')
            o.append(f'<circle cx="{X(g[m]["mean"])}" cy="{y + dy}" r="9" fill="{c}" stroke="#fff" stroke-width="2"/>')
        o.append(t(W - R + 24, y + 8, f'{g["key"]["mean"]:.3f} / {g["ridge"]["mean"]:.3f} / {g["baseline"]["mean"]:.3f}', 20, MUTE))
    o.append(t(W - R + 24, T - 28, f"key / Ridge / {nv}", 18, MUTE))
    o.append(t(60, H - 36, ("Cross-fitted: probe and map on different halves of the training prompts. " if FIT == "cross" else "")
                           + f"Dots: mean of {len(seeds)} split seeds; lines: widest 95% CI. Layers picked on validation. Words alone: {BOW:.2f}.", 19, MUTE))
    o.append("</svg>")
    out = STAGE / f"figure_{a.dataset}.svg"
    out.write_text("\n".join(o))
    print(out)


if __name__ == "__main__":
    main()
