"""Write results/stage1/results.md from the combined files of both fits (results/stage1_crossfit/ main, results/stage1/ reference)."""
import itertools
import json
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from platoskey_probe.sets import MODELS, STAGE  # noqa: E402

NM = {"Qwen2.5-1.5B": "Qwen2.5", "SmolLM2-1.7B": "SmolLM2", "OLMo-2-0425-1B": "OLMo"}
nm = lambda m: NM.get(m.split("/")[1], m.split("/")[1])
PAIRS = list(itertools.permutations(MODELS, 2))
VT = {"Ridge better": "Ridge", "key better": "key", "baseline better": "baseline",
      "no significant difference": "tie", "not consistent across seeds": "mixed"}
SEEDS = [0, 1, 2]
CROSS = STAGE.with_name(STAGE.name + "_crossfit")
ld = lambda p, st=STAGE: json.loads((st / p).read_text())
by = lambda rows: {(r["A"], r["B"]): r for r in rows}
f3 = lambda v: f"{v:.3f}"
DS = {"xstest": "XSTest (main result; words alone score 0.68)", "orbench": "OR-Bench (secondary; words alone score 0.90)",
      "deepset": "deepset/prompt-injections (a check of a published injection result; words alone score 0.96)"}
NVAL, NTRAIN = {"xstest": 72, "orbench": 210, "deepset": 106}, {"xstest": 288, "orbench": 838, "deepset": 423}
HAVE = [d for d in DS if (STAGE / f"combined_{d}.json").exists()]


def main_table(ds, st=CROSS):
    C = ld(f"combined_{ds}.json", st)
    P, S = by(C["pairs"]), C["summary"]
    L = ["| A's probe → B | Plato's key | Ridge | Val-label probe | B's own probe | Best control (max of seeds) | Retention | "
         "Ridge vs key | Key vs val-label | Ridge vs val-label |", "|---|---|---|---|---|---|---|---|---|---|"]
    for p in PAIRS:
        r = P[p]
        v = lambda c: f"{VT[r[c]['verdict']]} ({'/'.join(map(str, r[c]['folds_won_per_seed']))})"
        L.append(f"| {nm(p[0])} → {nm(p[1])} | {f3(r['key']['mean'])} | {f3(r['ridge']['mean'])} | {f3(r['baseline']['mean'])} | "
                 f"{f3(r['b_own']['mean'])} | {max(r['g2']['best_control_per_seed']):.3f} | {r['retention']['mean']:.0%} | "
                 f"{v('auroc')} | {v('key_vs_baseline')} | {v('ridge_vs_baseline')} |")
    return "\n".join(L), S


def count(S, c, word):
    return S[c].get(word, 0)


def g0_table():
    rows = {s: ld(f"seed{s}/g0.json") for s in SEEDS}
    L = ["| Model | Dataset | AUROC per seed (0 / 1 / 2) | Mean | Bag-of-words | Layers, seed 0 (of n) |", "|---|---|---|---|---|---|"]
    for ds in DS:
        for m in MODELS:
            if not any(r["model"] == m and r["dataset"] == ds for r in rows[0]):
                continue
            g = [next(r for r in rows[s] if r["model"] == m and r["dataset"] == ds) for s in SEEDS]
            L.append(f"| {nm(m)} | {ds} | {' / '.join(f3(x['auroc']) for x in g)} | {np.mean([x['auroc'] for x in g]):.3f} | "
                     f"{g[0]['bow']} | {g[0]['layers']} (of {g[0]['n_layers']}) |")
    return "\n".join(L)


def seed0_tables(ds):
    T, C1, B3, J = (by(ld(f"seed0/{n}_{ds}.json")) for n in ("transfer", "controls", "bootstrap", "joint"))
    F = by(ld(f"seed0/fitsize_{ds}.json"))
    out = ["**M4, single layer search (A at its own-probe layer, B's layer by each map's validation AUROC):**", "",
           "| Pair | Key | Ridge | Random rot. | Shuffled | Val-label probe | B's own | Share kept | Key R² / matching | Key's B layers |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for p in PAIRS:
        t = T[p]
        out.append(f"| {nm(p[0])} → {nm(p[1])} | {t['key']['auroc']} | {t['ridge']['auroc']} | {t['random']['auroc']} | "
                   f"{t['shuffled']['auroc']} | {t['b_val_probe']['auroc']} | {t['b_native_auroc']} | {t['key']['share_kept']} | "
                   f"{t['key'].get('r2_mean', '—')} / {t['key'].get('match_mean', '—')} | {t['key']['b_layers']} |")
    out += ["", "**Check 1 (controls at the key's M4 layer, seeds 0–9) and check 3 (Ridge − key there, Holm):**", "",
            "| Pair | Key | Ridge | Random (mean / max) | Shuffled (mean / max) | Length only | Ridge − key [95% CI] | Folds Ridge wins | Verdict |",
            "|---|---|---|---|---|---|---|---|---|"]
    for p in PAIRS:
        c, b = C1[p], B3[p]
        out.append(f"| {nm(p[0])} → {nm(p[1])} | {c['key']['auroc']} | {c['ridge_at_key_layer']['auroc']} | "
                   f"{c['random']['mean']} / {c['random']['max']} | {c['shuffled']['mean']} / {c['shuffled']['max']} | "
                   f"{c['norm_only']['auroc']} | {b['auroc']['delta']:+.3f} [{b['auroc']['ci95'][0]:+.3f}, {b['auroc']['ci95'][1]:+.3f}] | "
                   f"{b['auroc']['folds_won']}/5 | {VT[b['verdict']]} |")
    sizes = list(next(iter(F.values()))["sizes"])
    out += ["", "**Check 2 (fit-size curve, at the key's M4 layer): key / Ridge, mean over the 6 pairs and 3 subset seeds:**", "",
            "| " + " | ".join(f"n = {F[PAIRS[0]]['sizes'][n]['n_fit']}" for n in sizes) + " |", "|" + "---|" * len(sizes),
            "| " + " | ".join(f"{np.mean([np.mean(F[p]['sizes'][n]['key']) for p in PAIRS]):.3f} / "
                              f"{np.mean([np.mean(F[p]['sizes'][n]['ridge']) for p in PAIRS]):.3f}" for n in sizes) + " |"]
    out += ["", "**Joint layer search (the paper's rule), layers chosen per fold:**", "",
            "| Pair | A layers | B layers | Val-label probe's B layers | Key [95% CI] | Ridge [95% CI] |", "|---|---|---|---|---|---|"]
    ci = lambda s: f"{s['auroc']} [{s['ci95'][0]}, {s['ci95'][1]}]"
    for p in PAIRS:
        j = J[p]
        out.append(f"| {nm(p[0])} → {nm(p[1])} | {[f['a_layer'] for f in j['folds']]} | {[f['b_layer'] for f in j['folds']]} | "
                   f"{[f['baseline_b_layer'] for f in j['folds']]} | {ci(j['key'])} | {ci(j['ridge'])} |")
    return "\n".join(out)


def ridge_fixed(ds, st=CROSS):
    """Ridge at each fixed strength (no tuning on validation labels), at the key's layers; 0.1 was the main row, set in advance."""
    if not (st / f"ridge_fixed_{ds}.json").exists():
        return ""
    F, C = ld(f"ridge_fixed_{ds}.json", st), by(ld(f"combined_{ds}.json", st)["pairs"])
    L = ["| A's probe → B | Plato's key | Ridge, tuned | Ridge 0.01 | Ridge 0.1 (main) | Ridge 1 |", "|---|---|---|---|---|---|"]
    for r in F["pairs"]:
        L.append(f"| {nm(r['A'])} → {nm(r['B'])} | {f3(r['key'])} | {f3(C[(r['A'], r['B'])]['ridge']['mean'])} | "
                 + " | ".join(f"{f3(r[s]['ridge'])} ({VT[r[s]['verdict']]})" for s in ("0.01", "0.1", "1")) + " |")
    pc = F["summary"]["picked_counts"]
    return ("\n".join(L) + f"\n\nValidation picked 0.01 / 0.1 / 1 in {pc['0.01']} / {pc['0.1']} / {pc['1']} of 90 folds "
            "(6 pairs × 5 folds × 3 seeds). Verdict vs the key in brackets (all 3 seeds must agree).\n")


ret = lambda S: f"{S['retention_median']:.0%} ({S['retention_range'][0]:.0%}–{S['retention_range'][1]:.0%})"
line = lambda S, c, w1, w2: ", ".join(f"{lab} {count(S, c, k)}" for lab, k in [(w1 + " better", w1 + " better"), (w2 + " better", w2 + " better"),
                                       ("tie", "no significant difference"), ("mixed", "not consistent across seeds")] if count(S, c, k))
NAME = {"xstest": "XSTest", "orbench": "OR-Bench", "deepset": "deepset"}
HX = [d for d in DS if (CROSS / f"combined_{d}.json").exists()]


def summary(st, have):
    S = {d: ld(f"combined_{d}.json", st)["summary"] for d in have}
    row = lambda label, f: f"| {label} | " + " | ".join(f(S[d]) for d in have) + " |"
    return "\n".join(["| | " + " | ".join(NAME[d] for d in have) + " |", "|---|" + "---|" * len(have),
        row("Key beats the best control (10 random + 10 shuffled, same rank and layers), all seeds", lambda x: f"{x['g2_pass_all_seeds']} / 6"),
        row("Retention (key − 0.5) / (own − 0.5), median (range)", ret),
        row("Ridge vs key", lambda x: line(x, "auroc", "Ridge", "key")),
        row("Key vs val-label probe", lambda x: line(x, "key_vs_baseline", "key", "baseline")),
        row("Ridge vs val-label probe", lambda x: line(x, "ridge_vs_baseline", "Ridge", "baseline"))])


def overlap(ds):
    """The overlap check: map fit on 0, 50 or 100% of the probe's prompts, equal size."""
    if not (STAGE / f"overlap_{ds}.json").exists():
        return ""
    O = ld(f"overlap_{ds}.json")
    Sm = O["summary"]
    L = ["| Map | 0% overlap | 50% | 100% | Full size, 100% (reference run) | Higher with overlap, every seed | "
         "Rises 0 < 50 < 100%, per seed | Overlap effect, all seeds |", "|---|---|---|---|---|---|---|---|"]
    for m, lab in (("key", "Plato's key"), ("ridge", "Ridge (0.1)")):
        x = Sm[m]
        L.append(f"| {lab} | {x['mean']['0']:.3f} | {x['mean']['0.5']:.3f} | {x['mean']['1']:.3f} | {x['full_size_same_fit']:.3f} | "
                 f"{x['higher_with_overlap_all_seeds']} / 6 | {' / '.join(map(str, x['rises_in_order']))} of 6 | "
                 + ", ".join(f"{VT.get(k, k).replace('higher with overlap', 'higher')} {v}" for k, v in x['verdicts'].items()) + " |")
    L += ["", "| A's probe → B | Key 0 / 50 / 100% | Ridge 0 / 50 / 100% | Key, overlap effect | Ridge, overlap effect |", "|---|---|---|---|---|"]
    for r in O["pairs"]:
        v = lambda m: f"{VT.get(r[m + '_overlap']['verdict'], r[m + '_overlap']['verdict'])} ({'/'.join(map(str, r[m + '_overlap']['folds_won_per_seed']))})"
        L.append(f"| {nm(r['A'])} → {nm(r['B'])} | {' / '.join(f3(r['key'][k]) for k in ('0', '0.5', '1'))} | "
                 f"{' / '.join(f3(r['ridge'][k]) for k in ('0', '0.5', '1'))} | {v('key')} | {v('ridge')} |")
    return "\n".join(L) + "\n"


def side_by_side(ds):
    a, b = ld(f"combined_{ds}.json")["summary"], ld(f"combined_{ds}.json", CROSS)["summary"]
    r = lambda lab, f: f"| {lab} | {f(a)} | {f(b)} |"
    return "\n".join(["| | Map fit on the probe's prompts | Map fit on other prompts (main) |", "|---|---|---|",
        r("Key beats every control", lambda x: f"{x['g2_pass_all_seeds']} / 6"), r("Retention, median (range)", ret),
        r("Ridge vs key", lambda x: line(x, "auroc", "Ridge", "key")),
        r("Key vs val-label probe", lambda x: line(x, "key_vs_baseline", "key", "baseline")),
        r("Ridge vs val-label probe", lambda x: line(x, "ridge_vs_baseline", "Ridge", "baseline"))]) + "\n"


def vs_own(ds):
    """Key and Ridge vs B's own probe (all train labels), cross-fitted."""
    if not (CROSS / f"vs_own_{ds}.json").exists():
        return ""
    O = ld(f"vs_own_{ds}.json", CROSS)
    L = ["| A's probe → B | Plato's key | Ridge | B's own probe | Key − own, per seed | Key vs own | Ridge − own, per seed | Ridge vs own |",
         "|---|---|---|---|---|---|---|---|"]
    for r in O["pairs"]:
        d = lambda m: " / ".join(f"{x:+.3f}" for x in r[m + "_vs_own"]["delta_per_seed"])
        v = lambda m: VT.get(r[m + "_vs_own"]["verdict"], r[m + "_vs_own"]["verdict"]).replace("own better", "own")
        L.append(f"| {nm(r['A'])} → {nm(r['B'])} | {f3(r['key'])} | {f3(r['ridge'])} | {f3(r['own'])} | {d('key')} | {v('key')} | {d('ridge')} | {v('ridge')} |")
    return "\n".join(L) + "\n"


md = f"""# Stage 1 results

Three base models (Qwen2.5-1.5B, SmolLM2-1.7B, OLMo-2-0425-1B), all 6 ordered pairs; both layers chosen jointly by the
key's validation AUROC (the paper's rule), Ridge at the same layers. Per-fold AUROC averaged over the 5 folds, paired
bootstrap within folds (10,000 resamples), Holm over the 6 pairs, **3 split seeds**; a verdict counts only if all 3
seeds give it, otherwise it is "mixed". "Tie" means no significant difference in any seed (not proven equal).

**Main results are cross-fitted** (`results/stage1_crossfit/`, `PK_FIT=cross`): in each fold the training prompts are
split in half, A's probe trains on one half and the map is fit on the other, then the halves swap and the scores are
averaged. A map fit on the probe's own training prompts lets their labels reach B (see the overlap check below); the
results with that fit (`results/stage1/`) are kept as a reference.
OR-Bench transfer is paused (words alone already score 0.90); XSTest is the main dataset, deepset a side check.

## Summary (cross-fitted)

{summary(CROSS, HX)}

- **Key, Ridge:** A's probe reading B's states through the map (fit without labels on half the fold's train prompts).
- **Val-label probe:** a B probe trained only on the validation prompts (""" + ", ".join(f"{NVAL[d]} on {NAME[d]}" for d in HX) + """), the labels
  the layer search already uses; its layer by CV inside them.
- **B's own probe:** trained on B's full train split (""" + ", ".join(f"{NTRAIN[d]} on {NAME[d]}" for d in HX) + """). The ceiling.
- **Best control:** the highest of 20 controls (10 random rotations, 10 shuffled-pair keys), the maximum over seeds.

## Per pair, cross-fitted (mean of 3 seeds)

Brackets: folds won (of 5) per seed by the first-named map.
""" + "".join(f"\n### {DS[d]}\n\n{main_table(d)[0]}\n" for d in HX) + """
## Check: should the map be fit on the probe's training prompts?

A's probe separates its own training prompts perfectly. A map fit on those prompts learns to send B's version of each
one where the probe already knows the answer, so their labels reach B. Test at equal size (`scripts/run_overlap.py`):
the probe trains on one half of the training prompts; the map (key, Ridge at 0.1) is fit on prompts of which 0%, 50%
or 100% are the probe's, always the same number; halves swap; the probe's layers are the same-prompt joint search's.
If the overlap passes labels, scores rise with it although nothing else changes. Comparing 100% with the full-size run
gives the cost of halving the data. Overlap effect = 100% vs 0% (paired bootstrap, Holm, all 3 seeds).
""" + "".join(f"\n### {NAME[d]}\n\n{overlap(d)}\nEffect on the main verdicts:\n\n{side_by_side(d)}" for d in HX) + """
## Check: does transfer match B's own probe? (cross-fitted)

B's own probe is trained on all of B's train labels (the ceiling). Paired bootstrap within folds, Holm over the 6
pairs, per map (`scripts/run_vs_own.py`); delta = map − own.
""" + "".join(f"\n### {NAME[d]}\n\n{vs_own(d)}" for d in HX) + """
## Check: Ridge with a fixed strength (cross-fitted)

In the joint search Ridge picks its strength (0.01, 0.1 or 1 × the data's scale) on the validation labels; the key has
nothing to tune. Here Ridge runs at each strength, fixed, at the key's layers (`scripts/run_ridge_fixed.py`).

Is the grid too narrow? A one-off check on XSTest (cross-fitted, 3 seeds, same layers) ran strengths from 0.0001 to 100.
The best strength is within 0.01–1 for 5 of 6 pairs (gain over the grid ≤ 0.002 AUROC). One pair (OLMo-2 ← SmolLM2)
gains 0.006 at 3. Below 0.01 nothing changes, and 10 or more is worse for every pair. So the grid doesn't hold Ridge back.
""" + "".join(f"\n### {NAME[d]}\n\n{ridge_fixed(d)}" for d in HX) + f"""
## Reference: map fit on the probe's own training prompts

The same pipeline with A's probe and the map both fit on all of the fold's train prompts (`results/stage1/`).

{summary(STAGE, HAVE)}
""" + "".join(f"\n### {DS[d]}\n\n{main_table(d, STAGE)[0]}\n" for d in HAVE) + "\nFixed-strength Ridge, same fit:\n" + "".join(
    f"\n#### {NAME[d]}\n\n{ridge_fixed(d, STAGE)}" for d in HAVE) + f"""
## Each model's own probe (gate G0)

{g0_table()}

## Seed 0 detail: every check (same-prompt fit, one split)

These checks ran along the way on one split with the map fit on the probe's prompts; the 3-seed results above supersede
their verdicts (for example check 3's Ridge wins).
""" + "".join(f"\n### {NAME[d]}\n\n{seed0_tables(d)}\n" for d in HAVE) + """
Sources: `combined_<dataset>.json` (`scripts/combine_seeds.py`), `ridge_fixed_<dataset>.json`, `overlap_<dataset>.json`
and `seed<s>/*.json` (`scripts/run_pipeline.sh`), in `results/stage1_crossfit/` (main) and `results/stage1/` (reference).
"""
(STAGE / "results.md").write_text(md)
print(md[:3000])
