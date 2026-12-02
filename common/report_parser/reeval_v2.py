#!/usr/bin/env python3
"""Re-evaluate every in-domain report prediction file with the fixed parser (v2) next to the original parser (v1).

Metrics per file (n = 444 test reports):
  desc7_f1   mean over the seven image descriptors of the per-descriptor macro-F1   <- metric used in the revised paper
  desc7_acc  mean per-descriptor accuracy over the seven descriptors
  field11_f1 v1-style mean over all 11 fields (7 descriptors + BI-RADS + location + clock + size)   <- old "descriptor macro-F1"
  birads_acc / birads_f1 (unchanged by the fix), E_C = 1[A_7 < 6/7] count
v1 numbers are reproduced to check file identity against the paper; v2 references come from the reference report parsed by v2
(validated 3000/3000 against the registry fields)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, (__import__("os").environ["SURB_ROOT"] + "/reeval_v2_new"))
import clinical_report_parser_v1 as V1
import clinical_report_parser_v2 as V2

D7 = ["echo", "margin", "shape", "orientation", "calcification", "posterior", "vascularity"]


def f1s(yt, yp):
    labs = sorted(set(yt) | set(yp)); vals = []
    for lab in labs:
        tp = sum(1 for t, p in zip(yt, yp) if t == lab and p == lab)
        fp = sum(1 for t, p in zip(yt, yp) if t != lab and p == lab)
        fn = sum(1 for t, p in zip(yt, yp) if t == lab and p != lab)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        vals.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(vals)) if vals else None


def load(path):
    rows = []
    for l in open(path, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            g = r.get("generated_report") or r.get("prediction") or r.get("pred") or r.get("generated") or ""
            ref = r.get("reference_report") or r.get("reference") or r.get("ref") or ""
            rows.append((str(r.get("sample_id") or r.get("id")), g, ref))
    return rows


def evaluate(rows, P, fields):
    ps = [P.parse_report(g) for _, g, _ in rows]
    rs = [P.parse_report(r) for _, _, r in rows]
    acc, f1 = {}, {}
    for f in fields:
        pairs = [(r.get(f), p.get(f)) for p, r in zip(ps, rs) if r.get(f)]
        if not pairs:
            continue
        yt = [a for a, _ in pairs]; yp = [b if b is not None else "__missing__" for _, b in pairs]
        acc[f] = sum(t == p for t, p in zip(yt, yp)) / len(yt); f1[f] = f1s(yt, yp)
    a7, ec = [], []
    for (sid, _, _), p, r in zip(rows, ps, rs):
        av = [f for f in D7 if r.get(f)]
        c = sum(p.get(f) == r.get(f) for f in av)
        a7.append((sid, c, len(av))); ec.append(int(len(av) == 7 and c / 7 < 6 / 7))
    out = {"n": len(rows),
           "desc7_f1": float(np.mean([f1[f] for f in D7 if f in f1])),
           "desc7_acc": float(np.mean([acc[f] for f in D7 if f in acc])),
           "field11_f1": float(np.mean(list(f1.values()))),
           "field11_acc": float(np.mean(list(acc.values()))),
           "per_f1": {k: round(v, 4) for k, v in f1.items()}, "per_acc": {k: round(v, 4) for k, v in acc.items()},
           "EC": int(sum(ec)), "A7_hist": {str(k): int(sum(1 for _, c, n in a7 if n == 7 and c == k)) for k in range(8)}}
    if "birads" in f1:
        out["birads_acc"] = acc["birads"]; out["birads_f1"] = f1["birads"]
    out["_a7"] = {sid: [c, n] for sid, c, n in a7}
    return out


def main():
    spec = json.load(open(sys.argv[1])); res = {}
    for name, path in spec.items():
        if not Path(path).exists():
            res[name] = {"missing": path}; print("MISSING", name, path, flush=True); continue
        rows = load(path)
        r1 = evaluate(rows, V1, V1.FIELDS); r2 = evaluate(rows, V2, V2.FIELDS)
        res[name] = {"path": path, "v1": {k: v for k, v in r1.items() if k != "_a7"}, "v2": {k: v for k, v in r2.items() if k != "_a7"},
                     "a7_v2": r2["_a7"], "a7_v1": r1["_a7"]}
        print(f"{name:34s} n={r2['n']:3d} | v1 f11={r1['field11_f1']:.4f} d7={r1['desc7_f1']:.4f} EC={r1['EC']:3d} | "
              f"v2 f11={r2['field11_f1']:.4f} d7={r2['desc7_f1']:.4f} acc7={r2['desc7_acc']:.4f} EC={r2['EC']:3d} "
              f"| BI-RADS acc {r2.get('birads_acc', float('nan')):.4f} f1 {r2.get('birads_f1', float('nan')):.4f}", flush=True)
    json.dump(res, open(sys.argv[2], "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
