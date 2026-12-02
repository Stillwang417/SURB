from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Iterable, List

import numpy as np

from .clinical_report_parser import FIELDS, compare_clinical_slots, parse_report


def _chars(text: str) -> list[str]:
    return [c for c in str(text) if not c.isspace()]


def _ngram_counts(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1)))


def _bleu_n(pred: str, ref: str, n: int) -> float:
    pt = _chars(pred)
    rt = _chars(ref)
    if len(pt) < n or len(rt) < n:
        return 0.0
    pc = _ngram_counts(pt, n)
    rc = _ngram_counts(rt, n)
    overlap = sum(min(v, rc.get(k, 0)) for k, v in pc.items())
    precision = overlap / max(1, sum(pc.values()))
    bp = 1.0 if len(pt) > len(rt) else math.exp(1 - len(rt) / max(1, len(pt)))
    return float(bp * precision)


def _lcs_len(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def _rouge_l(pred: str, ref: str) -> float:
    pt = _chars(pred)
    rt = _chars(ref)
    if not pt or not rt:
        return 0.0
    lcs = _lcs_len(pt, rt)
    prec = lcs / len(pt)
    rec = lcs / len(rt)
    return float(2 * prec * rec / (prec + rec + 1e-12))


def compute_nlg_metrics(pred_texts: Iterable[str], ref_texts: Iterable[str]) -> dict:
    preds = list(pred_texts)
    refs = list(ref_texts)
    out = {"n": len(preds), "skipped_metrics": []}
    for n in [1, 2, 3, 4]:
        vals = [_bleu_n(p, r, n) for p, r in zip(preds, refs)]
        out[f"BLEU-{n}"] = float(np.mean(vals)) if vals else None
    rouge = [_rouge_l(p, r) for p, r in zip(preds, refs)]
    out["ROUGE-L"] = float(np.mean(rouge)) if rouge else None
    try:
        from nltk.translate.meteor_score import meteor_score

        vals = [meteor_score([_chars(r)], _chars(p)) for p, r in zip(preds, refs)]
        out["METEOR"] = float(np.mean(vals)) if vals else None
    except Exception as exc:
        out["METEOR"] = None
        out["skipped_metrics"].append({"metric": "METEOR", "reason": str(exc)[:160]})
    out["CIDEr"] = None
    out["BERTScore"] = None
    out["skipped_metrics"].append({"metric": "CIDEr", "reason": "optional dependency not required for P0"})
    out["skipped_metrics"].append({"metric": "BERTScore", "reason": "optional dependency not required for P0"})
    return out


def _f1_scores(y_true, y_pred):
    labels = sorted(set(y_true) | set(y_pred))
    per = {}
    total = len(y_true)
    weighted = 0.0
    macro_vals = []
    for lab in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p == lab)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lab and p == lab)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        support = sum(1 for t in y_true if t == lab)
        per[str(lab)] = {"precision": prec, "recall": rec, "f1": f1, "support": support}
        macro_vals.append(f1)
        weighted += f1 * support / max(1, total)
    return {"macro_f1": float(np.mean(macro_vals)) if macro_vals else None, "weighted_f1": weighted, "per_class": per}


def _suspicious_from_slots(slots: dict) -> int | None:
    b = slots.get("birads")
    if not b:
        return None
    try:
        return int(str(b)[0]) >= 4
    except Exception:
        return None


def compute_major_error_proxy(pred_text: str, ref_text: str) -> int:
    pred = parse_report(pred_text)
    ref = parse_report(ref_text)
    if not str(pred_text).strip():
        return 1
    if pred.get("birads") is None:
        return 1
    if pred.get("birads") != ref.get("birads"):
        return 1
    ps = _suspicious_from_slots(pred)
    rs = _suspicious_from_slots(ref)
    if ps is not None and rs is not None and ps != rs:
        return 1
    for field in ["margin", "shape", "orientation", "calcification"]:
        if ref.get(field) not in (None, "") and pred.get(field) not in (None, "") and pred.get(field) != ref.get(field):
            return 1
    return 0


def compute_clinical_metrics(pred_texts: Iterable[str], ref_texts: Iterable[str]) -> dict:
    preds = list(pred_texts)
    refs = list(ref_texts)
    pred_slots = [parse_report(x) for x in preds]
    ref_slots = [parse_report(x) for x in refs]
    out = {"n": len(preds)}
    birads_pairs = [(r.get("birads"), p.get("birads")) for p, r in zip(pred_slots, ref_slots) if r.get("birads")]
    if birads_pairs:
        y_true = [a for a, _ in birads_pairs]
        y_pred = [b if b is not None else "__missing__" for _, b in birads_pairs]
        out["BI-RADS_accuracy"] = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
        f1 = _f1_scores(y_true, y_pred)
        out["BI-RADS_macro_F1"] = f1["macro_f1"]
        out["BI-RADS_weighted_F1"] = f1["weighted_f1"]
        out["BI-RADS_per_class"] = f1["per_class"]
    else:
        out["BI-RADS_accuracy"] = None
        out["BI-RADS_macro_F1"] = None
        out["BI-RADS_weighted_F1"] = None

    field_acc = {}
    descriptor_f1 = {}
    for field in FIELDS:
        pairs = [(r.get(field), p.get(field)) for p, r in zip(pred_slots, ref_slots) if r.get(field)]
        if not pairs:
            continue
        y_true = [a for a, _ in pairs]
        y_pred = [b if b is not None else "__missing__" for _, b in pairs]
        field_acc[field] = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
        descriptor_f1[field] = _f1_scores(y_true, y_pred)["macro_f1"]
    out["per_field_accuracy"] = field_acc
    out["per_field_accuracy_mean"] = float(np.mean(list(field_acc.values()))) if field_acc else None
    out["descriptor_macro_F1"] = float(np.mean(list(descriptor_f1.values()))) if descriptor_f1 else None
    major = [compute_major_error_proxy(p, r) for p, r in zip(preds, refs)]
    out["major_clinical_error_rate_auto"] = float(np.mean(major)) if major else None
    out["major_clinical_error_count_auto"] = int(sum(major))
    return out
