#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from peft import PeftModel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mm_uncbirads.data.free_text_rrg_dataset import FreeTextRRGDataset
from mm_uncbirads.models.backbones.hulumed_processor_compat import HuluMedProcessorCompat, sanitize_error
from mm_uncbirads.models.backbones.lora_utils import load_hulumed_model_for_lora
from mm_uncbirads.reporting.clinical_report_parser import FIELDS, compare_clinical_slots, parse_report
from mm_uncbirads.reporting.generation_extract import safe_extract_generated_ids
from mm_uncbirads.reporting.rrg_metrics import compute_clinical_metrics, compute_nlg_metrics


SENSITIVE = re.compile(r"(HF_TOKEN|hf_[A-Za-z0-9]{20,}|Authorization\s*:|secret\s*=|password\s*=|paramiko|ssh\.connect)", re.I)
BI_RADS_RE = re.compile(r"(BI[-\s]?RADS|BI\s*[- ]?\s*RADS|BI-RADS\s*[0-6]|BI\s*RADS\s*[0-6])", re.I)
CLINICAL_KEYWORDS = [
    "低回声", "等回声", "高回声", "无回声", "混合回声", "囊性", "实性",
    "边界清", "边界不清", "边界欠清", "形态规则", "形态不规则",
    "水平", "垂直", "平行", "非平行", "钙化", "未见钙化",
    "后方回声", "增强", "衰减", "血流", "BI-RADS", "结节", "肿块", "左乳", "右乳",
]


def redact_text(text: str) -> str:
    return SENSITIVE.sub("[REDACTED]", text)


def redact(obj: Any) -> Any:
    return json.loads(redact_text(json.dumps(obj, ensure_ascii=False, default=str)))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(redact(obj), ensure_ascii=False, indent=2), encoding="utf-8")


def norm_text(s: Any) -> str:
    s = str(s or "").lower()
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"[，。；：、,.?!？！;:：\\-\\s]", "", s)
    return s


def char_overlap_ratio(a: str, b: str) -> float:
    aa, bb = norm_text(a), norm_text(b)
    if not aa or not bb:
        return 0.0
    ca, cb = Counter(aa), Counter(bb)
    inter = sum(min(ca[k], cb[k]) for k in ca)
    return inter / max(1, min(len(aa), len(bb)))


def keyword_set(text: str) -> set[str]:
    return {kw for kw in CLINICAL_KEYWORDS if kw.lower() in str(text).lower()}


def clinical_keyword_metrics(preds: Iterable[str], refs: Iterable[str]) -> dict[str, Any]:
    tp = fp = fn = 0
    per = []
    for p, r in zip(preds, refs):
        ps, rs = keyword_set(p), keyword_set(r)
        cur_tp, cur_fp, cur_fn = len(ps & rs), len(ps - rs), len(rs - ps)
        tp += cur_tp
        fp += cur_fp
        fn += cur_fn
        prec = cur_tp / (cur_tp + cur_fp) if cur_tp + cur_fp else 0.0
        rec = cur_tp / (cur_tp + cur_fn) if cur_tp + cur_fn else 0.0
        per.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "F1": f1, "macro_sample_F1": float(np.mean(per)) if per else None}


def is_free_text_valid(text: str) -> bool:
    t = str(text or "").strip()
    if not t:
        return False
    if t.startswith("{") or t.startswith("["):
        return False
    if "```" in t or "|" in t:
        return False
    return bool(re.search(r"(乳|结节|肿块|囊肿|BI[- ]?RADS|诊断|超声)", t, re.I))


def slot_unknown_rate(slots: list[dict[str, Any]]) -> float:
    total = missing = 0
    for s in slots:
        for f in FIELDS:
            total += 1
            if s.get(f) in (None, "", "unknown"):
                missing += 1
    return missing / total if total else 0.0


def prompt_leakage(row: dict[str, Any]) -> dict[str, Any]:
    prompt = row.get("prompt", "")
    ref = row.get("reference_report", "")
    ref_slots = row.get("clinical_slots", {}) or parse_report(ref)
    hits = []
    # These metadata fields are allowed in prompts by design.
    allowed = {"location", "clock", "size"}
    for k, v in ref_slots.items():
        if k in allowed or v in (None, ""):
            continue
        if len(norm_text(v)) >= 2 and norm_text(v) in norm_text(prompt):
            hits.append({"slot": k, "value": v})
    contains_report = bool(norm_text(ref) and norm_text(ref) in norm_text(prompt))
    contains_birads = bool(BI_RADS_RE.search(prompt))
    return {
        "sample_id": row.get("sample_id"),
        "target_slot_hit_count": len(hits),
        "target_slot_hits": hits,
        "prompt_contains_reference_report": contains_report,
        "prompt_contains_birads": contains_birads,
        "direct_leakage": bool(contains_report or contains_birads or hits),
    }


def load_report_model(base_model_dir: str, adapter_dir: str):
    base = load_hulumed_model_for_lora(base_model_dir, quantization="4bit")
    ap = Path(adapter_dir)
    if (ap / "lora_adapter").exists():
        ap = ap / "lora_adapter"
    model = PeftModel.from_pretrained(base, str(ap), is_trainable=False)
    if hasattr(model, "config"):
        model.config.use_cache = False
    model.eval()
    return model


def read_existing(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                out[str(r.get("sample_id"))] = r
            except Exception:
                continue
    return out


@torch.no_grad()
def generate_predictions(model, processor, rows: list[dict[str, Any]], out_path: Path, device: torch.device, max_new_tokens: int, heartbeat_path: Path) -> list[dict[str, Any]]:
    existing = read_existing(out_path)
    preds = list(existing.values())
    done = set(existing)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if existing else "w"
    start = time.time()
    with out_path.open(mode, encoding="utf-8") as f:
        for idx, row in enumerate(rows):
            sid = str(row.get("sample_id"))
            if sid in done:
                continue
            rec = {
                "sample_id": sid,
                "patient_id": row.get("patient_id"),
                "image_path": row.get("image_path"),
                "prompt": row.get("prompt", ""),
                "reference_report": row.get("reference_report", ""),
            }
            try:
                inputs = processor.build_generate_inputs(row["image_path"], row["prompt"], device=device, max_prompt_tokens=768, max_new_tokens=max_new_tokens)
                mi = processor.model_input_keys(inputs)
                output_ids = model.generate(**mi, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1)
                gen_ids, trace = safe_extract_generated_ids(output_ids, mi.get("input_ids"))
                text = processor.decode(gen_ids.detach().cpu())[0] if gen_ids.numel() else ""
                rec.update({"generated_report": text.strip(), "generation_error": None, "extract_trace": trace})
            except Exception as exc:
                rec.update({"generated_report": "", "generation_error": sanitize_error(exc), "extract_trace": {}})
            rec["parsed_reference_slots"] = parse_report(rec["reference_report"])
            rec["parsed_generated_slots"] = parse_report(rec["generated_report"])
            rec["clinical_slot_comparison"] = compare_clinical_slots(rec["parsed_generated_slots"], rec["parsed_reference_slots"])
            rec = redact(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            preds.append(rec)
            done.add(sid)
            if len(preds) % 5 == 0 or idx + 1 == len(rows):
                elapsed = time.time() - start
                write_json(heartbeat_path, {
                    "status": "generating",
                    "completed": len(preds),
                    "total": len(rows),
                    "elapsed_sec": elapsed,
                    "avg_sec_per_new_sample": elapsed / max(1, len(preds) - len(existing)),
                    "last_sample_id": sid,
                })
    return preds


def template_audit(preds: list[dict[str, Any]]) -> dict[str, Any]:
    gens = [p.get("generated_report", "") for p in preds]
    refs = [p.get("reference_report", "") for p in preds]
    overlaps = [char_overlap_ratio(g, r) for g, r in zip(gens, refs) if g and r]
    exact = sum(1 for g, r in zip(gens, refs) if norm_text(g) and norm_text(g) == norm_text(r))
    unique = len(set(norm_text(g) for g in gens if norm_text(g)))
    valid_n = max(1, sum(1 for g in gens if norm_text(g)))
    high = sum(1 for x in overlaps if x >= 0.9)
    return {
        "n": len(preds),
        "unique_generated_count": unique,
        "unique_generated_rate": unique / valid_n,
        "exact_copy_count": exact,
        "exact_copy_rate": exact / max(1, len(preds)),
        "mean_generated_reference_char_overlap": float(np.mean(overlaps)) if overlaps else None,
        "high_overlap_ge_0.9_count": high,
        "high_overlap_ge_0.9_rate": high / max(1, len(overlaps)),
        "template_inflation_risk": bool(overlaps and high / len(overlaps) >= 0.5),
        "BLEU_ROUGE_status": "secondary_lexical_metrics_due_to_template_risk",
    }


def suspicious_from_birads(b: Any) -> int | None:
    if b in (None, ""):
        return None
    s = str(b).lower().strip()
    m = re.match(r"([0-6])", s)
    if not m:
        return None
    return int(int(m.group(1)) >= 4)


def binary_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    if not y_true:
        return {"n": 0, "F1": None, "precision": None, "recall": None}
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"n": len(y_true), "positive_true": sum(y_true), "positive_pred": sum(y_pred), "precision": prec, "recall": rec, "F1": f1}


def diagnosis_metrics(preds: list[dict[str, Any]], clinical: dict[str, Any]) -> dict[str, Any]:
    st, sp = [], []
    for p in preds:
        rt = suspicious_from_birads((p.get("parsed_reference_slots") or {}).get("birads"))
        rp = suspicious_from_birads((p.get("parsed_generated_slots") or {}).get("birads"))
        if rt is None or rp is None:
            continue
        st.append(rt)
        sp.append(rp)
    susp = binary_metrics(st, sp)
    susp["AUROC"] = None
    susp["AUROC_status"] = "unavailable_no_probability_score"
    return {
        "BI-RADS_accuracy": clinical.get("BI-RADS_accuracy"),
        "BI-RADS_macro_F1": clinical.get("BI-RADS_macro_F1"),
        "BI-RADS_weighted_F1": clinical.get("BI-RADS_weighted_F1"),
        "BI-RADS_per_class": clinical.get("BI-RADS_per_class"),
        "suspicious_from_birads": susp,
    }


def build_side_by_side(preds: list[dict[str, Any]], path: Path, limit: int = 100) -> None:
    lines = ["# Stage508 Full-test Side-by-side Report Samples", ""]
    for rec in preds[:limit]:
        lines.extend([
            f"## sample_id={rec.get('sample_id')}",
            f"- Prompt: {rec.get('prompt', '')}",
            f"- Reference: {rec.get('reference_report', '')}",
            f"- Generated: {rec.get('generated_report', '')}",
            f"- Reference slots: `{json.dumps(rec.get('parsed_reference_slots', {}), ensure_ascii=False)}`",
            f"- Generated slots: `{json.dumps(rec.get('parsed_generated_slots', {}), ensure_ascii=False)}`",
            "",
        ])
    path.write_text(redact_text("\n".join(lines) + "\n"), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest_dir", default="outputs/mm_uncbirads_fulltrain_v1/rrg_stage470_ua_lg_free_text/data")
    ap.add_argument("--base_model_dir", default=(__import__("os").environ["SURB_ROOT"] + "/mm_uncbirads/checkpoints/backbones/ZJU-AI4H__Hulu-Med-14B"))
    ap.add_argument("--adapter_dir", default="outputs/mm_uncbirads_fulltrain_v1/rrg_stage470_ua_lg_free_text/stage499_two_stage_lg_rrg/best_report_checkpoint")
    ap.add_argument("--output_dir", default="outputs/mm_uncbirads_fulltrain_v1/rrg_stage470_ua_lg_free_text/stage508_stage499_full_test_report")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max_new_tokens", type=int, default=160)
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds = FreeTextRRGDataset(args.manifest_dir, args.split, input_mode="image_metadata", require_image_exists=True)
    rows = ds.rows
    exact_n = len(rows)
    write_json(out / "dataset_audit.json", {"split": args.split, "exact_usable_n": exact_n, "skipped": ds.skipped[:50], "has_mask_count": sum(1 for r in rows if r.get("has_mask"))})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = HuluMedProcessorCompat(args.base_model_dir, image_max_size=256)
    model = load_report_model(args.base_model_dir, args.adapter_dir)
    preds = generate_predictions(model, processor, rows, out / "full_test_predictions.jsonl", device, args.max_new_tokens, out / "heartbeat.json")
    preds = sorted(preds, key=lambda r: str(r.get("sample_id")))
    refs = [p["reference_report"] for p in preds]
    gens = [p["generated_report"] for p in preds]
    nlg = compute_nlg_metrics(gens, refs)
    clinical = compute_clinical_metrics(gens, refs)
    kw = clinical_keyword_metrics(gens, refs)
    gen_slots = [p["parsed_generated_slots"] for p in preds]
    nonempty = sum(1 for g in gens if g.strip()) / max(1, len(gens))
    schema_valid = sum(1 for g in gens if is_free_text_valid(g)) / max(1, len(gens))
    leakage_rows = [prompt_leakage(r) for r in rows]
    leak_count = sum(1 for r in leakage_rows if r["direct_leakage"])
    leakage = {
        "n": len(leakage_rows),
        "direct_target_leakage_count": leak_count,
        "direct_target_leakage_rate": leak_count / max(1, len(leakage_rows)),
        "verdict": "pass_no_direct_target_leakage" if leak_count == 0 else "fail_direct_target_leakage",
        "samples": leakage_rows,
    }
    template = template_audit(preds)
    diag = diagnosis_metrics(preds, clinical)
    metrics = {
        "stage": "508",
        "checkpoint": "Stage499 B_joint report-best",
        "adapter_dir": args.adapter_dir,
        "split": args.split,
        "exact_test_n": exact_n,
        "prediction_n": len(preds),
        "non_empty_generation_rate": nonempty,
        "schema_validity": schema_valid,
        "schema_definition": "free-text report validity: non-empty, non-JSON/table, contains report-like clinical text",
        "BLEU-1": nlg.get("BLEU-1"),
        "BLEU-2": nlg.get("BLEU-2"),
        "BLEU-4": nlg.get("BLEU-4"),
        "ROUGE-L": nlg.get("ROUGE-L"),
        "BLEU_ROUGE_status": "secondary_lexical_metrics",
        "descriptor_macro_F1": clinical.get("descriptor_macro_F1"),
        "clinical_keyword_precision": kw["precision"],
        "clinical_keyword_recall": kw["recall"],
        "clinical_keyword_F1": kw["F1"],
        "clinical_slot_accuracy_mean": clinical.get("per_field_accuracy_mean"),
        "clinical_slot_F1": clinical.get("descriptor_macro_F1"),
        "BI-RADS_accuracy": clinical.get("BI-RADS_accuracy"),
        "BI-RADS_macro_F1": clinical.get("BI-RADS_macro_F1"),
        "BI-RADS_weighted_F1": clinical.get("BI-RADS_weighted_F1"),
        "suspicious_F1": diag["suspicious_from_birads"].get("F1"),
        "suspicious_AUROC": None,
        "suspicious_AUROC_status": "unavailable_no_probability_score",
        "unknown_field_rate": slot_unknown_rate(gen_slots),
        "template_copying_rate": template.get("exact_copy_rate"),
        "report_uniqueness": template.get("unique_generated_rate"),
        "target_leakage_verdict": leakage["verdict"],
        "template_inflation_risk": template["template_inflation_risk"],
        "acceptance_non_empty_ge_0.95": nonempty >= 0.95,
        "acceptance_no_direct_target_leakage": leakage["verdict"] == "pass_no_direct_target_leakage",
        "primary_metrics": ["descriptor_macro_F1", "clinical_slot_accuracy_mean", "clinical_slot_F1", "BI-RADS_accuracy", "BI-RADS_macro_F1"],
        "secondary_metrics": ["BLEU-1", "BLEU-2", "BLEU-4", "ROUGE-L"],
    }
    write_json(out / "full_test_report_metrics.json", metrics)
    write_json(out / "clinical_slot_metrics.json", {"clinical": clinical, "clinical_keyword": kw, "per_field_accuracy": clinical.get("per_field_accuracy")})
    write_json(out / "diagnosis_metrics.json", diag)
    write_json(out / "leakage_audit.json", leakage)
    write_json(out / "template_inflation_audit.json", template)
    build_side_by_side(preds, out / "side_by_side_100.md", limit=100)
    sensitive_hits = []
    for root, _, files in os.walk(out):
        for name in files:
            p = Path(root) / name
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if SENSITIVE.search(text):
                sensitive_hits.append(str(p))
    write_json(out / "sensitive_check_strict.json", {"hits": sensitive_hits, "hit_count": len(sensitive_hits)})
    write_json(out / "heartbeat.json", {"status": "completed", "exact_test_n": exact_n, "prediction_n": len(preds), "output_dir": str(out)})
    print(json.dumps(redact(metrics), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
