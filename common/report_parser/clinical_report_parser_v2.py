"""Clinical report parser, v2 (2026-09-23).

Fixes two bugs of mm_uncbirads/reporting/clinical_report_parser.py that appear after NFKC normalisation turns the
full-width comma '，' into ASCII ',':
  * posterior: the capture r"后方回声([^，。；;]*)" ran past the ASCII comma into the flow sentence
    ("无明显变化,未见明显血流信号"), so the posterior slot silently became a posterior x flow joint label;
  * vascularity: the alternative r"血流信号" (and r"可见[^，。；;]*血流" spanning ASCII commas from the report's opening
    "可见约…") matched every report, so the slot was "有" for every reference and every prediction.
v2 splits clauses on both comma forms, reads posterior and flow from their own clauses, and checks negations first.
Everything else is unchanged from v1 (same field names and label vocabulary)."""
from __future__ import annotations

import math
import re
import unicodedata
from typing import Dict

FIELDS = ["echo", "margin", "shape", "orientation", "calcification", "posterior", "vascularity", "birads", "location", "clock", "size"]
EMPTY = {"", "nan", "none", "null", "未提供", "unknown"}


def normalize_value(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    t = unicodedata.normalize("NFKC", str(v).strip())
    t = t.replace("*", "×").replace("x", "×").replace("X", "×").replace("脳", "×")
    t = re.sub(r"\s+", " ", t).strip()
    if t.lower() in EMPTY:
        return ""
    return t.replace("无明显改变", "无明显变化")


def normalize_birads(t: str) -> str:
    return normalize_value(t).replace("BIRADS", "BI-RADS").replace("BI_RADS", "BI-RADS")


def parse_birads(text):
    text = normalize_birads(text)
    m = re.search(r"BI-RADS\s*([0-6])\s*([abcABC]?)", text, re.I) or \
        re.search(r"BI\s*[- ]?\s*RADS\s*[- ]?\s*([0-6])\s*([abcABC]?)", text, re.I)
    return (m.group(1) + m.group(2).lower()).strip() if m else None


def parse_size(text):
    text = normalize_value(text)
    m = re.search(r"(\d+(?:\.\d+)?)\s*[×xX*]\s*(\d+(?:\.\d+)?)(?:\s*[×xX*]\s*(\d+(?:\.\d+)?))?\s*(cm|mm|厘米|毫米)?", text)
    if not m:
        return None
    parts = [m.group(1), m.group(2)] + ([m.group(3)] if m.group(3) else [])
    return "×".join(parts) + (m.group(4) or "cm")


def _first(text, words):
    for w in words:
        if w and w in text:
            return w
    return None


CLAUSE = re.compile(r"[,，。;；]")


def parse_report(text: str) -> Dict[str, str | None]:
    text = normalize_value(text)
    out = {k: None for k in FIELDS}
    out["birads"] = parse_birads(text)
    out["size"] = parse_size(text)
    out["location"] = _first(text, ["左乳", "右乳", "双乳", "乳腺"])
    m = re.search(r"([0-9]{1,2})\s*点", text)
    out["clock"] = f"{m.group(1)}点" if m else None
    out["echo"] = _first(text, ["低回声", "等回声", "高回声", "混合回声", "无回声", "囊性", "实性"])
    clauses = [c.strip() for c in CLAUSE.split(text) if c.strip()]

    mc = [c for c in clauses if "边界" in c]
    if mc:
        c = mc[0]
        out["margin"] = "不清" if re.search(r"不清|欠清|模糊", c) else ("清" if "清" in c else None)
    if "不规则" in text:
        out["shape"] = "不规则"
    elif "规则" in text:
        out["shape"] = "规则"
    elif "分叶" in text:
        out["shape"] = "分叶"
    if "非平行" in text:
        out["orientation"] = "垂直"
    elif "垂直" in text:
        out["orientation"] = "垂直"
    elif "水平" in text or "平行" in text:
        out["orientation"] = "水平"
    cc = [c for c in clauses if "钙化" in c]
    if cc:
        out["calcification"] = "无" if re.search(r"未见|无", cc[0]) else "有"

    pc = [c for c in clauses if "后方回声" in c]
    if pc:
        c = pc[0].split("后方回声", 1)[1]
        if "增强" in c:
            out["posterior"] = "增强"
        elif "衰减" in c or "声影" in c:
            out["posterior"] = "衰减"
        elif c.strip():
            out["posterior"] = "无明显变化"
    fc = [c for c in clauses if "血流" in c]
    if fc:
        c = fc[0]
        out["vascularity"] = "无" if re.search(r"未见|无|未探及", c) else "有"
    return out


def compare_clinical_slots(pred_slots, ref_slots) -> dict:
    rows, correct, total = {}, 0, 0
    for key in FIELDS:
        ref, pred = ref_slots.get(key), pred_slots.get(key)
        if ref in (None, ""):
            rows[key] = {"available": False, "correct": None, "pred": pred, "ref": ref}
            continue
        ok = pred == ref
        rows[key] = {"available": True, "correct": bool(ok), "pred": pred, "ref": ref}
        correct += int(ok); total += 1
    return {"field_results": rows, "available_fields": total, "correct_fields": correct,
            "field_accuracy": correct / total if total else None}
