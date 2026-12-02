from __future__ import annotations

import re
from typing import Dict

from .report_text_builder import normalize_birads, normalize_value

FIELDS = ["echo", "margin", "shape", "orientation", "calcification", "posterior", "vascularity", "birads", "location", "clock", "size"]


def parse_birads(text: str) -> str | None:
    text = normalize_birads(text)
    m = re.search(r"BI-RADS\s*([0-6])\s*([abcABC]?)", text, re.I)
    if not m:
        m = re.search(r"BI\s*[- ]?\s*RADS\s*[- ]?\s*([0-6])\s*([abcABC]?)", text, re.I)
    if not m:
        return None
    return (m.group(1) + m.group(2).lower()).strip()


def parse_size(text: str) -> str | None:
    text = normalize_value(text)
    m = re.search(r"(\d+(?:\.\d+)?)\s*[×xX*]\s*(\d+(?:\.\d+)?)(?:\s*[×xX*]\s*(\d+(?:\.\d+)?))?\s*(cm|mm|厘米|毫米)?", text)
    if not m:
        return None
    unit = m.group(4) or "cm"
    parts = [m.group(1), m.group(2)]
    if m.group(3):
        parts.append(m.group(3))
    return "×".join(parts) + unit


def _contains_any(text: str, words):
    for word in words:
        if word and word in text:
            return word
    return None


def _parse_location(text: str) -> str | None:
    loc = _contains_any(text, ["左乳", "右乳", "双乳", "乳腺"])
    return loc


def _parse_clock(text: str) -> str | None:
    m = re.search(r"([0-9]{1,2})\s*点", text)
    return f"{m.group(1)}点" if m else None


def parse_report(text: str) -> Dict[str, str | None]:
    text = normalize_value(text)
    out = {k: None for k in FIELDS}
    out["birads"] = parse_birads(text)
    out["size"] = parse_size(text)
    out["location"] = _parse_location(text)
    out["clock"] = _parse_clock(text)
    out["echo"] = _contains_any(text, ["低回声", "等回声", "高回声", "混合回声", "无回声", "囊性", "实性"])

    if re.search(r"边界[^，。；;]*不清|边界欠清|边界模糊", text):
        out["margin"] = "不清"
    elif re.search(r"边界[^，。；;]*清", text):
        out["margin"] = "清"

    if "不规则" in text:
        out["shape"] = "不规则"
    elif "规则" in text:
        out["shape"] = "规则"
    elif "分叶" in text:
        out["shape"] = "分叶"

    if "垂直" in text:
        out["orientation"] = "垂直"
    elif "水平" in text:
        out["orientation"] = "水平"
    elif "平行" in text:
        out["orientation"] = "水平"
    elif "非平行" in text:
        out["orientation"] = "垂直"

    if re.search(r"未见[^，。；;]*钙化|无[^，。；;]*钙化|无钙化", text):
        out["calcification"] = "无"
    elif "钙化" in text:
        out["calcification"] = "有"

    if "后方回声" in text:
        m = re.search(r"后方回声([^，。；;]*)", text)
        out["posterior"] = normalize_value(m.group(1)) if m else None
    elif "无明显变化" in text:
        out["posterior"] = "无明显变化"
    elif "增强" in text:
        out["posterior"] = "增强"
    elif "衰减" in text:
        out["posterior"] = "衰减"

    if re.search(r"可见[^，。；;]*血流|有[^，。；;]*血流|血流信号", text):
        out["vascularity"] = "有"
    elif re.search(r"未见[^，。；;]*血流|无[^，。；;]*血流|无血流", text):
        out["vascularity"] = "无"
    return out


def compare_clinical_slots(pred_slots, ref_slots) -> dict:
    rows = {}
    correct = 0
    total = 0
    for key in FIELDS:
        ref = ref_slots.get(key)
        pred = pred_slots.get(key)
        if ref in (None, ""):
            rows[key] = {"available": False, "correct": None, "pred": pred, "ref": ref}
            continue
        ok = pred == ref
        rows[key] = {"available": True, "correct": bool(ok), "pred": pred, "ref": ref}
        correct += int(ok)
        total += 1
    return {"field_results": rows, "available_fields": total, "correct_fields": correct, "field_accuracy": correct / total if total else None}
