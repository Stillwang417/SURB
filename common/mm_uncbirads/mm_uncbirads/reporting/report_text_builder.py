from __future__ import annotations

import math
import re
import unicodedata
from typing import Mapping

EMPTY_VALUES = {"", "nan", "none", "null", "na", "n/a", "无补充", "未填写"}

ALIASES = {
    "sample_id": ["sample_id", "编号", "id", "ID"],
    "patient_id": ["patient_id", "登记号", "患者ID", "病人号"],
    "age": ["age", "年龄"],
    "location": ["location", "位置", "部位"],
    "clock": ["clock", "几点方向", "钟点方向"],
    "echo": ["echo", "回声"],
    "size": ["size", "大小（cm）", "大小", "尺寸"],
    "margin": ["margin", "边界"],
    "shape": ["shape", "形态"],
    "orientation": ["orientation", "方向"],
    "calcification": ["calcification", "钙化"],
    "posterior": ["posterior", "后方回声"],
    "vascularity": ["vascularity", "血流"],
    "conclusion": ["conclusion", "诊断结论"],
    "supplement": ["supplement", "补充"],
}


def normalize_value(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and math.isnan(v):
        return ""
    text = str(v).strip()
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("*", "×").replace("x", "×").replace("X", "×").replace("脳", "×")
    text = re.sub(r"\s+", " ", text).strip()
    if text.lower() in EMPTY_VALUES:
        return ""
    text = text.replace("无明显改变", "无明显变化")
    return text


def _get(row: Mapping, key: str) -> str:
    for name in ALIASES.get(key, [key]):
        if name in row:
            val = normalize_value(row.get(name))
            if val:
                return val
    return ""


def normalize_birads(text: str) -> str:
    text = normalize_value(text)
    if not text:
        return ""
    pattern = re.compile(r"BI\s*[- ]?\s*RADS\s*[- ]?\s*([0-6])\s*([abcABC]?)\s*类?", re.I)

    def repl(m):
        num = m.group(1)
        sub = m.group(2).lower()
        return f"BI-RADS {num}{sub}类"

    text = pattern.sub(repl, text)
    text = re.sub(r"BI-RADS\s+([0-6])([abc]?)类+", r"BI-RADS \1\2类", text, flags=re.I)
    text = re.sub(r"BI-RADS\s+([0-6])\s*类", r"BI-RADS \1类", text, flags=re.I)
    return text


def _phrase_calcification(v: str) -> str:
    v = normalize_value(v)
    if not v:
        return ""
    if v in {"无", "未见", "未见钙化", "无钙化"}:
        return "未见钙化"
    if v in {"有", "可见", "见"}:
        return "可见钙化"
    if "无" in v or "未见" in v:
        return "未见钙化"
    if "钙" in v:
        return v
    return f"{v}钙化"


def _phrase_vascularity(v: str) -> str:
    v = normalize_value(v)
    if not v:
        return ""
    if v in {"无", "未见", "未见血流", "无血流"}:
        return "未见明显血流信号"
    if v in {"有", "可见", "见"}:
        return "可见血流信号"
    if "无" in v or "未见" in v:
        return "未见明显血流信号"
    if "血流" in v:
        return v
    return f"{v}血流信号"


def _size_text(size: str) -> str:
    size = normalize_value(size)
    if not size:
        return ""
    if re.search(r"(cm|mm|厘米|毫米)", size, flags=re.I):
        return size
    return f"{size} cm"


def build_free_text_report(row: Mapping) -> str:
    location = _get(row, "location")
    clock = _get(row, "clock")
    size = _size_text(_get(row, "size"))
    echo = _get(row, "echo")
    margin = _get(row, "margin")
    shape = _get(row, "shape")
    orientation = _get(row, "orientation")
    calcification = _phrase_calcification(_get(row, "calcification"))
    posterior = _get(row, "posterior")
    vascularity = _phrase_vascularity(_get(row, "vascularity"))
    conclusion = normalize_birads(_get(row, "conclusion"))
    supplement = _get(row, "supplement")

    head = "".join([location, clock])
    if not head:
        head = "乳腺"
    lesion = f"{head}可见"
    if size:
        lesion += f"约{size}"
    if echo:
        lesion += f"{echo}结节"
    else:
        lesion += "结节"

    clauses = [lesion]
    if margin:
        clauses.append(f"边界{margin}")
    if shape:
        clauses.append(f"形态{shape}")
    if orientation:
        clauses.append(f"方向{orientation}")
    if calcification:
        clauses.append(calcification)
    if posterior:
        clauses.append(f"后方回声{posterior}")
    if vascularity:
        clauses.append(vascularity)

    report = "，".join(clauses) + "。"
    if conclusion:
        report += f"诊断结论：{conclusion}。"
    if supplement:
        report += f"补充：{supplement}。"
    report = re.sub(r"。+", "。", report)
    return report


def build_metadata_prompt(row: Mapping, mode: str = "image_metadata") -> str:
    mode = (mode or "image_metadata").strip()
    instruction = "请根据乳腺超声图像生成中文自然语言超声报告。输出应为完整报告文本，不要输出JSON或表格。"
    if mode == "image_only":
        return instruction
    if mode != "image_metadata":
        raise ValueError(f"Unsupported input mode: {mode}")
    parts = []
    for label, key in [("年龄", "age"), ("位置", "location"), ("几点方向", "clock"), ("大小", "size")]:
        val = _get(row, key)
        if val:
            parts.append(f"{label}：{val}")
    if not parts:
        return instruction
    return instruction + " 可用临床元数据：" + "；".join(parts) + "。"
