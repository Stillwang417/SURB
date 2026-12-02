#!/usr/bin/env python3
# BrEaST 外部验证清单构建器（预登记协议 v1，2026-08-28）
# 输出 manifests_breast/test.jsonl，schema 与内部 FreeTextRRGDataset 完全一致
import csv, json, os
from PIL import Image
import numpy as np

EV = (__import__("os").environ["SURB_ROOT"] + "/external_val")
IMG = os.path.join(EV, "BrEaST-Lesions_USG-images_and_masks")
MAP = json.load(open(os.path.join(EV, "slot_mapping_v1.json")))
PIXEL_UNIT_CM = True   # Pixel_size 按 cm/px 解读；换算后超出 [0.2,6.0]cm 视为异常 -> 未提供

def map_slot(slot, raw):
    raw = (raw or "").strip()
    if not raw or raw == "not applicable": return None
    if slot == "margin":
        return "清" if raw == "circumscribed" else ("不清" if raw.startswith("not circumscribed") else None)
    if slot == "posterior" and raw == "combined": return "EXCLUDE_SLOT"
    m = MAP[slot].get(raw)
    return m

def size_from_mask(mask_path, px_cm):
    try:
        a = np.array(Image.open(mask_path).convert("L")) > 127
        if not a.any(): return None
        ys, xs = np.where(a)
        h = (ys.max()-ys.min()+1) * px_cm
        w = (xs.max()-xs.min()+1) * px_cm
        lo, hi = sorted([h, w])
        if hi < 0.2 or hi > 6.0: return None
        return f"{hi:.1f}×{lo:.1f}"
    except Exception:
        return None

rows_out, skipped, nosize = [], [], 0
with open(os.path.join(EV, "breast_clinical.csv")) as f:
    rd = list(csv.DictReader(f))
for r in rd:
    cid = r["CaseID"].strip()
    if r["BIRADS"].strip() == "1" or r["Classification"].strip() == "normal":
        skipped.append(cid); continue
    img = os.path.join(IMG, r["Image_filename"].strip())
    if not os.path.exists(img):
        skipped.append(cid + "_noimg"); continue
    mask_rel = (r["Mask_tumor_filename"] or "").strip().split("&")[0]
    mask = os.path.join(IMG, mask_rel) if mask_rel else ""
    age = r["Age"].strip()
    age = age if age.isdigit() else "未提供"
    size = None
    if mask and os.path.exists(mask):
        try: px = float(r["Pixel_size"])
        except ValueError: px = None
        if px: size = size_from_mask(mask, px if PIXEL_UNIT_CM else px/10.0)
    if size is None: nosize += 1; size = "未提供"
    slots = {
        "shape": map_slot("shape", r["Shape"]),
        "margin": map_slot("margin", r["Margin"]),
        "echo": map_slot("echo", r["Echogenicity"]),
        "posterior": map_slot("posterior", r["Posterior_features"]),
        "calcification": map_slot("calcification", r["Calcifications"]),
        "orientation": None, "vascularity": None,
        "birads": r["BIRADS"].strip(),
    }
    prompt = ("请根据乳腺超声图像生成中文自然语言超声报告。输出应为完整报告文本，不要输出JSON或表格。 "
              f"可用临床元数据：年龄：{age}；位置：未提供；几点方向：未提供；大小：{size}。")
    rows_out.append({
        "sample_id": f"breast_{cid}", "patient_id": f"breast_{cid}",
        "image_path": img, "image_exists": True,
        "mask_path": mask if mask and os.path.exists(mask) else "", "has_mask": bool(mask and os.path.exists(mask)),
        "metadata": {"编号": f"breast_{cid}", "登记号": f"breast_{cid}", "年龄": age, "位置": "未提供",
                      "几点方向": "未提供", "回声": "", "大小（cm）": size, "边界": "", "形态": "",
                      "方向": "", "钙化": "", "后方回声": "", "血流": "", "诊断结论": "", "补充": ""},
        "input_mode": "image_metadata", "input_prompt": prompt,
        "reference_report": "外部验证占位参考文本。", "clinical_slots": slots, "split": "test",
    })
os.makedirs(os.path.join(EV, "manifests_breast"), exist_ok=True)
with open(os.path.join(EV, "manifests_breast/test.jsonl"), "w") as f:
    for row in rows_out:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
sizes = [row["metadata"]["大小（cm）"] for row in rows_out if row["metadata"]["大小（cm）"] != "未提供"]
print(f"写出 {len(rows_out)} 例（剔除 {len(skipped)}: {skipped}），大小未提供 {nosize} 例")
print("大小样例:", sizes[:8])
import collections
print("BI-RADS 分布:", dict(collections.Counter(r["clinical_slots"]["birads"] for r in rows_out)))
