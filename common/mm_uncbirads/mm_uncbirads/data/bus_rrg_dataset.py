from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable

import pandas as pd

from mm_uncbirads.reporting.clinical_report_parser import parse_report
from mm_uncbirads.reporting.report_text_builder import ALIASES, build_free_text_report, build_metadata_prompt, normalize_value


def get_field(row: dict, key: str) -> str:
    for name in ALIASES.get(key, [key]):
        if name in row:
            val = normalize_value(row.get(name))
            if val:
                return val
    return ""


def get_split_value(row: dict, split_key: str, row_index: int | None = None) -> str:
    for key in [split_key, "登记号", "patient_id", "患者ID", "病人号"]:
        if key in row:
            val = normalize_value(row.get(key))
            if val:
                return val
    val = get_field(row, "patient_id")
    if val:
        return val
    return f"__row_{row_index}" if row_index is not None else ""


def read_xlsx_rows(xlsx_path: str | Path) -> list[dict]:
    df = pd.read_excel(xlsx_path)
    return [{str(k): v for k, v in row.items()} for row in df.to_dict(orient="records")]


def build_image_index(image_root: str | Path | None) -> dict[str, str]:
    if not image_root:
        return {}
    root = Path(image_root)
    index = {}
    if not root.exists():
        return index
    for ext in ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.JPG", "*.PNG", "*.JPEG", "*.BMP"]:
        for p in root.rglob(ext):
            index.setdefault(p.stem, str(p))
    return index


def build_mask_index(mask_root: str | Path | None) -> dict[str, str]:
    if not mask_root:
        return {}
    root = Path(mask_root)
    index = {}
    if not root.exists():
        return index
    for ext in ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.json", "*.JPG", "*.PNG", "*.JPEG", "*.BMP"]:
        for p in root.rglob(ext):
            index.setdefault(p.stem, str(p))
    return index


def patient_level_split(rows: list[dict], split_key: str = "登记号", ratios=(0.70, 0.15, 0.15), seed: int = 42) -> dict[str, set[str]]:
    patients = sorted({get_split_value(r, split_key, i) for i, r in enumerate(rows)})
    rng = random.Random(seed)
    rng.shuffle(patients)
    n = len(patients)
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    train = set(patients[:n_train])
    val = set(patients[n_train : n_train + n_val])
    test = set(patients[n_train + n_val :])
    return {"train": train, "val": val, "test": test}


def assign_split(patient_id: str, split_sets: dict[str, set[str]]) -> str:
    for split, vals in split_sets.items():
        if patient_id in vals:
            return split
    return "test"


def build_manifest_rows(
    xlsx_path: str | Path,
    image_root: str | Path | None = None,
    mask_root: str | Path | None = None,
    split_key: str = "登记号",
    seed: int = 42,
    input_mode: str = "image_metadata",
) -> tuple[list[dict], dict]:
    rows = read_xlsx_rows(xlsx_path)
    image_index = build_image_index(image_root)
    mask_index = build_mask_index(mask_root)
    split_sets = patient_level_split(rows, split_key=split_key, seed=seed)
    manifests = []
    for i, row in enumerate(rows):
        sample_id = get_field(row, "sample_id") or str(i + 1)
        patient_id = get_split_value(row, split_key, i) or sample_id
        image_path = image_index.get(sample_id, "")
        mask_path = mask_index.get(sample_id, "")
        metadata = {str(k): normalize_value(v) for k, v in row.items()}
        reference_report = build_free_text_report(row)
        item = {
            "sample_id": sample_id,
            "patient_id": patient_id,
            "image_path": image_path,
            "image_exists": bool(image_path and Path(image_path).exists()),
            "mask_path": mask_path,
            "has_mask": bool(mask_path and Path(mask_path).exists()),
            "metadata": metadata,
            "input_mode": input_mode,
            "input_prompt": build_metadata_prompt(row, input_mode),
            "reference_report": reference_report,
            "clinical_slots": parse_report(reference_report),
            "split": assign_split(patient_id, split_sets),
        }
        manifests.append(item)
    summary = {
        "n_rows": len(rows),
        "n_unique_patients": len({m["patient_id"] for m in manifests}),
        "split_patient_counts": {k: len(v) for k, v in split_sets.items()},
        "split_row_counts": {s: sum(1 for m in manifests if m["split"] == s) for s in ["train", "val", "test"]},
        "missing_image_count": sum(1 for m in manifests if not m["image_exists"]),
        "mask_subset_count": sum(1 for m in manifests if m["has_mask"]),
    }
    return manifests, summary


def write_jsonl(path: str | Path, rows: Iterable[dict]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_manifest(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows
