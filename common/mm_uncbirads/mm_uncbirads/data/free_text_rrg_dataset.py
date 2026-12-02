from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mm_uncbirads.data.bus_rrg_dataset import load_manifest

CLINICAL_FIELDS = ["echo", "margin", "shape", "orientation", "calcification", "posterior", "vascularity"]


def read_split(manifest_dir: str | Path, split: str, subset_n: int | None = None) -> list[dict[str, Any]]:
    rows = load_manifest(Path(manifest_dir) / f"{split}.jsonl")
    if subset_n is not None:
        rows = rows[: int(subset_n)]
    return rows


class FreeTextRRGDataset:
    def __init__(self, manifest_dir: str | Path, split: str, input_mode: str = "image_metadata", subset_n: int | None = None, require_image_exists: bool = True):
        self.manifest_dir = Path(manifest_dir)
        self.split = split
        self.input_mode = input_mode
        rows = read_split(self.manifest_dir, split, subset_n)
        self.skipped = []
        self.rows = []
        for r in rows:
            if require_image_exists and not r.get("image_exists", False):
                self.skipped.append({"sample_id": r.get("sample_id"), "reason": "image_missing"})
                continue
            item = {
                "sample_id": str(r.get("sample_id")),
                "patient_id": str(r.get("patient_id")),
                "image_path": r.get("image_path", ""),
                "mask_path": r.get("mask_path", ""),
                "has_mask": bool(r.get("has_mask", False)),
                "prompt": r.get("input_prompt", ""),
                "target": r.get("reference_report", ""),
                "reference_report": r.get("reference_report", ""),
                "clinical_slots": r.get("clinical_slots", {}),
                "metadata": r.get("metadata", {}),
                "split": split,
            }
            if not item["target"].strip():
                self.skipped.append({"sample_id": r.get("sample_id"), "reason": "empty_reference_report"})
                continue
            self.rows.append(item)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]

    def audit(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "usable_samples": len(self.rows),
            "skipped_samples": len(self.skipped),
            "has_mask_count": sum(1 for r in self.rows if r.get("has_mask")),
            "mean_target_chars": sum(len(r["target"]) for r in self.rows) / max(1, len(self.rows)),
        }


def build_slot_vocab(rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    vocab = {f: [] for f in CLINICAL_FIELDS + ["birads"]}
    for r in rows:
        slots = r.get("clinical_slots", {})
        for f in CLINICAL_FIELDS + ["birads"]:
            v = slots.get(f)
            if v not in (None, "") and v not in vocab[f]:
                vocab[f].append(v)
    for f in vocab:
        vocab[f] = sorted(str(x) for x in vocab[f]) or ["unknown"]
    return vocab


class FreeTextRRGCollator:
    def __init__(self, processor_compat: Any, max_length: int = 1024, label_mask_prompt: bool = True):
        self.processor = processor_compat
        self.max_length = int(max_length)
        self.label_mask_prompt = bool(label_mask_prompt)

    def __call__(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        batch = self.processor.build_train_batch(
            images=[s["image_path"] for s in samples],
            prompts=[s["prompt"] for s in samples],
            targets=[s["target"] for s in samples],
            device=None,
            max_length=self.max_length,
            label_mask_prompt=self.label_mask_prompt,
        )
        if batch["labels"].shape != batch["input_ids"].shape:
            raise ValueError("labels.shape must equal input_ids.shape")
        target_counts = (batch["labels"] != -100).sum(dim=1)
        if int(target_counts.min().item()) <= 0:
            raise ValueError("reference_report token labels missing")
        batch["metadata"] = [
            {
                "sample_id": s["sample_id"],
                "patient_id": s["patient_id"],
                "target_token_count": int(target_counts[i].item()),
                "clinical_slots": s.get("clinical_slots", {}),
                "has_mask": bool(s.get("has_mask")),
            }
            for i, s in enumerate(samples)
        ]
        return batch
