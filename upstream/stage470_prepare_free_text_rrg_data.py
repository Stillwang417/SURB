#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from mm_uncbirads.data.bus_rrg_dataset import build_manifest_rows, write_jsonl


def _safe_counter(rows, key):
    vals = []
    for r in rows:
        v = r.get("metadata", {}).get(key, "")
        if v:
            vals.append(v)
    return dict(Counter(vals).most_common())


def main():
    ap = argparse.ArgumentParser(description="Prepare patient-level free-text breast ultrasound RRG manifests.")
    ap.add_argument("--xlsx", required=True)
    ap.add_argument("--image_root", default=None)
    ap.add_argument("--mask_root", default=None)
    ap.add_argument("--out_dir", default="outputs/mm_uncbirads_fulltrain_v1/rrg_stage470_ua_lg_free_text/data")
    ap.add_argument("--split_key", default="登记号")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--input_mode", choices=["image_only", "image_metadata"], default="image_metadata")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, summary = build_manifest_rows(
        args.xlsx,
        image_root=args.image_root,
        mask_root=args.mask_root,
        split_key=args.split_key,
        seed=args.seed,
        input_mode=args.input_mode,
    )

    for split in ["train", "val", "test"]:
        write_jsonl(out / f"{split}.jsonl", [r for r in rows if r["split"] == split])
        write_jsonl(out / "splits" / f"patient_level_{split}.jsonl", [{"patient_id": p} for p in sorted({r["patient_id"] for r in rows if r["split"] == split})])

    conclusions = [r["metadata"].get("诊断结论", "") for r in rows if r["metadata"].get("诊断结论", "")]
    stats = {
        **summary,
        "xlsx": args.xlsx,
        "image_root": args.image_root,
        "mask_root": args.mask_root,
        "split_key": args.split_key,
        "seed": args.seed,
        "BI-RADS_distribution": dict(Counter([r["clinical_slots"].get("birads") or "missing" for r in rows]).most_common()),
        "conclusion_unique_count": len(set(conclusions)),
        "top_20_conclusions": dict(Counter(conclusions).most_common(20)),
        "descriptor_distributions": {
            "回声": _safe_counter(rows, "回声"),
            "边界": _safe_counter(rows, "边界"),
            "形态": _safe_counter(rows, "形态"),
            "方向": _safe_counter(rows, "方向"),
            "钙化": _safe_counter(rows, "钙化"),
            "后方回声": _safe_counter(rows, "后方回声"),
            "血流": _safe_counter(rows, "血流"),
        },
        "missing_field_count": {
            key: sum(1 for r in rows if not r.get("metadata", {}).get(key, ""))
            for key in ["年龄", "位置", "几点方向", "回声", "大小（cm）", "边界", "形态", "方向", "钙化", "后方回声", "血流", "诊断结论"]
        },
    }
    (out / "data_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "split_summary.json").write_text(json.dumps({k: stats[k] for k in ["n_rows", "n_unique_patients", "split_patient_counts", "split_row_counts", "missing_image_count", "mask_subset_count"]}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats["split_row_counts"], ensure_ascii=False))
    if stats["missing_image_count"]:
        print(f"WARNING: missing_image_count={stats['missing_image_count']}. Check image id/path mapping.")


if __name__ == "__main__":
    main()
