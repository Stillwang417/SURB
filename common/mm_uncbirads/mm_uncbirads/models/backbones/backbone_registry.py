from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .hf_medical_vlm_backbone import HFMedicalVLMBackbone


MODEL_ID_ALIASES = {
    "ZJU-AI4H/Hulu-Med-14B": "hulumed14b",
    "ZJU-AI4H/Hulu-Med-7B": "hulumed7b",
    "google/medgemma-27b-it": "medgemma27b",
    "Qwen/Qwen3.5-9B": "qwen35_9b",
}


def infer_backbone_family(model_id_or_dir: str) -> str:
    value = str(model_id_or_dir)
    for model_id, alias in MODEL_ID_ALIASES.items():
        if model_id in value or model_id.replace("/", "__") in value:
            return alias
    lower = value.lower()
    if "hulu-med" in lower:
        return "hulumed"
    if "medgemma" in lower:
        return "medgemma"
    if "qwen" in lower:
        return "qwen"
    return "unknown"


def build_backbone(config: Mapping[str, Any]) -> HFMedicalVLMBackbone:
    return HFMedicalVLMBackbone(config)


def resolve_local_dir(model_id: str, root: str | Path = (__import__("os").environ["SURB_ROOT"] + "/mm_uncbirads/checkpoints/backbones")) -> str:
    return str(Path(root) / model_id.replace("/", "__"))
