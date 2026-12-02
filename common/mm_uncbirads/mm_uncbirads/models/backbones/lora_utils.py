from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import torch

from .hulumed_processor_compat import patch_hulumed_dynamic_module_cache


PREFERRED_LORA_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def gpu_total_memory_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    props = torch.cuda.get_device_properties(0)
    return float(props.total_memory) / (1024**3)


def recommended_quantization() -> str:
    return "none" if gpu_total_memory_gb() >= 80.0 else "4bit"


def build_bnb_config(load_in_4bit: bool = True, compute_dtype: torch.dtype = torch.bfloat16) -> Any:
    from transformers import BitsAndBytesConfig

    if not load_in_4bit:
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )


def load_hulumed_model_for_lora(
    model_dir: str | Path,
    quantization: str = "4bit",
    trust_remote_code: bool = True,
    device_map: str = "auto",
    torch_dtype: torch.dtype = torch.bfloat16,
) -> torch.nn.Module:
    from transformers import AutoModelForCausalLM

    patch_hulumed_dynamic_module_cache(model_dir)
    kwargs: dict[str, Any] = {
        "trust_remote_code": trust_remote_code,
        "local_files_only": True,
        "device_map": device_map,
    }
    if quantization == "4bit":
        kwargs["quantization_config"] = build_bnb_config(True, torch_dtype)
    else:
        kwargs["torch_dtype"] = torch_dtype
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), **kwargs)
    if hasattr(model, "config"):
        model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if quantization == "4bit":
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    return model


def _is_linear_like(module: torch.nn.Module) -> bool:
    name = module.__class__.__name__.lower()
    return isinstance(module, torch.nn.Linear) or "linear" in name


def scan_linear_module_suffixes(model: torch.nn.Module, limit: int = 400) -> list[str]:
    suffixes: list[str] = []
    for name, module in model.named_modules():
        if _is_linear_like(module):
            suffixes.append(name.split(".")[-1])
    ordered = sorted(set(suffixes))
    return ordered[:limit]


def find_lora_target_modules(model: torch.nn.Module) -> tuple[list[str], list[str]]:
    suffixes = scan_linear_module_suffixes(model)
    targets = [suffix for suffix in PREFERRED_LORA_SUFFIXES if suffix in suffixes]
    if not targets:
        targets = suffixes[:12]
    return targets, suffixes


def attach_lora(
    model: torch.nn.Module,
    target_modules: list[str] | None = None,
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
) -> torch.nn.Module:
    from peft import LoraConfig, TaskType, get_peft_model

    if target_modules is None:
        target_modules, _ = find_lora_target_modules(model)
    config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=target_modules,
    )
    peft_model = get_peft_model(model, config)
    return peft_model


def count_parameters(model: torch.nn.Module) -> dict[str, float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "trainable_ratio": float(trainable / total) if total else 0.0,
    }


def clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
