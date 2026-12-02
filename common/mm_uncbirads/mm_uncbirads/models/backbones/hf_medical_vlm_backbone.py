from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch

from mm_uncbirads.models.backbones.hulumed_processor_compat import HuluMedProcessorCompat


@dataclass
class HFBackboneGeneration:
    text: str
    loader_class: str
    mode: str
    prompt: str
    qwen_prefix_ready: bool


class HFMedicalVLMBackbone:
    """Adapter for medical VLM decoder/reasoner backbones.

    Two modes are supported.

    `gum_prefix_decoder` is the GUM-BI-RADS main-method path. Independent
    encoders, grounding, evidence chain, adapter tokens, and GECCU produce a
    structured prompt/prefix contract. The external backbone is used only for
    report decoding and reasoning.

    `external_vlm_baseline` directly sends image + prompt to the external VLM
    and is intended only as a baseline.
    """

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = dict(config)
        self.model_id = str(self.config.get("model_id", ""))
        self.local_dir = str(self.config.get("local_dir", ""))
        self.mode = str(self.config.get("mode", "gum_prefix_decoder"))
        self.trust_remote_code = bool(self.config.get("trust_remote_code", True))
        self.device_map = str(self.config.get("device_map", "auto"))
        self.quantization = str(self.config.get("quantization", "none"))
        self.freeze_backbone = bool(self.config.get("freeze_backbone", True))
        self.torch_dtype_name = str(self.config.get("torch_dtype", "bfloat16"))
        self.processor = None
        self.tokenizer = None
        self.compat = None
        self.model = None
        self.loader_class = "not_loaded"

    @property
    def torch_dtype(self) -> torch.dtype:
        return {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }.get(self.torch_dtype_name, torch.bfloat16)

    def load(self) -> None:
        import transformers
        from transformers import AutoModelForCausalLM, AutoModelForVision2Seq, AutoProcessor, AutoTokenizer

        self.compat = HuluMedProcessorCompat(self.local_dir, trust_remote_code=self.trust_remote_code, local_files_only=True)
        self.processor = self.compat
        self.tokenizer = self.compat.tokenizer

        kwargs: dict[str, Any] = {
            "trust_remote_code": self.trust_remote_code,
            "local_files_only": True,
            "device_map": self.device_map,
        }
        if self.quantization == "4bit":
            kwargs["load_in_4bit"] = True
        else:
            kwargs["torch_dtype"] = self.torch_dtype

        classes: list[tuple[str, Any]] = []
        image_text_cls = getattr(transformers, "AutoModelForImageTextToText", None)
        if image_text_cls is not None:
            classes.append(("AutoModelForImageTextToText", image_text_cls))
        classes.append(("AutoModelForVision2Seq", AutoModelForVision2Seq))
        classes.append(("AutoModelForCausalLM", AutoModelForCausalLM))
        errors = []
        for name, cls in classes:
            try:
                self.model = cls.from_pretrained(self.local_dir, **kwargs)
                self.loader_class = name
                break
            except Exception as exc:
                errors.append(f"{name}: {repr(exc)}")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        if self.model is None:
            raise RuntimeError("Could not load HF medical VLM backbone: " + " | ".join(errors))
        if self.freeze_backbone:
            for param in self.model.parameters():
                param.requires_grad = False
        self.model.eval()

    def is_loaded(self) -> bool:
        return self.model is not None

    def build_gum_prompt(
        self,
        clinical_text: str,
        evidence_plan: Mapping[str, Any] | None = None,
        geccu: Mapping[str, Any] | None = None,
        adapter_token_summary: str | None = None,
    ) -> str:
        lines = [
            "You are a grounded breast ultrasound report decoder.",
            "Use only the provided GUM-BI-RADS evidence chain, lesion evidence, uncertainty, and allowed clinical context.",
            "Return JSON with keys: findings, birads_features, birads_category, malignancy_suspicion, uncertainty, evidence_sentences.",
            "",
            "Allowed clinical context:",
            clinical_text or "N/A",
            "",
            "GUM evidence plan:",
            str(evidence_plan or {}),
            "",
            "GECCU uncertainty:",
            str(geccu or {}),
        ]
        if adapter_token_summary:
            lines.extend(["", "Adapter prefix summary:", adapter_token_summary])
        lines.append("Do not invent unsupported lesion localization. If bbox/mask evidence is absent, state that supervised localization is unavailable.")
        return "\n".join(lines)

    def build_external_baseline_prompt(self, clinical_text: str) -> str:
        return "\n".join(
            [
                "You are a breast ultrasound radiology report generation model.",
                "Generate a concise structured report.",
                "Return JSON with keys: findings, birads_features, birads_category, malignancy_suspicion, uncertainty, evidence_sentences.",
                "",
                "Clinical context:",
                clinical_text or "N/A",
            ]
        )

    def _prepare_inputs(self, prompt: str, image: Any | None = None) -> dict[str, Any]:
        if self.compat is None:
            self.compat = HuluMedProcessorCompat(self.local_dir, trust_remote_code=self.trust_remote_code, local_files_only=True)
            self.processor = self.compat
            self.tokenizer = self.compat.tokenizer
        return self.compat.build_generate_inputs(
            image=image,
            prompt=prompt,
            device=None,
            dtype=None,
            max_prompt_tokens=int(self.config.get("max_prompt_tokens", 768)),
            max_new_tokens=int(self.config.get("max_new_tokens", 256)),
            add_generation_prompt=True,
        )

    def generate(
        self,
        prompt: str,
        image: Any | None = None,
        max_new_tokens: int = 256,
    ) -> HFBackboneGeneration:
        if self.model is None:
            self.load()
        assert self.model is not None
        inputs = self._prepare_inputs(prompt, image=image)
        device = next(self.model.parameters()).device
        moved = self.compat.model_input_keys(inputs) if self.compat is not None else inputs
        moved = {key: value.to(device) if torch.is_tensor(value) else value for key, value in moved.items()}
        with torch.no_grad():
            if hasattr(self.model, "generate"):
                output_ids = self.model.generate(**moved, max_new_tokens=max_new_tokens, do_sample=False)
            else:
                outputs = self.model(**moved)
                text = f"forward_ok logits_shape={tuple(outputs.logits.shape)}"
                return HFBackboneGeneration(text=text, loader_class=self.loader_class, mode=self.mode, prompt=prompt, qwen_prefix_ready=True)
        decoder = self.compat if self.compat is not None else (self.processor if self.processor is not None and hasattr(self.processor, "batch_decode") else self.tokenizer)
        if decoder is None:
            text = str(output_ids.detach().cpu().tolist()[:20])
        else:
            decoded = decoder.batch_decode(output_ids.detach().cpu(), skip_special_tokens=True)
            text = decoded[0] if decoded else ""
        return HFBackboneGeneration(text=text, loader_class=self.loader_class, mode=self.mode, prompt=prompt, qwen_prefix_ready=True)


def summarize_adapter_tokens(token_metadata: Sequence[Sequence[Mapping[str, Any]]] | None) -> str:
    if not token_metadata:
        return "No adapter token metadata."
    roles: dict[str, int] = {}
    for row in token_metadata:
        for item in row:
            role = str(item.get("token_role", "unknown"))
            roles[role] = roles.get(role, 0) + 1
    return ", ".join(f"{key}:{value}" for key, value in sorted(roles.items()))
