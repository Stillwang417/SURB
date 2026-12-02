from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Sequence

import torch
from PIL import Image, ImageOps


DEFAULT_IMAGE_TOKEN = "<image>"
SENSITIVE_RE = re.compile(r"(hf_[A-Za-z0-9]{30,}|Authorization\s*:|password\s*=|secret\s*=|token\s*=)", re.IGNORECASE)
HULUMED_REMOTE_FILES = [
    "configuration_hulumed_encoder.py",
    "configuration_hulumed_qwen3.py",
    "image_processing_hulumed.py",
    "modeling_hulumed_encoder.py",
    "modeling_hulumed_qwen3.py",
    "processing_hulumed.py",
]


def sanitize_error(exc: BaseException | str, max_len: int = 700) -> str:
    text = repr(exc) if isinstance(exc, BaseException) else str(exc)
    text = SENSITIVE_RE.sub("[REDACTED]", text)
    return text[:max_len]


def sanitize_traceback(text: str, max_len: int = 5000) -> str:
    return SENSITIVE_RE.sub("[REDACTED]", text or "")[:max_len]


def patch_hulumed_dynamic_module_cache(model_dir: str | Path) -> list[str]:
    """Patch HF dynamic-module cache for Hulu-Med relative imports."""

    model_dir = Path(model_dir)
    patched: list[str] = []
    cache_root = Path(os.environ.get("HF_HOME", (__import__("os").environ["SURB_ROOT"] + "/hf_home"))) / "modules" / "transformers_modules"
    if not cache_root.exists():
        return patched
    candidates = [p for p in cache_root.rglob("*") if p.is_dir() and "Hulu" in str(p)]
    candidates.extend([p for p in cache_root.rglob("*") if p.is_dir() and "hulumed" in str(p).lower()])
    for folder in set(candidates):
        for name in HULUMED_REMOTE_FILES:
            src = model_dir / name
            if src.exists():
                dst = folder / name
                try:
                    if not dst.exists():
                        shutil.copy2(src, dst)
                        patched.append(str(dst))
                except OSError:
                    pass
    return sorted(set(patched))


def load_image(image: Any, image_max_size: int | None = None) -> Image.Image:
    if isinstance(image, Image.Image):
        pil = image.convert("RGB")
    elif isinstance(image, (str, Path)):
        pil = ImageOps.exif_transpose(Image.open(image)).convert("RGB")
    elif torch.is_tensor(image):
        tensor = image.detach().cpu()
        if tensor.ndim == 4:
            tensor = tensor[0]
        if tensor.ndim != 3:
            raise ValueError(f"Cannot convert tensor image with shape {tuple(tensor.shape)}")
        if tensor.shape[0] in {1, 3}:
            tensor = tensor.permute(1, 2, 0)
        arr = tensor.float()
        if arr.min() < 0:
            arr = (arr * 0.5 + 0.5).clamp(0, 1)
        else:
            arr = arr.clamp(0, 1)
        import numpy as np

        pil = Image.fromarray((arr.numpy() * 255).astype(np.uint8)).convert("RGB")
    else:
        raise TypeError(f"Unsupported image type: {type(image)!r}")
    if image_max_size and max(pil.size) > int(image_max_size):
        pil = pil.copy()
        pil.thumbnail((int(image_max_size), int(image_max_size)))
    return pil


class HuluMedProcessorCompat:
    """Compatibility wrapper for Hulu-Med processor, training, and generation.

    The key safety rule is that generation never truncates image placeholder
    tokens after image preprocessing. If text must be shortened, only the text
    prompt is compacted before the image placeholder prefix is created.
    """

    def __init__(
        self,
        model_dir: str | Path,
        trust_remote_code: bool = True,
        local_files_only: bool = True,
        use_fast: bool = True,
        image_max_size: int = 256,
    ) -> None:
        from transformers import AutoImageProcessor, AutoProcessor, AutoTokenizer

        self.model_dir = str(model_dir)
        self.trust_remote_code = bool(trust_remote_code)
        self.local_files_only = bool(local_files_only)
        self.use_fast = bool(use_fast)
        self.image_max_size = int(image_max_size)
        self.processor: Any | None = None
        self.image_processor: Any | None = None
        self.tokenizer: Any | None = None
        self.processor_type = "uninitialized"
        self.auto_processor_error: str | None = None
        self.patched_cache_files = patch_hulumed_dynamic_module_cache(self.model_dir)

        try:
            self.processor = AutoProcessor.from_pretrained(
                self.model_dir,
                trust_remote_code=self.trust_remote_code,
                local_files_only=self.local_files_only,
                use_fast=self.use_fast,
            )
            self.tokenizer = getattr(self.processor, "tokenizer", None)
            self.image_processor = getattr(self.processor, "image_processor", None)
            self.processor_type = "auto_processor"
        except Exception as exc:
            self.auto_processor_error = sanitize_error(exc)
            self.image_processor = AutoImageProcessor.from_pretrained(
                self.model_dir,
                trust_remote_code=self.trust_remote_code,
                local_files_only=self.local_files_only,
            )
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_dir,
                trust_remote_code=self.trust_remote_code,
                local_files_only=self.local_files_only,
                use_fast=self.use_fast,
            )
            self.processor_type = "manual_hulumed_fallback"
        if self.tokenizer is None:
            raise RuntimeError("HuluMedProcessorCompat could not load a tokenizer.")
        if self.image_processor is None and self.processor_type != "auto_processor":
            raise RuntimeError("HuluMedProcessorCompat could not load an image processor.")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def summary(self) -> dict[str, Any]:
        return {
            "processor_type": self.processor_type,
            "auto_processor_error": self.auto_processor_error,
            "tokenizer_class": type(self.tokenizer).__name__ if self.tokenizer is not None else None,
            "image_processor_class": type(self.image_processor).__name__ if self.image_processor is not None else None,
            "patched_cache_file_count": len(self.patched_cache_files),
            "image_max_size": self.image_max_size,
        }

    def _chat_text(self, content: str, add_generation_prompt: bool = True) -> str:
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            try:
                return self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                )
            except Exception:
                pass
        suffix = "\nAssistant:" if add_generation_prompt else ""
        return f"User: {content}{suffix}"

    def _manual_image_inputs(self, images: Sequence[Any]) -> dict[str, Any]:
        pil_images = [load_image(image, image_max_size=self.image_max_size) for image in images]
        image_inputs = self.image_processor(images=pil_images)
        grid_sizes = torch.as_tensor(image_inputs["grid_sizes"], dtype=torch.long)
        merge_sizes = torch.as_tensor(image_inputs["merge_sizes"], dtype=torch.long)
        visual_lengths = (grid_sizes.prod(dim=1) // (merge_sizes ** 2)).long()
        return {
            "pixel_values": torch.as_tensor(image_inputs["pixel_values"], dtype=torch.float32),
            "grid_sizes": grid_sizes,
            "merge_sizes": merge_sizes,
            "modals": ["image"] * len(pil_images),
            "visual_lengths": visual_lengths,
            "resized_image_sizes": [list(img.size) for img in pil_images],
        }

    def _tokenize_batch(
        self,
        texts: Sequence[str],
        device: torch.device | str | None,
        max_length: int | None,
    ) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            list(texts),
            return_tensors="pt",
            padding=True,
            truncation=max_length is not None,
            max_length=max_length,
        )
        if device is not None:
            encoded = {k: v.to(device) if torch.is_tensor(v) else v for k, v in encoded.items()}
        return encoded

    def _image_token_id(self) -> int | None:
        try:
            idx = self.tokenizer.convert_tokens_to_ids(DEFAULT_IMAGE_TOKEN)
            if idx is not None and int(idx) >= 0 and idx != self.tokenizer.unk_token_id:
                return int(idx)
        except Exception:
            pass
        try:
            ids = self.tokenizer(DEFAULT_IMAGE_TOKEN, add_special_tokens=False)["input_ids"]
            return int(ids[0]) if len(ids) == 1 else None
        except Exception:
            return None

    def _count_image_placeholders(self, input_ids: torch.Tensor) -> int | None:
        image_token_id = self._image_token_id()
        if image_token_id is None:
            return None
        return int((input_ids == image_token_id).sum().item())

    def compact_prompt(self, prompt: str, max_prompt_tokens: int | None = None) -> str:
        if not max_prompt_tokens or max_prompt_tokens <= 0:
            return prompt
        ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        if len(ids) <= max_prompt_tokens:
            return prompt
        keep_head = min(160, max_prompt_tokens // 3)
        keep_tail = max(64, max_prompt_tokens - keep_head)
        compact_ids = ids[:keep_head] + ids[-keep_tail:]
        compact = self.tokenizer.decode(compact_ids, skip_special_tokens=True)
        return "\n".join(
            [
                "[Prompt compacted for generation; image tokens were not truncated.]",
                compact,
                "Return only one valid JSON object. Do not use markdown or code fences.",
            ]
        )

    def describe_batch(self, batch: dict[str, Any], prompt: str | None = None, target: str | None = None) -> dict[str, Any]:
        trace: dict[str, Any] = {}
        for key, value in batch.items():
            if torch.is_tensor(value):
                trace[f"{key}.shape"] = list(value.shape)
                if key in {"grid_sizes", "merge_sizes", "visual_lengths", "prompt_lengths"}:
                    trace[f"{key}.value"] = value.detach().cpu().tolist()
            elif isinstance(value, list):
                trace[f"{key}.len"] = len(value)
                if key in {"modals", "resized_image_sizes"}:
                    trace[f"{key}.value"] = value
        if "input_ids" in batch and torch.is_tensor(batch["input_ids"]):
            trace["image_placeholder_count"] = self._count_image_placeholders(batch["input_ids"])
            trace["input_token_count"] = int(batch["input_ids"].shape[-1])
        if "visual_lengths" in batch and torch.is_tensor(batch["visual_lengths"]):
            trace["expected_image_token_count"] = int(batch["visual_lengths"].sum().item())
        if prompt is not None:
            trace["prompt_char_length"] = len(prompt)
            trace["prompt_token_length_text_only"] = len(self.tokenizer(prompt, add_special_tokens=False)["input_ids"])
        if target is not None:
            trace["target_char_length"] = len(target)
            trace["target_token_length"] = len(self.tokenizer(target, add_special_tokens=False)["input_ids"])
        return trace

    def build_generate_inputs(
        self,
        image: Any | None,
        prompt: str,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        max_prompt_tokens: int | None = None,
        max_new_tokens: int = 512,
        add_generation_prompt: bool = True,
        truncate_text_only: bool = True,
    ) -> dict[str, Any]:
        """Build model.generate inputs without labels or unsafe truncation."""

        if self.processor_type == "auto_processor" and self.processor is not None:
            try:
                pil = load_image(image, image_max_size=self.image_max_size) if image is not None else None
                text_prompt = self.compact_prompt(prompt, max_prompt_tokens) if truncate_text_only else prompt
                if pil is not None:
                    messages = [{"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": text_prompt}]}]
                    text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
                    inputs = self.processor(text=[text], images=[pil], return_tensors="pt")
                else:
                    text = self._chat_text(text_prompt, add_generation_prompt=add_generation_prompt)
                    inputs = self.tokenizer([text], return_tensors="pt", padding=True)
                return self._move_batch(dict(inputs), device=device, dtype=dtype)
            except Exception:
                pass

        images = [image] if image is not None else []
        image_inputs = self._manual_image_inputs(images) if images else None
        text_prompt = self.compact_prompt(prompt, max_prompt_tokens) if truncate_text_only else prompt
        image_prefix = ""
        if image_inputs is not None:
            image_prefix = DEFAULT_IMAGE_TOKEN * int(image_inputs["visual_lengths"][0].item()) + "\n"
        text = self._chat_text(image_prefix + text_prompt, add_generation_prompt=add_generation_prompt)
        batch = self._tokenize_batch([text], device=None, max_length=None)
        if image_inputs is not None:
            batch.update({k: v for k, v in image_inputs.items() if k not in {"visual_lengths", "resized_image_sizes"}})
            batch["visual_lengths"] = image_inputs["visual_lengths"]
            batch["resized_image_sizes"] = image_inputs["resized_image_sizes"]
        return self._move_batch(batch, device=device, dtype=dtype)

    def build_inputs(
        self,
        image: Any | None,
        prompt: str,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        add_generation_prompt: bool = True,
        max_length: int | None = None,
    ) -> dict[str, Any]:
        # Backward-compatible generation path. max_length is interpreted as a
        # text-only prompt budget, not as an unsafe full input truncation.
        return self.build_generate_inputs(
            image=image,
            prompt=prompt,
            device=device,
            dtype=dtype,
            max_prompt_tokens=max_length,
            add_generation_prompt=add_generation_prompt,
            truncate_text_only=True,
        )

    def build_train_batch(
        self,
        images: Sequence[Any] | Any | None,
        prompts: Sequence[str] | str,
        targets: Sequence[str] | str,
        device: torch.device | str | None = None,
        max_length: int | None = 1024,
        label_mask_prompt: bool = True,
        dtype: torch.dtype | None = None,
    ) -> dict[str, Any]:
        if isinstance(prompts, str):
            prompts = [prompts]
        if isinstance(targets, str):
            targets = [targets]
        if images is None:
            image_list: list[Any] = []
        elif isinstance(images, Sequence) and not isinstance(images, (str, bytes, Image.Image)):
            image_list = list(images)
        else:
            image_list = [images]
        if image_list and len(image_list) != len(prompts):
            raise ValueError("Number of images must match prompts for Hulu-Med training batches.")
        if len(prompts) != len(targets):
            raise ValueError("prompts and targets must have the same length.")

        image_inputs = self._manual_image_inputs(image_list) if image_list else None
        prompt_texts: list[str] = []
        encoded_rows: list[list[int]] = []
        label_rows: list[list[int]] = []
        prompt_lengths = []
        max_row_len = 0
        for i, prompt in enumerate(prompts):
            image_prefix = ""
            if image_inputs is not None:
                image_prefix = DEFAULT_IMAGE_TOKEN * int(image_inputs["visual_lengths"][i].item()) + "\n"
            target_full = str(targets[i])
            if self.tokenizer.eos_token:
                target_full += self.tokenizer.eos_token
            target_ids = self.tokenizer(target_full, add_special_tokens=False)["input_ids"]
            text_prompt = str(prompt)
            if max_length is not None:
                # Compact only text context before image placeholders are added.
                image_prefix_ids = self.tokenizer(self._chat_text(image_prefix, add_generation_prompt=True), add_special_tokens=True)["input_ids"]
                target_budget = min(len(target_ids), max(64, max_length // 3))
                prompt_budget = max(32, max_length - target_budget - len(image_prefix_ids))
                text_prompt = self.compact_prompt(text_prompt, prompt_budget)
                target_ids = target_ids[:target_budget]
            prompt_text = self._chat_text(image_prefix + text_prompt, add_generation_prompt=True)
            prompt_ids = self.tokenizer(prompt_text, add_special_tokens=True)["input_ids"]
            if max_length is not None and len(prompt_ids) + len(target_ids) > max_length:
                # Last-resort guard. This path should be rare because image inputs
                # are resized and text was compacted above. It preserves the start
                # of prompt where image placeholders live.
                target_budget = min(len(target_ids), max(64, max_length // 4))
                target_ids = target_ids[:target_budget]
                prompt_ids = prompt_ids[: max_length - len(target_ids)]
            if not target_ids:
                raise ValueError("target_token_count became 0 after truncation")
            input_ids = prompt_ids + target_ids
            labels_i = ([-100] * len(prompt_ids) if label_mask_prompt else prompt_ids.copy()) + target_ids.copy()
            prompt_texts.append(prompt_text)
            encoded_rows.append(input_ids)
            label_rows.append(labels_i)
            prompt_lengths.append(len(prompt_ids))
            max_row_len = max(max_row_len, len(input_ids))
        pad_id = int(self.tokenizer.pad_token_id)
        input_tensor = torch.full((len(encoded_rows), max_row_len), pad_id, dtype=torch.long)
        attn_tensor = torch.zeros((len(encoded_rows), max_row_len), dtype=torch.long)
        labels = torch.full((len(encoded_rows), max_row_len), -100, dtype=torch.long)
        for i, (ids, labs) in enumerate(zip(encoded_rows, label_rows)):
            input_tensor[i, : len(ids)] = torch.as_tensor(ids, dtype=torch.long)
            attn_tensor[i, : len(ids)] = 1
            labels[i, : len(labs)] = torch.as_tensor(labs, dtype=torch.long)
        full = {"input_ids": input_tensor, "attention_mask": attn_tensor, "labels": labels}
        full["prompt_lengths"] = torch.as_tensor(prompt_lengths, dtype=torch.long)
        if image_inputs is not None:
            full.update({k: v for k, v in image_inputs.items() if k not in {"visual_lengths", "resized_image_sizes"}})
            full["visual_lengths"] = image_inputs["visual_lengths"]
            full["resized_image_sizes"] = image_inputs["resized_image_sizes"]
        return self._move_batch(full, device=device, dtype=dtype)

    def model_input_keys(self, batch: dict[str, Any]) -> dict[str, Any]:
        blocked = {"labels", "prompt_lengths", "visual_lengths", "resized_image_sizes", "metadata", "shape_trace"}
        return {k: v for k, v in batch.items() if k not in blocked and not k.startswith("_")}

    def _move_batch(
        self,
        batch: dict[str, Any],
        device: torch.device | str | None,
        dtype: torch.dtype | None,
    ) -> dict[str, Any]:
        moved: dict[str, Any] = {}
        for key, value in batch.items():
            if torch.is_tensor(value):
                if device is not None:
                    if key == "pixel_values" and value.is_floating_point() and dtype is not None:
                        moved[key] = value.to(device=device, dtype=dtype)
                    else:
                        moved[key] = value.to(device)
                else:
                    moved[key] = value
            elif isinstance(value, list):
                moved[key] = value
            else:
                moved[key] = value
        return moved

    def decode(self, output_ids: Any, skip_special_tokens: bool = True, use_think: bool = False) -> list[str]:
        decoder = self.processor if self.processor_type == "auto_processor" and self.processor is not None else self.tokenizer
        if hasattr(decoder, "batch_decode"):
            try:
                return decoder.batch_decode(output_ids, skip_special_tokens=skip_special_tokens, use_think=use_think)
            except TypeError:
                return decoder.batch_decode(output_ids, skip_special_tokens=skip_special_tokens)
        return [str(output_ids)]


def write_json_report(report: dict[str, Any], output_dir: str | Path, name: str) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    clean = json.loads(SENSITIVE_RE.sub("[REDACTED]", json.dumps(report, ensure_ascii=False)))
    (output_dir / f"{name}.json").write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
