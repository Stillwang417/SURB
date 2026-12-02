from __future__ import annotations

from typing import Any

import torch


def safe_extract_generated_ids(output_ids: Any, input_ids: Any | None = None) -> tuple[Any, dict]:
    """Extract generated token ids from HF generate output robustly.

    Some remote-code VLMs return the full prompt+generation sequence, while
    others return only newly generated tokens. The old Stage475 code always
    sliced by input length, which turns generated-only outputs into an empty
    tensor. This helper only slices when the output is longer than the prompt.
    """

    trace = {
        "extract_strategy": "unknown",
        "output_len": None,
        "input_len": None,
        "slicing_would_be_empty": None,
    }
    if not torch.is_tensor(output_ids):
        return output_ids, {**trace, "extract_strategy": "non_tensor_output"}
    if input_ids is None or not torch.is_tensor(input_ids):
        trace.update({"extract_strategy": "generated_only_no_input_ids", "output_len": int(output_ids.shape[-1])})
        return output_ids, trace
    output_len = int(output_ids.shape[-1])
    input_len = int(input_ids.shape[-1])
    trace.update({"output_len": output_len, "input_len": input_len, "slicing_would_be_empty": output_len <= input_len})
    if output_len > input_len:
        trace["extract_strategy"] = "sliced_full_sequence"
        return output_ids[:, input_len:], trace
    trace["extract_strategy"] = "generated_only_output"
    return output_ids, trace
