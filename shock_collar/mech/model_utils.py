"""Model loading and architecture-agnostic layer resolution for Qwen3.5 / Guava-4B."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


def select_precision_for_device(quantize: str = "auto", for_training: bool = False) -> tuple[torch.dtype, bool]:
    """Return (compute_dtype, use_4bit) tuned for Kaggle T4 vs Ampere/Ada/Hopper GPUs."""
    if not torch.cuda.is_available():
        return torch.float32, False

    major, _ = torch.cuda.get_device_capability(0)
    bf16_native = major >= 8
    compute_dtype = torch.bfloat16 if bf16_native else torch.float16

    if quantize == "4bit":
        return compute_dtype, True
    if quantize in ("bf16", "bfloat16"):
        return torch.bfloat16, False
    if quantize in ("fp16", "float16"):
        return torch.float16, False

    # auto mode: on T4 (16 GB, no native bf16), use 4-bit for QLoRA training or multi-adapter safety,
    # and fp16 (or 4-bit if VRAM < 15 GB) for crisp inference.
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if for_training:
        return compute_dtype, True
    if not bf16_native and total_gb < 15.0:
        return compute_dtype, True
    if total_gb < 11.5:
        return compute_dtype, True
    return compute_dtype, False


def load_guava_model(
    model_id: str = "AIcell/Guava-4B",
    quantize: str = "auto",
    for_training: bool = False,
    adapter_path: str | None = None,
    device_map: str = "auto",
) -> tuple[nn.Module, Any]:
    """Load Guava-4B (Qwen3_5ForConditionalGeneration) + AutoProcessor cleanly across GPUs."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    compute_dtype, use_4bit = select_precision_for_device(quantize=quantize, for_training=for_training)
    # Keep 4B QLoRA training cleanly on cuda:0 so multimodal ViT+LM autograd avoids cross-GPU PCIe overhead
    resolved_device_map: Any = device_map
    if for_training and device_map == "auto" and torch.cuda.is_available():
        resolved_device_map = {"": 0}
    kwargs: dict[str, Any] = {"device_map": resolved_device_map}

    if use_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        kwargs["dtype"] = compute_dtype

    processor = AutoProcessor.from_pretrained(model_id)
    try:
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    except Exception:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)

    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return model, processor


def get_tokenizer(processor_or_tokenizer: Any) -> Any:
    return getattr(processor_or_tokenizer, "tokenizer", processor_or_tokenizer)


def get_transformer_layers(model: nn.Module) -> nn.ModuleList:
    """Resolve decoder layers across Qwen3_5ForConditionalGeneration, CausalLM, and PeftModel."""
    candidates = [model]
    seen: set[int] = set()
    while candidates:
        cur = candidates.pop(0)
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        layers = getattr(cur, "layers", None)
        if isinstance(layers, nn.ModuleList) and len(layers) > 0:
            first = layers[0]
            if hasattr(first, "mlp") and hasattr(first.mlp, "down_proj"):
                return layers
        for attr in ("base_model", "model", "language_model", "text_model", "decoder"):
            sub = getattr(cur, attr, None)
            if sub is not None and id(sub) not in seen:
                candidates.append(sub)
    raise RuntimeError(
        f"Could not locate transformer decoder layers with mlp.down_proj inside {type(model).__name__}."
    )


def get_down_proj_col(down_proj: nn.Module, neuron_idx: int) -> torch.Tensor:
    """Extract float32 column W_down[:, neuron_idx], supporting nn.Linear, LoRA, and bnb 4-bit."""
    base = getattr(down_proj, "base_layer", down_proj)
    weight = base.weight
    if hasattr(weight, "quant_state") and weight.quant_state is not None:
        import bitsandbytes as bnb

        w_deq = bnb.functional.dequantize_4bit(weight.data, weight.quant_state).float()
        return w_deq[:, neuron_idx].detach().cpu()
    return weight.detach().float()[:, neuron_idx].cpu()


def get_down_proj_col_norm(down_proj: nn.Module, neuron_idx: int) -> float:
    return float(torch.linalg.norm(get_down_proj_col(down_proj, neuron_idx)).item())
