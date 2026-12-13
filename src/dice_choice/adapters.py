"""Explicit adapter modes and parameter audits."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable

@dataclass(frozen=True)
class AdapterConfig:
    mode: str
    lora_r: int = 8
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")

def audit_parameters(model) -> dict:
    rows = [(n, p) for n, p in model.named_parameters()]
    trainable = [(n, p) for n, p in rows if p.requires_grad]
    def count(items): return sum(p.numel() for _, p in items)
    groups = {
        "lora": [(n,p) for n,p in trainable if "lora_" in n.lower() or ".lora" in n.lower()],
        "head": [(n,p) for n,p in trainable if not n.startswith("backbone.") and "lora_" not in n.lower() and ".lora" not in n.lower()],
        "backbone": [(n,p) for n,p in trainable if n.startswith("backbone.") and "lora_" not in n.lower()],
    }
    return {"total_parameters": count(rows), "trainable_parameters": count(trainable),
            "trainable_ratio": count(trainable) / max(count(rows), 1),
            "by_group": {k: count(v) for k,v in groups.items()},
            "trainable_names": [n for n,_ in trainable],
            "lora_names": [n for n,_ in groups["lora"]]}

def apply_adapter(model, config: AdapterConfig):
    if config.mode not in {"none", "lora", "full"}:
        raise ValueError("adapter must be none, lora, or full")
    if config.mode == "full":
        for p in model.parameters(): p.requires_grad_(True)
        return model
    for p in model.backbone.parameters(): p.requires_grad_(False)
    if config.mode == "lora":
        try:
            from peft import LoraConfig, TaskType, get_peft_model
        except ImportError as exc:
            raise RuntimeError("adapter=lora requires PEFT") from exc
        cfg = LoraConfig(r=config.lora_r, lora_alpha=config.lora_alpha,
                         lora_dropout=config.lora_dropout, target_modules=list(config.lora_targets),
                         task_type=TaskType.FEATURE_EXTRACTION, inference_mode=False)
        model.backbone = get_peft_model(model.backbone, cfg)
        hits = [n for n,_ in model.backbone.named_parameters() if "lora_" in n.lower()]
        if not hits:
            raise RuntimeError(f"none of LoRA targets matched: {config.lora_targets}")
    return model

def assert_mode(model, mode: str):
    info = audit_parameters(model)
    if mode == "none" and info["by_group"]["backbone"]:
        raise AssertionError("head-only has trainable backbone parameters")
    if mode == "lora" and info["by_group"]["backbone"]:
        raise AssertionError("LoRA mode has trainable base backbone parameters")
    if mode == "full" and not info["by_group"]["backbone"]:
        raise AssertionError("full mode has no trainable backbone parameters")
    return info
