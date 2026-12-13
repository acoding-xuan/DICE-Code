"""Compact checkpoint-v2 protocol and legacy full-checkpoint compatibility."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file

SCHEMA = "dice-choice-checkpoint-v2"

def sha256_file(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024), b""): h.update(chunk)
    return h.hexdigest()

def _cpu_state(module, predicate=None):
    return {n:p.detach().cpu().contiguous() for n,p in module.state_dict().items() if predicate is None or predicate(n)}

def save_checkpoint(directory, model, manifest, metrics=None, tokenizer=None, backbone_config=None):
    out=Path(directory)
    if (out/"manifest.json").exists() or (out/"config.json").exists(): raise FileExistsError(f"refusing to overwrite checkpoint: {out}")
    out.mkdir(parents=True)
    m=dict(manifest); m["schema_version"]=SCHEMA
    mode=m.get("adapter")
    if mode not in {"none","lora","full"}: raise ValueError("manifest adapter must be none, lora, or full")
    state=model.state_dict()
    head={k:v.detach().cpu().contiguous() for k,v in state.items() if not k.startswith("backbone.") and "lora_" not in k.lower()}
    save_file(head, str(out/"decision_head.safetensors"))
    if mode == "full":
        save_file({k:v.detach().cpu().contiguous() for k,v in state.items() if k.startswith("backbone.")}, str(out/"backbone.safetensors"))
    if mode == "lora":
        adapter={k:v.detach().cpu().contiguous() for k,v in state.items() if "lora_" in k.lower()}
        if not adapter: raise ValueError("LoRA checkpoint has no adapter tensors")
        (out/"adapter").mkdir()
        save_file(adapter, str(out/"adapter"/"adapter_model.safetensors"))
    (out/"manifest.json").write_text(json.dumps(m,indent=2,ensure_ascii=False)+"\n")
    if tokenizer is not None:
        tokenizer.save_pretrained(out / "tokenizer")
    if backbone_config is not None:
        backbone_config.save_pretrained(out / "backbone_config")
    if metrics is not None: (out/"metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n")
    return out

def validate_base_fingerprint(directory, base_model, expected_sha256=None):
    """Validate an explicitly supplied base model before loading compact weights."""
    manifest=read_manifest(directory)
    if manifest is None: return
    recorded=manifest.get("base_model")
    if recorded and base_model is None:
        base_model=recorded
    if base_model is None: raise ValueError("compact checkpoint requires --base-model or manifest base_model")
    expected_sha256=expected_sha256 or manifest.get("base_config_sha256")
    if expected_sha256 and sha256_file(Path(base_model)/"config.json") != expected_sha256:
        raise ValueError("base model config SHA256 mismatch")

def load_model_from_checkpoint(directory, base_model=None, device="cpu", trust_remote_code=False,
                               torch_dtype=torch.bfloat16):
    """Rebuild a DecisionModel from v2 metadata; callers use this single loader."""
    from transformers import AutoModel, AutoTokenizer
    from .model import DecisionModel
    from .adapters import AdapterConfig, apply_adapter
    directory=Path(directory); manifest=read_manifest(directory)
    if manifest is None:
        raise ValueError("legacy checkpoint reconstruction requires caller-supplied model config")
    base_model=base_model or manifest.get("base_model")
    if not base_model: raise ValueError("base_model is required for compact checkpoint")
    validate_base_fingerprint(directory, base_model)
    tokenizer=AutoTokenizer.from_pretrained(str(directory/"tokenizer") if (directory/"tokenizer").exists() else base_model, local_files_only=True, trust_remote_code=trust_remote_code)
    # RQ2 compares inference paths, so avoid silently loading DICE in FP32 while
    # the Qwen generation baselines use BF16.  Callers can still explicitly
    # request FP32 for a compatibility investigation.
    backbone=AutoModel.from_pretrained(base_model, local_files_only=True, trust_remote_code=trust_remote_code, torch_dtype=torch_dtype)
    model=DecisionModel(backbone, manifest["set_head"])
    if manifest.get("adapter")=="lora":
        lora=manifest.get("lora",{})
        model=apply_adapter(model, AdapterConfig("lora", lora.get("r",8), lora.get("alpha",32), lora.get("dropout",.05), tuple(lora.get("targets",("q_proj","k_proj","v_proj","o_proj")))))
    load_checkpoint(directory, model, strict=True)
    # DecisionModel constructs its norm/scalar head after the BF16 backbone,
    # so those new modules begin as FP32.  Convert the complete reconstructed
    # model only after loading checkpoint tensors to keep every inference path
    # internally dtype-consistent.
    return model.to(device=device, dtype=torch_dtype), tokenizer, manifest

def read_manifest(directory):
    p=Path(directory)/"manifest.json"
    return json.loads(p.read_text()) if p.exists() else None

def load_checkpoint(directory, model, strict=True):
    directory=Path(directory); manifest=read_manifest(directory)
    if manifest is None:
        legacy=directory/"best.safetensors"
        if not legacy.exists(): raise FileNotFoundError(f"not a v2 or legacy checkpoint: {directory}")
        model.load_state_dict(load_file(str(legacy)), strict=strict)
        return {"schema_version":"legacy-full", "adapter":"full"}
    if manifest.get("schema_version") != SCHEMA: raise ValueError("unsupported checkpoint schema")
    mode=manifest.get("adapter")
    parts=[]
    head=directory/"decision_head.safetensors"
    if head.exists(): parts.append(load_file(str(head)))
    if mode=="full": parts.append(load_file(str(directory/"backbone.safetensors")))
    if mode=="lora": parts.append(load_file(str(directory/"adapter"/"adapter_model.safetensors")))
    state={k:v for part in parts for k,v in part.items()}
    missing,unexpected=model.load_state_dict(state, strict=False)
    allowed_missing = {n for n,_ in model.named_parameters() if n.startswith("backbone.")}
    invalid_missing = [n for n in missing if n not in allowed_missing]
    if mode == "full": invalid_missing = missing
    if strict and (invalid_missing or unexpected):
        raise RuntimeError(f"checkpoint mismatch missing={invalid_missing} unexpected={unexpected}")
    return manifest
