#!/usr/bin/env python3
"""Canonical DDP/FSDP DICE training.

The only model/objective/checkpoint implementations used here are in
``src/dice_choice``.  Legacy helper code is deliberately limited to the
strict pipeline JSONL schema and exact token construction.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import random
import statistics
import sys
import time
from datetime import timedelta
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "legacy_pipeline")]

import torch
import torch.distributed as dist
from safetensors.torch import save_file
from transformers import AutoModel, AutoTokenizer

from dice_choice.adapters import AdapterConfig, apply_adapter, assert_mode
from dice_choice.checkpoint import SCHEMA, load_model_from_checkpoint, sha256_file
from dice_choice.model import DecisionModel, pack_choice_inputs
from dice_choice.objectives import choice_loss
from train_pipeline_decisions import SPLITS, load_training_examples, pack_complete_questions, read_training_records, target_for


def rank0() -> bool:
    return dist.get_rank() == 0


def emit(obj: dict) -> None:
    if rank0():
        print(json.dumps(obj, ensure_ascii=False), flush=True)


def append_step_log(out: Path, record: dict) -> None:
    """Persist one rank-zero optimizer-step record for later curve analysis."""
    if rank0():
        with (out / "train_steps.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def barrier() -> None:
    dist.barrier()


def partition(items: list, rank: int, world: int) -> list:
    return items[rank::world]


def broadcast_indices(indices: list[int] | None, size: int, device: torch.device) -> list[int]:
    data = torch.tensor(indices if rank0() else [0] * size, dtype=torch.long, device=device)
    dist.broadcast(data, 0)
    return data.cpu().tolist()


def max_rounds(value: int, device: torch.device) -> int:
    data = torch.tensor([value], dtype=torch.long, device=device)
    dist.all_reduce(data, op=dist.ReduceOp.MAX)
    return int(data.item())


def model_core(model, strategy: str):
    return model.module if strategy == "ddp" else model


def full_state(model, strategy: str):
    if strategy == "ddp":
        return {k: v.detach().cpu().contiguous() for k, v in model.module.state_dict().items()}
    from torch.distributed.fsdp import FullStateDictConfig, FullyShardedDataParallel as FSDP, StateDictType
    config = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, config):
        return model.state_dict()


def write_v2_checkpoint(directory: Path, state: dict, manifest: dict, tokenizer, backbone_config, metrics: dict) -> None:
    """Rank-zero writer for canonical compact/full checkpoint-v2."""
    directory.mkdir(parents=True, exist_ok=False)
    mode = manifest["adapter"]
    head = {k: v.contiguous() for k, v in state.items() if not k.startswith("backbone.") and "lora_" not in k.lower()}
    save_file(head, str(directory / "decision_head.safetensors"))
    if mode == "full":
        save_file({k: v.contiguous() for k, v in state.items() if k.startswith("backbone.")}, str(directory / "backbone.safetensors"))
    elif mode == "lora":
        adapter = {k: v.contiguous() for k, v in state.items() if "lora_" in k.lower()}
        if not adapter:
            raise RuntimeError("LoRA state dictionary contains no adapter tensors")
        (directory / "adapter").mkdir()
        save_file(adapter, str(directory / "adapter" / "adapter_model.safetensors"))
    manifest = dict(manifest)
    manifest["schema_version"] = SCHEMA
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    tokenizer.save_pretrained(directory / "tokenizer")
    backbone_config.save_pretrained(directory / "backbone_config")


def save_epoch_artifacts(out: Path, epoch: int, model, strategy: str, optimizer, order: list[int], cursor: int, manifest: dict, tokenizer, backbone_config, metrics: dict, device: torch.device) -> Path:
    state = full_state(model, strategy)
    if strategy == "fsdp":
        # This collective reconstructs original named optimizer state on rank
        # zero. A raw rank-local ``optimizer.state_dict()`` cannot resume a
        # FULL_SHARD run exactly because parameter IDs/shards differ by rank.
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        optimizer_state = FSDP.full_optim_state_dict(model, optimizer, rank0_only=True)
    else:
        optimizer_state = optimizer.state_dict()
    if rank0():
        checkpoint = out / f"epoch_{epoch:03d}"
        write_v2_checkpoint(checkpoint, state, manifest, tokenizer, backbone_config, metrics)
        torch.save(optimizer_state, checkpoint / "optimizer.pt")
        (checkpoint / "data_cursor.json").write_text(json.dumps({"epoch": epoch, "cursor": cursor, "optimizer_step": metrics["step"]}, indent=2) + "\n")
        (checkpoint / "epoch_order_sha256.json").write_text(json.dumps({"sha256": hashlib.sha256("\n".join(map(str, order)).encode()).hexdigest()}, indent=2) + "\n")
    # The checkpoint directory is created by rank zero. Wait until it is
    # visible before another rank writes its RNG state.
    barrier()
    rng = {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device), "python": random.getstate()}
    torch.save(rng, out / f"epoch_{epoch:03d}" / f"rng_state_rank{dist.get_rank()}.pt")
    barrier()
    return out / f"epoch_{epoch:03d}"


def save_step_artifacts(out: Path, step: int, model, strategy: str, args, tokenizer, backbone_config, metrics: dict) -> None:
    """Optional intra-epoch checkpoint, disabled unless --save-steps is given.

    Only the tensors the public strict loader needs are written, so a dense
    sweep stays cheap: no optimizer state, no RNG, no reload probe.
    """
    state = full_state(model, strategy)
    if rank0():
        manifest = {
            "architecture": "dice_i" if args.set_head == "none" else "dice_s",
            "set_head": args.set_head,
            "adapter": args.adapter,
            "base_model": args.model,
            "base_config_sha256": sha256_file(Path(args.model) / "config.json"),
            "loss": args.loss,
            "objective": args.objective,
            "seed": args.seed,
            "precision": args.precision,
            "world_size": dist.get_world_size(),
            "global_batch_questions": args.global_batch_questions,
        }
        if args.adapter == "lora":
            manifest["lora"] = {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout, "targets": list(args.lora_targets)}
        write_v2_checkpoint(out / "step_ckpt" / f"step_{step:06d}", state, manifest, tokenizer, backbone_config, metrics)
    barrier()


@torch.no_grad()
def write_reload_probe(checkpoint: Path, examples: list[dict], tokenizer) -> None:
    """Prove the public strict loader can produce a deterministic prediction.

    The probe is intentionally CPU/FP32 so it does not interfere with DDP/FSDP
    collectives or consume a training GPU.  It records the exact question IDs,
    candidate order, logits and Top-1 produced after strict reconstruction.
    """
    reloaded, reload_tokenizer, _ = load_model_from_checkpoint(checkpoint, device="cpu")
    reloaded.eval()
    probe = examples[: min(4, len(examples))]
    packed = pack_choice_inputs(probe, reload_tokenizer.pad_token_id)
    logits, valid = reloaded(packed)
    rows = []
    for ex, z, mask in zip(probe, logits, valid):
        count = int(mask.sum().item())
        values = z[:count].tolist()
        rows.append({"id": ex["id"], "candidate_ids": ex["candidate_ids"], "logits": values, "top1": int(torch.tensor(values).argmax().item())})
    (checkpoint / "reload_probe.json").write_text(json.dumps({"backend": "flat_packed", "precision": "fp32_cpu", "rows": rows}, indent=2) + "\n")


@torch.no_grad()
def evaluate(model, examples: list[dict], tokenizer, args, strategy: str, device: torch.device) -> float | None:
    """All ranks participate; rank zero receives a globally question-mean CE."""
    local = partition(examples, dist.get_rank(), dist.get_world_size())
    groups = pack_complete_questions(local, max(1, args.global_microbatch_questions // dist.get_world_size()), args.max_microbatch_tokens)
    rounds = max_rounds(len(groups), device)
    fallback = examples[0]
    local_sum = torch.zeros((), dtype=torch.float64, device=device)
    local_count = torch.zeros((), dtype=torch.float64, device=device)
    model.eval()
    for idx in range(rounds):
        real = idx < len(groups)
        group = groups[idx] if real else [fallback]
        packed = pack_choice_inputs(group, tokenizer.pad_token_id)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.precision == "bf16"):
            logits, _ = model(packed)
            value = choice_loss(logits, group, "ce")["total"]
        if real:
            local_sum += value.double() * len(group)
            local_count += len(group)
    dist.all_reduce(local_sum, op=dist.ReduceOp.SUM)
    dist.all_reduce(local_count, op=dist.ReduceOp.SUM)
    return float((local_sum / local_count).item()) if rank0() else None


def setup_model(args, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    backbone = AutoModel.from_pretrained(args.model, local_files_only=True, trust_remote_code=False, torch_dtype=torch.float32)
    raw = DecisionModel(backbone, args.set_head)
    raw = apply_adapter(raw, AdapterConfig(args.adapter, args.lora_r, args.lora_alpha, args.lora_dropout, tuple(args.lora_targets)))
    audit = assert_mode(raw, args.adapter)
    if args.gradient_checkpointing:
        raw.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(raw.backbone, "enable_input_require_grads"):
            raw.backbone.enable_input_require_grads()
    raw.backbone.config.use_cache = False
    raw.to(device)
    if args.strategy == "ddp":
        from torch.nn.parallel import DistributedDataParallel as DDP
        # A one-update head-only warmup deliberately leaves LoRA tensors unused.
        # DDP needs unused-parameter discovery only for that explicit schedule.
        return DDP(raw, device_ids=[device.index], output_device=device.index, broadcast_buffers=False, find_unused_parameters=args.head_steps > 0), raw, tokenizer, audit
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
    policy = partial(transformer_auto_wrap_policy, transformer_layer_cls={Qwen3DecoderLayer})
    return FSDP(raw, auto_wrap_policy=policy, sharding_strategy=ShardingStrategy.FULL_SHARD, device_id=device, sync_module_states=True, use_orig_params=True, limit_all_gathers=True), raw, tokenizer, audit


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True); p.add_argument("--output-dir", required=True); p.add_argument("--model", required=True)
    p.add_argument("--set-head", choices=["none", "attention"], required=True); p.add_argument("--adapter", choices=["none", "lora", "full"], required=True)
    p.add_argument("--strategy", choices=["ddp", "fsdp"], required=True); p.add_argument("--objective", choices=["observed_outcome"], default="observed_outcome")
    p.add_argument("--loss", choices=["ce", "brier", "ce_brier", "choice_rlcd"], default="ce")
    p.add_argument("--brier-weight", type=float, default=.1)
    p.add_argument("--reward-samples", type=int, default=32)
    p.add_argument("--rlcd-baseline", choices=["conditional", "none"], default="conditional")
    p.add_argument("--epochs", type=int, default=3); p.add_argument("--global-batch-questions", type=int, default=128); p.add_argument("--global-microbatch-questions", type=int, default=8)
    p.add_argument("--head-steps", type=int, default=0); p.add_argument("--max-length", type=int, default=512); p.add_argument("--max-microbatch-tokens", type=int, default=0)
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--seed", type=int, default=17); p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--backbone-lr", type=float, default=2e-5); p.add_argument("--head-lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=8); p.add_argument("--lora-alpha", type=int, default=32); p.add_argument("--lora-dropout", type=float, default=.05); p.add_argument("--lora-targets", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"])
    p.add_argument("--train-limit", type=int, default=0); p.add_argument("--dev-limit", type=int, default=0)
    p.add_argument("--performance-warmup-steps", type=int, default=0, help="exclude this many initial optimizer steps from performance aggregates")
    p.add_argument("--save-steps", type=int, default=0, help="also write a lightweight intra-epoch checkpoint every N optimizer steps (0 = epoch checkpoints only)")
    p.add_argument("--equivalence-probe", action="store_true", help="persist first-update trainable gradients/parameters for world-size equivalence checks")
    return p.parse_args()


def main():
    args = parse_args()
    local_rank = int(os.environ["LOCAL_RANK"]); device = torch.device("cuda", local_rank); torch.cuda.set_device(device)
    # Allow a configurable timeout for long distributed steps and checkpointing.
    dist.init_process_group("nccl", device_id=device,
                            timeout=timedelta(seconds=int(os.environ.get("DICE_NCCL_TIMEOUT_SEC", "3600"))))
    world = dist.get_world_size()
    if args.global_batch_questions % world or args.global_microbatch_questions % world:
        raise ValueError("global batch and microbatch must be divisible by world size")
    if args.adapter == "full" and args.strategy != "fsdp": raise ValueError("adapter=full requires --strategy fsdp")
    if args.adapter != "full" and args.strategy != "ddp": raise ValueError("head-only/LoRA require --strategy ddp")
    if args.strategy == "fsdp" and args.head_steps: raise ValueError("FSDP full training requires --head-steps 0")
    out = Path(args.output_dir)
    if rank0():
        if out.exists() and any(out.iterdir()): raise FileExistsError(f"refusing non-empty output: {out}")
        # A failed pre-training launch may leave an empty output directory.
        # The guard above still rejects every non-empty directory.
        out.mkdir(parents=True, exist_ok=True)
    barrier()
    random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    # RLCD samples actions from the running policy. A dedicated, rank-identical
    # generator keeps that sampling reproducible without touching model init.
    sampling_generator = torch.Generator(device=device).manual_seed(args.seed + 104729)
    records, files = read_training_records(args.input)
    model, raw, tokenizer, audit = setup_model(args, device)
    examples, _ = load_training_examples(args.input, tokenizer, args.max_length)
    splits = {s: [x for x in examples if x["split"] == s] for s in SPLITS}
    train = [x for x in splits["train"] if target_for(x, args.objective) is not None]
    dev = [x for x in splits["dev"] if target_for(x, args.objective) is not None]
    if args.train_limit: train = train[:args.train_limit]
    if args.dev_limit: dev = dev[:args.dev_limit]
    if len(train) < args.global_batch_questions or not dev: raise ValueError("insufficient train/dev questions")
    if rank0():
        emit({"stage": "dataset", "train": len(train), "dev": len(dev), "world": world, "global_batch": args.global_batch_questions})
    if args.adapter == "full":
        # FSDP rewrites parameter names; all original parameters are trainable.
        body = [p for p in model.parameters() if p.requires_grad]
        head = []
    else:
        body = [p for n, p in model.named_parameters() if "backbone." in n and "lora_" not in n.lower() and p.requires_grad]
        head = [p for n, p in model.named_parameters() if ("backbone." not in n or "lora_" in n.lower()) and p.requires_grad]
    groups = []
    if body:
        groups.append({"params": body, "lr": args.backbone_lr})
    if head:
        groups.append({"params": head, "lr": args.head_lr})
    if not groups:
        raise RuntimeError("optimizer has no trainable parameters")
    optimizer = torch.optim.AdamW(groups, weight_decay=.01)
    order = list(range(len(train))); rng = random.Random(args.seed); best = float("inf"); started = time.time(); logs=[]
    step_timings: list[float] = []
    path_counts: list[int] = []
    token_counts: list[int] = []
    padded_token_counts: list[int] = []
    peak_memory_bytes: list[int] = []
    probe_before: dict[str, torch.Tensor] | None = None
    steps_per_epoch = math.ceil(len(train) / args.global_batch_questions)
    for epoch in range(args.epochs):
        epoch_loss_sum = 0.0; epoch_loss_count = 0; epoch_reward_sum = 0.0; epoch_reward_count = 0
        if rank0(): rng.seed(args.seed + epoch); rng.shuffle(order)
        tensor = torch.tensor(order if rank0() else [0] * len(order), device=device, dtype=torch.long); dist.broadcast(tensor, 0); order = tensor.cpu().tolist()
        for epoch_step in range(steps_per_epoch):
            torch.cuda.reset_peak_memory_stats(device)
            step_started = time.perf_counter()
            indices = order[epoch_step * args.global_batch_questions:(epoch_step + 1) * args.global_batch_questions]
            if len(indices) < args.global_batch_questions: indices += order[:args.global_batch_questions-len(indices)]
            local_n = args.global_batch_questions // world; local = [train[i] for i in indices[dist.get_rank()*local_n:(dist.get_rank()+1)*local_n]]
            groups = pack_complete_questions(local, args.global_microbatch_questions // world, args.max_microbatch_tokens); rounds=max_rounds(len(groups),device); fallback=local[0]
            local_paths = sum(len(x["leaf_tokens"]) for x in local)
            local_tokens = sum(len(path) for x in local for path in x["leaf_tokens"])
            local_padded = 0
            for group in groups:
                width = max(len(path) for ex in group for path in ex["leaf_tokens"])
                local_padded += width * sum(len(ex["leaf_tokens"]) for ex in group)
            optimizer.zero_grad(set_to_none=True); local_sum=0.0; local_reward=0.0; model.train()
            warm = args.adapter in {"none", "lora"} and epoch == 0 and epoch_step < args.head_steps
            core = model_core(model, args.strategy)
            if args.adapter == "lora":
                for name, parameter in core.named_parameters():
                    if "lora_" in name.lower():
                        parameter.requires_grad_(not warm)
            if args.adapter == "none":
                for name, parameter in core.named_parameters():
                    if name.startswith("backbone."):
                        parameter.requires_grad_(False)
            for r in range(rounds):
                real=r < len(groups); group=groups[r] if real else [fallback]
                sync = not (args.strategy == "ddp" and r + 1 < rounds)
                context = model.no_sync() if args.strategy == "ddp" and not sync else __import__("contextlib").nullcontext()
                packed = pack_choice_inputs(group, tokenizer.pad_token_id)
                with context:
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.precision == "bf16"):
                        logits,_=model(packed)
                        values=choice_loss(logits,group,args.loss,args.brier_weight,args.reward_samples,args.rlcd_baseline,sampling_generator)
                        raw_loss=values["total"] * len(group)
                        loss=raw_loss * (world / args.global_batch_questions) if real else raw_loss * 0.0
                    loss.backward()
                if real:
                    local_sum += float(raw_loss.detach())
                    if "sampled_reward" in values: local_reward += float(values["sampled_reward"]) * len(group)
            loss_sum = torch.tensor([local_sum], dtype=torch.float64, device=device)
            dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
            batch_loss = float(loss_sum.item()) / args.global_batch_questions
            batch_reward = None
            if args.loss == "choice_rlcd":
                reward_sum = torch.tensor([local_reward], dtype=torch.float64, device=device)
                dist.all_reduce(reward_sum, op=dist.ReduceOp.SUM)
                batch_reward = float(reward_sum.item()) / args.global_batch_questions
                epoch_reward_sum += batch_reward; epoch_reward_count += 1
            epoch_loss_sum += batch_loss; epoch_loss_count += 1
            norm = model.clip_grad_norm_(1.0) if args.strategy == "fsdp" else torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            if not torch.isfinite(norm): raise RuntimeError("nonfinite gradient norm")
            if args.equivalence_probe and epoch == 0 and epoch_step == 0 and rank0():
                # DDP has completed its all-reduce by this point. Store only
                # trainable tensors, compactly, for a true one-step numerical
                # comparison without conflating it with checkpoints.
                source = model_core(model, args.strategy)
                probe_before = {}
                for name, parameter in source.named_parameters():
                    if parameter.requires_grad:
                        probe_before[f"parameter_before::{name}"] = parameter.detach().cpu().contiguous()
                        if parameter.grad is not None:
                            probe_before[f"gradient::{name}"] = parameter.grad.detach().cpu().contiguous()
            optimizer.step()
            if probe_before is not None and rank0():
                source = model_core(model, args.strategy)
                for name, parameter in source.named_parameters():
                    if parameter.requires_grad:
                        probe_before[f"parameter_after::{name}"] = parameter.detach().cpu().contiguous()
                save_file(probe_before, str(out / "equivalence_first_update.safetensors"))
                probe_before = None
            torch.cuda.synchronize(device)
            timing = time.perf_counter() - step_started
            # Throughput counts add across ranks; wall time and peak allocated
            # memory are bottleneck/max quantities, never rank averages.
            counts = torch.tensor([local_paths, local_tokens, local_padded], dtype=torch.float64, device=device)
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            wall = torch.tensor([timing], dtype=torch.float64, device=device)
            dist.all_reduce(wall, op=dist.ReduceOp.MAX)
            memory = torch.tensor([torch.cuda.max_memory_allocated(device)], dtype=torch.int64, device=device)
            dist.all_reduce(memory, op=dist.ReduceOp.MAX)
            if rank0():
                step_timings.append(float(wall.item()))
                path_counts.append(int(counts[0].item()))
                token_counts.append(int(counts[1].item()))
                padded_token_counts.append(int(counts[2].item()))
                peak_memory_bytes.append(int(memory.item()))
            step_record = {
                "epoch": epoch + 1,
                "epoch_step": epoch_step + 1,
                "step": (epoch * steps_per_epoch) + epoch_step + 1,
                "phase": "head" if warm else "train",
                "loss": args.loss,
                "train_ce": batch_loss,
                "train_ce_running_mean": epoch_loss_sum / max(epoch_loss_count, 1),
                "grad_norm": float(norm.detach().item()),
                "learning_rates": [float(group["lr"]) for group in optimizer.param_groups],
                "step_time_seconds": float(wall.item()),
                "peak_memory_bytes_max_across_ranks": int(memory.item()),
                "sampled_reward": batch_reward,
                "candidate_paths": int(counts[0].item()),
                "unpadded_tokens": int(counts[1].item()),
                "padded_tokens": int(counts[2].item()),
                "elapsed_seconds": time.time() - started,
            }
            append_step_log(out, step_record)
            if args.save_steps and (epoch_step + 1) % args.save_steps == 0:
                save_step_artifacts(out, (epoch * steps_per_epoch) + epoch_step + 1, model, args.strategy, args, tokenizer, raw.backbone.config, step_record)
            if rank0() and (epoch_step < 2 or (epoch_step+1) % 25 == 0):
                payload={"stage":"step","epoch":epoch+1,"step":epoch_step+1,"phase":"head" if warm else "train","loss":batch_loss,"loss_running_mean":epoch_loss_sum/max(epoch_loss_count,1),"grad_norm":float(norm.detach()),"elapsed":time.time()-started}
                if batch_reward is not None: payload["sampled_reward"]=batch_reward
                emit(payload)
        dev_ce=evaluate(model,dev,tokenizer,args,args.strategy,device)
        global_step=(epoch+1)*steps_per_epoch
        perf = {}
        if rank0() and step_timings:
            measured = step_timings[min(args.performance_warmup_steps, len(step_timings)):]
            if not measured:
                measured = step_timings
            offset = len(step_timings) - len(measured)
            ordered = sorted(measured)
            p95 = ordered[min(len(ordered) - 1, math.ceil(.95 * len(ordered)) - 1)]
            total_time = sum(measured)
            perf = {"warmup_steps_excluded": offset,
                    "measured_steps": len(measured),
                    "step_time_seconds": {"median": statistics.median(measured), "p95": p95},
                    "questions_per_second": (len(measured) * args.global_batch_questions) / total_time,
                    "candidate_paths_per_second": sum(path_counts[offset:]) / total_time,
                    "effective_tokens_per_second": sum(token_counts[offset:]) / total_time,
                    "padding_ratio": sum(padded_token_counts[offset:]) / max(sum(token_counts[offset:]), 1),
                    "peak_memory_bytes_max_across_ranks": int(max(peak_memory_bytes))}
        train_ce = epoch_loss_sum/max(epoch_loss_count,1)
        metrics={"epoch":epoch+1,"step":global_step,"loss":args.loss,"train_ce":train_ce,"dev_ce":dev_ce, "performance": perf}
        if epoch_reward_count: metrics["sampled_reward"] = epoch_reward_sum / epoch_reward_count
        manifest={"architecture":"dice_i" if args.set_head=="none" else "dice_s","set_head":args.set_head,"adapter":args.adapter,"base_model":args.model,"base_config_sha256":sha256_file(Path(args.model)/"config.json"),"loss":args.loss,"brier_weight":args.brier_weight,"reward_samples":args.reward_samples,"rlcd_baseline":args.rlcd_baseline,"objective":args.objective,"seed":args.seed,"precision":args.precision,"parameter_counts":audit,"world_size":world,"global_batch_questions":args.global_batch_questions,"data_sha256":{str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in files}}
        if args.adapter == "lora":
            manifest["lora"] = {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout, "targets": args.lora_targets}
        checkpoint = save_epoch_artifacts(out,epoch+1,model,args.strategy,optimizer,order,(epoch_step+1)*args.global_batch_questions,manifest,tokenizer,raw.backbone.config,metrics,device)
        # Strictly reconstruct from the public checkpoint protocol before the
        # next epoch.  Prediction parity is exercised by the smoke verifier,
        # where it can compare before/after logits without perturbing training.
        if rank0():
            write_reload_probe(checkpoint, dev, tokenizer)
        if rank0():
            logs.append(metrics); (out/"train_log.json").write_text(json.dumps(logs,indent=2)+"\n"); emit({"stage":"epoch","**":metrics})
            if dev_ce < best: best=dev_ce; best_epoch=epoch+1
        barrier()
    if rank0():
        (out/"summary.json").write_text(json.dumps({"best_dev_ce":best,"best_epoch":best_epoch,"epochs":args.epochs},indent=2)+"\n")
    barrier(); dist.destroy_process_group()


if __name__ == "__main__": main()
