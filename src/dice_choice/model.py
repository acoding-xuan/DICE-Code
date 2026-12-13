"""The single DICE-I/DICE-S model definition used by training and inference."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class PackedChoiceInputs:
    """CPU-built flat candidate paths for one complete-question microbatch.

    Keeping this representation on CPU until the model call makes the host to
    device transfer one dense input/mask copy rather than one copy per path.
    ``question_offsets`` preserves the original complete-question grouping.
    """
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    lengths: torch.Tensor
    question_offsets: torch.Tensor
    candidate_counts: torch.Tensor
    choice_mask: torch.Tensor

    def to(self, device: torch.device) -> "PackedChoiceInputs":
        return PackedChoiceInputs(
            self.input_ids.to(device, non_blocking=True),
            self.attention_mask.to(device, non_blocking=True),
            self.lengths.to(device, non_blocking=True),
            self.question_offsets.to(device, non_blocking=True),
            self.candidate_counts.to(device, non_blocking=True),
            self.choice_mask.to(device, non_blocking=True),
        )


def pack_choice_inputs(examples: Sequence[dict], pad_token_id: int) -> PackedChoiceInputs:
    """Build the unchanged flat DICE inputs once on CPU.

    This intentionally does not sort or alter questions/candidates.  The
    regular ``forward(examples, pad_token_id)`` remains a compatibility API.
    """
    if not examples:
        raise ValueError("at least one complete question is required")
    paths = [path for ex in examples for path in ex["leaf_tokens"]]
    if not paths or any(not path for path in paths):
        raise ValueError("every candidate path must contain at least one token")
    lengths = torch.tensor([len(path) for path in paths], dtype=torch.long)
    width = int(lengths.max().item())
    tokens = torch.full((len(paths), width), pad_token_id, dtype=torch.long)
    for index, path in enumerate(paths):
        tokens[index, : len(path)] = torch.as_tensor(path, dtype=torch.long)
    mask = torch.arange(width, dtype=torch.long)[None, :] < lengths[:, None]
    counts = torch.tensor([len(ex["candidate_ids"]) for ex in examples], dtype=torch.long)
    offsets = torch.cat((torch.zeros(1, dtype=torch.long), counts.cumsum(0)))
    choice_mask = torch.tensor([ex.get("type", "choice") == "choice" for ex in examples], dtype=torch.bool)
    return PackedChoiceInputs(tokens, mask, lengths, offsets, counts, choice_mask)


class DecisionModel(nn.Module):
    def __init__(self, backbone: nn.Module, set_head: str = "none", set_dim: int = 128):
        super().__init__()
        if set_head not in {"none", "attention"}:
            raise ValueError("set_head must be none or attention")
        self.backbone = backbone
        self.set_head = set_head
        hidden = int(backbone.config.hidden_size)
        self.norm = nn.LayerNorm(hidden)
        self.scalar = nn.Linear(hidden, 1)
        nn.init.normal_(self.scalar.weight, std=0.02)
        nn.init.zeros_(self.scalar.bias)
        if set_head == "attention":
            self.set_project = nn.Linear(hidden + 1, set_dim)
            self.set_attention = nn.MultiheadAttention(set_dim, 4, batch_first=True)
            self.set_output = nn.Linear(set_dim, 1)
            nn.init.zeros_(self.set_output.weight)
            nn.init.zeros_(self.set_output.bias)

    def forward_packed(self, packed: PackedChoiceInputs):
        """Score pre-packed candidate paths without changing DICE semantics."""
        device = next(self.parameters()).device
        packed = packed.to(device)
        tokens, mask, lengths = packed.input_ids, packed.attention_mask, packed.lengths
        hidden = self.backbone(input_ids=tokens, attention_mask=mask, use_cache=False).last_hidden_state
        leaves = hidden[torch.arange(tokens.shape[0], device=device), lengths - 1]
        questions = packed.candidate_counts.numel()
        kmax = int(packed.candidate_counts.max().item())
        candidate_index = torch.arange(kmax, device=device)[None, :]
        valid = candidate_index < packed.candidate_counts[:, None]
        flat_question = torch.repeat_interleave(torch.arange(questions, device=device), packed.candidate_counts)
        flat_candidate = torch.cat([torch.arange(int(n), device=device) for n in packed.candidate_counts.tolist()])
        h = leaves.new_zeros((questions, kmax, leaves.shape[-1]))
        h[flat_question, flat_candidate] = leaves
        h = self.norm(h)
        logits = self.scalar(h).squeeze(-1).float()
        if self.set_head == "attention":
            choice = packed.choice_mask.nonzero(as_tuple=False).flatten().tolist()
            if choice:
                ix = torch.tensor(choice, device=device)
                log_k = valid[ix].sum(-1).float().log()[:, None, None].expand(-1, kmax, 1)
                u = self.set_project(torch.cat((h[ix], log_k.to(h.dtype)), dim=-1))
                mixed, _ = self.set_attention(u, u, u, key_padding_mask=~valid[ix], need_weights=False)
                logits = logits.index_add(0, ix, self.set_output(torch.tanh(u + mixed)).squeeze(-1).float())
        return logits.masked_fill(~valid, -1e9), valid

    def forward(self, examples: Sequence[dict] | PackedChoiceInputs, pad_token_id: int | None = None):
        if isinstance(examples, PackedChoiceInputs):
            return self.forward_packed(examples)
        if pad_token_id is None:
            raise ValueError("pad_token_id is required for unpacked examples")
        return self.forward_packed(pack_choice_inputs(examples, pad_token_id))
