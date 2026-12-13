"""Question-normalized Direct Choice objectives."""
from __future__ import annotations
import torch
import torch.nn.functional as F

def _targets(logits, examples):
    out = []
    for z, ex in zip(logits, examples):
        k = len(ex["candidate_ids"])
        target = ex.get("target")
        if target is None:
            i = ex.get("gold_index")
            if i is None: raise ValueError(f"missing target for {ex.get('id', '<unknown>')}")
            target = [float(j == i) for j in range(k)]
        t = torch.as_tensor(target, device=z.device, dtype=torch.float32)
        if t.numel() != k or not torch.isfinite(t).all() or (t < 0).any() or not torch.isclose(t.sum(), torch.tensor(1., device=z.device)):
            raise ValueError("target must be a finite probability vector over real candidates")
        out.append((z[:k].float(), t))
    return out

def choice_loss(logits, examples, loss="ce", brier_weight=0.1, reward_samples=32,
                rlcd_baseline="conditional", generator=None):
    if loss not in {"ce", "brier", "ce_brier", "choice_rlcd"}:
        raise ValueError("unknown choice loss")
    if brier_weight < 0 or not torch.isfinite(torch.tensor(float(brier_weight))):
        raise ValueError("brier_weight must be finite and non-negative")
    terms = _targets(logits, examples)
    ce_terms, brier_terms = [], []
    for z,t in terms:
        p = z.softmax(-1)
        ce_terms.append(-(t * z.log_softmax(-1)).sum())
        brier_terms.append((p - t).square().sum())
    ce = torch.stack(ce_terms).mean(); brier = torch.stack(brier_terms).mean()
    if loss == "ce": return {"total": ce, "ce": ce, "brier": brier}
    if loss == "brier": return {"total": brier, "ce": ce, "brier": brier}
    if loss == "ce_brier": return {"total": ce + brier_weight*brier, "ce": ce, "brier": brier}
    if reward_samples <= 0: raise ValueError("reward_samples must be positive")
    if rlcd_baseline not in {"conditional", "none"}: raise ValueError("invalid RLCD baseline")
    surrogates = []
    rewards = []
    for z, t in terms:
        p = z.softmax(-1)
        actions = torch.multinomial(p, reward_samples, replacement=True, generator=generator)
        hit = actions.eq(t.argmax()).to(p.dtype)
        counts = torch.bincount(actions, minlength=p.numel()).to(p.dtype)
        coefficient = 2.0 / (reward_samples * (reward_samples - 1))
        local_reward = (2.0 / reward_samples) * hit - coefficient * (counts[actions] - 1.0)
        if rlcd_baseline == "conditional":
            other_probability_sum = p[actions].sum() - p[actions]
            baseline = (2.0 / reward_samples) * p[t.argmax()].detach() - coefficient * other_probability_sum.detach()
        else:
            baseline = torch.zeros_like(local_reward)
        surrogates.append(-(local_reward.detach() - baseline.detach()) .mul(p.log()[actions]).sum())
        rewards.append(2.0 * hit.mean() - (counts * (counts - 1.0)).sum() / (reward_samples * (reward_samples - 1)))
    rlcd = torch.stack(surrogates).mean()
    return {"total": rlcd, "ce": ce, "brier": brier, "sampled_reward": torch.stack(rewards).mean().detach(), "rlcd": rlcd}
