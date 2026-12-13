"""Calibration and selective prediction metrics, independent of model code."""
from __future__ import annotations
import math
import torch

def fit_temperature(logits, gold, max_iter=50):
    x = torch.as_tensor(logits, dtype=torch.float64); y = torch.as_tensor(gold, dtype=torch.long)
    if x.ndim != 2 or y.ndim != 1 or len(x) != len(y): raise ValueError("invalid calibration arrays")
    log_t = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], max_iter=max_iter, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); loss = torch.nn.functional.cross_entropy(x / log_t.exp(), y); loss.backward(); return loss
    raw = torch.nn.functional.cross_entropy(x, y).item(); opt.step(closure)
    t = float(log_t.exp().detach()); scaled = torch.nn.functional.cross_entropy(x/t, y).item()
    if not math.isfinite(scaled) or scaled > raw + 1e-10: return {"temperature":1.0,"raw_nll":raw,"scaled_nll":raw,"fallback":True}
    return {"temperature":t,"raw_nll":raw,"scaled_nll":scaled,"fallback":False}

def ece(probs, gold, bins=10, adaptive=False):
    p = torch.as_tensor(probs, dtype=torch.float64); y = torch.as_tensor(gold); conf, pred = p.max(-1); correct = pred.eq(y).double()
    grid = torch.linspace(0,1,bins+1,dtype=p.dtype)
    edges = grid if not adaptive else torch.cat((grid[:1], torch.quantile(conf, grid[1:-1]), grid[-1:]))
    total=0.; rows=[]
    for i in range(bins):
        mask=(conf>=edges[i]) & ((conf<edges[i+1]) if i+1<bins else (conf<=edges[i+1]))
        if mask.any():
            n=int(mask.sum()); acc=float(correct[mask].mean()); c=float(conf[mask].mean()); total += n/len(y)*abs(acc-c); rows.append({"bin":i,"n":n,"accuracy":acc,"confidence":c})
    return total, rows

def risk_coverage(probs, gold):
    p=torch.as_tensor(probs,dtype=torch.float64); y=torch.as_tensor(gold); conf,pred=p.max(-1); ok=pred.eq(y)
    # Stable ordering makes equal-confidence work points reproducible.  Input
    # rows are already frozen in canonical example-ID order by the RQ3 tools.
    order=torch.argsort(conf,descending=True,stable=True); risks=[]; cover=[]; errors=0
    for i,idx in enumerate(order,1): errors += int(not ok[idx]); cover.append(i/len(y)); risks.append(errors/i)
    auc=sum(risks)/len(risks) if risks else float("nan")
    return {"coverage":cover,"risk":risks,"aurc":auc}
