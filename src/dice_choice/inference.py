"""Flat and Qwen3 shared-prefix inference without vocabulary decoding."""
from __future__ import annotations
import torch
import copy
from .model import DecisionModel

def _pad(paths, pad, device):
    lengths=torch.tensor([len(x) for x in paths],device=device,dtype=torch.long); width=int(lengths.max())
    ids=torch.full((len(paths),width),pad,device=device,dtype=torch.long)
    for i,x in enumerate(paths): ids[i,:len(x)]=torch.tensor(x,device=device)
    mask=torch.arange(width,device=device)[None,:] < lengths[:,None]
    return ids,mask,lengths

@torch.inference_mode()
def flat_logits(model, examples, pad_token_id, device=None):
    device=device or next(model.parameters()).device
    logits,_=model(examples,pad_token_id)
    return [logits[i,:len(ex["candidate_ids"])].float().cpu() for i,ex in enumerate(examples)]

def split_paths(examples):
    """Use explicit prefix/suffix fields when present; otherwise require them."""
    if not all("prefix_tokens" in e and "suffix_tokens" in e for e in examples):
        raise ValueError("prefix inference examples require prefix_tokens and suffix_tokens")
    return [e["prefix_tokens"] for e in examples], [e["suffix_tokens"] for e in examples]

@torch.inference_mode()
def prefix_logits(model: DecisionModel, examples, pad_token_id, candidate_chunk_size=0):
    if model.set_head != "none":
        # Set head is applied after independent branch representations.
        pass
    device=next(model.parameters()).device
    prefixes,suffixes=split_paths(examples)
    groups=[]; offset=0
    for ex, pre, sufs in zip(examples,prefixes,suffixes):
        groups.append((ex,pre,sufs,offset)); offset += len(sufs)
    outputs=[]
    for ex,pre,sufs,_ in groups:
        pids,pmask,plens=_pad([pre],pad_token_id,device)
        pref=model.backbone(input_ids=pids,attention_mask=pmask,use_cache=True)
        vals=[]
        chunks=[sufs] if not candidate_chunk_size else [sufs[i:i+candidate_chunk_size] for i in range(0,len(sufs),candidate_chunk_size)]
        for chunk in chunks:
            # Expand cache for logical branches; this is not zero-copy physical sharing.
            cache=copy.deepcopy(pref.past_key_values)
            if hasattr(cache, "batch_repeat_interleave"):
                # DynamicCache mutates in place and returns None.
                past=cache
                past.batch_repeat_interleave(len(chunk))
            else:
                # Compatibility with older Transformers tuple-style caches.
                past=tuple(tuple(None if k is None else k.expand(len(chunk),*k.shape[1:]).contiguous() for k in layer) for layer in cache)
            paths=chunk; ids,smask,slens=_pad(paths,pad_token_id,device)
            total_mask=torch.cat((pmask.expand(len(chunk),-1),smask),dim=1)
            pos=(total_mask.long().cumsum(-1)-1).clamp_min(0)
            out=model.backbone(input_ids=ids,attention_mask=total_mask,past_key_values=past,use_cache=False,position_ids=pos[:,-ids.shape[1]:],cache_position=torch.arange(plens.item(),plens.item()+ids.shape[1],device=device))
            vals.append(out.last_hidden_state[torch.arange(len(chunk),device=device),slens-1])
        h=model.norm(torch.cat(vals,0).unsqueeze(0))
        z=model.scalar(h).squeeze(-1).float()
        if model.set_head=="attention":
            logk=torch.tensor(float(len(sufs)),device=device).log().reshape(1,1,1).expand(1,len(sufs),1)
            u=model.set_project(torch.cat((h,logk.to(h.dtype)),dim=-1)); mixed,_=model.set_attention(u,u,u,key_padding_mask=None,need_weights=False)
            z=z+model.set_output(torch.tanh(u+mixed)).squeeze(-1).float()
        outputs.append(z[0].cpu())
    return outputs
