#!/usr/bin/env python3
"""Canonical single-card DICE trainer.

The legacy pipeline validator/tokenizer is reused; model, adapters, objectives,
and checkpoint writing are canonicalized in :mod:`dice_choice`.
"""
from __future__ import annotations
import argparse, hashlib, json, random, sys, importlib.metadata, time, os, faulthandler
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"legacy_pipeline"))
import torch
from dice_choice.adapters import AdapterConfig, apply_adapter, assert_mode, audit_parameters
from dice_choice.checkpoint import save_checkpoint
from dice_choice.model import DecisionModel
from dice_choice.objectives import choice_loss

def main():
    faulthandler.enable()
    p=argparse.ArgumentParser()
    p.add_argument('--input'); p.add_argument('--output-dir'); p.add_argument('--model');
    p.add_argument('--objective',choices=['observed_outcome']); p.add_argument('--set-head',choices=['none','attention'])
    p.add_argument('--adapter',choices=['none','lora','full']); p.add_argument('--loss',choices=['ce','brier','ce_brier','choice_rlcd'])
    p.add_argument('--brier-weight',type=float,default=.1); p.add_argument('--reward-samples',type=int,default=32); p.add_argument('--rlcd-baseline',choices=['conditional','none'],default='conditional')
    p.add_argument('--steps',type=int,default=300); p.add_argument('--head-steps',type=int,default=12); p.add_argument('--batch-questions',type=int,default=12); p.add_argument('--microbatch-questions',type=int,default=4)
    p.add_argument('--max-microbatch-tokens',type=int,default=16384); p.add_argument('--eval-every',type=int,default=50); p.add_argument('--max-length',type=int,default=512); p.add_argument('--seed',type=int,default=17)
    p.add_argument('--save-epoch-checkpoints',action='store_true')
    p.add_argument('--sampling',choices=['random','sequential'],default='sequential'); p.add_argument('--backbone-lr',type=float,default=2e-5); p.add_argument('--head-lr',type=float,default=2e-4); p.add_argument('--precision',choices=['bf16','fp32'],default='bf16'); p.add_argument('--gradient-checkpointing',action='store_true')
    p.add_argument('--validate-only',action='store_true'); p.add_argument('--self-check',action='store_true'); a=p.parse_args()
    from train_pipeline_decisions import read_training_records, load_training_examples, pack_complete_questions, target_for, SPLITS, data_schema_summary, self_check
    if a.self_check: self_check(); return
    for name in ('input','output_dir','model','objective','set_head','adapter','loss'):
        if getattr(a,name) is None: p.error(f'--{name.replace("_","-")} is required')
    started_at=time.time()
    print(json.dumps({'stage':'process_started','pid':os.getpid(),'input':a.input,'output_dir':a.output_dir}, ensure_ascii=False), flush=True)
    records,files=read_training_records(a.input)
    if a.validate_only: print(json.dumps(data_schema_summary(records),ensure_ascii=False)); return
    out=Path(a.output_dir)
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'refusing non-empty output: {out}')
    out.mkdir(parents=True, exist_ok=True)
    if a.steps<=0 or a.batch_questions<=0 or a.microbatch_questions<=0: raise ValueError('steps and batch sizes must be positive')
    random.seed(a.seed); torch.manual_seed(a.seed)
    from transformers import AutoModel, AutoTokenizer
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,trust_remote_code=False)
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    backbone=AutoModel.from_pretrained(a.model,local_files_only=True,torch_dtype=torch.float32,trust_remote_code=False)
    model=DecisionModel(backbone,a.set_head)
    apply_adapter(model,AdapterConfig(a.adapter)); audit=assert_mode(model,a.adapter)
    if a.gradient_checkpointing:
        model.backbone.gradient_checkpointing_enable()
        if hasattr(model.backbone, 'enable_input_require_grads'):
            model.backbone.enable_input_require_grads()
    print(json.dumps({'stage':'loading_training_examples','input':a.input}, ensure_ascii=False), flush=True)
    examples,_=load_training_examples(a.input,tok,a.max_length)
    print(json.dumps({'stage':'loaded_training_examples','questions':len(examples)}, ensure_ascii=False), flush=True)
    splits={s:[e for e in examples if e['split']==s] for s in SPLITS}
    train=[e for e in splits['train'] if target_for(e,a.objective) is not None]
    dev=[e for e in splits['dev'] if target_for(e,a.objective) is not None]
    if not train or not dev: raise ValueError('train/dev need observed_outcome targets')
    for split_name, group in splits.items():
        pack_complete_questions(group,a.microbatch_questions,a.max_microbatch_tokens)
        print(json.dumps({'stage':'packed_split','split':split_name,'questions':len(group)}, ensure_ascii=False), flush=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cpu' and a.precision=='bf16': raise RuntimeError('bf16 training requires CUDA')
    model.to(device); model.backbone.config.use_cache=False
    head_params=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('backbone.')]
    body_params=[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('backbone.')]
    opt=torch.optim.AdamW(([{'params':body_params,'lr':a.backbone_lr}] if body_params else []) + [{'params':head_params,'lr':a.head_lr}],weight_decay=.01)
    order=list(range(len(train))); g=torch.Generator(device=device).manual_seed(a.seed+104729); logs=[]; best=float('inf'); best_state=None
    for step in range(a.steps):
        if a.sampling=='sequential' and (step*a.batch_questions)%len(order)==0: random.Random(a.seed+step).shuffle(order)
        ids=[order[(step*a.batch_questions+i)%len(order)] for i in range(a.batch_questions)] if a.sampling=='sequential' else random.sample(range(len(train)),a.batch_questions)
        batch=[train[i] for i in ids]; groups=pack_complete_questions(batch,a.microbatch_questions,a.max_microbatch_tokens); opt.zero_grad(set_to_none=True); total=0.
        warm = step < a.head_steps
        for p0 in body_params: p0.requires_grad_(not warm)
        for group_opt in opt.param_groups:
            if group_opt['params'] is head_params: group_opt['lr']=a.head_lr
            elif group_opt['params'] is body_params: group_opt['lr']=0.0 if warm else a.backbone_lr
        model.train()
        # Redirected logs must show liveness during every optimizer step.
        if True:
            print(json.dumps({'stage':'optimizer_step_start','step':step+1,'questions':len(batch)}, ensure_ascii=False), flush=True)
        for group in groups:
            z,_=model(group,tok.pad_token_id); vals=choice_loss(z,group,a.loss,a.brier_weight,a.reward_samples,a.rlcd_baseline,g); (vals['total']*len(group)/len(batch)).backward(); total+=float(vals['total'].detach())*len(group)/len(batch)
        active_params=[p0 for p0 in model.parameters() if p0.requires_grad]
        torch.nn.utils.clip_grad_norm_(active_params,1.0); opt.step(); item={'step':step+1,'loss':total,'phase':'head' if warm else 'adapter','adapter':a.adapter,'set_head':a.set_head,'loss_name':a.loss,'elapsed_sec':time.time()-started_at}
        item.update({'ce':float(vals['ce'].detach()),'brier':float(vals['brier'].detach()),'total_objective':float(vals['total'].detach())})
        if 'sampled_reward' in vals: item['sampled_reward']=float(vals['sampled_reward'])
        print(json.dumps({'stage':'optimizer_step_done','step':step+1,'loss':total,'elapsed_sec':item['elapsed_sec']}, ensure_ascii=False), flush=True)
        if (step+1)%a.eval_every==0 or step+1==a.steps:
            model.eval(); nll=0.; count=0
            with torch.no_grad():
                for group in pack_complete_questions(dev,a.microbatch_questions,a.max_microbatch_tokens):
                    z,_=model(group,tok.pad_token_id)
                    for row,ex in zip(z,group): nll += float(choice_loss(row[None,:], [ex], 'ce')['total']); count+=1
            item['dev_ce']=nll/count; logs.append(item)
            print(json.dumps({'stage':'evaluation','step':step+1,'dev_ce':item['dev_ce'],'loss':total}, ensure_ascii=False), flush=True)
            if nll/count<best: best=nll/count; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if a.save_epoch_checkpoints:
                snapshot = out / f'epoch_{(step+1)//a.eval_every:04d}'
                if not snapshot.exists():
                    snapshot_manifest={'architecture':'dice_i' if a.set_head=='none' else 'dice_s','set_head':a.set_head,'adapter':a.adapter,'base_model':a.model,'objective':a.objective,'loss':a.loss,'seed':a.seed,'precision':a.precision,'max_length':a.max_length,'parameter_counts':audit}
                    save_checkpoint(snapshot,model,snapshot_manifest,{'step':step+1,'dev_ce':item['dev_ce']},tokenizer=tok,backbone_config=model.backbone.config)
        elif step<3: logs.append(item)
    if best_state is None: raise RuntimeError('no best checkpoint selected')
    model.load_state_dict(best_state)
    # Persist raw logits for calibration/test tools without refitting or rerunning later.
    for split_name in ('dev','calibration','test'):
        rows=[]; model.eval()
        with torch.no_grad():
            for group in pack_complete_questions(splits[split_name],a.microbatch_questions,a.max_microbatch_tokens):
                z,_=model(group,tok.pad_token_id)
                for values,ex in zip(z,group):
                    k=len(ex['candidate_ids']); rows.append({'split':split_name,'example_id':ex['id'],'candidate_ids':ex['candidate_ids'],'raw_logits':values[:k].float().cpu().tolist(),'gold_index':ex.get('gold_index')})
        if rows: (out/f'predictions_{split_name}.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    manifest={'architecture':'dice_i' if a.set_head=='none' else 'dice_s','set_head':a.set_head,'adapter':a.adapter,'base_model':a.model,'base_revision':getattr(model.backbone.config,'_commit_hash',None),'base_config_sha256':hashlib.sha256((Path(a.model)/'config.json').read_bytes()).hexdigest(),'tokenizer_sha256':hashlib.sha256((Path(a.model)/'tokenizer.json').read_bytes()).hexdigest(),'objective':a.objective,'loss':a.loss,'seed':a.seed,'precision':a.precision,'max_length':a.max_length,'parameter_counts':audit,'data_sha256':{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},'dependencies':{k:importlib.metadata.version(k) for k in ('torch','transformers','peft','safetensors')}}
    manifest['lora']={'r':8,'alpha':32,'dropout':.05,'targets':['q_proj','k_proj','v_proj','o_proj']} if a.adapter=='lora' else None
    save_checkpoint(out/'best',model,manifest,{'best_dev_ce':best},tokenizer=tok,backbone_config=model.backbone.config); (out/'config.json').write_text(json.dumps(vars(a),indent=2)+'\n'); (out/'train_log.json').write_text(json.dumps(logs,indent=2)+'\n')
    print(json.dumps({'done':str(out),'best_dev_ce':best,'audit':audit}), flush=True)
if __name__=='__main__': main()
