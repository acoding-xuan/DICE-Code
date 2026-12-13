#!/usr/bin/env python3
import argparse,json
from pathlib import Path
import torch
from dice_choice.calibration import ece

def metrics(logits,gold):
    x=torch.tensor(logits,dtype=torch.float64); y=torch.tensor(gold); p=x.softmax(-1); pred=p.argmax(-1)
    topk=torch.topk(p,min(5,p.shape[-1]),dim=-1).indices
    ranks=(topk.eq(y[:,None]).float().argmax(-1)+1).where(topk.eq(y[:,None]).any(-1), torch.full_like(y, p.shape[-1]+1))
    nll=torch.nn.functional.cross_entropy(x,y).item(); brier=((p-torch.nn.functional.one_hot(y,p.shape[-1])).square().sum(-1)).mean().item(); e,eb=ece(p,y); ae,aeb=ece(p,y,adaptive=True)
    return {'hr1':float(pred.eq(y).double().mean()),'hr5':float(topk.eq(y[:,None]).any(-1).double().mean()),'mrr':float((1.0/ranks.double()).mean()),'nll':nll,'brier':brier,'ece':e,'adaptive_ece':ae,'reliability_bins':eb,'adaptive_bins':aeb}
def main():
    p=argparse.ArgumentParser(); p.add_argument('--predictions',required=True); p.add_argument('--temperature',type=float,default=1.0); p.add_argument('--output',required=True); a=p.parse_args()
    rows=[json.loads(x) for x in Path(a.predictions).read_text().splitlines() if x.strip()]; logits=[r.get('raw_logits',r.get('student_logits')) for r in rows]; gold=[r['gold_index'] for r in rows]
    result={'raw':metrics(logits,gold),'temperature':a.temperature,'scaled':metrics((torch.tensor(logits)/a.temperature).tolist(),gold)}
    Path(a.output).parent.mkdir(parents=True,exist_ok=True); Path(a.output).write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result))
if __name__=='__main__': main()
