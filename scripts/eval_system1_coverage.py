#!/usr/bin/env python3
"""Evaluate calibrated confidence and frozen selective-prediction work points.

With one predictions file this emits a *descriptive* risk--coverage curve only.
With ``--select-predictions`` and ``--apply-predictions``, thresholds are chosen
on the former (normally cal_tau) and applied unchanged to the latter (normally
test).  This deliberately prevents test-risk oracle coverage from being
presented as a deployment work point.
"""
import argparse,json,math
from pathlib import Path
import torch
from dice_choice.calibration import risk_coverage

def load(path):
 rows=[json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
 if not rows: raise ValueError('empty predictions')
 return rows

def scores(rows, temperature, confidence):
 logits=torch.tensor([r['raw_logits'] for r in rows],dtype=torch.float64)/temperature; probs=logits.softmax(-1); gold=torch.tensor([r['gold_index'] for r in rows],dtype=torch.long)
 if confidence=='margin':
  top=torch.topk(probs,2,dim=-1).values; conf=top[:,0]-top[:,1]
 else: conf=probs.max(-1).values
 return probs, gold, conf

def curve_from(probs, gold, confidence):
 if confidence=='margin':
  top=torch.topk(probs,2,dim=-1).values; conf=top[:,0]-top[:,1]
  order=torch.argsort(conf,descending=True,stable=True); pred=probs.argmax(-1); ok=pred.eq(gold); risks=[]; coverage=[]; errors=0
  for i,j in enumerate(order,1): errors+=int(not ok[j]); coverage.append(i/len(gold)); risks.append(errors/i)
  curve={'coverage':coverage,'risk':risks,'aurc':sum(risks)/len(risks)}
 else: curve=risk_coverage(probs,gold)
 return curve

def upper_bound(errors, accepted, alpha=.05):
 """One-sided Wilson upper bound; NaN for an empty accepted set."""
 if not accepted: return float('nan')
 z=1.6448536269514722  # Phi^-1(.95)
 p=errors/accepted; denom=1+z*z/accepted
 return (p+z*z/(2*accepted)+z*math.sqrt((p*(1-p)+z*z/(4*accepted))/accepted))/denom

def choose_threshold(conf, correct, target):
 """Largest whole confidence-tie group whose Wilson bound fits the target.

 A scalar deployment threshold accepts every request with ``confidence >= tau``;
 therefore testing a prefix that bisects equal-confidence requests would not
 describe the threshold actually applied to test.
 """
 order=torch.argsort(conf,descending=True,stable=True)
 errors=0; n=0; chosen=None; start=0
 while start < len(order):
  score=float(conf[order[start]])
  end=start+1
  while end < len(order) and float(conf[order[end]]) == score: end += 1
  members=order[start:end]; n += end-start; errors += int((~correct[members]).sum())
  if upper_bound(errors,n) <= target: chosen=(score,n,errors)
  start=end
 if chosen is None: return {'threshold':None,'accepted':0,'errors':0,'coverage':0.0,'risk':None,'upper_95':None}
 threshold,n,errors=chosen
 return {'threshold':threshold,'accepted':n,'errors':errors,'coverage':n/len(conf),'risk':errors/n,'upper_95':upper_bound(errors,n)}

def apply_threshold(conf, correct, threshold):
 if threshold is None: return {'accepted':0,'errors':0,'coverage':0.0,'risk':None,'upper_95':None}
 mask=conf >= threshold; n=int(mask.sum()); errors=int((~correct[mask]).sum())
 return {'accepted':n,'errors':errors,'coverage':n/len(conf),'risk':errors/n if n else None,'upper_95':upper_bound(errors,n) if n else None}

def choose_coverage_threshold(conf, target_coverage):
 """Choose a cal_tau threshold at a requested rank, keeping all ties."""
 if not len(conf): return None
 if target_coverage >= 1.0: return float('-inf')
 if target_coverage <= 0.0: return float('inf')
 order=torch.argsort(conf,descending=True,stable=True)
 position=max(0,min(len(order)-1,math.ceil(target_coverage*len(order))-1))
 return float(conf[order[position]])

def main():
 p=argparse.ArgumentParser(); p.add_argument('--predictions'); p.add_argument('--select-predictions'); p.add_argument('--apply-predictions'); p.add_argument('--output',required=True); p.add_argument('--temperature',type=float,default=1.0); p.add_argument('--confidence',choices=['max_probability','margin'],default='max_probability'); p.add_argument('--risk-targets',type=float,nargs='+',default=[.05,.10]); p.add_argument('--target-coverages',type=float,nargs='+',default=[.25,.50,.75,1.0]); a=p.parse_args()
 if bool(a.select_predictions) != bool(a.apply_predictions): p.error('--select-predictions and --apply-predictions must be used together')
 if not a.predictions and not a.select_predictions: p.error('provide --predictions or select/apply predictions')
 if a.predictions and a.select_predictions: p.error('--predictions cannot be combined with select/apply predictions')
 rows=load(a.predictions or a.apply_predictions); probs,gold,conf=scores(rows,a.temperature,a.confidence)
 curve=curve_from(probs,gold,a.confidence)
 accepted=[]
 for i,r in enumerate(rows): accepted.append({'example_id':r.get('example_id'),'confidence':float((probs[i].max() if a.confidence=='max_probability' else torch.topk(probs[i],2).values.diff().abs().item())),'correct':bool(probs[i].argmax()==gold[i])})
 result={'confidence':a.confidence,'temperature':a.temperature,'curve_kind':'descriptive_test_or_input_curve','curve':curve,'accepted_rejected':accepted}
 if a.select_predictions:
  select=load(a.select_predictions); sp,sg,sc=scores(select,a.temperature,a.confidence); correct=sp.argmax(-1).eq(sg)
  apply_correct=probs.argmax(-1).eq(gold)
  result['frozen_workpoints']={}
  for target in a.risk_targets:
   selected=choose_threshold(sc,correct,target)
   result['frozen_workpoints'][str(target)]={'risk_target':target,'cal_tau':selected,'applied':apply_threshold(conf,apply_correct,selected['threshold'])}
  result['frozen_flow_workpoints']={}
  for target in a.target_coverages:
   threshold=choose_coverage_threshold(sc,target)
   result['frozen_flow_workpoints'][str(target)]={'target_coverage':target,'cal_tau':{'threshold':threshold},'applied':apply_threshold(conf,apply_correct,threshold)}
 out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result))
if __name__=='__main__': main()
