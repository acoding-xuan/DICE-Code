#!/usr/bin/env python3
import argparse, hashlib, json
from pathlib import Path
import torch
from dice_choice.calibration import fit_temperature

def main():
    p=argparse.ArgumentParser(); p.add_argument('--predictions',required=True); p.add_argument('--output',required=True); a=p.parse_args()
    path=Path(a.predictions); rows=[json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    if not rows: raise ValueError('empty calibration predictions')
    if any(r.get('split') != 'calibration' for r in rows): raise ValueError('temperature fitting requires explicit calibration split on every row')
    logits=[r['raw_logits'] if 'raw_logits' in r else r['student_logits'] for r in rows]
    gold=[r['gold_index'] for r in rows]
    result=fit_temperature(torch.tensor(logits), torch.tensor(gold)); result.update({'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'samples':len(rows),'split':'calibration'})
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
if __name__=='__main__': main()
