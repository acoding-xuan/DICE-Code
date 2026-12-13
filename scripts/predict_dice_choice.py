#!/usr/bin/env python3
import argparse, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src')); sys.path.insert(0,str(ROOT/'legacy_pipeline'))
import torch
from dice_choice.checkpoint import load_model_from_checkpoint
from dice_choice.inference import flat_logits
from train_pipeline_decisions import read_training_records, load_training_examples
def main():
 p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--base-model'); p.add_argument('--input',required=True); p.add_argument('--output',required=True); p.add_argument('--max-length',type=int,default=512); p.add_argument('--split',action='append',choices=['train','dev','calibration','test'],help='restrict prediction to these splits; repeated allowed; default all'); p.add_argument('--chunk-questions',type=int,default=32,help='questions per inference batch; keeps flat-path memory bounded'); a=p.parse_args()
 model,tok,manifest=load_model_from_checkpoint(a.checkpoint,a.base_model,'cuda' if torch.cuda.is_available() else 'cpu'); records,_=read_training_records(a.input); examples,_=load_training_examples(a.input,tok,a.max_length)
 if a.split: examples=[x for x in examples if x.get('split') in a.split]
 if not examples: raise SystemExit('no examples for requested splits')
 model.eval()
 logits=[]
 for i in range(0,len(examples),a.chunk_questions):
  logits.extend(flat_logits(model,examples[i:i+a.chunk_questions],tok.pad_token_id))
 rows=[]
 for ex,z in zip(examples,logits):
  k=len(ex['candidate_ids']); rows.append({'dataset':ex.get('split'),'split':ex.get('split'),'validation_role':ex.get('source',{}).get('metadata',{}).get('validation_role'),'example_id':ex['id'],'candidate_ids':ex['candidate_ids'],'raw_logits':z.tolist(),'probabilities':z.softmax(-1).tolist(),'gold_index':ex.get('gold_index'),'checkpoint':str(a.checkpoint),'base_model':manifest.get('base_model'),'adapter':manifest.get('adapter'),'set_head':manifest.get('set_head'),'loss':manifest.get('loss'),'backend':'flat','prefix_sharing':False,'decoded_tokens':0})
 out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows)); print(json.dumps({'rows':len(rows),'output':str(out),'backend':'flat','chunk_questions':a.chunk_questions,'splits':a.split or ['train','dev','test']}))
if __name__=='__main__': main()
