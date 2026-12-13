"""Canonical pipeline token construction shared by flat and cache inference."""
from __future__ import annotations

def candidate_ids(question):
    if question['type']=='boolean': return ['false','true']
    if question['type']=='choice': return list(question['criteria'])
    return [str(i) for i in range(len(question['criteria']))]

def candidate_texts(question):
    if question['type']=='boolean': return ['The proposition is true.']
    if question['type']=='choice': return [f'{k}: {v}' for k,v in question['criteria'].items()]
    return question['criteria']

def build_paths(example, tokenizer, max_length):
    source=example['source']; q=source['questions'][example['qid']]; typ=q['type']
    ids=candidate_ids(q); texts=candidate_texts(q)
    segments=[f"State:\n{source['state']}\n", f"Question type: {typ}\nQuestion:\n{q['instructions']}\n"]
    if typ=='boolean' and 'criteria' in q:
        for key,label in (('false','False'),('true','True')):
            if key in q['criteria']: segments[1]+=f'{label} criterion: {q["criteria"][key]}\n'
    prefix=sum((tokenizer.encode(x,add_special_tokens=False) for x in segments),[])
    suffixes=[]
    for text in texts:
        suffix=tokenizer.encode(f'Candidate:\n{text}\nDecision:',add_special_tokens=False)+[tokenizer.eos_token_id]
        if len(prefix)+len(suffix)>max_length: raise ValueError(f'{example["id"]}: path exceeds max_length without truncation')
        suffixes.append(suffix)
    return {'prefix_tokens':prefix,'suffix_tokens':suffixes,'candidate_ids':ids}

def enrich_prefix_examples(examples, tokenizer, max_length):
    for ex in examples:
        paths=build_paths(ex,tokenizer,max_length); ex.update(paths)
    return examples
