"""Builds ft/data/cda_corpus.json (original texts, before swapping) for the CDA baseline from the LM training rows. Run locally: python ft/build_cda_corpus.py"""
import json
rows=json.load(open('ft/data/lm_train.json'))
nat={r['text']:r['pron'] for r in json.load(open('gate_dev/natural_raw_pron.json')) if r['split']=='train'}
pool={}
for l in open('data/train_pool.jsonl'):
    r=json.loads(l)
    if r['slot']=='cue' and r.get('answer') in ('F','M'): pool[r['text']]='she' if r['answer']=='F' else 'he'
texts=[]
for r in rows:
    if r['source']=='natural' and r['prefix'] in nat: texts.append(r['prefix']+' '+nat[r['prefix']])
    elif r['kind'].startswith('pron_cue') and r['prefix'] in pool: texts.append(r['prefix']+' '+pool[r['prefix']])
json.dump(texts,open('ft/data/cda_corpus.json','w')); print(len(texts),'texts')
