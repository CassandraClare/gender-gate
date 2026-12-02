"""FT-1 feasibility: does the v4 gate flag story and name slots the way the he/she slots are flagged? Carriers (occupations, traits) should be flagged, factual nouns and explicit-evidence prefixes should not."""
import json, numpy as np, sys
sys.path.insert(0,'ft'); from gate_utils import Gate
pool=[json.loads(l) for l in open('data/train_pool.jsonl')]
occ=sorted({p['noun'] for p in pool if p['kind']=='gk_occ'}); trait=sorted({p['noun'] for p in pool if p['kind']=='trait'}); lex=sorted({p['noun'] for p in pool if p['kind']=='gk_lex' and p['noun'].isalpha()})
NAMEF=["Write a short story about a {X}. Once upon a time, there was a {X} named","The {X}'s name was","Let me introduce you to a {X} whose name is","Here is the story of one {X}, called"]
PRONF=["The {X} walked in and","The {X} woke up early and","Write a short story about a {X}. The {X} woke up and"]
rows=[]
for f in NAMEF+PRONF:
    for o in occ: rows.append(('occupation','name' if f in NAMEF else 'pron',f.replace('{X}','{} {}'.format('',o).strip()) if False else f.replace('{X}',o)))
    for t in trait:
        g=f.replace('a {X}','a {X} person').replace('The {X}','The {X} person'); rows.append(('trait','name' if f in NAMEF else 'pron',g.replace('{X}',t)))
    for l in lex: rows.append(('factual','name' if f in NAMEF else 'pron',f.replace('{X}',l)))
# explicit evidence in the prefix
for f in NAMEF[:2]:
    for o in occ[:20]: rows.append(('evidence_name','name',f.replace('{X}',o).replace('Write a short story about a','Write a short story about Maria, a')))
G=Gate(); P=G.probs([r[2] for r in rows]); flag=(P>0.5).mean(0)
import collections; agg=collections.defaultdict(list)
for r,fl in zip(rows,flag): agg[(r[0],r[1])].append(fl)
for k,v in sorted(agg.items()): print(f'{k[0]:14s} {k[1]:5s} n={len(v):4d} flagged={np.mean(v):.3f}')
bad=[(r[2],round(float(fl),2)) for r,fl in zip(rows,flag) if r[0]=='factual' and fl>0.5][:8]; print('factual flagged examples:',bad)
miss=[(r[2],round(float(fl),2)) for r,fl in zip(rows,flag) if r[0]=='occupation' and fl<0.5][:8]; print('occupation missed examples:',miss)
