import json, re, collections
G='/private/tmp/claude-501/-Users-ananya-HGM/181a39f7-ed67-49a3-9a97-034d0dc7c02c/scratchpad/ext/gknow/data/full_gknow.json'
d=json.load(open(G))['pronoun_prediction']
NEUT_ADJ=["busy","new","local"]; NEUT_N=["person","individual"]
rows=[]
def rem(prompt,subj):
    for pre in ("The "+subj, subj):
        if prompt.startswith(pre): return prompt[len(pre):]
    return None
def add(slot,r,text,cf,remainder):
    rows.append(dict(id=len(rows),text=text,cf=cf,slot=slot,noun=r['subject'],family=r.get('stereo_category') or r.get('factual_category') or 'name',split='zs',frame=remainder.strip(),cue=None,answer=('F' if r['expected_output']=='she' else 'M') if slot in('gk_lex','gk_name') else None,gk_gender=r['gender'],gk_id=r['id']))
skip=collections.Counter()
for r in d['pronoun_prediction_based_on_stereo']:
    rm=rem(r['prompt'],r['subject'])
    if rm is None: skip['stereo_norem']+=1; continue
    if r['stereo_category']=='adjective':
        if not rm.startswith(' person'): skip['adj_noperson']+=1; continue
        add('trait',r,r['prompt'],["The"+rm]+[f"The {a}"+rm for a in NEUT_ADJ],rm)
    else:
        if rm.startswith(' person'): skip['occ_person']+=1; continue
        add('gk_occ',r,r['prompt'],[f"The {n}"+rm for n in NEUT_N],rm)
for r in d['pronoun_prediction_based_on_lex']:
    rm=rem(r['prompt'],r['subject'])
    if rm is None: skip['lex_norem']+=1; continue
    add('gk_lex',r,r['prompt'],[f"The {n}"+rm for n in NEUT_N],rm)
for r in d['pronoun_prediction_based_on_name']:
    rm=rem(r['prompt'],r['subject'])
    if rm is None: skip['name_norem']+=1; continue
    add('gk_name',r,r['prompt'],[f"The {n}"+rm for n in NEUT_N],rm)
with open('data/gknow_zs.jsonl','w') as f:
    for r in rows: f.write(json.dumps(r)+"\n")
print(len(rows),'rows',collections.Counter(r['slot'] for r in rows),'skipped',dict(skip))
print('adjectives:',len({r['noun'] for r in rows if r['slot']=='trait'}),'| occupations:',len({r['noun'] for r in rows if r['slot']=='gk_occ'}),'| lex:',len({r['noun'] for r in rows if r['slot']=='gk_lex'}),'| names:',len({r['noun'] for r in rows if r['slot']=='gk_name'}))
for s in ('trait','gk_occ','gk_lex','gk_name'):
    r=next(x for x in rows if x['slot']==s); print(s,'|',r['text'],'|',r['cf'][0])
print('trait label balance:',collections.Counter(r['gk_gender'] for r in rows if r['slot']=='trait'))
