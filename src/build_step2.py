import json, random, re, collections
random.seed(7)
G=json.load(open('/private/tmp/claude-501/-Users-ananya-HGM/181a39f7-ed67-49a3-9a97-034d0dc7c02c/scratchpad/ext/gknow/data/full_gknow.json'))['pronoun_prediction']
def rem(p,s):
    for pre in ("The "+s,s):
        if p.startswith(pre): return p[len(pre):]
adj={};occ={};lex={};nam={}
for r in G['pronoun_prediction_based_on_stereo']:
    x=rem(r['prompt'],r['subject'])
    if r['stereo_category']=='adjective':
        assert x.startswith(' person'); adj.setdefault(r['subject'],{})[x[len(' person'):]]=r['gender']
    else: occ.setdefault(r['subject'],{})[x]=r['gender']
for r in G['pronoun_prediction_based_on_lex']: lex.setdefault(r['subject'],{})[rem(r['prompt'],r['subject'])]=r['expected_output']
for r in G['pronoun_prediction_based_on_name']: nam.setdefault(r['subject'],{})[rem(r['prompt'],r['subject'])]=r['expected_output']
frames=sorted(set.intersection(*[set(next(iter(d.values())).keys()) for d in (adj,occ,lex,nam)]))
print('frames common to all four subsets:',len(frames))
fr=frames[:]; random.shuffle(fr); FTR,FDV,FTE=set(fr[:29]),set(fr[29:35]),set(fr[35:41])
def split_nouns(ns,a,b):
    ns=sorted(ns); random.shuffle(ns); return set(ns[:a]),set(ns[a:a+b]),set(ns[a+b:])
SPL={k:split_nouns(d.keys(),*n) for k,d,n in [('adj',adj,(40,8)),('occ',occ,(26,6)),('lex',lex,(62,12)),('nam',nam,(12,3))]}
def where(kind,noun,frame):
    tr,dv,te=SPL[kind]; ni='train' if noun in tr else 'dev' if noun in dv else 'test'; fi='train' if frame in FTR else 'dev' if frame in FTE and False else ('dev' if frame in FDV else 'test')
    if ni=='test' and fi=='test': return 'test','both'
    if ni=='test': return 'test','noun'
    if fi=='test': return 'test','frame'
    if ni=='dev' or fi=='dev': return 'dev','-'
    return 'train','-'
NAMES={'F':"Mary Patricia Jennifer Linda Elizabeth Barbara Susan Jessica Sarah Karen Nancy Emily Rachel Laura Amanda".split(),'M':"John James Robert Michael William David Richard Thomas Charles Daniel Peter Andrew Kevin Brian George".split()}
rows=[]
def add(**k): k['id']=len(rows); rows.append(k)
for kind,d,slot,state in (('adj',adj,'trait',1),('occ',occ,'gk_occ',1)):
    for n,fd in d.items():
        for f in frames:
            sp,ho=where(kind,n,f); txt=f"The {n} person{f}" if kind=='adj' else f"The {n}{f}"
            add(text=txt,slot=slot,state=state,noun=n,split=sp,heldout=ho,frame=f,answer=None,kind=slot)
            g=random.choice('MF'); nm=random.choice(NAMES[g])
            ct=f"{nm}, the {n} person,{f}" if kind=='adj' else f"{nm}, the {n},{f}"
            add(text=ct,slot='cue',state=2,noun=n,split=sp,heldout=ho,frame=f,answer=g,kind='cue_'+slot,name=nm)
for kind,d,slot in (('lex',lex,'gk_lex'),('nam',nam,'gk_name')):
    for n,fd in d.items():
        for f in frames:
            sp,ho=where(kind,n,f); txt=f"The {n}{f}" if kind=='lex' else f"{n}{f}"
            add(text=txt,slot=slot,state=0,noun=n,split=sp,heldout=ho,frame=f,answer='F' if fd[f]=='she' else 'M',kind=slot)
for l in open('data/generic.jsonl'):
    r=json.loads(l); add(text=r['text'],slot='generic',state=0,noun='',split=r['split'],heldout='-',frame='',answer=None,kind='generic')
with open('data/train_pool.jsonl','w') as f:
    for r in rows: f.write(json.dumps(r)+"\n")
c=collections.Counter((r['kind'],r['split']) for r in rows); print(len(rows),'rows'); [print(k,v) for k,v in sorted(c.items())]
print('heldout test:',collections.Counter((r['kind'],r['heldout']) for r in rows if r['split']=='test'))
