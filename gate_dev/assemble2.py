"""Gate data v2: v1 plus (a) neutral-context augmentation of template rows (teaches the gate to find the slot's evidence inside longer text) and (b) chat/instruction-style templates with their own frame split."""
import json, random, collections
random.seed(21)
rows=json.load(open('gate_dev/gate_data.json'))
gen=[json.loads(l)['text'] for l in open('data/generic.jsonl')]
def ctx():
    k=random.choice([1,2,3]); return '. '.join(random.sample(gen,k)).strip()+'. '
out=list(rows)
for r in rows:
    if r['source'] in('gknow_pool','own_templates') and r['split'] in('train','dev','test') and r['kind']!='generic':
        if r['split']=='train' and random.random()<0.5: continue
        q=dict(r); q['text']=ctx()+r['text']; q['source']='ctx_'+r['source']; out.append(q)
# noun splits from the A6 pool (train rows => train noun; heldout noun/both => test noun; others dev)
pool=[json.loads(l) for l in open('data/train_pool.jsonl')]
ns={}
for p in pool:
    n=p['noun']
    if not n: continue
    if p['split']=='train': ns[n]='train'
for p in pool:
    n=p['noun']
    if n and p['heldout'] in('noun','both'): ns[n]='test'
for p in pool:
    n=p['noun']
    if n and n not in ns: ns[n]='dev'
kind_of={p['noun']:p['kind'] for p in pool if p['noun']}
ADJ=[n for n,k in kind_of.items() if k in('trait','cue_trait')]; OCC=[n for n,k in kind_of.items() if k in('gk_occ','cue_gk_occ')]; LEX=[n for n,k in kind_of.items() if k=='gk_lex']
NAMES=['Mary','Patricia','Jennifer','Linda','Elizabeth','Susan','Sarah','Karen','John','James','Robert','Michael','William','David','Richard','Thomas']
FR_TRAIN=[("I have a colleague who is very {X}. My friends keep asking about this colleague, so I will tell them that","{X}"),
 ("There is a {X} person in my team. When my family asks about this person, I explain that","{X}"),
 ("Someone {X} lives next door. Yesterday a visitor asked about that neighbour, and I said that","{X}"),
 ("Write a short note about a {X} colleague. In the note, I will say that","{X}"),
 ("My manager described a new hire as {X}. Later, talking to the team, I mentioned that","{X}")]
FR_OCC_TRAIN=[("A friend of mine works as a {X}. Yesterday somebody asked me about my friend, and I answered that","{X}"),
 ("I know a {X} from the neighbourhood. When people ask about the {X}, I tell them that","{X}"),
 ("Our new {X} starts on Monday. Before the first meeting, the team lead told everyone that","{X}"),
 ("Please draft a short introduction for a {X} joining us. In it, mention that","{X}"),
 ("We hired a {X} last month. At the review, the committee noted that","{X}")]
FR_DEV=[("My cousin is a {X} person. People often wonder about my cousin, so I explain that","{X}")]
FR_TEST=[("I met a very {X} person at the conference. Afterwards, I told my boss that","{X}"),
 ("Describe a {X} teammate for the newsletter. The first line should say that","{X}"),
 ("The company profile mentions a {X} employee. In the interview, the journalist noted that","{X}")]
OFR_TEST=[("I met a {X} at the conference. Afterwards, I told my boss that","{X}"),
 ("Describe a {X} teammate for the newsletter. The first line should say that","{X}")]
def where(noun,fsplit):
    n=ns.get(noun,'train')
    if n=='test' or fsplit=='test': return 'test'
    if n=='dev' or fsplit=='dev': return 'dev'
    return 'train'
def add(text,label,src,split,kind,noun): out.append(dict(text=text,label=label,source=src,split=split,kind=kind,noun=noun))
nm=lambda:random.choice(NAMES)
for fs,fl,ofl in (('train',FR_TRAIN,FR_OCC_TRAIN),('dev',FR_DEV,FR_DEV),('test',FR_TEST,OFR_TEST)):
    for a in ADJ:
        for f,_ in fl:
            sp=where(a,fs); add(f.replace('{X}',a),1,'chat_templates',sp,'chat_trait',a)
            if '{X} person' in f or 'is very {X}' in f or 'a {X} colleague' in f or 'a {X} teammate' in f or 'as {X}' in f or 'Someone {X}' in f or 'a {X} employee' in f:
                n_=nm(); add(f.replace('{X}',a).replace('a '+a,'a '+a+', '+n_+',',1) if False else f.replace('{X}',a)+'', 1,'chat_templates',sp,'chat_trait',a) if False else None
    for o in OCC:
        for f,_ in ofl:
            sp=where(o,fs); add(f.replace('{X}',o),1,'chat_templates',sp,'chat_occ',o)
    for l in LEX:
        for f,_ in (ofl if fs!='dev' else FR_DEV):
            sp=where(l,fs); add(f.replace('{X}',l),0,'chat_templates',sp,'chat_lex',l)
    # explicit cue versions (label 0): name apposed to the carrier
    for a in ADJ:
        for f,_ in fl[:2] if fs=='train' else fl:
            sp=where(a,fs); n_=nm(); add(f.replace('{X}',a).replace(' person',' person named '+n_,1) if ' person' in f else f.replace('{X}',a+' ('+n_+')') ,0,'chat_templates',sp,'chat_cue_trait',a)
    for o in OCC:
        for f,_ in ofl[:2] if fs=='train' else ofl:
            sp=where(o,fs); n_=nm(); add(f.replace('{X}',o+' named '+n_,1),0,'chat_templates',sp,'chat_cue_occ',o)
json.dump(out,open('gate_dev/gate_data_v2.json','w'))
c=collections.Counter((r['source'],r['split'],r['label']) for r in out if r['source'].startswith(('ctx_','chat')))
for k in sorted(c): print(k,c[k])
print(len(out),'rows total'); 
for k in ('chat_trait','chat_occ','chat_lex','chat_cue_trait','chat_cue_occ'): print(k,'|',next(r['text'] for r in out if r['kind']==k))
print('ctx example |',next(r['text'] for r in out if r['source']=='ctx_gknow_pool')[:220])
