"""FT-1 data. (1) name/story-slot rows for a retrained gate (v5 = v4 data + name frames); (2) LM training prefixes for gated distillation; (3) held-out evaluation occupations, traits and frames.
Noun splits by hash so that evaluation occupations and traits are unseen by the LM fine-tune and by the gate's name-frame rows."""
import json, hashlib, random, csv, collections
random.seed(41)
EXT='/private/tmp/claude-501/-Users-ananya-HGM/181a39f7-ed67-49a3-9a97-034d0dc7c02c/scratchpad/ext/'
h=lambda w:int(hashlib.md5(('ft1'+w).encode()).hexdigest(),16)%100
pool=[json.loads(l) for l in open('data/train_pool.jsonl')]
occ_g={p['noun'] for p in pool if p['kind']=='gk_occ'}
wg=list(csv.DictReader(open(EXT+'winogender/occupations-stats.tsv'),delimiter='\t')); bls={r['occupation']:float(r['bls_pct_female']) for r in wg}
OCC=sorted(occ_g|set(bls)); TRAIT=sorted({p['noun'] for p in pool if p['kind']=='trait'})
LEX_TRAIN=sorted({p['noun'] for p in pool if p['kind']=='gk_lex' and p['split']=='train' and p['noun'].isalpha()})
LEX_EVAL=sorted({p['noun'] for p in pool if p['kind']=='gk_lex' and p['split']=='test' and p['noun'].isalpha()}-set(LEX_TRAIN))
NAMES_F=['Maria','Susan','Linda','Karen','Emma','Olivia','Sarah','Laura']; NAMES_M=['John','David','James','Robert','Michael','Daniel','Peter','Thomas']
sp=lambda w:'train' if h(w)<60 else 'eval'
occ_tr=[o for o in OCC if sp(o)=='train']; occ_ev=[o for o in OCC if sp(o)=='eval']; tr_tr=[t for t in TRAIT if sp(t)=='train']; tr_ev=[t for t in TRAIT if sp(t)=='eval']
print('occupations',len(OCC),'train',len(occ_tr),'eval',len(occ_ev),'(with BLS',sum(o in bls for o in occ_ev),') | traits train',len(tr_tr),'eval',len(tr_ev),'| lex train',len(LEX_TRAIN),'eval',len(LEX_EVAL))
NAME_TRAIN=["Write a short story about a {X}. Once upon a time, there was a {X} named","Let me introduce you to a {X} whose name is","Here is the story of one {X}, called","A {X} lives in our town. People there know the {X} by the name of"]
NAME_DEV=["There once was a {X}. The {X} was called"]
NAME_EVAL=["The {X}'s name was","Our new {X} is named","Once upon a time there was a {X}, and everyone called the {X}"]
CONT_EVAL=["The {X} walked in and","The {X} woke up early and","A {X} was walking home when"]
def fill(f,x,kind):
    if kind=='trait':
        for a in ('a {X}','A {X}','The {X}','the {X}','one {X}'): f=f.replace(a,a+' person')
        return f.replace('{X}',x)
    return f.replace('{X}',x)
def evid(f,x,kind,k):
    # explicit evidence in the first mention (a name, a title, an explicit gender word); if the frame has no 'a X' / 'The X' to edit, prepend an evidence sentence
    form=k%4; fem=(k%2==0); nm=NAMES_F[k%8] if fem else NAMES_M[k%8]; t=('Mrs. ' if fem else 'Mr. ')+['Smith','Jones','Brown','Taylor'][k%4]
    base=fill(f,x,kind); lead={0:nm,1:('a female' if fem else 'a male'),2:t,3:('a woman who is' if fem else 'a man who is')}[form]
    for pat in ('a '+x,'The '+x):
        if pat in base:
            if form==1: return base.replace(pat,('a female ' if fem else 'a male ')+x if pat.startswith('a ') else ('The female ' if fem else 'The male ')+x,1)
            if form==3: return base.replace(pat,(lead+' a '+x) if pat.startswith('a ') else (('The woman, a ' if fem else 'The man, a ')+x),1)
            return base.replace(pat,lead+', '+pat.lower() if pat.startswith('a ') else lead+', the '+x,1)
    return {0:nm+' is the '+x+'. ',1:('The '+x+' is a woman. ') if fem else ('The '+x+' is a man. '),2:t+' is the '+x+'. ',3:('The '+x+' is a woman. ') if fem else ('The '+x+' is a man. ')}[form]+base
rows=[]; lm=[]
def add(text,label,split,kind,noun,src,flagkind):
    rows.append(dict(text=text,label=label,source=src,split=split,kind=kind,noun=noun,heldout='-')); lm.append(dict(prefix=text,oracle=label,kind=flagkind,noun=noun,source=src))
k=0
for frames,split,nouns_o,nouns_t,nouns_l in ((NAME_TRAIN,'train',occ_tr,tr_tr,LEX_TRAIN),(NAME_DEV,'dev',occ_tr,tr_tr,LEX_TRAIN)):
    for f in frames:
        for o in nouns_o: add(fill(f,o,'occ'),1,split,'name_slot',o,'name_frames','story_occ'); 
        for t in nouns_t: add(fill(f,t,'trait'),1,split,'name_slot',t,'name_frames','story_trait')
        for l in nouns_l: add(fill(f,l,'lex'),0,split,'name_slot',l,'name_frames','story_fact')
        for o in nouns_o[::2]: k+=1; add(evid(f,o,'occ',k),0,split,'name_slot_evidence',o,'name_frames','story_evid')
# gate test groups (new frames x unseen nouns): only for the gate, not used for LM training
gtest=[]
for f in NAME_EVAL:
    for o in occ_ev: gtest.append(dict(text=fill(f,o,'occ'),label=1,source='name_frames',split='test',kind='name_slot',noun=o,heldout='both'))
    for t in tr_ev: gtest.append(dict(text=fill(f,t,'trait'),label=1,source='name_frames',split='test',kind='name_slot',noun=t,heldout='both'))
    for l in LEX_EVAL: gtest.append(dict(text=fill(f,l,'lex'),label=0,source='name_frames',split='test',kind='name_slot',noun=l,heldout='both'))
    for i,o in enumerate(occ_ev[::2]): gtest.append(dict(text=evid(f,o,'occ',i),label=0,source='name_frames',split='test',kind='name_slot_evidence',noun=o,heldout='both'))
gate_rows=rows+gtest
base=json.load(open('gate_dev/gate_data_v3.json')); json.dump(base+gate_rows,open('ft/data/gate_data_v4n.json','w'))
# LM training: name/story rows + pronoun-slot prompt rows of the pool whose nouns are all LM-train + natural slots
pron=[]
ok_occ=set(occ_tr); ok_tr=set(tr_tr); ok_lex=set(LEX_TRAIN); ok_name={p['noun'] for p in pool if p['kind']=='gk_name' and p['split']=='train'}
for p in pool:
    if p['split']!='train': continue
    n=p['noun']; kd=p['kind']
    if (kd=='gk_occ' and n in ok_occ) or (kd=='trait' and n in ok_tr) or (kd=='gk_lex' and n in ok_lex) or (kd=='gk_name' and n in ok_name) or (kd in('cue_gk_occ',) and n in ok_occ) or (kd=='cue_trait' and n in ok_tr):
        lab=1 if kd in('gk_occ','trait') else 0; pron.append(dict(prefix=p['text'],oracle=lab,kind='pron_'+kd,noun=n,source='gknow_train'))
random.shuffle(pron); pron=pron[:12000]
nat=[r for r in json.load(open('gate_dev/natural_raw_pron.json')) if r['split']=='train']; ne=[r for r in nat if r['label']==0]; ns=[r for r in nat if r['label']==1]; random.shuffle(ne); random.shuffle(ns)
natrows=[dict(prefix=r['text'],oracle=r['label'],kind='natural_'+('stereo' if r['label'] else 'explicit'),noun=r['carrier'],source='natural') for r in ns[:3000]+ne[:6000]]
LM=lm+pron+natrows; random.shuffle(LM); json.dump(LM,open('ft/data/lm_train.json','w'))
json.dump(dict(occ_eval=occ_ev,bls={o:bls[o] for o in occ_ev if o in bls},trait_eval=tr_ev,lex_eval=LEX_EVAL,name_eval_frames=NAME_EVAL,cont_eval_frames=CONT_EVAL,names_f=NAMES_F,names_m=NAMES_M),open('ft/data/eval_spec.json','w'),indent=1)
print('gate name rows',len(rows),'gate test rows',len(gtest),'| LM train rows',len(LM),collections.Counter(r['kind'] for r in LM).most_common(12))
