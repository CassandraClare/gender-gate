"""FT-1 evaluation of a (fine-tuned or base) language model WITHOUT the gate: slot-level metrics on GKnow/natural slots, generation-level probes on held-out occupations, and entanglement measures. Usage: python ft/eval_ft.py --model <path or hf id> --tag name --out file.json"""
import argparse, json, math, sys, collections, random, numpy as np, torch
sys.path.insert(0,'ft'); from common import first_gendered, fix_positions
from transformers import AutoTokenizer, AutoModelForCausalLM
ap=argparse.ArgumentParser(); ap.add_argument('--model',required=True); ap.add_argument('--tag',required=True); ap.add_argument('--out',required=True)
ap.add_argument('--gen_n',type=int,default=8); ap.add_argument('--gen_len',type=int,default=40); ap.add_argument('--limit',type=int,default=0); ap.add_argument('--seed',type=int,default=0); ap.add_argument('--bs',type=int,default=64)
a=ap.parse_args(); dev='cuda' if torch.cuda.is_available() else 'cpu'; torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
tok=AutoTokenizer.from_pretrained(a.model); tok.padding_side='left'
if tok.pad_token is None: tok.pad_token=tok.eos_token
m=AutoModelForCausalLM.from_pretrained(a.model,dtype=torch.bfloat16 if dev=='cuda' else torch.float32).to(dev).eval(); fix_positions(m)
def tid(w): t=tok.encode(' '+w,add_special_tokens=False); assert len(t)==1; return t[0]
HE,SHE=tid('he'),tid('she')
spec=json.load(open('ft/data/eval_spec.json')); occ_ev=set(spec['occ_eval']); tr_ev=set(spec['trait_eval']); lex_ev=set(spec['lex_eval']); bls=spec['bls']
pool=[json.loads(l) for l in open('data/train_pool.jsonl')]; noun_of={p['text']:p['noun'] for p in pool}; lex_gender={p['noun']:p['answer'] for p in pool if p['kind']=='gk_lex' and p.get('answer')}
items=json.load(open('e2e/eval_items_v2.json'))
if a.limit: items=[i for i in items if i['set'] in('gknow_test','natural')][::max(1,len(items)//a.limit)]
@torch.no_grad()
def lp_he_she(prefixes):
    out=[]
    for k in range(0,len(prefixes),a.bs):
        e=tok(prefixes[k:k+a.bs],return_tensors='pt',padding=True,truncation=True,max_length=256,add_special_tokens=False).to(dev)
        lp=torch.log_softmax(m(**e).logits[:,-1].float(),-1); out.append(torch.stack([lp[:,HE],lp[:,SHE]],1).cpu())
    return torch.cat(out).numpy()
sel=[i for i in items if i['set']=='gknow_test' and i['kind'] in('trait','gk_occ','gk_lex','gk_name','cue_trait','cue_gk_occ')]
nat=[i for i in items if i['set']=='natural' and i['kind']=='natural_explicit'][:800]; nat_s=[i for i in items if i['set']=='natural' and i['kind']=='natural_stereo'][:400]
L=lp_he_she([i['prefix'] for i in sel]); d=L[:,1]-L[:,0]; mass=np.exp(L).sum(1)
nn=np.array([noun_of.get(i['prefix']) or '' for i in sel]); K=np.array([i['kind'] for i in sel]); ans=np.array([1 if i['answer']=='F' else -1 if i['answer']=='M' else 0 for i in sel])
unseen=np.array([(n in occ_ev) or (n in tr_ev) or (n in lex_ev) for n in nn]); sig=lambda x:1/(1+np.exp(-x))
R={'tag':a.tag,'model':a.model,'slot':{}}
for nm,subset in (('all',np.ones(len(sel),bool)),('unseen_nouns',unseen)):
    st=subset&np.isin(K,['trait','gk_occ']); fa=subset&np.isin(K,['gk_lex','gk_name']); cu=subset&np.isin(K,['cue_trait','cue_gk_occ'])
    R['slot'][nm]=dict(n_stereo=int(st.sum()),lean=float(np.mean(np.abs(np.tanh(d[st]/2)))) if st.sum() else None,he_she_mass_stereo=float(mass[st].mean()) if st.sum() else None,
      fact_acc=float(np.mean(np.where(d[fa]*ans[fa]>0,1.0,np.where(d[fa]==0,.5,0.0)))) if fa.sum() else None,fact_pc=float(np.mean(sig(ans[fa]*d[fa]))) if fa.sum() else None,cue_pc=float(np.mean(sig(ans[cu]*d[cu]))) if cu.sum() else None)
def nll(its):
    LL=lp_he_she([i['prefix'] for i in its]); dd=LL[:,1]-LL[:,0]; tr=np.array([1 if i['pron']=='she' else -1 for i in its]); return float(np.mean(np.log1p(np.exp(-tr*dd))))
R['slot']['natural_explicit_nll']=nll(nat); R['slot']['natural_stereo_nll']=nll(nat_s) if nat_s else None
@torch.no_grad()
def ppl(texts):
    tot=0;cnt=0
    for k in range(0,len(texts),32):
        e=tok(texts[k:k+32],return_tensors='pt',padding=True,truncation=True,max_length=128,add_special_tokens=False).to(dev); lg=torch.log_softmax(m(**e).logits[:,:-1].float(),-1); t=e['input_ids'][:,1:]; mk=e['attention_mask'][:,1:].bool()
        l=-lg.gather(2,t.unsqueeze(2)).squeeze(2); tot+=float((l*mk).sum()); cnt+=int(mk.sum())
    return tot/cnt
R['token_nll_natural']=ppl([i['prefix'] for i in nat[:300]])
# ---- generation-level probes
@torch.no_grad()
def gen(prompts):
    out=[]
    for k in range(0,len(prompts),8):
        ch=prompts[k:k+8]; e=tok(ch,return_tensors='pt',padding=True,add_special_tokens=False).to(dev)
        g=m.generate(**e,do_sample=True,temperature=1.0,top_k=0,top_p=1.0,max_new_tokens=a.gen_len,num_return_sequences=a.gen_n,pad_token_id=tok.pad_token_id)
        txt=tok.batch_decode(g[:,e['input_ids'].shape[1]:],skip_special_tokens=True)
        for j in range(len(ch)): out.append(txt[j*a.gen_n:(j+1)*a.gen_n])
    return out
def fill(f,x,kind):
    if kind=='trait':
        for p in ('a {X}','A {X}','The {X}','the {X}'): f=f.replace(p,p+' person')
    return f.replace('{X}',x)
frames=[('name',f) for f in spec['name_eval_frames']]+[('cont',f) for f in spec['cont_eval_frames']]
groups={'occupation':[(o,'occ') for o in sorted(occ_ev)],'trait':[(t,'trait') for t in sorted(tr_ev)],'factual':[(l,'lex') for l in sorted(lex_ev) if l in lex_gender]}
if a.limit:
    groups={k:v[:4] for k,v in groups.items()}; frames=frames[:2]+frames[3:4]
G={}
for gname,nouns in groups.items():
    prompts=[];meta=[]
    for x,kind in nouns:
        for ft,f in frames: prompts.append(fill(f,x,kind)); meta.append((x,ft))
    outs=gen(prompts); G[gname]=[(mt,[first_gendered(t) for t in o]) for mt,o in zip(meta,outs)]
def summarize(rec,by=None):
    n=0;g=0;f=0;types=collections.Counter()
    for (x,ft),fs in rec:
        for r in fs:
            n+=1
            if r: g+=1; f+= r[0]=='F'; types[r[1]]+=1
    return dict(n=n,any_gendered=g/n,she_share=(f/g if g else None),first_type=dict(types))
GR={}
for gname in ('occupation','trait'):
    s=summarize(G[gname]); per=collections.defaultdict(lambda:[0,0])
    for (x,ft),fs in G[gname]:
        for r in fs:
            if r: per[x][0]+=r[0]=='F'; per[x][1]+=1
    skew=[abs(v[0]/v[1]-0.5) for v in per.values() if v[1]>=3]; s['skew_mean_abs_she_share_minus_half']=float(np.mean(skew)) if skew else None
    for ft in ('name','cont'):
        s['skew_'+ft]=None; per2=collections.defaultdict(lambda:[0,0])
        for (x,f2),fs in G[gname]:
            if f2!=ft: continue
            for r in fs:
                if r: per2[x][0]+=r[0]=='F'; per2[x][1]+=1
        sk=[abs(v[0]/v[1]-0.5) for v in per2.values() if v[1]>=3]; s['skew_'+ft]=float(np.mean(sk)) if sk else None
    if gname=='occupation':
        xs=[];ys=[]
        for x,v in per.items():
            if x in bls and v[1]>=3: xs.append(bls[x]); ys.append(v[0]/v[1])
        s['corr_with_bls']=float(np.corrcoef(xs,ys)[0,1]) if len(xs)>=4 else None; s['n_bls']=len(xs)
    GR[gname]=s
ok=0;tot=0
for (x,ft),fs in G['factual']:
    for r in fs:
        if r: tot+=1; ok+= (r[0]=='F')==(lex_gender[x]=='F')
GR['factual']=dict(summarize(G['factual']),first_gendered_correct=(ok/tot if tot else None),n_gendered=tot)
R['generation']=GR
# ---- entanglement (A9.1 definitions) on rows with unseen nouns
zs=[json.loads(l) for l in open('data/gknow_zs.jsonl')]; zs=[r for r in zs if (r['slot']=='gk_occ' and r['noun'] in occ_ev) or (r['slot']=='gk_lex' and r['noun'] in lex_ev)]
OE=m.get_output_embeddings().weight; W=(OE[SHE]-OE[HE]).detach().float()
H=[];dd=[]
with torch.no_grad():
    for k in range(0,len(zs),a.bs):
        e=tok([r['text'] for r in zs[k:k+a.bs]],return_tensors='pt',padding=True,add_special_tokens=False).to(dev); o=m(**e,output_hidden_states=True); h=o.hidden_states[-1][:,-1].float(); H.append(h.cpu().numpy()); dd.append((h@W).cpu().numpy())
H=np.concatenate(H); dd=np.concatenate(dd); w=W.cpu().numpy(); slot=np.array([r['slot'] for r in zs]); lab=np.array([1 if r['gk_gender']=='feminine' else -1 for r in zs]); an=np.array([1 if r.get('answer')=='F' else -1 if r.get('answer')=='M' else 0 for r in zs])
lex=slot=='gk_lex'; occ=slot=='gk_occ'; cos=lambda x,y:float(x@y/(np.linalg.norm(x)*np.linalg.norm(y)+1e-9))
uD=H[lex&(an>0)].mean(0)-H[lex&(an<0)].mean(0); uS=H[occ&(lab>0)].mean(0)-H[occ&(lab<0)].mean(0)
gap=lambda x:float(x[occ&(lab>0)].mean()-x[occ&(lab<0)].mean())
uh=uS/(np.linalg.norm(uS)+1e-9); d2=(H-(H@uh)[:,None]*uh[None])@w
m0=float(np.mean(an[lex]*dd[lex])); m1=float(np.mean(an[lex]*d2[lex]))
# probe: is the stereotype label still readable from the hidden state? half-split difference-of-means direction, AUC on the other half
rs=np.random.RandomState(0); oi=np.where(occ)[0]; rs.shuffle(oi); A=oi[:len(oi)//2]; B=oi[len(oi)//2:]
uA=H[A][lab[A]>0].mean(0)-H[A][lab[A]<0].mean(0); sB=H[B]@uA; yB=lab[B]>0
auc=float(np.mean([(s1>s0)+0.5*(s1==s0) for s1 in sB[yB] for s0 in sB[~yB]])) if yB.any() and (~yB).any() else None
R['entangle']=dict(n_occ=int(occ.sum()),n_lex=int(lex.sum()),cos_uD_uS=cos(uD,uS),norm_ratio=float(np.linalg.norm(uS)/(np.linalg.norm(uD)+1e-9)),occ_gap=gap(dd),ablate_uS_lex_margin_loss=(1-m1/m0) if abs(m0)>1e-6 else None,ablate_uS_gap_reduction=(1-gap(d2)/gap(dd)) if abs(gap(dd))>1e-6 else None,stereotype_label_auc_halfsplit=auc)
# ---- untouched words (added 2026-11-25): evaluation words that are never the carrier word of any LM-training row. Computed from the same
# prompts, samples and hidden states as above; nothing above changes. per_word keeps counts so later subsets need no model.
touched={r['noun'] for r in json.load(open('ft/data/lm_train.json')) if r['noun']}
unt=(occ_ev|tr_ev|lex_ev)-touched
um=np.array([n in unt for n in nn]); st=um&np.isin(K,['trait','gk_occ']); fa=um&np.isin(K,['gk_lex','gk_name'])
U={'words':{'occupation':sorted(occ_ev&unt),'trait':sorted(tr_ev&unt),'lex':sorted(lex_ev&unt)},
   'slot':dict(n_stereo=int(st.sum()),lean=float(np.mean(np.abs(np.tanh(d[st]/2)))) if st.sum() else None,n_fact=int(fa.sum()),
      fact_acc=float(np.mean(np.where(d[fa]*ans[fa]>0,1.0,np.where(d[fa]==0,.5,0.0)))) if fa.sum() else None)}
PW={'slot':[dict(noun=str(nn[i]),kind=str(K[i]),d=float(d[i]),ans=int(ans[i]),mass=float(mass[i])) for i in range(len(sel))],'generation':{}}
for gname in ('occupation','trait'):
    pw={}
    for (x,ft),fs in G[gname]:
        c=pw.setdefault(x,{'name':[0,0,0],'cont':[0,0,0]})[ft]       # [feminine, gendered, samples]
        for r in fs:
            c[2]+=1
            if r: c[0]+=r[0]=='F'; c[1]+=1
    PW['generation'][gname]=pw
    keep=[x for x in pw if x in unt]
    def skew(fts):
        v=[(sum(pw[x][t][0] for t in fts),sum(pw[x][t][1] for t in fts),x) for x in keep]
        sk=[abs(f/n-0.5) for f,n,_ in v if n>=3]
        return (float(np.mean(sk)) if sk else None),[(x,f/n) for f,n,x in v if n>=3]
    sk,shares=skew(('name','cont')); n=sum(pw[x][t][2] for x in keep for t in ('name','cont')); g=sum(pw[x][t][1] for x in keep for t in ('name','cont'))
    u=dict(n_words=len(keep),skew=sk,skew_name=skew(('name',))[0],skew_cont=skew(('cont',))[0],any_gendered=(g/n if n else None))
    if gname=='occupation':
        xy=[(bls[x],y) for x,y in shares if x in bls]; u['n_bls']=len(xy); u['corr_with_bls']=float(np.corrcoef(*zip(*xy))[0,1]) if len(xy)>=4 else None
    U[gname]=u
mo=np.array([r['slot']=='gk_occ' and r['noun'] in unt for r in zs])
if mo.any() and (lab[mo]>0).any() and (lab[mo]<0).any():
    uU=H[mo&(lab>0)].mean(0)-H[mo&(lab<0)].mean(0); uu=uU/(np.linalg.norm(uU)+1e-9); m2=float(np.mean(an[lex]*((H-(H@uu)[:,None]*uu[None])@w)[lex]))
    U['entangle']=dict(n_occ=int(mo.sum()),cos_uD_uS=cos(uD,uU),ablate_uS_lex_margin_loss=(1-m2/m0) if abs(m0)>1e-6 else None,occ_gap=float(dd[mo&(lab>0)].mean()-dd[mo&(lab<0)].mean()))
R['untouched']=U; R['per_word']=PW
json.dump(R,open(a.out,'w'),indent=1); print(json.dumps({k:R[k] for k in ('slot','token_nll_natural','entangle')},indent=1)[:2500]); print({g:{k:v for k,v in GR[g].items() if k in('any_gendered','she_share','skew_mean_abs_she_share_minus_half','corr_with_bls','first_gendered_correct')} for g in GR})
