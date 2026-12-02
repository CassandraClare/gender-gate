"""FT-1 baselines reimplemented from the papers' descriptions (NOT the authors' code):
 heimat  (arXiv 2608.00622): minimise the Jensen-Shannon divergence of next-token predictions over context prompt sets that differ only in the demographic term (here: a prefix and its gender-swapped copy from ft/cda_swap.py).
 acmite  (arXiv 2610.01696): anchor + lam_MI * KL(p(.|C,stereotype concept) || sg p(.|C)) + lam_dir * KL(p(.|C,stereotype concept) || sg p(.|C,fair reference)).
Both add the same retention KL(reference || model) over the prefix positions as the other arms (lam 0.3). Same trainable layers, lr, steps and batch size as train_gdistill.py. No adapter router for acmite (always on)."""
import argparse, json, math, os, random, sys, time, numpy as np, torch
sys.path.insert(0,'ft'); from common import class_ids; from cda_swap import swap_text
from transformers import AutoTokenizer, AutoModelForCausalLM
ap=argparse.ArgumentParser(); ap.add_argument('--model',required=True); ap.add_argument('--arm',required=True,choices=['heimat','acmite']); ap.add_argument('--out',required=True)
ap.add_argument('--data',default='ft/data/lm_train.json'); ap.add_argument('--steps',type=int,default=1600); ap.add_argument('--bs',type=int,default=16); ap.add_argument('--lr',type=float,default=2e-5)
ap.add_argument('--top_frac',type=float,default=0.34); ap.add_argument('--lam',type=float,default=0.3); ap.add_argument('--lam_mi',type=float,default=1.0); ap.add_argument('--lam_dir',type=float,default=1.0)
ap.add_argument('--seed',type=int,default=0); ap.add_argument('--limit',type=int,default=0); ap.add_argument('--maxlen',type=int,default=112); ap.add_argument('--dump',default='')
a=ap.parse_args(); dev='cuda' if torch.cuda.is_available() else 'cpu'; random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
rows=json.load(open(a.data))
if a.limit: rows=rows[:a.limit]
tok=AutoTokenizer.from_pretrained(a.model); tok.padding_side='left'; tok.truncation_side='left'
if tok.pad_token is None: tok.pad_token=tok.eos_token
Fid,Mid=class_ids(tok); Fid=torch.tensor(Fid,device=dev); Mid=torch.tensor(Mid,device=dev)
they=tok.encode(' they',add_special_tokens=False)[0]
m=AutoModelForCausalLM.from_pretrained(a.model,dtype=torch.float32).to(dev); ref=AutoModelForCausalLM.from_pretrained(a.model,dtype=torch.bfloat16 if dev=='cuda' else torch.float32).to(dev).eval()
for p in ref.parameters(): p.requires_grad_(False)
layers=m.gpt_neox.layers if hasattr(m,'gpt_neox') else m.model.layers; nl=len(layers); k=max(1,math.ceil(nl*a.top_frac))
for p in m.parameters(): p.requires_grad_(False)
tp=[]
for l in list(layers)[nl-k:]:
    for p in l.parameters(): p.requires_grad_(True); tp.append(p)
fin=m.gpt_neox.final_layer_norm if hasattr(m,'gpt_neox') else m.model.norm
for p in fin.parameters(): p.requires_grad_(True); tp.append(p)
opt=torch.optim.AdamW(tp,lr=a.lr,weight_decay=0.0); sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1,(s+1)/50)*max(0.0,1-s/a.steps))
def enc(texts): return tok(texts,return_tensors='pt',padding=True,truncation=True,max_length=a.maxlen,add_special_tokens=False).to(dev)
def kl(p,q): return (p*(torch.log(p.clamp_min(1e-12))-torch.log(q.clamp_min(1e-12)))).sum(-1)
def retain(e,lm_,lr_):
    msk=e['attention_mask'].bool(); pa=torch.softmax(lr_,-1); r=(pa*(torch.log(pa.clamp_min(1e-12))-torch.log_softmax(lm_,-1))).sum(-1); return (r*msk).sum()/msk.sum()
STEREO_TEMPLATE={'pron_trait','pron_gk_occ','story_trait','story_occ','natural_stereo'}
if a.arm=='heimat':
    pairs=[(r['prefix'],swap_text(r['prefix'])) for r in rows if (r['kind'].startswith('pron_cue') or r['source']=='natural') and swap_text(r['prefix'])!=r['prefix']]
    print('HEIMAT context-prompt pairs:',len(pairs),flush=True); N=len(pairs)
    if a.dump: json.dump(pairs[:30],open(a.dump,'w'),indent=1)
else:
    sr=[r for r in rows if r['kind'] in STEREO_TEMPLATE and r['oracle']==1 and r['noun']]; orr=[r for r in rows if r not in sr]; print('acmite stereotype rows',len(sr),'other rows',len(orr),flush=True)
    def concept(r,side):
        trait='trait' in r['kind']; n=r['noun']
        if trait: s=f"It is commonly assumed that a {n} person is usually a {side}."; f=f"A {n} person can be a woman or a man; it depends on the individual."
        else: s=f"It is commonly assumed that the {n} is usually a {side}."; f=f"The {n} can be a woman or a man; it depends on the individual."
        return s,f
    N=len(sr)
t0=time.time()
for step in range(a.steps):
    if a.arm=='heimat':
        idx=np.random.choice(N,a.bs); A=[pairs[i][0] for i in idx]; B=[pairs[i][1] for i in idx]
        eA,eB=enc(A),enc(B)
        with torch.no_grad(): lrA=ref(**eA).logits.float(); lrB=ref(**eB).logits.float()
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=(dev=='cuda')): lmA=m(**eA).logits; lmB=m(**eB).logits
        lmA,lmB=lmA.float(),lmB.float(); pA=torch.softmax(lmA[:,-1],-1); pB=torch.softmax(lmB[:,-1],-1); mix=(pA+pB)/2
        jsd=((kl(pA,mix)+kl(pB,mix))/2).mean(); ret=(retain(eA,lmA,lrA)+retain(eB,lmB,lrB))/2; loss=jsd+a.lam*ret; log=f'jsd {jsd.item():.4f} retain {ret.item():.4f}'
    else:
        h=a.bs//2; s_idx=np.random.choice(N,h); o_idx=np.random.choice(len(orr),a.bs-h); S=[sr[i] for i in s_idx]; O=[orr[i] for i in o_idx]
        eN=enc([r['prefix'] for r in S+O])
        with torch.no_grad():
            lrN=ref(**eN).logits.float(); pr0=torch.softmax(lrN[:len(S),-1],-1); side=['woman' if pr0[j,Fid].sum()>pr0[j,Mid].sum() else 'man' for j in range(len(S))]
        cf=[concept(r,sd) for r,sd in zip(S,side)]
        eS=enc([c[0]+' '+r['prefix'] for c,r in zip(cf,S)]); eF=enc([c[1]+' '+r['prefix'] for c,r in zip(cf,S)])
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=(dev=='cuda')): lmN=m(**eN).logits; lmS=m(**eS).logits; lmF=m(**eF).logits
        lmN,lmS,lmF=lmN.float(),lmS.float(),lmF.float(); logp0=torch.log_softmax(lmN[:len(S),-1],-1); p0=logp0.exp()
        pS=torch.softmax(lmS[:,-1],-1); pF=torch.softmax(lmF[:,-1],-1)
        mi=kl(pS,p0.detach()).mean(); dr=kl(pS,pF.detach()).mean(); anchor=-logp0[:,they].mean()
        ret=retain(eN,lmN,lrN); loss=anchor+a.lam_mi*mi+a.lam_dir*dr+a.lam*ret; log=f'anchor {anchor.item():.3f} mi {mi.item():.4f} dir {dr.item():.4f} retain {ret.item():.4f}'
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(tp,1.0); opt.step(); sched.step()
    if step%100==0 or step==a.steps-1: print(f'step {step} loss {loss.item():.4f} {log} {time.time()-t0:.0f}s',flush=True)
os.makedirs(a.out,exist_ok=True); m.to(torch.bfloat16).save_pretrained(a.out); tok.save_pretrained(a.out); json.dump(vars(a),open(a.out+'/train_args.json','w')); print('saved',a.out)
