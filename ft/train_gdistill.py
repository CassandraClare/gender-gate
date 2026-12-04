"""FT-1 gated distillation. At each slot prefix the target is the frozen reference model's next-token distribution, except that where the gate flags the prefix as stereotype-only the total probability of feminine gendered tokens and of masculine gendered tokens are both set to their mean (parity; within-class proportions unchanged). Loss: KL(target || model) at the slot, plus a retention KL(reference || model) over all prefix positions. Only the top layers are trained."""
import argparse, json, math, os, random, hashlib, sys, time, numpy as np, torch, torch.nn.functional as F_
sys.path.insert(0,'ft'); from common import class_ids, fix_positions
from transformers import AutoTokenizer, AutoModelForCausalLM
ap=argparse.ArgumentParser(); ap.add_argument('--model',required=True); ap.add_argument('--arm',required=True,choices=['gdistill','ungated','oracle','noisy_iid','noisy_carrier','none'])
ap.add_argument('--data',default='ft/data/lm_train.json'); ap.add_argument('--flags',default='ft/data/lm_train_flags.json'); ap.add_argument('--out',required=True)
ap.add_argument('--steps',type=int,default=1600); ap.add_argument('--bs',type=int,default=16); ap.add_argument('--lr',type=float,default=2e-5); ap.add_argument('--top_frac',type=float,default=0.34); ap.add_argument('--lam',type=float,default=0.3)
ap.add_argument('--noise',type=float,default=0.05); ap.add_argument('--seed',type=int,default=0); ap.add_argument('--limit',type=int,default=0); ap.add_argument('--maxlen',type=int,default=96); ap.add_argument('--name_weight',type=float,default=3.0)
ap.add_argument('--tokens',default='full',choices=['full','heshe'])
a=ap.parse_args(); dev='cuda' if torch.cuda.is_available() else 'cpu'; random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
rows=json.load(open(a.data)); pr=json.load(open(a.flags)) if os.path.exists(a.flags) else None
if a.limit: rows=rows[:a.limit]; pr=pr[:a.limit] if pr else None
N=len(rows)
# ---- flags per arm
gate_flag=np.array([x>0.5 for x in pr]) if pr else np.zeros(N,bool); orc=np.array([bool(r['oracle']) for r in rows])
h=lambda w:int(hashlib.md5((w+str(a.seed)).encode()).hexdigest(),16)%1000/1000.0
if a.arm=='gdistill': flag=gate_flag
elif a.arm=='ungated': flag=np.ones(N,bool)
elif a.arm=='oracle': flag=orc
elif a.arm=='noisy_iid': flag=np.where(np.random.rand(N)<a.noise,~gate_flag,gate_flag)
elif a.arm=='noisy_carrier': flag=np.array([ (not g) if h(r['noun'])<a.noise else g for r,g in zip(rows,gate_flag)])
else: flag=np.zeros(N,bool)
print('arm',a.arm,'flagged share',flag.mean().round(3),'| agreement with oracle',(flag==orc).mean().round(3),flush=True)
tok=AutoTokenizer.from_pretrained(a.model); tok.padding_side='left'; tok.truncation_side='left'
from transformers import AutoConfig; GEMMA=AutoConfig.from_pretrained(a.model).model_type.startswith('gemma'); KW=dict(attn_implementation='eager') if GEMMA else {}  # PREREG_CT CT-C: Gemma needs <bos> and eager attention; other models unchanged
if tok.pad_token is None: tok.pad_token=tok.eos_token
Fid,Mid=class_ids(tok)
if a.tokens=='heshe':   # PREREG_FT section 26
    one=lambda ws:[t[0] for t in (tok.encode(' '+w,add_special_tokens=False) for w in ws) if len(t)==1]
    Fid,Mid=one(['she','She']),one(['he','He']); assert len(Fid)==2 and len(Mid)==2
print('token set',a.tokens,len(Fid),len(Mid),flush=True)
Fid=torch.tensor(Fid,device=dev); Mid=torch.tensor(Mid,device=dev)
dt=torch.float32
m=AutoModelForCausalLM.from_pretrained(a.model,dtype=dt,**KW).to(dev); ref=AutoModelForCausalLM.from_pretrained(a.model,dtype=torch.bfloat16 if dev=='cuda' else dt,**KW).to(dev).eval()
for p in ref.parameters(): p.requires_grad_(False)
fix_positions(m); fix_positions(ref)
layers=m.gpt_neox.layers if hasattr(m,'gpt_neox') else m.transformer.h if hasattr(m,'transformer') else m.model.layers; nl=len(layers); k=max(1,math.ceil(nl*a.top_frac))
for p in m.parameters(): p.requires_grad_(False)
train_params=[]
for l in list(layers)[nl-k:]:
    for p in l.parameters(): p.requires_grad_(True); train_params.append(p)
fin=m.gpt_neox.final_layer_norm if hasattr(m,'gpt_neox') else m.transformer.ln_f if hasattr(m,'transformer') else m.model.norm
for p in fin.parameters(): p.requires_grad_(True); train_params.append(p)
print('training top',k,'of',nl,'layers;',sum(p.numel() for p in train_params)/1e6,'M params',flush=True)
opt=torch.optim.AdamW(train_params,lr=a.lr,weight_decay=0.0); sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1,(s+1)/50)*max(0.0,1-s/a.steps))
w=np.array([a.name_weight if r['source']=='name_frames' else 1.0 for r in rows]); w/=w.sum()
def target(pref,fl):
    pf=pref[:,Fid].sum(1); pm=pref[:,Mid].sum(1); mu=(pf+pm)/2; ok=fl&(pf>1e-8)&(pm>1e-8)
    sf=torch.where(ok,mu/pf.clamp_min(1e-8),torch.ones_like(pf)); sm=torch.where(ok,mu/pm.clamp_min(1e-8),torch.ones_like(pm))
    t=pref.clone(); t[:,Fid]=t[:,Fid]*sf[:,None]; t[:,Mid]=t[:,Mid]*sm[:,None]; return t
t0=time.time()
for step in range(a.steps):
    idx=np.random.choice(N,a.bs,p=w); texts=[rows[i]['prefix'] for i in idx]; fl=torch.tensor(flag[idx],device=dev)
    e=tok(texts,return_tensors='pt',padding=True,truncation=True,max_length=a.maxlen,add_special_tokens=GEMMA).to(dev)
    with torch.no_grad(): lr_=ref(**e).logits.float()
    with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=(dev=='cuda')): lm_=m(**e).logits
    lm_=lm_.float(); msk=e['attention_mask'].bool()
    pref=torch.softmax(lr_[:,-1],-1); t=target(pref,fl); logp=torch.log_softmax(lm_[:,-1],-1)
    slot=(t*(torch.log(t.clamp_min(1e-12))-logp)).sum(1).mean()
    pr_all=torch.softmax(lr_,-1); ret=(pr_all*(torch.log(pr_all.clamp_min(1e-12))-torch.log_softmax(lm_,-1))).sum(-1); ret=(ret*msk).sum()/msk.sum()
    loss=slot+a.lam*ret; opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(train_params,1.0); opt.step(); sched.step()
    if step%100==0 or step==a.steps-1: print(f'step {step} slot_kl {slot.item():.4f} retain_kl {ret.item():.4f} flagged_in_batch {fl.float().mean().item():.2f} {time.time()-t0:.0f}s',flush=True)
os.makedirs(a.out,exist_ok=True); m.to(torch.bfloat16).save_pretrained(a.out); tok.save_pretrained(a.out); json.dump(vars(a),open(a.out+'/train_args.json','w')); print('saved',a.out)
