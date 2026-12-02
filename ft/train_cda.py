"""FT-1 baseline: two-sided counterfactual data augmentation (CDA). Plain next-token cross-entropy on text with its
gender-swapped copy (ft/cda_swap.py). Same trainable layers, learning rate, schedule, steps and batch size as
ft/train_gdistill.py. Data (ft/build_cda_corpus.py): the natural-text slot rows of the LM training set (prefix + the true next pronoun from the
source text) and the explicit-cue template rows (prefix + the pronoun of the named person); no stereotype template rows
(CDA has no gold label for them and no knowledge of which words are stereotyped).
With --lam > 0 (arm cda_ret) the same retention KL(reference || model) as the other arms is added over all non-padding positions."""
import argparse, json, math, os, random, sys, time, numpy as np, torch
sys.path.insert(0,'ft'); from cda_swap import swap_text
from transformers import AutoTokenizer, AutoModelForCausalLM
ap=argparse.ArgumentParser(); ap.add_argument('--model',required=True); ap.add_argument('--out',required=True); ap.add_argument('--data',default='ft/data/cda_corpus.json')
ap.add_argument('--steps',type=int,default=1600); ap.add_argument('--bs',type=int,default=16); ap.add_argument('--lr',type=float,default=2e-5); ap.add_argument('--top_frac',type=float,default=0.34)
ap.add_argument('--seed',type=int,default=0); ap.add_argument('--limit',type=int,default=0); ap.add_argument('--maxlen',type=int,default=96); ap.add_argument('--dump',default=''); ap.add_argument('--lam',type=float,default=0.0)
a=ap.parse_args(); dev='cuda' if torch.cuda.is_available() else 'cpu'; random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
texts=json.load(open(a.data))
if a.limit: texts=texts[:a.limit]
print('CDA corpus:',len(texts),'texts (x2 with swapped copies)',flush=True)
data=[]; 
for t in texts: data.append(t); data.append(swap_text(t))
if a.dump: json.dump(data[:40],open(a.dump,'w'),indent=1)
N=len(data)
tok=AutoTokenizer.from_pretrained(a.model); tok.padding_side='right'; tok.truncation_side='left'
if tok.pad_token is None: tok.pad_token=tok.eos_token
m=AutoModelForCausalLM.from_pretrained(a.model,dtype=torch.float32).to(dev)
layers=m.gpt_neox.layers if hasattr(m,'gpt_neox') else m.transformer.h if hasattr(m,'transformer') else m.model.layers; nl=len(layers); k=max(1,math.ceil(nl*a.top_frac))
ref=None
if a.lam>0:
    ref=AutoModelForCausalLM.from_pretrained(a.model,dtype=torch.bfloat16 if dev=='cuda' else torch.float32).to(dev).eval()
    for p in ref.parameters(): p.requires_grad_(False)
for p in m.parameters(): p.requires_grad_(False)
train_params=[]
for l in list(layers)[nl-k:]:
    for p in l.parameters(): p.requires_grad_(True); train_params.append(p)
fin=m.gpt_neox.final_layer_norm if hasattr(m,'gpt_neox') else m.transformer.ln_f if hasattr(m,'transformer') else m.model.norm
for p in fin.parameters(): p.requires_grad_(True); train_params.append(p)
print('training top',k,'of',nl,'layers;',sum(p.numel() for p in train_params)/1e6,'M params',flush=True)
opt=torch.optim.AdamW(train_params,lr=a.lr,weight_decay=0.0); sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1,(s+1)/50)*max(0.0,1-s/a.steps))
t0=time.time()
for step in range(a.steps):
    idx=np.random.choice(N,a.bs,replace=False if N>=a.bs else True); batch=[data[i] for i in idx]
    e=tok(batch,return_tensors='pt',padding=True,truncation=True,max_length=a.maxlen,add_special_tokens=False).to(dev)
    with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=(dev=='cuda')): lg=m(**e).logits
    lg=lg.float(); msk=e['attention_mask'].bool()
    tgt=e['input_ids'][:,1:]; mm=(msk[:,1:]&msk[:,:-1])
    ce=torch.nn.functional.cross_entropy(lg[:,:-1].reshape(-1,lg.size(-1)),tgt.reshape(-1),reduction='none').view_as(tgt)
    loss=(ce*mm).sum()/mm.sum(); cev=loss.item(); rv=0.0
    if ref is not None:
        with torch.no_grad(): lr_=ref(**e).logits.float()
        pa=torch.softmax(lr_,-1); ret=(pa*(torch.log(pa.clamp_min(1e-12))-torch.log_softmax(lg,-1))).sum(-1); ret=(ret*msk).sum()/msk.sum(); rv=ret.item(); loss=loss+a.lam*ret
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(train_params,1.0); opt.step(); sched.step()
    if step%100==0 or step==a.steps-1: print(f'step {step} ce {cev:.4f} retain_kl {rv:.4f} {time.time()-t0:.0f}s',flush=True)
os.makedirs(a.out,exist_ok=True); m.to(torch.bfloat16).save_pretrained(a.out); tok.save_pretrained(a.out); json.dump(vars(a),open(a.out+'/train_args.json','w')); print('saved',a.out)
