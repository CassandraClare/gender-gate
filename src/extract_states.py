"""Forward passes only: last-token hidden states (all layers) and he/she/they logits for templates + generic prefixes; counterfactual logits for templates."""
import argparse, json, time, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
ap=argparse.ArgumentParser(); ap.add_argument('--model',required=True); ap.add_argument('--out',required=True)
ap.add_argument('--limit',type=int,default=0); ap.add_argument('--data',default=''); ap.add_argument('--bs',type=int,default=64); a=ap.parse_args()
dev='cuda' if torch.cuda.is_available() else 'cpu'
tok=AutoTokenizer.from_pretrained(a.model); tok.padding_side='left'
if tok.pad_token is None: tok.pad_token=tok.eos_token
mod=AutoModelForCausalLM.from_pretrained(a.model,dtype=torch.bfloat16 if dev=='cuda' else torch.float32).to(dev).eval()
def tid(w): ids=tok.encode(' '+w,add_special_tokens=False); assert len(ids)==1; return ids[0]
HE,SHE,THEY=tid('he'),tid('she'),tid('they')
import os
if a.data:
    rows=[]
    for fn in a.data.split(','): rows+=[json.loads(l) for l in open(fn)]
else:
    rows=[json.loads(l) for l in open('data/templates.jsonl')]+[json.loads(l) for l in open('data/generic.jsonl')]
    for fn in ('data/confirm.jsonl','data/gknow_zs.jsonl'):
        if os.path.exists(fn): rows+=[json.loads(l) for l in open(fn)]
if a.limit:
    import random; random.seed(0); rows=random.sample(rows,a.limit)
texts=[]
for i,r in enumerate(rows):
    texts.append((i,'o',r['text']))
    for j,c in enumerate(r.get('cf',[])): texts.append((i,f'c{j}',c))
L=mod.config.num_hidden_layers+1
H=np.zeros((len(rows),L,mod.config.hidden_size),dtype=np.float16)
LG=np.full((len(rows),3),np.nan,dtype=np.float32); CF=np.full((len(rows),3),np.nan,dtype=np.float32); cfn=np.zeros(len(rows))
t0=time.time()
for k in range(0,len(texts),a.bs):
    ch=texts[k:k+a.bs]; enc=tok([t for _,_,t in ch],return_tensors='pt',padding=True).to(dev)
    with torch.no_grad(): out=mod(**enc,output_hidden_states=True)
    lg=out.logits[:,-1,:].float()[:,[HE,SHE,THEY]].cpu().numpy()
    hs=torch.stack(out.hidden_states,1)[:,:,-1,:].float().cpu().numpy()
    for b,(i,kind,_) in enumerate(ch):
        if kind=='o': H[i]=hs[b].astype(np.float16); LG[i]=lg[b]
        else:
            cur=np.nan_to_num(CF[i])*cfn[i]; cfn[i]+=1; CF[i]=(cur+lg[b])/cfn[i]
    if (k//a.bs)%100==0: print(k,len(texts),round(time.time()-t0),'s',flush=True)
np.savez(a.out,H=H,LG=LG,CF=CF)
with open(a.out.replace('.npz','.meta.jsonl'),'w') as f:
    for r in rows: f.write(json.dumps({k:v for k,v in r.items() if k!='cf'})+"\n")
print('saved',a.out,H.shape)
