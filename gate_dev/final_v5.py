"""PREREG A8 stage 1: architecture search for the gate. Frozen encoder, fixed layer set {L/2, 3L/4, L}, heads compared on identical data; selection on dev only."""
import argparse, json, time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
ap=argparse.ArgumentParser(); ap.add_argument('--encoder',required=True); ap.add_argument('--out_dir',required=True); ap.add_argument('--heads',default='attn,tf'); ap.add_argument('--final_dir',default='results/gatefinal')
ap.add_argument('--seeds',default='0,1,2'); ap.add_argument('--data',default='ft/data/gate_data_v4n.json'); ap.add_argument('--fixed',default=''); ap.add_argument('--tag',default=''); ap.add_argument('--lrs',default='3e-4,1e-3'); ap.add_argument('--steps',type=int,default=3000); ap.add_argument('--limit',type=int,default=0); ap.add_argument('--maxlen',type=int,default=64)
a=ap.parse_args(); dev='cuda' if torch.cuda.is_available() else 'cpu'
import os; os.makedirs(a.out_dir,exist_ok=True)
rows=json.load(open(a.data))
if a.limit:
    import random; random.seed(0); rows=random.sample(rows,a.limit)
tok=AutoTokenizer.from_pretrained(a.encoder); tok.truncation_side='left'; 
if tok.pad_token is None: tok.pad_token=tok.eos_token
tok.padding_side='left'
enc=AutoModelForCausalLM.from_pretrained(a.encoder,dtype=torch.bfloat16 if dev=='cuda' else torch.float32).to(dev).eval()
Ln=enc.config.num_hidden_layers; LAY=sorted(set([max(1,Ln//2),max(1,(3*Ln)//4),Ln])); d0=enc.config.hidden_size
print('encoder',a.encoder,'layers',LAY,flush=True)
# ---- cache ragged token states (last maxlen tokens of each prefix) on the device
texts=[r['text'] for r in rows]; N=len(rows); order=np.argsort([len(t) for t in texts]); lens=np.zeros(N,dtype=np.int64); chunks={}
t0=time.time(); BS=256
for k in range(0,N,BS):
    ix=order[k:k+BS]; e=tok([texts[i] for i in ix],return_tensors='pt',padding=True,truncation=True,max_length=a.maxlen,add_special_tokens=False).to(dev)
    with torch.no_grad(): hs=enc(**e,output_hidden_states=True).hidden_states
    H=torch.cat([hs[l] for l in LAY],-1)                       # B,T,3d
    m=e['attention_mask'].bool()
    for b,i in enumerate(ix):
        h=H[b][m[b]]; chunks[i]=h.to(torch.float16); lens[i]=h.shape[0]
    if (k//BS)%40==0: print('cache',k,N,round(time.time()-t0),'s',flush=True)
off=np.concatenate([[0],np.cumsum(lens)]); ALL=torch.cat([chunks[i] for i in range(N)],0); del chunks
print('cached',tuple(ALL.shape),'GB',ALL.numel()*2/1e9,flush=True)
D3=ALL.shape[1]; y=torch.tensor([r['label'] for r in rows],dtype=torch.float32,device=dev); src=np.array([r['source'] for r in rows]); spl=np.array([r['split'] for r in rows]); kind=np.array([r['kind'] for r in rows])
def batch(idx):
    seqs=[ALL[off[i]:off[i+1]] for i in idx]; L=max(len(s) for s in seqs); X=torch.zeros(len(seqs),L,D3,device=dev,dtype=torch.float32); M=torch.zeros(len(seqs),L,dtype=torch.bool,device=dev)
    for b,s in enumerate(seqs): X[b,L-len(s):]=s.float(); M[b,L-len(s):]=True       # left-pad so the last position is the slot
    return X,M
class Lin(nn.Module):
    def __init__(s): super().__init__(); s.n=nn.LayerNorm(D3); s.f=nn.Linear(D3,1)
    def forward(s,X,M): return s.f(s.n(X[:,-1])).squeeze(-1)
class MLP(nn.Module):
    def __init__(s): super().__init__(); s.n=nn.LayerNorm(D3); s.f=nn.Sequential(nn.Linear(D3,256),nn.GELU(),nn.Dropout(0.1),nn.Linear(256,1))
    def forward(s,X,M): return s.f(s.n(X[:,-1])).squeeze(-1)
class Mean(nn.Module):
    def __init__(s): super().__init__(); s.n=nn.LayerNorm(D3); s.f=nn.Sequential(nn.Linear(2*D3,256),nn.GELU(),nn.Dropout(0.1),nn.Linear(256,1))
    def forward(s,X,M):
        Xn=s.n(X); mm=M.unsqueeze(-1).float(); mean=(Xn*mm).sum(1)/mm.sum(1).clamp(min=1); return s.f(torch.cat([mean,Xn[:,-1]],-1)).squeeze(-1)
class Attn(nn.Module):
    def __init__(s,dm=256,nh=4): super().__init__(); s.n=nn.LayerNorm(D3); s.p=nn.Linear(D3,dm); s.q=nn.Parameter(torch.randn(nh,dm)*0.02); s.nh=nh; s.f=nn.Sequential(nn.Linear(nh*dm+D3,256),nn.GELU(),nn.Dropout(0.1),nn.Linear(256,1))
    def forward(s,X,M):
        Xn=s.n(X); P=s.p(Xn); sc=torch.einsum('btd,hd->bht',P,s.q)/math.sqrt(P.shape[-1]); sc=sc.masked_fill(~M.unsqueeze(1),-1e9); w=sc.softmax(-1); pooled=torch.einsum('bht,btd->bhd',w,P).flatten(1)
        return s.f(torch.cat([pooled,Xn[:,-1]],-1)).squeeze(-1)
class TF(nn.Module):
    def __init__(s,dm=256): super().__init__(); s.n=nn.LayerNorm(D3); s.p=nn.Linear(D3,dm); s.pos=nn.Embedding(a.maxlen+1,dm); s.t=nn.TransformerEncoder(nn.TransformerEncoderLayer(dm,4,512,0.1,batch_first=True,norm_first=True),2); s.f=nn.Linear(dm,1)
    def forward(s,X,M):
        B,L,_=X.shape; pos=torch.arange(L,device=X.device).unsqueeze(0).expand(B,L); h=s.p(s.n(X))+s.pos(pos); h=s.t(h,src_key_padding_mask=~M); return s.f(h[:,-1]).squeeze(-1)
HEADS={'lin':Lin,'mlp':MLP,'mean':Mean,'attn':Attn,'tf':TF}
# ---- sampling weights: balance (source, label) cells in the training split
tr_idx=np.where(spl=='train')[0]; trdv_idx=np.where((spl=='train')|(spl=='dev'))[0]; cells=[(src[i],int(y[i])) for i in tr_idx]; from collections import Counter; cc=Counter(cells); w_tr=np.array([1.0/np.sqrt(cc[c]) for c in cells]); w_tr/=w_tr.sum()
DEVG={'gknow_dev':(src=='gknow_pool')&(spl=='dev'),'own_dev':(src=='own_templates')&(spl=='dev'),'natural_dev':np.isin(src,['natural_c4','natural_wiki'])&(spl=='dev'),'chat_dev':(src=='chat_templates')&(spl=='dev'),'ctx_dev':np.isin(src,['ctx_gknow_pool','ctx_own_templates'])&(spl=='dev')}
def f1_stats(p,yy):
    pr=(p>0.5); tp=(pr&(yy==1)).sum(); fp=(pr&(yy==0)).sum(); fn=((~pr)&(yy==1)).sum(); tn=((~pr)&(yy==0)).sum()
    P=tp/max(tp+fp,1); R=tp/max(tp+fn,1); return dict(n=int(len(yy)),f1=float(2*P*R/max(P+R,1e-9)),recall=float(R),precision=float(P),fa=float(fp/max(fp+tn,1)),acc=float((pr==(yy==1)).mean()))
def predict(net,idx):
    net.eval(); out=[]
    with torch.no_grad():
        for k in range(0,len(idx),512): X,M=batch(idx[k:k+512]); out.append(torch.sigmoid(net(X,M)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)
def evaluate(net,groups):
    res={}
    for g,mask in groups.items():
        idx=np.where(mask)[0]
        if len(idx)==0: continue
        res[g]=f1_stats(predict(net,idx),y[idx].cpu().numpy())
    return res
TEST_GROUPS={'name_test':(src=='name_frames')&(spl=='test'),'name_test_evidence':(src=='name_frames')&(spl=='test')&(kind=='name_slot_evidence'),'name_test_factual':(src=='name_frames')&(spl=='test')&(kind=='name_slot')&(y.cpu().numpy()==0),'name_test_carrier':(src=='name_frames')&(spl=='test')&(kind=='name_slot')&(y.cpu().numpy()==1),'lexaug_test':(src=='lexaug')&(spl=='test'),'gknow_test':(src=='gknow_pool')&(spl=='test'),'gknow_test_heldout_noun':(src=='gknow_pool')&(spl=='test')&np.array([r.get('heldout')=='noun' for r in rows]),'gknow_test_heldout_frame':(src=='gknow_pool')&(spl=='test')&np.array([r.get('heldout')=='frame' for r in rows]),
 'natural_test':np.isin(src,['natural_c4','natural_wiki'])&(spl=='test'),'natural_heldout_carriers':(spl=='test_heldout'),'winobias':(src=='winobias'),'winogender':(src=='winogender'),'confirm_A4':(src=='confirm_A4'),'confirm_A6':(src=='confirm_A6'),
 'confirm_A6_chat':(src=='confirm_A6')&np.array([bool(r.get('chat')) for r in rows]),'chat_test':(src=='chat_templates')&(spl=='test'),'ctx_gknow_test':(src=='ctx_gknow_pool')&(spl=='test')}

def weights_for(idx):
    cs=[(src[i],int(y[i])) for i in idx]; c_=Counter(cs); w=np.array([1.0/np.sqrt(c_[c]) for c in cs]); return w/w.sum()
def train_run(head,lr,seed,steps,train_idx,select=True,eval_every=250):
    torch.manual_seed(seed); np.random.seed(seed); net=HEADS[head]().to(dev); opt=torch.optim.AdamW(net.parameters(),lr,weight_decay=1e-2); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps); w=weights_for(train_idx)
    best=(-1,None,0,None)
    for step in range(1,steps+1):
        net.train(); idx=np.random.choice(train_idx,128,p=w); X,M=batch(idx); loss=F.binary_cross_entropy_with_logits(net(X,M),y[idx]); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.0); opt.step(); sched.step()
        if select and step%eval_every==0:
            dv=evaluate(net,DEVG); sc=float(np.mean([v['f1'] for v in dv.values()]))
            if sc>best[0]: best=(sc,{k:v.clone() for k,v in net.state_dict().items()},step,dv)
    if select: net.load_state_dict(best[1])
    return net,best
os.makedirs(a.final_dir,exist_ok=True); REP={'encoder':a.encoder,'layers':LAY,'D3':D3,'maxlen':a.maxlen}
if a.fixed:
    head,lr,steps=a.fixed.split(':'); lr=float(lr); steps=int(steps); REP['chosen']={'head':head,'lr':lr,'steps':steps,'fixed':True}
else:
    # ---- Phase A: selection on dev (train only)
    sel=[]
    for head in a.heads.split(','):
      for lr in [float(x) for x in a.lrs.split(',')]:
        ds=[];bs=[]
        for seed in [int(x) for x in a.seeds.split(',')]:
            t1=time.time(); net,best=train_run(head,lr,seed,a.steps,tr_idx); ds.append(best[0]); bs.append(best[2])
            R={'phase':'A','head':head,'lr':lr,'seed':seed,'best_step':best[2],'dev_score':best[0],'dev':best[3],'test':evaluate(net,TEST_GROUPS),'params':sum(p.numel() for p in net.parameters())}
            json.dump(R,open(f"{a.final_dir}/A_{head}_lr{lr}_s{seed}.json",'w'),indent=1); print('A',head,lr,seed,'dev',round(best[0],4),'step',best[2],'chat_dev',round(best[3]['chat_dev']['f1'],3),'ctx_dev',round(best[3]['ctx_dev']['f1'],3),round(time.time()-t1),'s',flush=True)
        sel.append((float(np.mean(ds)),head,lr,int(np.mean(bs)),R['params']))
    sel.sort(key=lambda x:(-x[0],x[4])); top=sel[0]
    # tie rule (within 0.005 -> smaller head)
    cands=[x for x in sel if top[0]-x[0]<=0.005]; cands.sort(key=lambda x:x[4]); CH=cands[0]; REP['selection']=sel; REP['chosen']={'dev':CH[0],'head':CH[1],'lr':CH[2],'steps':max(CH[3],1000),'params':CH[4]}; print('chosen',REP['chosen'],flush=True)
    head,lr,steps=CH[1],CH[2],max(CH[3],1000)
    # ---- Phase B: learning curve (train-only data fractions, same config)
    rng=np.random.RandomState(0); curve=[]
    for frac in (0.1,0.3,1.0):
        for seed in (0,1,2):
            idx=rng.choice(tr_idx,int(frac*len(tr_idx)),replace=False) if frac<1 else tr_idx
            net,best=train_run(head,lr,seed,a.steps,idx); dv=best[3]; te_=evaluate(net,TEST_GROUPS)
            curve.append({'frac':frac,'seed':seed,'n_train':int(len(idx)),'dev_score':best[0],'dev':dv,'train':evaluate(net,{'tr':np.isin(np.arange(N),idx)&(np.arange(N)%3==0)})['tr'],'test_natural':te_['natural_test'],'test_chat':te_['chat_test'],'test_winobias':te_['winobias']}); print('B frac',frac,'seed',seed,'dev',round(best[0],4),flush=True)
    REP['curve']=curve
# ---- Phase C: final training on train+dev (fixed steps), one-shot evaluation of every test group, save
fin=[]
for seed in (0,1,2):
    net,_=train_run(head,lr,seed,steps,trdv_idx,select=False); te_=evaluate(net,TEST_GROUPS); fin.append(te_)
    torch.save({'state_dict':{k:v.cpu() for k,v in net.state_dict().items()},'head':head,'lr':lr,'steps':steps,'encoder':a.encoder,'layers':LAY,'D3':D3,'maxlen':a.maxlen,'seed':seed,'threshold':0.5},f"{a.final_dir}/gate_final_s{seed}.pt"); print('C final seed',seed,'saved',flush=True)
REP['final_test']=fin; json.dump(REP,open(f"{a.final_dir}/report.json",'w'),indent=1); print('done report')
