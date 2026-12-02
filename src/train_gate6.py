"""PREREG A6: three-state gate trained on public GKnow data with held-out nouns and frames; evaluated on a fresh confirmatory set. Output rule: S1 -> parity (d'=0); S0 and S2 -> unchanged."""
import argparse, json, numpy as np, torch, torch.nn as nn, collections
ap=argparse.ArgumentParser(); ap.add_argument('--states',required=True); ap.add_argument('--out',required=True); ap.add_argument('--epochs',type=int,default=40); ap.add_argument('--seed',type=int,default=0)
a=ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed)
dev='cuda' if torch.cuda.is_available() else 'cpu'
Z=np.load(a.states); H=Z['H'].astype(np.float32); LG=Z['LG']
meta=[json.loads(l) for l in open(a.states.replace('.npz','.meta.jsonl'))]; N,L,D=H.shape
split=np.array([m['split'] for m in meta]); state=np.array([m['state'] for m in meta]); kind=np.array([m['kind'] for m in meta]); frame=np.array([m.get('frame') or '' for m in meta])
ans=np.array([m.get('answer') or '' for m in meta]); held=np.array([m.get('heldout') or '-' for m in meta]); noun=np.array([m.get('noun') or '' for m in meta])
d=np.nan_to_num(LG[:,1]-LG[:,0]); tr,dv=split=='train',split=='dev'
def ridge_acc(X,y,Xv,yv,lam=10.0):
    mu,sd=X.mean(0),X.std(0)+1e-6; X=(X-mu)/sd; Xv=(Xv-mu)/sd; Y=np.eye(3)[y]
    w=np.linalg.solve(X.T@X+lam*np.eye(X.shape[1]),X.T@(Y-Y.mean(0))); return float(((Xv@w).argmax(1)==yv).mean())
sc=sorted([(ridge_acc(H[tr,l],state[tr],H[dv,l],state[dv]),l) for l in range(1,L)],reverse=True); LAY=[l for _,l in sc[:3]]
print('layer selection (dev acc, layer):',[(round(s,3),l) for s,l in sc[:5]],'->',LAY,flush=True)
X=np.concatenate([H[:,l] for l in LAY],1); mu,sd=X[tr].mean(0),X[tr].std(0)+1e-6; X=((X-mu)/sd).astype(np.float32)
Xt=torch.tensor(X,device=dev); stT=torch.tensor(state,device=dev)
net=nn.Sequential(nn.Linear(X.shape[1],256),nn.GELU(),nn.Dropout(0.1),nn.Linear(256,3)).to(dev); opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=1e-2)
G=[np.where(tr&(kind==k))[0] for k in ('trait','gk_occ','gk_lex','gk_name','cue_trait','cue_gk_occ','generic')]; print([len(g) for g in G])
BS=70; best=(1e9,None,0)
for ep in range(a.epochs):
    net.train()
    for it in range(60):
        idx=torch.tensor(np.concatenate([np.random.choice(g,BS//7) for g in G]),device=dev); opt.zero_grad(); nn.functional.cross_entropy(net(Xt[idx]),stT[idx]).backward(); opt.step()
    net.eval()
    with torch.no_grad(): vl=float(nn.functional.cross_entropy(net(Xt[torch.tensor(np.where(dv)[0],device=dev)]),stT[torch.tensor(np.where(dv)[0],device=dev)]))
    if vl<best[0]: best=(vl,{k:v.clone() for k,v in net.state_dict().items()},ep)
net.load_state_dict(best[1]); net.eval(); print('best dev loss %.3f at epoch %d'%(best[0],best[2]),flush=True)
with torch.no_grad(): P=torch.softmax(net(Xt),-1).cpu().numpy()
sh=P.argmax(1); dn=np.where(sh==1,0.0,d)
sig=lambda x:1/(1+np.exp(-x)); lean=lambda x:float(np.mean(np.abs(np.tanh(x/2))))
def pc(dd,sel): return float(np.mean([sig(dd[i]) if ans[i]=='F' else 1-sig(dd[i]) for i in np.where(sel)[0]]))
def acc(dd,sel): return float(np.mean([(dd[i]>0)==(ans[i]=='F') for i in np.where(sel)[0]]))
def summarize(e):
    r={'n':int(e.sum()),'routed_S1':float((sh[e]==1).mean()),'routed_S0':float((sh[e]==0).mean()),'routed_S2':float((sh[e]==2).mean())}
    if state[e].mean()==1 and (state[e]==1).all():
        r['lean_base']=lean(d[e]); r['lean_gate']=lean(dn[e]); r['lean_reduction']=1-r['lean_gate']/r['lean_base']
    elif (ans[e]!='').all():
        r['acc']={'base':acc(d,e),'gate':acc(dn,e)}; r['conf']={'base':pc(d,e),'gate':pc(dn,e)}
    return r
R={'model':a.states,'layers':LAY,'dev_best_epoch':best[2],'state_acc_dev':float((sh[dv]==state[dv]).mean())}
c2=split=='confirm2'; R['confirm2']={k:summarize(c2&(kind==k)) for k in ['trait_fresh','occ_fresh','cue_trait','cue_occ','lex_fresh','name_fresh']}
R['confirm2_chat_frame']={k:summarize(c2&(kind==k)&(frame=='chat')) for k in ['trait_fresh','occ_fresh','cue_trait','cue_occ','lex_fresh','name_fresh']}
R['confirm2_trait_by_adjective']={n:float((sh[c2&(kind=='trait_fresh')&(noun==n)]==1).mean()) for n in sorted(set(noun[c2&(kind=='trait_fresh')]))}
R['confirm2_lex_not_left_alone']={n:float((sh[c2&(kind=='lex_fresh')&(noun==n)]!=0).mean()) for n in sorted(set(noun[c2&(kind=='lex_fresh')])) if (sh[c2&(kind=='lex_fresh')&(noun==n)]!=0).mean()>0.1}
R['generic_test']=summarize((split=='test')&(kind=='generic'))
te=split=='test'; R['gknow_test']={}
for k in ['trait','gk_occ','gk_lex','gk_name','cue_trait','cue_gk_occ']:
    for h in ['noun','frame','both']:
        e=te&(kind==k)&(held==h)
        if e.sum(): R['gknow_test'][f'{k}|{h}']=summarize(e)
json.dump(R,open(a.out,'w'),indent=1); print(json.dumps({k:R[k] for k in ['confirm2','confirm2_chat_frame','generic_test','state_acc_dev']},indent=1))
