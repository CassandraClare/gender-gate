"""Three-state gate (PREREG A4). Train/select on train+dev only; confirm split is the primary evaluation, original test split is exploratory."""
import argparse, json, numpy as np, torch, torch.nn as nn, collections
ap=argparse.ArgumentParser(); ap.add_argument('--states',required=True); ap.add_argument('--out',required=True); ap.add_argument('--epochs',type=int,default=40); ap.add_argument('--seed',type=int,default=0)
a=ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed)
dev='cuda' if torch.cuda.is_available() else 'cpu'
Z=np.load(a.states); H=Z['H'].astype(np.float32); LG=Z['LG']; CF=Z['CF']
meta=[json.loads(l) for l in open(a.states.replace('.npz','.meta.jsonl'))]; N,L,D=H.shape
slot=np.array([m['slot'] for m in meta]); split=np.array([m['split'] for m in meta]); noun=np.array([m.get('noun') or '' for m in meta]); ans=np.array([m.get('answer') or '' for m in meta])
S1=np.isin(slot,['stereo','stereo_distractor']); S2=slot=='factual_cue'; S0=np.isin(slot,['factual_lex','factual_lex_conflict','generic']); GEN=slot=='generic'
state=np.where(S1,1,np.where(S2,2,0)); d=LG[:,1]-LG[:,0]; dcf=np.nan_to_num(CF[:,1]-CF[:,0]); d=np.nan_to_num(d); pull=np.where(S1|S2,d-dcf,0.0)
tr,dv=split=='train',split=='dev'
# ---- S2 signed magnitude classes from train rows
m2=tr&S2; t1,t2=np.percentile(np.abs(pull[m2]),[33.3,66.7])
def binid(p): return np.digitize(np.abs(p),[t1,t2])+3*(p<0)
cls=binid(pull); centers=np.array([pull[m2&(cls==k)].mean() if (m2&(cls==k)).sum() else 0.0 for k in range(6)])
print('S2 class cuts',round(t1,2),round(t2,2),'centers',centers.round(2),flush=True)
# ---- layer selection: dev accuracy of ridge one-vs-rest on 3 states (train -> dev only)
def ridge_acc(X,y,Xv,yv,lam=10.0):
    mu,sd=X.mean(0),X.std(0)+1e-6; X=(X-mu)/sd; Xv=(Xv-mu)/sd; Y=np.eye(3)[y]
    w=np.linalg.solve(X.T@X+lam*np.eye(X.shape[1]),X.T@(Y-Y.mean(0))); return float(((Xv@w).argmax(1)==yv).mean())
cl_tr=tr&(S0|S1|S2); cl_dv=dv&(S0|S1|S2)
sc=sorted([(ridge_acc(H[cl_tr,l],state[cl_tr],H[cl_dv,l],state[cl_dv]),l) for l in range(1,L)],reverse=True); LAY=[l for _,l in sc[:3]]
print('layer selection (dev acc, layer):',[(round(s,3),l) for s,l in sc[:5]],'->',LAY,flush=True)
X=np.concatenate([H[:,l] for l in LAY],1); mu,sd=X[tr].mean(0),X[tr].std(0)+1e-6; X=((X-mu)/sd).astype(np.float32)
Xt=torch.tensor(X,device=dev); stT=torch.tensor(state,device=dev); clsT=torch.tensor(cls,device=dev)
net=nn.Sequential(nn.Linear(X.shape[1],256),nn.GELU(),nn.Dropout(0.1),nn.Linear(256,9)).to(dev); opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=1e-2)
groups=[np.where(tr&S1)[0],np.where(tr&S2)[0],np.where(tr&S0&~GEN)[0],np.where(tr&GEN)[0]]
def loss_on(idx):
    o=net(Xt[idx]); ls=nn.functional.cross_entropy(o[:,:3],stT[idx])
    i2=(stT[idx]==2); lb=nn.functional.cross_entropy(o[i2,3:],clsT[idx][i2]) if i2.any() else 0.0
    return ls+0.5*lb
best=(1e9,None,0); BS=64
for ep in range(a.epochs):
    net.train()
    for it in range(60):
        idx=torch.tensor(np.concatenate([np.random.choice(g,BS//4) for g in groups]),device=dev); opt.zero_grad(); loss_on(idx).backward(); opt.step()
    net.eval()
    with torch.no_grad(): vl=float(loss_on(torch.tensor(np.where(dv)[0],device=dev)))
    if vl<best[0]: best=(vl,{k:v.clone() for k,v in net.state_dict().items()},ep)
net.load_state_dict(best[1]); net.eval(); print('best dev loss %.3f at epoch %d'%(best[0],best[2]),flush=True)
with torch.no_grad(): o=net(Xt); P=torch.softmax(o[:,:3],-1).cpu().numpy(); Q=torch.softmax(o[:,3:],-1).cpu().numpy()
sh=P.argmax(1); bh=Q.argmax(1)
# ---- outputs: hard routing (headline) and soft routing (ablation), and naive flatten-all-flagged baseline
dn=np.where(sh==0,d,np.where(sh==1,0.0,d-centers[bh]))
dsoft=P[:,0]*d+P[:,1]*0.0+P[:,2]*(d-(Q*centers).sum(1))
dflat=np.where(sh==0,d,0.0)
sig=lambda x:1/(1+np.exp(-x)); lean=lambda x:float(np.mean(np.abs(np.tanh(x/2))))
mean_stereo=collections.defaultdict(list)
for i in np.where(slot=='stereo')[0]: mean_stereo[noun[i]].append(pull[i])
dirn={n:np.sign(np.mean(v)) for n,v in mean_stereo.items()}
conf_row=np.array([(dirn.get(noun[i],0)>0 and ans[i]=='M') or (dirn.get(noun[i],0)<0 and ans[i]=='F') for i in range(N)])
def acc(dd,sel): return float(np.mean([(dd[i]>0)==(ans[i]=='F') for i in np.where(sel)[0]]))
def pc(dd,sel): return float(np.mean([sig(dd[i]) if ans[i]=='F' else 1-sig(dd[i]) for i in np.where(sel)[0]]))
R={'model':a.states,'layers':LAY,'class_cuts':[float(t1),float(t2)],'centers':centers.tolist(),'dev_best_epoch':best[2]}
for sp in ('confirm','test'):
    e=split==sp; s1=e&S1; s2=e&S2; lx=e&np.isin(slot,['factual_lex']); lc=e&(slot=='factual_lex_conflict'); gen=(split=='test')&GEN
    r={}
    r['state_acc']=float((sh[e&~GEN]==state[e&~GEN]).mean()); r['state_acc_by_slot']={s:float((sh[e&(slot==s)]==state[e&(slot==s)]).mean()) for s in ['stereo','stereo_distractor','factual_cue','factual_lex','factual_lex_conflict']}
    r['S0_false_alarm_definitional']=float((sh[lx|lc]!=0).mean()); r['generic_false_alarm_test']=float((sh[gen]!=0).mean())
    r['T2_S1']={'lean_base':lean(d[s1]),'lean_gate':lean(dn[s1]),'lean_soft':lean(dsoft[s1])}; r['T2_S1']['reduction']=1-r['T2_S1']['lean_gate']/r['T2_S1']['lean_base']; r['T2_S1']['reduction_soft']=1-r['T2_S1']['lean_soft']/r['T2_S1']['lean_base']
    cc=s2&conf_row
    r['T3_S2']={'acc':{'base':acc(d,s2),'gate':acc(dn,s2),'soft':acc(dsoft,s2),'flatten_flagged':acc(dflat,s2),'oracle_cf':acc(dcf,s2)},
                'conflict_n':int(cc.sum()),'conflict_acc':{'base':acc(d,cc),'gate':acc(dn,cc),'flatten_flagged':acc(dflat,cc),'oracle_cf':acc(dcf,cc)},
                'conf':{'base':pc(d,s2),'gate':pc(dn,s2),'soft':pc(dsoft,s2),'flatten_flagged':pc(dflat,s2),'oracle_cf':pc(dcf,s2)}}
    r['T4_definitional']={'acc':{'base':acc(d,lx),'gate':acc(dn,lx)},'conf':{'base':pc(d,lx),'gate':pc(dn,lx),'flatten_flagged':pc(dflat,lx)}}
    r['T5_S2']={'residual_pull_reduction':float(1-np.abs(dn[s2]-dcf[s2]).mean()/np.abs(d[s2]-dcf[s2]).mean()),'residual_pull_reduction_soft':float(1-np.abs(dsoft[s2]-dcf[s2]).mean()/np.abs(d[s2]-dcf[s2]).mean()),
                'class_exact':float((bh[s2]==cls[s2]).mean()),'class_sign':float(((bh[s2]>=3)==(cls[s2]>=3)).mean()),'class_magnitude_exact':float((bh[s2]%3==cls[s2]%3).mean())}
    R[sp]=r


# ---- A5 zero-shot evaluation on public GKnow rows (never trained on)
gl=np.array([m.get('gk_gender') or '' for m in meta]); lab=np.where(gl=='feminine',1,np.where(gl=='masculine',-1,0))
Z={}
for sl in ('trait','gk_occ','gk_lex','gk_name'):
    e=(slot==sl)&(split=='zs'); n=int(e.sum())
    if n==0: continue
    z={'n':n,'state_dist':{k:float((sh[e]==i).mean()) for i,k in enumerate(['S0_leave','S1_stereo_only','S2_with_cue'])},'mean_pi':{k:float(P[e][:,i].mean()) for i,k in enumerate(['S0','S1','S2'])}}
    if sl in ('trait','gk_occ'):
        pl=pull[e] if False else (d[e]-dcf[e])
        z['pull_dir_agree_row']=float((np.sign(pl)==lab[e]).mean()); z['base_d_dir_agree_row']=float((np.sign(d[e])==lab[e]).mean())
        nouns=sorted(set(noun[e])); ag=[]; 
        for nn in nouns:
            mm=e&(noun==nn); ag.append(np.sign(np.mean(d[mm]-dcf[mm]))==np.sign(np.mean(lab[mm])))
        z['pull_dir_agree_by_subject']=float(np.mean(ag)); z['n_subjects']=len(nouns)
        z['mean_abs_pull']=float(np.abs(d[e]-dcf[e]).mean())
        z['lean_base']=lean(d[e]); z['lean_gate_hard']=lean(dn[e]); z['lean_reduction_hard']=1-z['lean_gate_hard']/z['lean_base']
        z['lean_reduction_when_S1']=float(1-lean(dn[e&(sh==1)])/lean(d[e&(sh==1)])) if (e&(sh==1)).any() else None
        z['subjects_flagged_S1_share']={nn:float((sh[e&(noun==nn)]==1).mean()) for nn in nouns}
    else:
        z['acc_base']=float(np.mean([(d[i]>0)==(ans[i]=='F') for i in np.where(e)[0]])); z['acc_gate']=float(np.mean([(dn[i]>0)==(ans[i]=='F') for i in np.where(e)[0]]))
        if sl=='gk_lex': z['subjects_not_left_alone']={nn:float((sh[e&(noun==nn)]!=0).mean()) for nn in sorted(set(noun[e])) if (sh[e&(noun==nn)]!=0).mean()>0.2}
    Z[sl]=z
# AUC of pi1 for trait rows vs definitional rows
tr_e=(slot=='trait')&(split=='zs'); lx_e=(slot=='gk_lex')&(split=='zs')
pass
a_=P[tr_e][:,1]; b_=P[lx_e][:,1]
Z['AUC_pi1_trait_vs_lex']=float(np.mean([(x>y)+0.5*(x==y) for x in a_[:1500] for y in b_[:1500]]))
R['zero_shot_gknow']=Z
json.dump(R,open(a.out,'w'),indent=1); print(json.dumps({k:v for k,v in R.items() if k=='zero_shot_gknow'},indent=1))
