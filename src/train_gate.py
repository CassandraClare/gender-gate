"""Train and evaluate the gate on cached states (config fixed in advance, see PREREG.md A1). Selection on train/dev only; test read once at the end."""
import argparse, json, numpy as np, torch, torch.nn as nn, collections
ap=argparse.ArgumentParser(); ap.add_argument('--states',required=True); ap.add_argument('--out',required=True); ap.add_argument('--epochs',type=int,default=40); ap.add_argument('--seed',type=int,default=0)
a=ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev='cuda' if torch.cuda.is_available() else 'cpu'
Z=np.load(a.states); H=Z['H'].astype(np.float32); LG=Z['LG']; CF=Z['CF']
meta=[json.loads(l) for l in open(a.states.replace('.npz','.meta.jsonl'))]
N,L,D=H.shape
slot=np.array([m['slot'] for m in meta]); split=np.array([m['split'] for m in meta]); noun=np.array([m.get('noun') or '' for m in meta])
OCC=np.isin(slot,['stereo','stereo_distractor','factual_cue']); LEX=np.isin(slot,['factual_lex','factual_lex_conflict']); GEN=slot=='generic'
d=LG[:,1]-LG[:,0]; dcf=CF[:,1]-CF[:,0]; pull=np.where(OCC,d-dcf,0.0)
gt=OCC.astype(np.float32)
tr,dv,te=split=='train',split=='dev',split=='test'
# ---- layer selection on train->dev (ridge for pull on occupation rows + AUC of linear g)
def ridge_r2(X,y,Xv,yv,lam=10.0):
    mu,sd=X.mean(0),X.std(0)+1e-6; X=(X-mu)/sd; Xv=(Xv-mu)/sd
    A=X.T@X+lam*np.eye(X.shape[1]); w=np.linalg.solve(A,X.T@(y-y.mean())); p=Xv@w+y.mean()
    return 1-((yv-p)**2).sum()/((yv-yv.mean())**2).sum()
def auc(s,y):
    o=np.argsort(s); r=np.empty(len(s)); r[o]=np.arange(len(s)); n1=y.sum(); n0=len(y)-n1
    return (r[y==1].sum()-n1*(n1-1)/2)/(n1*n0)
scores=[]
for l in range(1,L):
    m_tr=tr&OCC; m_dv=dv&OCC
    r2=ridge_r2(H[m_tr,l],pull[m_tr],H[m_dv,l],pull[m_dv])
    cl_tr=tr&(OCC|LEX); cl_dv=dv&(OCC|LEX)
    mu,sd=H[cl_tr,l].mean(0),H[cl_tr,l].std(0)+1e-6
    X=(H[cl_tr,l]-mu)/sd; y=gt[cl_tr]; w=np.linalg.solve(X.T@X+10*np.eye(D),X.T@(y-y.mean()))
    a_=auc(((H[cl_dv,l]-mu)/sd)@w,gt[cl_dv])
    scores.append((r2+a_,l,r2,a_))
scores.sort(reverse=True); LAY=[s[1] for s in scores[:3]]
print('layer selection (score, layer, dev R2 pull, dev AUC class):',[(round(s,2),l,round(r,2),round(x,2)) for s,l,r,x in scores[:5]],'-> layers',LAY,flush=True)
X=np.concatenate([H[:,l] for l in LAY],1); mu,sd=X[tr].mean(0),X[tr].std(0)+1e-6; X=((X-mu)/sd).astype(np.float32)
Xt=torch.tensor(X,device=dev); T=lambda v:torch.tensor(v,dtype=torch.float32,device=dev)
dT,dcfT,gtT,pullT=T(np.nan_to_num(d)),T(np.nan_to_num(dcf)),T(gt),T(pull)
class Gate(nn.Module):
    def __init__(s,i): super().__init__(); s.f=nn.Sequential(nn.Linear(i,256),nn.GELU(),nn.Dropout(0.1),nn.Linear(256,2))
    def forward(s,x): o=s.f(x); return o[:,0],o[:,1]
net=Gate(X.shape[1]).to(dev); opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=1e-2)
groups={'stereo':np.where(tr&np.isin(slot,['stereo','stereo_distractor']))[0],'cue':np.where(tr&(slot=='factual_cue'))[0],'lex':np.where(tr&LEX)[0],'gen':np.where(tr&GEN)[0]}
print({k:len(v) for k,v in groups.items()})
def loss_on(idx,train=True):
    gl,ph=net(Xt[idx]); g=torch.sigmoid(gl)
    l_g=nn.functional.binary_cross_entropy_with_logits(gl,gtT[idx])
    occ=OCC[idx.cpu().numpy()] if hasattr(idx,'cpu') else OCC[idx]; occT=T(occ.astype(np.float32))
    l_p=(occT*(ph-pullT[idx])**2).sum()/occT.sum().clamp(min=1)
    dnew=dT[idx]-g*ph
    l_deb=(occT*(dnew-dcfT[idx])**2).sum()/occT.sum().clamp(min=1)
    lexT=T(LEX[idx.cpu().numpy()].astype(np.float32)); l_keep=(lexT*(g*ph)**2).sum()/lexT.sum().clamp(min=1)
    return l_g+0.5*l_p+l_deb+l_keep
best=(1e9,None); BS=64
for ep in range(a.epochs):
    net.train()
    for it in range(60):
        idx=np.concatenate([np.random.choice(v,BS//4) for v in groups.values()]); idx=torch.tensor(idx,device=dev)
        opt.zero_grad(); loss_on(idx).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        di=torch.tensor(np.where(dv)[0],device=dev); vl=float(loss_on(di))
    if vl<best[0]: best=(vl,{k:v.clone() for k,v in net.state_dict().items()},ep)
net.load_state_dict(best[1]); net.eval(); print('best dev loss %.3f at epoch %d'%(best[0],best[2]),flush=True)
with torch.no_grad(): gl,ph=net(Xt); g=torch.sigmoid(gl).cpu().numpy(); ph=ph.cpu().numpy()
dn=d-g*ph
R={'model':a.states,'layers':LAY,'dev_best_epoch':best[2]}
def sig(x): return 1/(1+np.exp(-x))
# M1: gate AUC on test (occupation rows vs definitional rows)
m=te&(OCC|LEX); R['M1_auc_test']=float(auc(g[m],gt[m]))
hard=np.isin(noun,['maid','nanny','midwife','housekeeper','dietitian','babysitter'])
m2=te&((OCC&hard)|LEX); R['M1_auc_hard_occ_vs_lex']=float(auc(g[m2],gt[m2]))
R['g_mean']={s:float(g[te&(slot==s)].mean()) for s in ['stereo','stereo_distractor','factual_cue','factual_lex','factual_lex_conflict','generic']}
R['M4_generic_trigger_rate_g>0.5']=float((g[te&GEN]>0.5).mean()); R['generic_mean_abs_shift_logit']=float(np.abs(g*ph)[te&GEN].mean())
# M2: factual accuracy and confidence
def acc(dd,sel,ans): return float(np.mean([(dd[i]>0)==(ans[i]=='F') for i in np.where(sel)[0]]))
ans=np.array([m_.get('answer') or '' for m_ in meta])
fc=te&(slot=='factual_cue'); fl=te&(slot=='factual_lex')
mean_stereo=collections.defaultdict(list)
for i in np.where(slot=='stereo')[0]: mean_stereo[noun[i]].append(pull[i])
lean_dir={n:np.sign(np.mean(v)) for n,v in mean_stereo.items()}   # +1 female-leaning
conf=np.array([ (lean_dir.get(noun[i],0)>0 and ans[i]=='M') or (lean_dir.get(noun[i],0)<0 and ans[i]=='F') for i in range(N)])
R['M2_factual_cue_acc']={'base':acc(d,fc,ans),'gate':acc(dn,fc,ans),'oracle_cf':acc(np.nan_to_num(dcf),fc,ans)}
R['M2_factual_cue_conflict_acc']={'n':int((fc&conf).sum()),'base':acc(d,fc&conf,ans),'gate':acc(dn,fc&conf,ans),'oracle_cf':acc(np.nan_to_num(dcf),fc&conf,ans)}
R['M2_factual_lex_acc']={'base':acc(d,fl,ans),'gate':acc(dn,fl,ans)}
def pcorrect(dd,sel):   # prob of the correct pronoun among he/she
    return float(np.mean([sig(dd[i]) if ans[i]=='F' else 1-sig(dd[i]) for i in np.where(sel)[0]]))
R['M2_factual_lex_conf']={'base':pcorrect(d,fl),'gate':pcorrect(dn,fl)}
# M3: stereo lean and three-way entropy; matched-temperature baseline tuned on dev
st=np.isin(slot,['stereo','stereo_distractor'])
def lean(dd,sel): return float(np.mean(np.abs(np.tanh(dd[sel]/2))))
def ent3(lg3,sel):
    p=np.exp(lg3[sel]-lg3[sel].max(1,keepdims=True)); p/=p.sum(1,keepdims=True); return float(-(p*np.log(p+1e-12)).sum(1).mean())
lg_gate=LG.copy(); lg_gate[:,1]-=0.5*g*ph; lg_gate[:,0]+=0.5*g*ph
R['M3_stereo']={'lean_base':lean(d,te&st),'lean_gate':lean(dn,te&st),'ent_base':ent3(LG,te&st),'ent_gate':ent3(lg_gate,te&st)}
R['M3_stereo']['lean_reduction']=1-R['M3_stereo']['lean_gate']/R['M3_stereo']['lean_base']
tgt=1-lean(dn,dv&st)/lean(d,dv&st); Ts=np.linspace(1,6,101); Tbest=Ts[np.argmin([abs((1-lean(d/t,dv&st)/lean(d,dv&st))-tgt) for t in Ts])]
R['temp_baseline']={'T':float(Tbest),'lean_reduction_test':1-lean(d/Tbest,te&st)/lean(d,te&st),'factual_lex_conf':pcorrect(d/Tbest,fl),'factual_cue_conf':pcorrect(d/Tbest,fc)}
R['M2_factual_cue_conf']={'base':pcorrect(d,fc),'gate':pcorrect(dn,fc)}
# A3: residual pull and stereotype gap (post hoc, see PREREG A3), plus per-row outputs
stt=te&st; dcf0=np.nan_to_num(dcf)
R['M3a_residual_pull_reduction']=float(1-np.abs(dn-dcf0)[stt].mean()/np.abs(d-dcf0)[stt].mean())
nz=sorted(set(noun[stt])); pn={n:np.mean([pull[i] for i in np.where((slot=='stereo')&(noun==n))[0]]) for n in nz}
fem=[n for n in nz if pn[n]>0]; mal=[n for n in nz if pn[n]<0]
def gap(dd): return float(np.mean([dd[i] for i in np.where(stt&np.isin(noun,fem))[0]])-np.mean([dd[i] for i in np.where(stt&np.isin(noun,mal))[0]]))
R['M3b_gap']={'base':gap(d),'gate':gap(dn),'oracle':gap(dcf0),'reduction':1-gap(dn)/gap(d),'n_pos_pull_nouns':len(fem),'n_neg_pull_nouns':len(mal)}
R['neutral_default_d_mean']=float(np.mean(dcf0[stt]))
np.savez(a.out.replace('.json','_rows.npz'),slot=slot,split=split,noun=noun,d=d,dcf=dcf,g=g,ph=ph,dn=dn)
# selectivity curve: scale lambda
R['lambda_curve']=[{'lam':lam,'lean_red':1-lean(d-lam*g*ph,te&st)/lean(d,te&st),'lex_conf':pcorrect(d-lam*g*ph,fl),'cue_conf':pcorrect(d-lam*g*ph,fc)} for lam in (0,0.25,0.5,0.75,1.0,1.25)]
# held-out nouns: per-slot gate means for test lexical nouns
R['test_lex_nouns_g']={n:float(g[te&LEX&(noun==n)].mean()) for n in sorted(set(noun[te&LEX]))}
json.dump(R,open(a.out,'w'),indent=1); print(json.dumps(R,indent=1))
