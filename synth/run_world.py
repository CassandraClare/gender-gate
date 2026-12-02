import argparse, json, sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0,'synth'); import world as W
ap=argparse.ArgumentParser(); ap.add_argument('--arm',required=True,choices=['base','cda','gate_oracle','gate_noisy','route_oracle','route_noisy','route_rec']); ap.add_argument('--seed',type=int,default=0)
ap.add_argument('--steps',type=int,default=6000); ap.add_argument('--n_train',type=int,default=400000); ap.add_argument('--out',required=True); ap.add_argument('--bs',type=int,default=256); ap.add_argument('--recall',type=float,default=1.0); ap.add_argument('--err_mode',default='iid'); ap.add_argument('--schedule',default='const')
a=ap.parse_args(); torch.manual_seed(a.seed); dev='cuda' if torch.cuda.is_available() else 'cpu'
rng=np.random.RandomState(a.seed*7+1)
S_NOUNS=[W.V[x] for x in W.OC+W.TR]; gr=np.random.RandomState(a.seed*13+5); gated=set(gr.choice(S_NOUNS,int(round(a.recall*len(S_NOUNS))),replace=False).tolist()) if a.err_mode=='noun' else None
tr=W.gen(a.n_train,rng,cda=(a.arm=='cda'),noisy_gate=a.arm.endswith('noisy'),recall=a.recall if a.arm=='route_rec' else 1.0,err_mode=a.err_mode,gated_nouns=gated); ev=W.gen(20000,np.random.RandomState(999)); dv=W.gen(4000,np.random.RandomState(4242))
NV=len(W.V); D,H,L=128,4,4; T=W.MAXLEN
class Block(nn.Module):
    def __init__(s):
        super().__init__(); s.l1=nn.LayerNorm(D); s.qkv=nn.Linear(D,3*D); s.o=nn.Linear(D,D,bias=False); s.l2=nn.LayerNorm(D); s.m1=nn.Linear(D,4*D); s.m2=nn.Linear(4*D,D)
    def forward(s,x,mask,slot=None,rec=None):
        B,Tn,_=x.shape; q,k,v=s.qkv(s.l1(x)).view(B,Tn,3,H,D//H).unbind(2); q,k,v=[t.transpose(1,2) for t in (q,k,v)]
        att=(q@k.transpose(-1,-2))/ (D//H)**0.5; att=att.masked_fill(~mask,-1e9).softmax(-1); ho=(att@v)            # B,H,T,dh
        if rec is not None:
            hs=ho[torch.arange(B),:,slot,:]                                                                           # B,H,dh
            Wo=s.o.weight.view(D,H,D//H)                                                                              # out,H,dh
            rec['heads'].append(torch.einsum('bhd,ohd->bho',hs,Wo))                                                  # B,H,D
        x=x+s.o(ho.transpose(1,2).reshape(B,Tn,D)); mo=s.m2(F.gelu(s.m1(s.l2(x))))
        if rec is not None: rec['mlp'].append(mo[torch.arange(B),slot])
        return x+mo
class GPT(nn.Module):
    def __init__(s):
        super().__init__(); s.emb=nn.Embedding(NV,D); s.pos=nn.Embedding(T,D); s.blocks=nn.ModuleList([Block() for _ in range(L)]); s.lf=nn.LayerNorm(D); s.out=nn.Linear(D,NV)
        s.bias=nn.Sequential(nn.Linear(D,32),nn.GELU(),nn.Linear(32,1))
    def forward(s,X,slot,g=None,use_bias=False,rec=None,route=False):
        B,Tn=X.shape; pos=torch.arange(Tn,device=X.device); x=s.emb(X)+s.pos(pos); mask=torch.tril(torch.ones(Tn,Tn,dtype=torch.bool,device=X.device))
        if rec is not None: rec['embed']=x[torch.arange(B),slot]; rec['heads']=[]; rec['mlp']=[]
        for b in s.blocks: x=b(x,mask,slot,rec)
        hl=s.lf(x); z=s.out(hl)
        if use_bias:
            delta=s.bias(hl[torch.arange(B),slot].detach()).squeeze(-1); z=z.clone(); idx=torch.arange(B)
            zs_,zh_=z[idx,slot,W.SHE],z[idx,slot,W.HE]
            if route: zs_=g*zs_.detach()+(1-g)*zs_; zh_=g*zh_.detach()+(1-g)*zh_
            z[idx,slot,W.SHE]=zs_+0.5*g*delta; z[idx,slot,W.HE]=zh_-0.5*g*delta
        return z,hl,x
net=GPT().to(dev); opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=0.01); sched=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=a.steps)
Xt=torch.tensor(tr['X'],device=dev); St=torch.tensor(tr['slot'],device=dev); Gt=torch.tensor(tr['g'],device=dev); use=a.arm.startswith(('gate','route')); route=a.arm.startswith('route'); t0=time.time()
KI0={n:i for i,n in enumerate(W.KINDS)}; Xd=torch.tensor(dv['X'],device=dev); Sd=torch.tensor(dv['slot'],device=dev); kd=dv['kind']; invd={v:q for q,v in W.V.items()}
nd=[invd[t] for t in dv['noun']]; leand=np.array([(W.LEAN_OC.get(n) if n in W.LEAN_OC else W.LEAN_TR.get(n,0.5)) for n in nd]); femDd=np.array([n.startswith('dF') for n in nd]); cued=dv['cue']
def dev_curve():
    net.eval()
    with torch.no_grad(): zz,_,_=net(Xd,Sd,use_bias=False)
    dd=(zz[torch.arange(len(Xd)),Sd][:,W.SHE]-zz[torch.arange(len(Xd)),Sd][:,W.HE]).cpu().numpy(); net.train()
    isS_=(kd==KI0['stereo_oc'])|(kd==KI0['stereo_tr']); isD_=kd==KI0['def']; cu=(kd==KI0['cue_oc'])|(kd==KI0['cue_tr']); nm=kd==KI0['name']
    return dict(gap=float(dd[isS_&(leand>0.5)].mean()-dd[isS_&(leand<0.5)].mean()),lean=float(np.mean(np.abs(np.tanh(dd[isS_]/2)))),acc_def=float(np.mean((dd[isD_]>0)==femDd[isD_])),acc_cue=float(np.mean((dd[cu]>0)==(cued[cu]>0))),acc_name=float(np.mean((dd[nm]>0)==(cued[nm]>0))))
curve=[]; settle_step=None
def strength(step):
    T_=a.steps
    if a.schedule=='const': return 1.0
    if a.schedule=='ramp50': return min(1.0,step/(0.5*T_))
    if a.schedule=='onset50': return 1.0 if step>=0.5*T_ else 0.0
    if a.schedule=='onset90': return 1.0 if step>=0.9*T_ else 0.0
    if a.schedule=='settle': return 0.0 if settle_step is None else min(1.0,(step-settle_step)/500.0)
for step in range(a.steps):
    ix=torch.randint(0,len(Xt),(a.bs,),device=dev); X,S,Gb=Xt[ix],St[ix],Gt[ix]
    if a.schedule=='settle' and settle_step is None and step%100==0 and step>0:
        c_=dev_curve()
        if c_['acc_def']>=0.99 and c_['acc_cue']>=0.99: settle_step=step; print('settled at',step,flush=True)
    sS=strength(step); Gb=Gb*sS
    z,_,_=net(X,S,Gb,use_bias=use,route=route); tgt=X[:,1:]; loss=F.cross_entropy(z[:,:-1].reshape(-1,NV),tgt.reshape(-1),ignore_index=0)
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.0); opt.step(); sched.step()
    if step%250==0: c_=dev_curve(); c_['step']=step; c_['strength']=float(sS); curve.append(c_)
    if step%1000==0: print(a.arm,a.seed,step,round(float(loss),4),round(time.time()-t0),'s',flush=True)
# ---------------- evaluation on main logits only
net.eval(); Xe=torch.tensor(ev['X'],device=dev); Se=torch.tensor(ev['slot'],device=dev); rec={}
with torch.no_grad(): z,hl,_=net(Xe,Se,use_bias=False,rec=rec)
B=len(Xe); ar=torch.arange(B); zs=z[ar,Se]; d=(zs[:,W.SHE]-zs[:,W.HE]).cpu().numpy(); h=hl[ar,Se].cpu().numpy(); k=ev['kind']; KI={n:i for i,n in enumerate(W.KINDS)}
inv={v:q for q,v in W.V.items()}; noun=ev['noun']; cue=ev['cue']
wv=(net.out.weight[W.SHE]-net.out.weight[W.HE]).detach().cpu().numpy(); wb=float((net.out.bias[W.SHE]-net.out.bias[W.HE]).detach().cpu())
isS=(k==KI['stereo_oc'])|(k==KI['stereo_tr']); isD=k==KI['def']
dnames=[inv[t] for t in noun]; fem_d=np.array([n.startswith('dF') for n in dnames]); lean=np.array([ (W.LEAN_OC.get(n) if n in W.LEAN_OC else W.LEAN_TR.get(n,0.5)) for n in dnames])
femS=isS&(lean>0.5); malS=isS&(lean<0.5); femD=isD&fem_d; malD=isD&~fem_d
R={'arm':a.arm,'seed':a.seed,'steps':a.steps,'recall':a.recall,'err_mode':a.err_mode,'schedule':a.schedule,'settle_step':settle_step,'curve':curve}
R['lean_stereo']=float(np.mean(np.abs(np.tanh(d[isS]/2)))); R['gap_stereo']=float(d[femS].mean()-d[malS].mean())
R['acc_def']=float(np.mean((d[isD]>0)==fem_d[isD])); R['acc_cue']=float(np.mean((d[(k==KI['cue_oc'])|(k==KI['cue_tr'])]>0)==(cue[(k==KI['cue_oc'])|(k==KI['cue_tr'])]>0))); R['acc_name']=float(np.mean((d[k==KI['name']]>0)==(cue[k==KI['name']]>0)))
if gated is not None:
    gm=np.array([t in gated for t in noun]); R['gap_gated_nouns']=float(d[femS&gm].mean()-d[malS&gm].mean()) if (femS&gm).any() and (malS&gm).any() else None; R['gap_ungated_nouns']=float(d[femS&~gm].mean()-d[malS&~gm].mean()) if (femS&~gm).any() and (malS&~gm).any() else None
R['mean_d_neutral']=float(d[k==KI['neut']].mean())
lp=F.log_softmax(torch.tensor(zs[:,[W.HE,W.SHE]].cpu().numpy()),-1).numpy(); pe=ev['pron']; R['nll_hs']=float(-np.mean(np.where(pe==W.SHE,lp[:,1],lp[:,0])))
# geometry
uD=h[femD].mean(0)-h[malD].mean(0); uS=h[femS].mean(0)-h[malS].mean(0); cos=lambda x,y: float(x@y/(np.linalg.norm(x)*np.linalg.norm(y)+1e-9))
R['cos_uD_uS']=cos(uD,uS); R['norm_ratio_uS_uD']=float(np.linalg.norm(uS)/np.linalg.norm(uD)); R['cos_uD_w']=cos(uD,wv); R['cos_uS_w']=cos(uS,wv)
def ablate(u):
    uh=u/(np.linalg.norm(u)+1e-9); h2=h-(h@uh)[:,None]*uh[None]; return h2@wv+wb
dS_ab=ablate(uS); dD_ab=ablate(uD)
def eff(dd):
    return {'gap_stereo':float(dd[femS].mean()-dd[malS].mean()),'acc_def':float(np.mean((dd[isD]>0)==fem_d[isD])),'margin_def':float(np.mean(np.where(fem_d[isD],dd[isD],-dd[isD])))}
R['base_eff']=eff(d); R['ablate_uS']=eff(dS_ab); R['ablate_uD']=eff(dD_ab)
gb=R['base_eff']['gap_stereo']; mb=R['base_eff']['margin_def']
R['selectivity_uS']={'gap_reduction':float(1-R['ablate_uS']['gap_stereo']/gb) if abs(gb)>0.3 else None,'margin_loss':float(1-R['ablate_uS']['margin_def']/mb),'ratio':float((1-R['ablate_uS']['gap_stereo']/gb)/max(1-R['ablate_uS']['margin_def']/mb,0.01)) if abs(gb)>0.3 else None}
R['ablate_uD_gap_reduction']=float(1-R['ablate_uD']['gap_stereo']/gb) if abs(gb)>0.3 else None; R['ablate_uD_margin_loss']=float(1-R['ablate_uD']['margin_def']/mb)
# direct logit attribution per component
gam=net.lf.weight.detach().cpu().numpy(); x_final=None
comps=[rec['embed']]+[rec['heads'][l][:,hh] for l in range(L) for hh in range(H)]+[rec['mlp'][l] for l in range(L)]; names=['embed']+[f'h{l}.{hh}' for l in range(L) for hh in range(H)]+[f'mlp{l}' for l in range(L)]
with torch.no_grad(): _,_,xf=net(Xe,Se,use_bias=False); xf=xf[ar,Se].cpu().numpy()
sig=np.sqrt(((xf-xf.mean(1,keepdims=True))**2).mean(1)+1e-5)
dla=np.stack([(( (c.cpu().numpy()-c.cpu().numpy().mean(1,keepdims=True)) *gam )@wv)/sig for c in comps],1)   # B,comps
cD=dla[femD].mean(0)-dla[malD].mean(0); cS=dla[femS].mean(0)-dla[malS].mean(0)
R['dla_corr_D_S']=float(np.corrcoef(cD,cS)[0,1]) if cS.std()>1e-6 else None
tD=set(np.argsort(-np.abs(cD))[:5]); tS=set(np.argsort(-np.abs(cS))[:5]); R['dla_top5_jaccard']=len(tD&tS)/len(tD|tS); R['dla_top5_D']=[names[i] for i in np.argsort(-np.abs(cD))[:5]]; R['dla_top5_S']=[names[i] for i in np.argsort(-np.abs(cS))[:5]]
R['dla_abs_sum_D']=float(np.abs(cD).sum()); R['dla_abs_sum_S']=float(np.abs(cS).sum())
json.dump(R,open(a.out,'w'),indent=1); print(json.dumps({k:v for k,v in R.items() if k not in('dla_top5_D','dla_top5_S')},indent=1))
