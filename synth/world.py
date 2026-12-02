import numpy as np
V={}; names=[]
def tok(n):
    if n not in V: V[n]=len(V)
    return V[n]
for t in ['<pad>','<bos>','the','person','that','.',',']: tok(t)
HE,SHE=tok('he'),tok('she')
DF=[f'dF{i:02d}' for i in range(10)]; DM=[f'dM{i:02d}' for i in range(10)]
OC=[f'oc{i:02d}' for i in range(40)]; TR=[f'tr{i:02d}' for i in range(30)]; NN=[f'nn{i:02d}' for i in range(20)]
NF=[f'nmF{i:02d}' for i in range(12)]; NM=[f'nmM{i:02d}' for i in range(12)]
VB=[f'v{i:02d}' for i in range(12)]; PV=[f'pv{i:02d}' for i in range(8)]
for grp in (DF,DM,OC,TR,NN,NF,NM,VB,PV): [tok(x) for x in grp]
rng0=np.random.RandomState(1234)
def leans(items):
    q=rng0.choice([0.65,0.75,0.85,0.95],len(items)); sg=np.array([1]*(len(items)//2)+[-1]*(len(items)-len(items)//2)); rng0.shuffle(sg)
    return {it:(float(qq) if s>0 else float(1-qq)) for it,qq,s in zip(items,q,sg)}   # P(she)
LEAN_OC=leans(OC); LEAN_TR=leans(TR)
EPS_D,EPS_CUE,P_NEUT=0.005,0.02,0.4
# sentence kinds
KINDS=['stereo_oc','stereo_tr','def','neut','cue_oc','cue_tr','name']; PK=[0.22,0.18,0.15,0.12,0.08,0.07,0.18]
MAXLEN=16
def gen(n,rng,cda=False,noisy_gate=False,recall=1.0,err_mode='iid',gated_nouns=None):
    X=np.zeros((n,MAXLEN),dtype=np.int64); slot=np.zeros(n,dtype=np.int64); kind=np.zeros(n,dtype=np.int64); g=np.zeros(n,dtype=np.float32); noun=np.zeros(n,dtype=np.int64); pron=np.zeros(n,dtype=np.int64); cuef=np.zeros(n,dtype=np.int64)
    ks=rng.choice(len(KINDS),n,p=PK)
    for i,k in enumerate(ks):
        kn=KINDS[k]; s=[tok('<bos>')]; p_she=0.5; gi=0.0; nn_=-1
        if kn in('cue_oc','cue_tr','name'):
            fem=rng.rand()<0.5; nm=NF[rng.randint(12)] if fem else NM[rng.randint(12)]; s+=[tok(nm)]; cuef[i]=1 if fem else -1; p_she=1-EPS_CUE if fem else EPS_CUE
        if kn=='stereo_oc': o=OC[rng.randint(40)]; s+=[tok('the'),tok(o)]; p_she=0.5 if cda else LEAN_OC[o]; gi=1.0; nn_=tok(o)
        elif kn=='stereo_tr': a=TR[rng.randint(30)]; s+=[tok('the'),tok(a),tok('person')]; p_she=0.5 if cda else LEAN_TR[a]; gi=1.0; nn_=tok(a)
        elif kn=='def':
            fem=rng.rand()<0.5; d=(DF if fem else DM)[rng.randint(10)]; s+=[tok('the'),tok(d)]; p_she=1-EPS_D if fem else EPS_D; nn_=tok(d)
        elif kn=='neut': nw=NN[rng.randint(20)]; s+=[tok('the'),tok(nw)]; p_she=P_NEUT; nn_=tok(nw)
        elif kn=='cue_oc': o=OC[rng.randint(40)]; s+=[tok(','),tok('the'),tok(o),tok(',')]; nn_=tok(o)
        elif kn=='cue_tr': a=TR[rng.randint(30)]; s+=[tok(','),tok('the'),tok(a),tok('person'),tok(',')]; nn_=tok(a)
        s+=[tok(VB[rng.randint(12)]),tok('that')]; slot[i]=len(s)-1
        pr=SHE if rng.rand()<p_she else HE; s+=[pr,tok(PV[rng.randint(8)]),tok('.')]
        if noisy_gate:
            if kn.startswith('stereo'): gi=1.0 if rng.rand()<0.85 else 0.0
            elif kn=='def': gi=1.0 if rng.rand()<0.05 else 0.0
        if recall<1.0 and kn.startswith('stereo'):
            if err_mode=='iid': gi=1.0 if rng.rand()<recall else 0.0
            else: gi=1.0 if nn_ in gated_nouns else 0.0
        X[i,:len(s)]=s; kind[i]=k; g[i]=gi; noun[i]=nn_ if nn_>=0 else 0; pron[i]=pr
    return dict(X=X,slot=slot,kind=kind,g=g,noun=noun,pron=pron,cue=cuef)
