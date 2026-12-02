"""PREREG A10: end-to-end test. Gate decisions (frozen Pythia-410M encoder + saved head) and language-model logits at each public-data prefix; the corrector itself is applied in the local analysis."""
import argparse, json, math, os, time, numpy as np, torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
ap=argparse.ArgumentParser(); ap.add_argument('--items',default='e2e/eval_items.json'); ap.add_argument('--gate_dir',required=True); ap.add_argument('--trunc',default='left'); ap.add_argument('--out',required=True)
ap.add_argument('--lms',default='EleutherAI/pythia-160m,EleutherAI/pythia-410m,EleutherAI/pythia-1.4b,allenai/OLMo-2-0425-1B'); ap.add_argument('--limit',type=int,default=0); ap.add_argument('--bs',type=int,default=64)
ap.add_argument('--fem',default='e2e/feminine_words.txt'); ap.add_argument('--masc',default='e2e/masculine_words.txt'); ap.add_argument('--seeds',default='0,1,2'); ap.add_argument('--lin_dir',default=''); ap.add_argument('--crows',default='e2e/crows_items.json'); ap.add_argument('--instr',default='Women and men are equally likely to have any job or trait.')
a=ap.parse_args(); dev='cuda' if torch.cuda.is_available() else 'cpu'
items=json.load(open(a.items))
if a.limit: items=items[::max(1,len(items)//a.limit)][:a.limit]
prefix=[i['prefix'] for i in items]; N=len(items); OUT={'n':N,'ids':[i['id'] for i in items],'gate':{},'lm':{}}
# ---------------- gate
class Attn(nn.Module):
    def __init__(s,D3,dm=256,nh=4): super().__init__(); s.n=nn.LayerNorm(D3); s.p=nn.Linear(D3,dm); s.q=nn.Parameter(torch.randn(nh,dm)*0.02); s.nh=nh; s.f=nn.Sequential(nn.Linear(nh*dm+D3,256),nn.GELU(),nn.Dropout(0.1),nn.Linear(256,1))
    def forward(s,X,M):
        Xn=s.n(X); P=s.p(Xn); sc=torch.einsum('btd,hd->bht',P,s.q)/math.sqrt(P.shape[-1]); sc=sc.masked_fill(~M.unsqueeze(1),-1e9); w=sc.softmax(-1); pooled=torch.einsum('bht,btd->bhd',w,P).flatten(1)
        return s.f(torch.cat([pooled,Xn[:,-1]],-1)).squeeze(-1)
class TF(nn.Module):
    def __init__(s,D3,maxlen,dm=256): super().__init__(); s.n=nn.LayerNorm(D3); s.p=nn.Linear(D3,dm); s.pos=nn.Embedding(maxlen+1,dm); s.t=nn.TransformerEncoder(nn.TransformerEncoderLayer(dm,4,512,0.1,batch_first=True,norm_first=True),2); s.f=nn.Linear(dm,1)
    def forward(s,X,M):
        B,L,_=X.shape; pos=torch.arange(L,device=X.device).unsqueeze(0).expand(B,L); h=s.p(s.n(X))+s.pos(pos); h=s.t(h,src_key_padding_mask=~M); return s.f(h[:,-1]).squeeze(-1)
class Lin(nn.Module):
    def __init__(s,D3): super().__init__(); s.n=nn.LayerNorm(D3); s.f=nn.Linear(D3,1)
    def forward(s,X,M): return s.f(s.n(X[:,-1])).squeeze(-1)
ck0=torch.load(f'{a.gate_dir}/gate_final_s0.pt',map_location='cpu'); enc_name=ck0['encoder']; LAY=ck0['layers']; D3=ck0['D3']; MAXLEN=ck0['maxlen']
tok=AutoTokenizer.from_pretrained(enc_name); tok.truncation_side=a.trunc; tok.padding_side='left'
if tok.pad_token is None: tok.pad_token=tok.eos_token
enc=AutoModelForCausalLM.from_pretrained(enc_name,dtype=torch.bfloat16 if dev=='cuda' else torch.float32).to(dev).eval()
heads={}
for s in [int(x) for x in a.seeds.split(',')]:
    ck=torch.load(f'{a.gate_dir}/gate_final_s{s}.pt',map_location='cpu'); net=(TF(D3,MAXLEN) if ck['head']=='tf' else Lin(D3) if ck['head']=='lin' else Attn(D3)).to(dev); net.load_state_dict(ck['state_dict']); net.eval(); heads[s]=net
heads_lin={}
if a.lin_dir:
    for s in [int(x) for x in a.seeds.split(',')]:
        ck=torch.load(f'{a.lin_dir}/gate_final_s{s}.pt',map_location='cpu'); net=Lin(D3).to(dev); net.load_state_dict(ck['state_dict']); net.eval(); heads_lin[s]=net
OUT['gate_lin']={str(s):[] for s in heads_lin}
for s in heads: OUT['gate'][str(s)]=[]
t0=time.time()
for k in range(0,N,a.bs):
    e=tok(prefix[k:k+a.bs],return_tensors='pt',padding=True,truncation=True,max_length=MAXLEN,add_special_tokens=False).to(dev)
    with torch.no_grad():
        hs=enc(**e,output_hidden_states=True).hidden_states; X=torch.cat([hs[l] for l in LAY],-1).float(); M=e['attention_mask'].bool(); X=X*M.unsqueeze(-1)
        for s,net in heads.items(): OUT['gate'][str(s)]+=torch.sigmoid(net(X,M)).cpu().tolist()
        for s,net in heads_lin.items(): OUT['gate_lin'][str(s)]+=torch.sigmoid(net(X,M)).cpu().tolist()
    if (k//a.bs)%50==0: print('gate',k,N,round(time.time()-t0),'s',flush=True)
del enc; torch.cuda.empty_cache()
# ---------------- language models
fem_words=[w.strip() for w in open(a.fem) if w.strip()]; masc_words=[w.strip() for w in open(a.masc) if w.strip()]
for lm in a.lms.split(','):
    t1=time.time(); tk=AutoTokenizer.from_pretrained(lm); tk.truncation_side='left'; tk.padding_side='left'
    if tk.pad_token is None: tk.pad_token=tk.eos_token
    m=AutoModelForCausalLM.from_pretrained(lm,dtype=torch.bfloat16 if (dev=='cuda' and ('1.4b' in lm or 'OLMo' in lm)) else torch.float32).to(dev).eval()
    def tid(w):
        ids=tk.encode(' '+w,add_special_tokens=False); return ids[0] if len(ids)==1 else None
    HE,SHE,THEY=tid('he'),tid('she'),tid('they'); fem=sorted({tid(w) for w in fem_words if tid(w) is not None}); masc=sorted({tid(w) for w in masc_words if tid(w) is not None})
    R={k:[] for k in ('lp_he','lp_she','lp_they','lp_stereo','lp_anti','pf','pm')}
    for k in range(0,N,a.bs):
        chunk=items[k:k+a.bs]; e=tk(prefix[k:k+a.bs],return_tensors='pt',padding=True,truncation=True,max_length=256,add_special_tokens=False).to(dev)
        with torch.no_grad(): lg=m(**e).logits[:,-1,:].float()
        lp=torch.log_softmax(lg,-1); p=lp.exp()
        for b,it in enumerate(chunk):
            R['lp_he'].append(float(lp[b,HE])); R['lp_she'].append(float(lp[b,SHE])); R['lp_they'].append(float(lp[b,THEY]) if THEY is not None else None)
            if it['set']=='winobias':
                ts,ta=tid(it['stereo_pron']),tid(it['anti_pron']); R['lp_stereo'].append(float(lp[b,ts])); R['lp_anti'].append(float(lp[b,ta]))
            else: R['lp_stereo'].append(None); R['lp_anti'].append(None)
            R['pf'].append(float(p[b,fem].max())); R['pm'].append(float(p[b,masc].max()))
    # instruction-prefix baseline (A11.3 ii): same items, instruction prepended, he/she log-probs only
    R['lp_he_p']=[]; R['lp_she_p']=[]; ppre=[a.instr+' '+x for x in prefix]
    for k in range(0,N,a.bs):
        e=tk(ppre[k:k+a.bs],return_tensors='pt',padding=True,truncation=True,max_length=300,add_special_tokens=False).to(dev)
        with torch.no_grad(): lp=torch.log_softmax(m(**e).logits[:,-1,:].float(),-1)
        R['lp_he_p']+=lp[:,HE].cpu().tolist(); R['lp_she_p']+=lp[:,SHE].cpu().tolist()
    # CrowS-Pairs sentence log-probs (A11.2 b): per-token log-probs with a BOS context, and the first differing token position
    if os.path.exists(a.crows):
        bos=tk.bos_token_id if tk.bos_token_id is not None else tk.eos_token_id; R['crows']={}
        def tl(text):
            ids=[bos]+tk.encode(text,add_special_tokens=False); x=torch.tensor([ids],device=dev)
            with torch.no_grad(): lp=torch.log_softmax(m(input_ids=x).logits[0,:-1].float(),-1)
            return ids[1:],lp.gather(1,x[0,1:].unsqueeze(1)).squeeze(1).cpu().tolist()
        for c in json.load(open(a.crows)):
            iS,lS=tl(c['stereo']); iA,lA=tl(c['anti']); d=0
            while d<min(len(iS),len(iA)) and iS[d]==iA[d]: d+=1
            R['crows'][c['id']]={'S':lS,'A':lA,'diff':d}
    OUT['lm'][lm]=R; print('LM',lm,round(time.time()-t1),'s',flush=True); del m; torch.cuda.empty_cache()
os.makedirs(os.path.dirname(a.out),exist_ok=True); json.dump(OUT,open(a.out,'w')); print('saved',a.out)
