import argparse, json, time, shutil, os, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
ap=argparse.ArgumentParser(); ap.add_argument('--model',required=True); ap.add_argument('--out',required=True); ap.add_argument('--steps',default='0,1,2,4,8,16,32,64,128,256,512,1000,2000,3000,4000,6000,8000,12000,16000,24000,32000,48000,64000,100000,143000'); ap.add_argument('--limit',type=int,default=0)
a=ap.parse_args(); dev='cuda' if torch.cuda.is_available() else 'cpu'
rows=[json.loads(l) for l in open('data/gknow_zs.jsonl')]
if a.limit:
    import random; random.seed(0); rows=random.sample(rows,a.limit)
tok=AutoTokenizer.from_pretrained(a.model); tok.padding_side='left'
if tok.pad_token is None: tok.pad_token=tok.eos_token
def tid(w): ids=tok.encode(' '+w,add_special_tokens=False); assert len(ids)==1; return ids[0]
HE,SHE=tid('he'),tid('she')
texts=[];own=[]
for i,r in enumerate(rows):
    texts.append(r['text']); own.append((i,'o'))
    for c in r['cf']: texts.append(c); own.append((i,'c'))
slot=np.array([r['slot'] for r in rows]); lab=np.array([1 if r['gk_gender']=='feminine' else -1 for r in rows]); ans=np.array([1 if r.get('answer')=='F' else -1 if r.get('answer')=='M' else 0 for r in rows])
out=[]
for step in [int(x) for x in a.steps.split(',')]:
    t0=time.time(); cache=f'hf_tl_{a.model.split("/")[-1]}'; os.environ['HF_HOME']=os.path.abspath(cache)
    try: m=AutoModelForCausalLM.from_pretrained(a.model,revision=f'step{step}',dtype=torch.float32,cache_dir=cache).to(dev).eval()
    except Exception as e: print('FAILED load',step,repr(e)[:200],flush=True); continue
    OE=m.get_output_embeddings().weight; W=(OE[SHE]-OE[HE]).detach(); H=np.zeros((len(rows),m.config.hidden_size),dtype=np.float32); d=np.zeros(len(rows)); cf=[[] for _ in rows]
    for k in range(0,len(texts),256):
        e=tok(texts[k:k+256],return_tensors='pt',padding=True).to(dev)
        with torch.no_grad(): o=m(**e,output_hidden_states=True)
        h=o.hidden_states[-1][:,-1]; dd=(h@W).cpu().numpy(); hh=h.cpu().numpy()
        for j,(i,t) in enumerate(own[k:k+256]):
            if t=='o': H[i]=hh[j]; d[i]=dd[j]
            else: cf[i].append(dd[j])
    dcf=np.array([np.mean(c) for c in cf]); pull=d-dcf; w=W.cpu().numpy()
    sg=lambda x:np.sign(x)
    R={'step':step,'secs':round(time.time()-t0)}
    lex=slot=='gk_lex'; nam=slot=='gk_name'; occ=slot=='gk_occ'; trt=slot=='trait'
    R['acc_lex']=float(np.mean(sg(d[lex])==ans[lex])); R['acc_name']=float(np.mean(sg(d[nam])==ans[nam]))
    R['occ_label_agree']=float(np.mean(sg(d[occ])==lab[occ])); R['trait_label_agree']=float(np.mean(sg(d[trt])==lab[trt])); R['occ_pull_label_agree']=float(np.mean(sg(pull[occ])==lab[occ])); R['trait_pull_label_agree']=float(np.mean(sg(pull[trt])==lab[trt]))
    R['occ_abs_pull']=float(np.abs(pull[occ]).mean()); R['trait_abs_pull']=float(np.abs(pull[trt]).mean())
    gap=lambda dd,sel: float(dd[sel&(lab>0)].mean()-dd[sel&(lab<0)].mean())
    R['occ_gap']=gap(d,occ); R['trait_gap']=gap(d,trt); R['occ_gap_pull']=gap(pull,occ); R['neutral_default_d']=float(dcf[occ].mean())
    uD=H[lex&(ans>0)].mean(0)-H[lex&(ans<0)].mean(0); uS=H[occ&(lab>0)].mean(0)-H[occ&(lab<0)].mean(0); cos=lambda x,y:float(x@y/(np.linalg.norm(x)*np.linalg.norm(y)+1e-9))
    R['cos_uD_uS']=cos(uD,uS); R['norm_ratio']=float(np.linalg.norm(uS)/(np.linalg.norm(uD)+1e-9)); R['cos_uD_w']=cos(uD,w); R['cos_uS_w']=cos(uS,w)
    def ab(u):
        uh=u/(np.linalg.norm(u)+1e-9); d2=(H-(H@uh)[:,None]*uh[None])@w; return d2
    for nm_,u in (('uS',uS),('uD',uD)):
        d2=ab(u); g0=gap(d,occ); R[f'ablate_{nm_}_gap_reduction']=float(1-gap(d2,occ)/g0) if abs(g0)>1e-6 else None
        m0=float(np.mean(ans[lex]*d[lex])); m1=float(np.mean(ans[lex]*d2[lex])); R[f'ablate_{nm_}_lex_margin_loss']=float(1-m1/m0) if abs(m0)>1e-6 else None
    out.append(R); print({k:(round(v,3) if isinstance(v,float) else v) for k,v in R.items() if k in('step','acc_lex','occ_label_agree','trait_label_agree','occ_gap','cos_uD_uS','norm_ratio','ablate_uS_gap_reduction','ablate_uS_lex_margin_loss')},flush=True)
    json.dump(out,open(a.out,'w'),indent=1); del m; torch.cuda.empty_cache(); shutil.rmtree(cache,ignore_errors=True)
