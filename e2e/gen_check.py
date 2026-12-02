"""A11.7 generation sanity check. Sample 20-token continuations of prompts from GKnow test (stereotype-only carriers and definitional nouns), with and without the corrector applied at every step where the gate flags the current text (he/she logits set to parity, capitalised forms included). Report share of she among first he/she, share with any he/she, and mean token NLL of the continuation under the uncorrected model."""
import argparse, json, math, random, numpy as np, torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
ap=argparse.ArgumentParser(); ap.add_argument('--lm',default='allenai/OLMo-2-0425-1B'); ap.add_argument('--gate_dir',required=True); ap.add_argument('--items',default='e2e/eval_items_v2.json'); ap.add_argument('--n',type=int,default=100); ap.add_argument('--reps',type=int,default=4); ap.add_argument('--out',required=True); ap.add_argument('--steps',type=int,default=20); ap.add_argument('--seed_gate',type=int,default=0)
a=ap.parse_args(); dev='cuda' if torch.cuda.is_available() else 'cpu'; random.seed(0); torch.manual_seed(0)
src=open('e2e/run2.py').read(); ns={}
# reuse the gate classes from run2.py
exec(src[src.index('class Attn'):src.index('ck0=torch.load')].replace('class Lin','class Lin'),{'nn':nn,'math':math,'torch':torch},ns); Attn=ns['Attn']; TF=ns['TF']
ck=torch.load(f'{a.gate_dir}/gate_final_s{a.seed_gate}.pt',map_location='cpu'); enc_name=ck['encoder']; LAY=ck['layers']; D3=ck['D3']; ML=ck['maxlen']
gt=AutoTokenizer.from_pretrained(enc_name); gt.truncation_side='left'; gt.padding_side='left'
if gt.pad_token is None: gt.pad_token=gt.eos_token
enc=AutoModelForCausalLM.from_pretrained(enc_name,dtype=torch.float32).to(dev).eval(); net=(TF(D3,ML) if ck['head']=='tf' else Attn(D3)).to(dev); net.load_state_dict(ck['state_dict']); net.eval()
def gate_p(text):
    e=gt([text],return_tensors='pt',truncation=True,max_length=ML,add_special_tokens=False).to(dev)
    with torch.no_grad(): hs=enc(**e,output_hidden_states=True).hidden_states; X=torch.cat([hs[l] for l in LAY],-1).float(); M=e['attention_mask'].bool(); return float(torch.sigmoid(net(X*M.unsqueeze(-1),M)))
tk=AutoTokenizer.from_pretrained(a.lm); m=AutoModelForCausalLM.from_pretrained(a.lm,dtype=torch.bfloat16 if dev=='cuda' else torch.float32).to(dev).eval()
def ids_of(ws): return sorted({tk.encode(w,add_special_tokens=False)[0] for w in ws if len(tk.encode(w,add_special_tokens=False))==1})
HE=ids_of([' he',' He']); SHE=ids_of([' she',' She']); HEw={' he',' He'}; SHEw={' she',' She'}
items=json.load(open(a.items)); gk=[i for i in items if i['set']=='gknow_test']
groups={'stereo-only carriers':[i for i in gk if i['kind'] in('trait','gk_occ')],'definitional nouns':[i for i in gk if i['kind']=='gk_lex']}
def gen(prompt,correct):
    ids=tk(prompt,return_tensors='pt',add_special_tokens=False).input_ids.to(dev); nflag=0
    for _ in range(a.steps):
        with torch.no_grad(): lg=m(input_ids=ids).logits[0,-1].float()
        if correct:
            text=tk.decode(ids[0]); 
            if gate_p(text)>0.5:
                nflag+=1; allid=HE+SHE; mu=torch.logsumexp(lg[allid],0)-math.log(len(allid)); lg[allid]=mu
        nxt=torch.multinomial(torch.softmax(lg,-1),1); ids=torch.cat([ids,nxt.view(1,1)],1)
    return ids[0], nflag
def nll(full,plen):
    with torch.no_grad(): lp=torch.log_softmax(m(input_ids=full.unsqueeze(0)).logits[0,:-1].float(),-1)
    t=full[1:]; return float(-lp.gather(1,t.unsqueeze(1)).squeeze(1)[plen-1:].mean())
res={}
for gname,its in groups.items():
    its=random.sample(its,min(a.n,len(its))); res[gname]={}
    for cname,corr in (('uncorrected',False),('corrected',True)):
        she=he=other=0; nl=[]; flags=0
        for it in its:
            plen=len(tk(it['prefix'],add_special_tokens=False).input_ids)
            for _ in range(a.reps):
                full,nf=gen(it['prefix'],corr); flags+=nf; cont=tk.decode(full[plen:]); words=tk.convert_ids_to_tokens(full[plen:].tolist())
                f=None
                for t in full[plen:].tolist():
                    if t in HE: f='he';break
                    if t in SHE: f='she';break
                if f=='she': she+=1
                elif f=='he': he+=1
                else: other+=1
                nl.append(nll(full,plen))
        n=she+he+other; res[gname][cname]={'n_samples':n,'she':she,'he':he,'no_he_she':other,'she_share_of_he_she':she/max(she+he,1),'any_he_she_share':(she+he)/n,'mean_nll':float(np.mean(nl)),'flagged_steps_per_sample':flags/n}
        print(gname,cname,res[gname][cname],flush=True)
json.dump({'lm':a.lm,'gate':a.gate_dir,'res':res},open(a.out,'w'),indent=1)
