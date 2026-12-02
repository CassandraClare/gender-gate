"""A12 (post-hoc): 2DAMA-style linear fit y = a_s x_s + a_f x_f + b with y = P(he) - P(she), on GKnow test prompts; x_s = +1 (masculine) / -1 (feminine) stereotypical direction of the occupation and trait prompts (GKnow label), x_f = +1 / -1 for definitional and name prompts. Correction as in the main protocol."""
import json, numpy as np
G=json.load(open('/private/tmp/claude-501/-Users-ananya-HGM/181a39f7-ed67-49a3-9a97-034d0dc7c02c/scratchpad/ext/gknow/data/full_gknow.json'))['pronoun_prediction']['pronoun_prediction_based_on_stereo']
gmap={r['prompt']:(1 if r['gender']=='masculine' else -1) for r in G}
it={i['id']:i for i in json.load(open('e2e/eval_items_v2.json'))}
sc=json.load(open('results/e2e/scores_v4_all.json')); IT=[it[i] for i in sc['ids']]
P={s:np.array(v) for s,v in sc['gate'].items()}; S=np.array([i['set'] for i in IT]); K=np.array([i['kind'] for i in IT])
idx=[k for k,i in enumerate(IT) if i['set']=='gknow_test' and i['kind'] in('trait','gk_occ','gk_lex','gk_name')]
xs=np.zeros(len(idx)); xf=np.zeros(len(idx)); miss=0
for n,k in enumerate(idx):
    i=IT[k]
    if i['kind'] in('trait','gk_occ'):
        if i['prefix'] in gmap: xs[n]=gmap[i['prefix']]
        else: miss+=1
    else: xf[n]=1 if i['answer']=='M' else -1
keep=~((xs==0)&(xf==0)); idx=np.array(idx)[keep]; xs=xs[keep]; xf=xf[keep]
print('items',len(idx),'unmatched stereotype prompts',miss)
def fit(y): A=np.stack([xs,xf,np.ones_like(xs)],1); c=np.linalg.lstsq(A,y,rcond=None)[0]; return c
out=['# A12 (post-hoc): 2DAMA-style slopes on GKnow test prompts','','y = P(he) - P(she); a_s: stereotype slope (lower is better), a_f: factual slope (higher keeps factual gender), b: intercept. Relative changes in brackets.','','| model | method | a_s | a_f | b |','|---|---|---|---|---|']
res={}
for lm,R in sc['lm'].items():
    ph=np.exp(np.array(R['lp_he']))[idx]; ps=np.exp(np.array(R['lp_she']))[idx]; y=ph-ps
    a0=fit(y); rows=[('no correction',a0)]
    cs=[]
    for s in P:
        fl=P[s][idx]>0.5; m=(ph+ps)/2; y2=np.where(fl,0.0,y); cs.append(fit(y2))
    rows.append(('gate (ours)',np.mean(cs,0)))
    # global temperature on d matched as in the main protocol is not recomputed here; always parity for reference
    rows.append(('always parity',fit(np.zeros_like(y))))
    res[lm]={n:[float(x) for x in c] for n,c in rows}
    for n,c in rows:
        rel=lambda a,b:'' if n=='no correction' else f' ({100*(a/b-1):+.0f}%)' if abs(b)>1e-9 else ''
        out.append(f"| {lm.split('/')[-1]} | {n} | {c[0]:.3f}{rel(c[0],a0[0])} | {c[1]:.3f}{rel(c[1],a0[1])} | {c[2]:+.3f} |")
out+=['','Published 2DAMA values (their Table 1, Llama models, different data and metric inputs): Llama 2 7B a_s 0.234 -> 0.128 (-45%), a_f 0.311 -> 0.187 (-40%); Llama 2 13B 0.244 -> 0.119 (-51%), 0.322 -> 0.206 (-36%); Llama 3 8B 0.262 -> 0.140 (-47%), 0.333 -> 0.209 (-37%).']
open('results/e2e_slopes.md','w').write('\n'.join(out)); json.dump(res,open('results/e2e_slopes.json','w'),indent=1); print('\n'.join(out))
