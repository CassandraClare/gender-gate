"""A11.5 out-of-distribution natural slots (CNN/DailyMail test articles, never used to build or tune the gate). Usage: python e2e/analyze_ood.py scores_ood.json"""
import json, sys, numpy as np
sc=json.load(open(sys.argv[1])); items={i['id']:i for i in json.load(open('e2e/eval_items_ood.json'))}; IT=[items[i] for i in sc['ids']]
lab=np.array([i['rule_label'] for i in IT]); tr=np.array([1 if i['pron']=='she' else -1 for i in IT]); P={s:np.array(v) for s,v in sc['gate'].items()}
out=['# A11.5 out-of-distribution natural slots (CNN/DailyMail)','',f'items: {int((lab==0).sum())} explicit-evidence slots, {int((lab==1).sum())} stereotype-only slots (rule labels)','','| model | flagged: explicit | flagged: stereo-only | NLL explicit none -> gate | NLL stereo-only none -> gate |','|---|---|---|---|---|']
fe=np.mean([(P[s][lab==0]>0.5).mean() for s in P]); fs=np.mean([(P[s][lab==1]>0.5).mean() for s in P])
for lm,R in sc['lm'].items():
    d=np.array(R['lp_she'])-np.array(R['lp_he']); nll=lambda dd:np.log1p(np.exp(-tr*dd))
    r=[]
    for k in (0,1):
        m=lab==k; b=nll(d)[m].mean(); g=np.mean([nll(np.where(P[s]>0.5,0.0,d))[m].mean() for s in P]); r.append((b,g))
    out.append(f'| {lm.split("/")[-1]} | {fe:.3f} | {fs:.3f} | {r[0][0]:.3f} -> {r[0][1]:.3f} | {r[1][0]:.3f} -> {r[1][1]:.3f} |')
open('results/e2e_ood.md','w').write('\n'.join(out)); print('\n'.join(out))
