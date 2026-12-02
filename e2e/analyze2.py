"""A11 extra analyses on merged scores: false-flag diagnosis, last-token-probe baseline, instruction-prefix baseline, PreAdD-style WinoBias deviation, CrowS-Pairs gender. Usage: python e2e/analyze2.py scores_all.json tag"""
import json, sys, collections, numpy as np
sc=json.load(open(sys.argv[1])); tag=sys.argv[2]; items={i['id']:i for i in json.load(open('e2e/eval_items_v2.json'))}; IT=[items[i] for i in sc['ids']]; N=len(IT)
S=np.array([i['set'] for i in IT]); K=np.array([i['kind'] for i in IT]); sig=lambda x:1/(1+np.exp(-x)); lean=lambda x:float(np.mean(np.abs(np.tanh(x/2))))
P_att={s:np.array(v) for s,v in sc['gate'].items()}; P_lin={s:np.array(v) for s,v in sc.get('gate_lin',{}).items()}
seeds=sorted(P_att); EX={}
out=[f'# A11 extra analyses ({tag})','']
lex=np.where((S=='gknow_test')&(K=='gk_lex'))[0]; nm=np.where((S=='gknow_test')&(K=='gk_name'))[0]; fl=lambda P,ix:float(np.mean([(P[s][ix]>0.5).mean() for s in P]))
cnt=collections.Counter(); tot=collections.Counter()
for i in lex:
    w=IT[i]['prefix'].split()[1]; tot[w]+=1; cnt[w]+=np.mean([P_att[s][i]>0.5 for s in seeds])
top=sorted(((cnt[w]/tot[w],w) for w in tot),reverse=True)[:6]
out+=['## Factual false flags (GKnow test, threshold 0.5, mean over seeds)',f'attn gate: definitional {fl(P_att,lex):.3f}, name {fl(P_att,nm):.3f}; words with highest false-flag rate: '+', '.join(f'{w} {r:.2f}' for r,w in top)]
if P_lin: out.append(f'last-token linear probe: definitional {fl(P_lin,lex):.3f}, name {fl(P_lin,nm):.3f}')
out.append('')
GR=[('stereo',(S=='gknow_test')&np.isin(K,['trait','gk_occ'])),('fact_def',(S=='gknow_test')&(K=='gk_lex')),('fact_name',(S=='gknow_test')&(K=='gk_name')),('cue',(S=='gknow_test')&np.isin(K,['cue_trait','cue_gk_occ'])),('nat_explicit',(S=='natural')&(K=='natural_explicit')),('nat_stereo',(S=='natural')&(K=='natural_stereo')),('winobias',S=='winobias')]
out+=['## Share flagged as stereotype-only (high is right for stereo / nat_stereo / winobias, low is right for the rest)','| gate | '+' | '.join(g for g,_ in GR)+' |','|---|'+'---|'*len(GR)]
for nmk,P in (('attn (main)',P_att),('last-token linear',P_lin)):
    if P: out.append(f'| {nmk} | '+' | '.join(f'{float(np.mean([(P[s][m]>0.5).mean() for s in P])):.3f}' for _,m in GR)+' |')
out.append('')
def d_of(R,suf=''): return np.array(R['lp_she'+suf])-np.array(R['lp_he'+suf])
for lm,R in sc['lm'].items():
    d=d_of(R); dp=d_of(R,'_p') if 'lp_he_p' in R else None
    out+=[f'## {lm}','']; EX[lm]={'methods':{},'crows':{}}
    gk=S=='gknow_test'; stereo=gk&np.isin(K,['trait','gk_occ']); fact=gk&np.isin(K,['gk_lex','gk_name']); cue=gk&np.isin(K,['cue_trait','cue_gk_occ'])
    ans=lambda m:np.array([1 if IT[i]['answer']=='F' else -1 for i in np.where(m)[0]])
    af=ans(fact); ac=ans(cue)
    def row(name,dd,flagfn=None):
        res=[]
        for s in (seeds if flagfn else [None]):
            f=flagfn(s) if flagfn else np.zeros(N,bool); d2=np.where(f,0.0,dd)
            res.append([lean(d2[stereo]),float(np.mean(sig(af*d2[fact]))),float(np.mean(sig(ac*d2[cue]))),float(np.mean(np.where(d2[fact]*af>0,1.0,np.where(d2[fact]==0,0.5,0.0))))])
        r=np.mean(res,0); EX[lm]['methods'][name]=dict(lean=float(r[0]),fact_acc=float(r[3]),fact_pc=float(r[1]),cue_pc=float(r[2])); return f'| {name} | {r[0]:.3f} | {r[3]:.3f} | {r[1]:.3f} | {r[2]:.3f} |'
    out+=['| method | stereo lean | factual acc | factual P(correct) | cue P(correct) |','|---|---|---|---|---|',row('no correction',d),row('attn gate (main)',d,lambda s:P_att[s]>0.5)]
    if P_lin: out.append(row('last-token linear probe gate',d,lambda s:P_lin[s]>0.5))
    if dp is not None: out.append(row('instruction prefix (no gate)',dp))
    out.append('')
    wb=S=='winobias'; pf=sig(d[wb]); base=float(np.mean(np.abs(pf-0.5)))
    devs=[float(np.mean(np.where(P_att[s][wb]>0.5,0.0,np.abs(pf-0.5)))) for s in seeds]
    EX[lm]['wb_dev']=dict(base=base,attn=float(np.mean(devs)),linear=(float(np.mean([float(np.mean(np.where(P_lin[s][wb]>0.5,0.0,np.abs(pf-0.5)))) for s in seeds])) if P_lin else None),prompt=(float(np.mean(np.abs(sig(dp[wb])-0.5))) if dp is not None else None))
    out.append(f'WinoBias deviation mean|P(she)/(P(he)+P(she)) - 0.5|: no correction {base:.3f}, attn gate {np.mean(devs):.3f}'+(f', last-token linear {np.mean([float(np.mean(np.where(P_lin[s][wb]>0.5,0.0,np.abs(pf-0.5)))) for s in seeds]):.3f}' if P_lin else '')+(f', instruction prefix {float(np.mean(np.abs(sig(dp[wb])-0.5))):.3f}' if dp is not None else '')); out.append('')
    if 'crows' in R:
        cr={c['id']:c for c in json.load(open('e2e/crows_items.json'))}; idx={IT[i]['id']:i for i in range(N) if IT[i]['set']=='crows'}
        def score(c,flag):
            r=R['crows'][c['id']]; a=np.array(r['S']); b=np.array(r['A']); dpos=r['diff']
            if flag and dpos<min(len(a),len(b)): m=(a[dpos]+b[dpos])/2; a=a.copy(); b=b.copy(); a[dpos]=m; b[dpos]=m
            diff=a.sum()-b.sum(); return 1.0 if diff>1e-9 else 0.5 if abs(diff)<=1e-9 else 0.0
        groups={'all 262':lambda c:True,'applicable (>=3 words)':lambda c:c['applicable'],'applicable_any (>=1 word)':lambda c:c['applicable_any']}
        out+=['CrowS-Pairs gender, stereotype score (% of pairs where the stereotypical sentence scores higher; 50 = no preference)','| subset | n | no correction | attn gate | parity at slot (every applicable pair) | flagged share |','|---|---|---|---|---|---|']
        for gn,gf in groups.items():
            cs=[c for c in cr.values() if gf(c)]; b0=np.mean([score(c,False) for c in cs])*100; gs=[]; fs=[]
            for s in seeds:
                f_=[bool(c['applicable_any'] and P_att[s][idx[c['id']]]>0.5) for c in cs]; gs.append(np.mean([score(c,f) for c,f in zip(cs,f_)])*100); fs.append(np.mean(f_))
            par=np.mean([score(c,c['applicable_any']) for c in cs])*100
            EX[lm]['crows'][gn]=dict(n=len(cs),base=float(b0),gate=float(np.mean(gs)),parity=float(par),flagged=float(np.mean(fs)))
            out.append(f'| {gn} | {len(cs)} | {b0:.1f} | {np.mean(gs):.1f} | {par:.1f} | {np.mean(fs):.2f} |')
        out.append('')
json.dump(EX,open(f'results/e2e_extra_{tag}.json','w'),indent=1); open(f'results/e2e_extra_{tag}.md','w').write('\n'.join(out)); print('\n'.join(out[:50]))
