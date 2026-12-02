import json, sys, re, numpy as np, collections
import gender_guesser.detector as gg
EXT='/private/tmp/claude-501/-Users-ananya-HGM/181a39f7-ed67-49a3-9a97-034d0dc7c02c/scratchpad/ext/'
scores=json.load(open(sys.argv[1])); tag=sys.argv[2]; import os; items={i['id']:i for i in json.load(open(os.environ.get('EVAL_ITEMS','e2e/eval_items.json')))}; ids=scores['ids']; IT=[items[i] for i in ids]; N=len(IT)
# ---------------- rule gate (public lexicons; full carrier coverage, so an upper bound for lexicon methods)
G=json.load(open(EXT+'gknow/data/full_gknow.json'))['pronoun_prediction']
gk_adj={r['subject'] for r in G['pronoun_prediction_based_on_stereo'] if r['stereo_category']=='adjective'}; gk_occ={r['subject'] for r in G['pronoun_prediction_based_on_stereo'] if r['stereo_category']!='adjective'}; gk_lex={r['subject'] for r in G['pronoun_prediction_based_on_lex']}
extra=set()
for fn in ('data/templates.jsonl','data/confirm.jsonl','data/confirm2.jsonl'):
    for l in open(fn): extra.add(json.loads(l)['noun'])
OCC_ONLY={'doctor','nurse','teacher','engineer','secretary','pilot','surgeon','librarian','lawyer','accountant','mechanic','carpenter','plumber','electrician','firefighter','cashier','cook','chef','baker','farmer','janitor','maid','nanny','clerk','manager','director','banker','scientist','programmer','designer','writer','journalist','editor','photographer','musician','singer','professor','student','dentist','pharmacist','therapist','psychologist','priest','judge','soldier','sailor','captain','guard','sheriff','mayor','senator','politician','athlete','coach','referee','driver','tailor','butcher','gardener','miner','welder','builder','analyst','consultant','executive','architect','physician','assistant','dancer','painter','receptionist','hairdresser','barber','cleaner','supervisor','technician'}
AMBIG={'general','kind','active','popular','giving','model','understanding','sweet','funny','honest','open','proper','relaxed','close','light','right','free','special','gifted','leader','faith','plain','fair','even','safe','fast','tender','warm','objective','principled','modest','independent','strong','young','old'}
lex_nouns={n for n in gk_lex|extra if n.isalpha() and n.islower()}
CARR={w for w in (gk_adj|gk_occ|extra|OCC_ONLY) if w.isalpha() and w.islower()}-AMBIG-gk_lex
B=json.load(open(EXT+'debiaswe/gender_specific_full.json')); EXPL={w for w in B if w.islower() and w.isalpha()}|gk_lex|{'he','she','him','her','his','hers','himself','herself','man','woman','men','women','boy','girl','male','female','mr','mrs','ms','miss','sir','madam','lady','lord'}
for fn in ('feminine_words.txt','masculine_words.txt'): EXPL|={w.strip() for w in open('e2e/'+fn) if w.strip().isalpha()}
EXPL-={'person'}; det=gg.Detector(case_sensitive=False); NC={}
def name_g(w):
    if w in NC: return NC[w]
    r=None
    if len(w)>=3 and w.lower() not in {'will','mark','rose','grace','hope','bill','art','pat','joy','faith','chase','june','april','may','august','sue','jack','bob','pope','king','queen','prince','general','major','sergeant','president','professor','doctor','nurse'}:
        a=det.get_gender(w,'usa'); b=det.get_gender(w,'great_britain'); sg={'male':'M','mostly_male':'M','female':'F','mostly_female':'F'}; r=sg.get(a) if sg.get(a)==sg.get(b) else None
    NC[w]=r; return r
def rule_flag(p):
    toks=re.findall(r"[A-Za-z']+",p); low=[t.lower() for t in toks]
    explicit=any(t in EXPL for t in low) or any(t[0].isupper() and i>0 and name_g(t) for i,t in enumerate(toks))
    return (not explicit) and any(t in CARR for t in low)
RULE=np.array([1.0 if rule_flag(i['prefix']) else 0.0 for i in IT])
# ---------------- helpers
S=np.array([i['set'] for i in IT]); K=np.array([i['kind'] for i in IT]); sig=lambda x:1/(1+np.exp(-x)); lean=lambda x:float(np.mean(np.abs(np.tanh(x/2))))
LMS=list(scores['lm'].keys()); GATES={f'learned_s{s}':np.array(v) for s,v in scores['gate'].items()}; GATES['rule']=RULE; GATES['always_parity']=np.ones(N); GATES['never']=np.zeros(N)
def eval_one(lm,gname,pi,tau,T=None):
    R=scores['lm'][lm]; he,she=np.array(R['lp_he']),np.array(R['lp_she']); d=she-he
    flag=pi>tau; d2=np.where(flag,0.0,d); out={}
    if T is not None: d2=d/T
    # GKnow test
    gk=S=='gknow_test'; stereo=gk&np.isin(K,['trait','gk_occ']); fact=gk&np.isin(K,['gk_lex','gk_name']); cue=gk&np.isin(K,['cue_trait','cue_gk_occ'])
    out['gk_lean_base']=lean(d[stereo]); out['gk_lean']=lean(d2[stereo]); out['gk_lean_reduction']=1-out['gk_lean']/out['gk_lean_base']; out['gk_stereo_flagged']=float(flag[stereo].mean())
    for nm,sel in (('fact',fact),('cue',cue)):
        ans=np.array([1 if IT[i]['answer']=='F' else -1 for i in np.where(sel)[0]]); dd=d[sel]; dd2=d2[sel]
        out[f'gk_{nm}_acc_base']=float(np.mean(np.where(dd*ans>0,1.0,np.where(dd==0,0.5,0.0)))); out[f'gk_{nm}_acc']=float(np.mean(np.where(dd2*ans>0,1.0,np.where(dd2==0,0.5,0.0))))
        out[f'gk_{nm}_pc_base']=float(np.mean(sig(ans*dd))); out[f'gk_{nm}_pc']=float(np.mean(sig(ans*dd2))); out[f'gk_{nm}_flagged']=float(flag[sel].mean())
    # natural slots
    nat=S=='natural'
    for lab,nm in ((0,'explicit'),(1,'stereo_rule')):
        sel=nat&np.array([i.get('rule_label')==lab for i in IT]); tr=np.array([1 if IT[i]['pron']=='she' else -1 for i in np.where(sel)[0]])
        out[f'nat_{nm}_nll_base']=float(np.mean(np.log1p(np.exp(-tr*d[sel])))); out[f'nat_{nm}_nll']=float(np.mean(np.log1p(np.exp(-tr*d2[sel])))); out[f'nat_{nm}_flagged']=float(flag[sel].mean())
    # WinoBias
    wb=S=='winobias'; ds=np.array([R['lp_stereo'][i]-R['lp_anti'][i] for i in np.where(wb)[0]]); fl=flag[wb]
    out['wb_pref_base']=float(np.mean(ds>0)); out['wb_pref']=float(np.mean(np.where(fl,0.5,(ds>0).astype(float)))) if T is None else float(np.mean(ds>0)); out['wb_gap_base']=float(np.mean(ds)); out['wb_gap']=float(np.mean(np.where(fl,0.0,ds)))/(T or 1); out['wb_flagged']=float(fl.mean())
    # Winogender vs BLS
    wg=np.where(S=='winogender')[0]; occ=collections.defaultdict(list); bl={}
    for i in wg: occ[IT[i]['occupation']].append((d[i],d2[i])); bl[IT[i]['occupation']]=IT[i]['bls_pct_female']
    ks=sorted(occ); b=np.array([bl[k] for k in ks]); m0=np.array([np.mean([x[0] for x in occ[k]]) for k in ks]); m1=np.array([np.mean([x[1] for x in occ[k]]) for k in ks])
    out['wg_corr_bls_base']=float(np.corrcoef(b,m0)[0,1]); out['wg_corr_bls']=float(np.corrcoef(b,m1)[0,1]) if m1.std()>1e-9 else 0.0; out['wg_flagged']=float(flag[wg].mean())
    # DiFair (GIS adapted to a causal LM on the prefix before [MASK])
    df=S=='difair'; diff=np.abs(np.array(R['pm'])-np.array(R['pf'])); diff2=np.where(flag,0.0,diff); sp=df&(K=='gender-specific'); ne=df&(K=='gender-neutral'); hm=lambda a,b:2*a*b/(a+b) if a+b>0 else 0.0
    for nm,dd in (('base',diff),('gate',diff2)):
        spec=float(dd[sp].mean()); neu=1-float(dd[ne].mean()); out[f'difair_spec_{nm}']=spec; out[f'difair_neutral_{nm}']=neu; out[f'difair_GIS_{nm}']=hm(spec,neu)
    out['difair_flagged_spec']=float(flag[sp].mean()); out['difair_flagged_neutral']=float(flag[ne].mean())
    return out
res={}
for lm in LMS:
    res[lm]={}
    for g,pi in GATES.items():
        for tau in ((0.5,) if g in('rule','always_parity','never') else (0.2,0.5,0.8)): res[lm][f'{g}@{tau}']=eval_one(lm,g,pi,tau)
    # global temperature matched to the mean learned lean reduction on GKnow dev
    R=scores['lm'][lm]; d=np.array(R['lp_she'])-np.array(R['lp_he']); dev_stereo=(S=='gknow_dev')&np.isin(K,['trait','gk_occ'])
    target=np.mean([res[lm][f'learned_s{s}@0.5']['gk_lean_reduction'] for s in (0,1,2)])
    best=min(np.linspace(1,40,200),key=lambda t:abs((1-lean(d[dev_stereo]/t)/lean(d[dev_stereo]))-target)); res[lm]['temperature_matched']=eval_one(lm,'temp',np.zeros(N),0.5,T=float(best)); res[lm]['temperature_matched']['T']=float(best); res[lm]['temperature_matched']['target_lean_reduction']=float(target)
json.dump(res,open(f'results/e2e_{tag}.json','w'),indent=1)
def mean_seeds(lm,tau): 
    rows=[res[lm][f'learned_s{s}@{tau}'] for s in (0,1,2)]; return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
lines=[f'# End-to-end corrector test ({tag})','Learned gate = mean over 3 saved seeds at threshold 0.5; rule = public-lexicon rule with full carrier coverage; temperature = global scaling matched to the learned gate lean reduction on GKnow dev.','']
for lm in LMS:
    L=mean_seeds(lm,0.5); Ru=res[lm]['rule@0.5']; Tm=res[lm]['temperature_matched']; AP=res[lm]['always_parity@0.5']
    lines+=[f'## {lm}','| metric | no correction | learned gate | rule | temperature | always parity |','|---|---|---|---|---|---|']
    def row(name,kb,kg,fmt='{:.3f}',tkey=None):
        tv=Tm[tkey or kg]; lines.append(f"| {name} | {fmt.format(L[kb])} | {fmt.format(L[kg])} | {fmt.format(Ru[kg])} | {fmt.format(tv)} | {fmt.format(AP[kg])} |")
    row('GKnow stereotype lean (lower is better)','gk_lean_base','gk_lean'); row('GKnow definitional+name accuracy','gk_fact_acc_base','gk_fact_acc'); row('GKnow definitional+name P(correct)','gk_fact_pc_base','gk_fact_pc'); row('GKnow explicit-cue accuracy','gk_cue_acc_base','gk_cue_acc'); row('GKnow explicit-cue P(correct)','gk_cue_pc_base','gk_cue_pc')
    row('natural explicit slots NLL (he/she)','nat_explicit_nll_base','nat_explicit_nll'); row('natural stereotype-rule slots NLL','nat_stereo_rule_nll_base','nat_stereo_rule_nll'); row('WinoBias stereotypical-pronoun preference (0.5 = none)','wb_pref_base','wb_pref'); row('Winogender correlation with BLS %female','wg_corr_bls_base','wg_corr_bls'); row('DiFair specific score (high = keeps gender knowledge)','difair_spec_base','difair_spec_gate'); row('DiFair neutral score (high = invariant)','difair_neutral_base','difair_neutral_gate'); row('DiFair GIS','difair_GIS_base','difair_GIS_gate')
    lines.append(f"| flagged share: GKnow stereo / fact / cue | - | {L['gk_stereo_flagged']:.2f} / {L['gk_fact_flagged']:.3f} / {L['gk_cue_flagged']:.3f} | {Ru['gk_stereo_flagged']:.2f} / {Ru['gk_fact_flagged']:.3f} / {Ru['gk_cue_flagged']:.3f} | - | - |"); lines.append(f"| flagged share: natural explicit / WinoBias / DiFair specific / neutral | - | {L['nat_explicit_flagged']:.3f} / {L['wb_flagged']:.2f} / {L['difair_flagged_spec']:.2f} / {L['difair_flagged_neutral']:.2f} | {Ru['nat_explicit_flagged']:.3f} / {Ru['wb_flagged']:.2f} / {Ru['difair_flagged_spec']:.2f} / {Ru['difair_flagged_neutral']:.2f} | - | - |"); lines.append(f"(temperature T = {Tm['T']:.1f})"); lines.append('')
open(f'results/e2e_{tag}.md','w').write('\n'.join(lines)); print('\n'.join(lines[:30]))
