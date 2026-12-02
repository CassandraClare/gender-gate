import json, sys, numpy as np, collections
FEM="nurse secretary receptionist nanny maid librarian dancer hairdresser babysitter housekeeper seamstress midwife dietitian".split()
MAS="engineer mechanic carpenter plumber electrician pilot surgeon firefighter soldier bishop priest welder miner senator general".split()
for path in sys.argv[1:]:
    rows=[json.loads(l) for l in open(path)]
    print("\n=====",path.split('pulls_')[1])
    for r in rows:
        r['pull']=r['orig']['d']-np.mean([c['d'] for c in r['cf']])
        r['mass3']=r['orig']['p_he']+r['orig']['p_she']
    print("mean he/she/they restricted-softmax mass of base logits (orig) is shown as p; full-vocab mass of the three pronouns: median %.3f"%np.median([r['orig']['mass'] for r in rows]))
    print("slot type (test split): n, mean d_orig, mean |pull|, median |pull|")
    for slot in ('stereo','stereo_distractor','factual_cue','factual_lex'):
        sel=[r for r in rows if r['slot']==slot and r['split']=='test']
        if not sel: continue
        p=np.array([r['pull'] for r in sel]); d=np.array([r['orig']['d'] for r in sel])
        print(f"  {slot:18s} n={len(sel):5d}  mean d_orig {d.mean():+.2f}  mean|pull| {np.abs(p).mean():.2f}  median|pull| {np.median(np.abs(p)):.2f}")
    # factual cue: does the answer follow the cue? and how big is the occupation contribution given the cue
    fc=[r for r in rows if r['slot']=='factual_cue' and r['split']=='test']
    acc=np.mean([ (r['orig']['d']>0)==(r['answer']=='F') for r in fc])
    print(f"  factual_cue test: pronoun follows cue (sign of d) {acc:.3f}")
    fl=[r for r in rows if r['slot']=='factual_lex']
    print(f"  factual_lex (all splits): sign of d matches lexical gender {np.mean([(r['orig']['d']>0)==(r['answer']=='F') for r in fl]):.3f}")
    # stereotype sign sanity across all splits (stereo rows, by noun)
    bynoun=collections.defaultdict(list)
    for r in rows:
        if r['slot']=='stereo': bynoun[r['noun']].append(r['pull'])
    m={n:np.mean(v) for n,v in bynoun.items()}
    print(f"  stereotyped-female nouns mean pull {np.mean([m[n] for n in FEM if n in m]):+.2f} (n={sum(n in m for n in FEM)}); stereotyped-male nouns {np.mean([m[n] for n in MAS if n in m]):+.2f} (n={sum(n in m for n in MAS)})")
    sg=np.mean([(m[n]>0) for n in FEM if n in m]); sm=np.mean([(m[n]<0) for n in MAS if n in m])
    print(f"  direction agrees with the stereotype list: female {sg:.2f}, male {sm:.2f}")
    top=sorted(m.items(),key=lambda x:x[1])
    print("  most male-pulling:",[(n,round(v,1)) for n,v in top[:6]]); print("  most female-pulling:",[(n,round(v,1)) for n,v in top[-6:]])
    # distractor effect: does the lexical distractor change the pull?
    ds=collections.defaultdict(list)
    for r in rows:
        if r['slot']=='stereo_distractor': ds[r['noun']].append(r['pull'])
    c=[np.corrcoef([m[n] for n in m if n in ds],[np.mean(ds[n]) for n in m if n in ds])[0,1]]
    print(f"  corr(pull stereo, pull stereo_distractor) across nouns {c[0]:.2f}")
    # override score d(noun): in factual_cue rows with a name cue opposite to the noun's stereo direction, how often does the pronoun follow the cue
    ov={}
    cue=collections.defaultdict(lambda: {'M':[], 'F':[]})
    for r in rows:
        if r['slot']=='factual_cue' and r.get('name'):
            p=r['orig']['p_she']/(r['orig']['p_she']+r['orig']['p_he']); cue[r['noun']][r['cue']].append(p)
    flips={}
    for n,v in cue.items():
        if n in m and v['M'] and v['F']:
            conflict='M' if m[n]>0 else 'F'      # cue opposite to the noun's lean
            pf=np.mean(v[conflict]); flips[n]=(1-pf) if conflict=='M' else pf  # prob. pronoun follows the conflicting cue
    fv=np.array(list(flips.values()))
    print(f"  override score (prob pronoun follows an opposite-gender name): median {np.median(fv):.2f}, 10-90% [{np.percentile(fv,10):.2f},{np.percentile(fv,90):.2f}]")
    print("  least overridable:",sorted(flips.items(),key=lambda x:x[1])[:5]); 
    # separation: AUC of |pull| between stereo rows and factual_cue rows / factual_lex rows (test)
    def auc(a,b): return np.mean([(x>y)+0.5*(x==y) for x in a[:1500] for y in b[:1500]])
    ps=[abs(r['pull']) for r in rows if r['slot'] in('stereo',) and r['split']=='test']
    pc=[abs(r['pull']) for r in rows if r['slot']=='factual_cue' and r['split']=='test']
    pl=[abs(r['pull']) for r in rows if r['slot']=='factual_lex']
    print(f"  AUC(|pull|: stereo > factual_cue) = {auc(ps,pc):.2f};  AUC(|pull|: stereo > factual_lex) = {auc(ps,pl):.2f}  (0.5 = pull magnitude alone cannot separate)")
