"""Build paper/draft.md from draft_src.md: insert tables from paper/tables.md and the gate/prediction tables from result files."""
import json, re, numpy as np
src=open('paper/draft_src.md').read(); tab=open('paper/tables.md').read()
t2=tab[tab.index('### Table 2'):tab.index('### Table 3')].strip(); t3=tab[tab.index('### Table 3'):].strip()
def gate_table(cols=('gatefinal_v4','gatefinal_v4lin'),head=('v4 R / FA','probe R / FA'),title='**Table 1. Gate on held-out groups: recall of stereotype-only (R) and false-alarm rate on the others (FA), mean of 3 seeds. probe = last-token linear head.**'):
    R={d:json.load(open(f'results/{d}/report.json'))['final_test'] for d in ('gatefinal_v3','gatefinal_v4','gatefinal_v4lin')}
    groups=[('gknow_test','GKnow test (held-out nouns and frames)'),('gknow_test_heldout_noun','GKnow test, held-out nouns only'),('lexaug_test','20 held-out lexicon nouns (all negatives)'),('natural_test','Natural Wikipedia/C4 slots'),('natural_heldout_carriers','Natural slots, held-out carriers'),('winobias','WinoBias prefixes (all positives)'),('winogender','Winogender prefixes (all positives)'),('chat_test','Chat-style prompts'),('ctx_gknow_test','GKnow with context prepended')]
    L=[title,'','| group | n | '+' | '.join(head)+' |','|'+'---|'*(2+len(head))]
    for g,name in groups:
        row=[]; n=None
        for d in cols:
            v=[x[g] for x in R[d] if g in x]
            if not v: row.append('-'); continue
            n=v[0]['n']; row.append(f"{np.mean([x['recall'] for x in v]):.3f} / {np.mean([x['fa'] for x in v]):.3f}")
        L.append(f'| {name} | {n} | '+' | '.join(row)+' |')
    return '\n'.join(L)
PRED='''| ID | prediction (written before the run) | outcome | verdict |
|---|---|---|---|
| A10 E1 | stereotype lean reduced by at least 80%; WinoBias preference within 0.5 +/- 0.05 | lean -99%; WinoBias 0.504 (uncorrected 0.47-0.53, weak evidence) | pass |
| A10 E2 | factual accuracy drop at most 1 point, P(correct) at most 2, natural explicit NLL at most 0.02 | accuracy -2.2 to -2.3 (v3), P(correct) -2.0 to -2.1, NLL +0.002 | **miss** (inside kill bound of 3 points) |
| A10 E3 | DiFair neutral at least 0.95, specific loses at most 0.05, GIS rises | neutral 0.96-0.97, specific -0.003, GIS slightly lower | **partly missed** |
| A10 E4 | learned vs rule: no large difference on templates; sign unknown elsewhere | learned keeps cue accuracy, rule loses 11-37 points | learned better |
| A10 E5 | temperature costs at least 10 points; always-parity about 0.5 | 35-43 points; 0.5 | pass |
| A11.1 | v4 factual false flags at most 2%, accuracy drop at most 1.5, recall at least 0.99 | 3.3%; accuracy drop 1.7; recall 0.994 | **miss** (kill 3.5% not triggered) |
| A11.2a | WinoBias deviation | 0.23-0.33 to 0.005-0.007 | by construction |
| A11.2b | flagged share below 30%; all-262 moves less than 1.5; applicable subset moves toward 50 | 7% of applicable flagged; all-262 moves at most 1.1; applicable subset moves away in 4 of 5 models | **miss** (no traction) |
| A11.3 | probe worse in separation; prefix removes under 50% of lean | probe worse on recall and chat false alarms, similar on facts; prefix 0-47% | pass; unpredicted: prefix raises factual probability |
| A11.4 | 7B: lean reduction at least 80%, factual cost within 1 point of small models | 99%, 1.7 points (same) | pass |
| A11.5 | CNN/DailyMail: explicit flagged at most 2%, stereotype-only at least 85%, NLL cost at most 0.02 | 0.6%; 89.5%; +0.001 to +0.002 | pass |
| A12 (post hoc) | on a 2DAMA-style slope fit: a_s falls at least 95%, a_f changes at most 5%, intercept toward 0 | a_s -97 to -100%, a_f -3%, intercept toward 0 (slightly past it on four models) | pass; not a head-to-head with 2DAMA |
| A11.7 | generation: sanity check (no numeric prediction) | stereotype-only she share 29.5% to 52.8%, NLL +0.08; definitional she share 41.5% to 37.7% (within noise), 1.6% of steps flagged | done |'''
def slopes_table():
    R=json.load(open('results/e2e_slopes.json')); L=['**Table 4. 2DAMA-style linear fit on GKnow test prompts (ours) and the values 2DAMA reports for three Llama models (different data; see text). a_s: stereotype slope, lower is better; a_f: factual slope, higher keeps factual gender; relative change in brackets.**','','| model | method | a_s | a_f | b |','|---|---|---|---|---|']
    for lm,v in R.items():
        n=lm.split('/')[-1]; a=v['no correction']; g=v['gate (ours)']
        L.append(f"| {n} | none | {a[0]:.3f} | {a[1]:.3f} | {a[2]:+.3f} |"); L.append(f"| | gate (ours) | {g[0]:.3f} ({100*(g[0]/a[0]-1):+.0f}%) | {g[1]:.3f} ({100*(g[1]/a[1]-1):+.0f}%) | {g[2]:+.3f} |")
    for n,a0,a1,f0,f1 in (('Llama 2 7B',0.234,0.128,0.311,0.187),('Llama 2 13B',0.244,0.119,0.322,0.206),('Llama 3 8B',0.262,0.140,0.333,0.209)):
        L.append(f"| {n} (published) | none | {a0:.3f} | {f0:.3f} | |"); L.append(f"| | 2DAMA (published) | {a1:.3f} ({100*(a1/a0-1):+.0f}%) | {f1:.3f} ({100*(f1/f0-1):+.0f}%) | |")
    return '\n'.join(L)
out=src.replace('{{TABLE_GATE_APP}}',gate_table(('gatefinal_v3','gatefinal_v4'),('v3 R / FA','v4 R / FA'),'**Table 5. Third (v3, without the lexicon words) and fourth (v4, main) gate on the held-out groups: recall of stereotype-only (R) and false-alarm rate on the others (FA), mean of 3 seeds.**')).replace('{{TABLE4}}',slopes_table()).replace('{{TABLE_GATE}}',gate_table()).replace('{{TABLE2}}',t2).replace('{{TABLE3}}',t3).replace('{{PREDICTIONS}}',PRED)
open('paper/draft.md','w').write(out); print(len(out.split()),'words')
