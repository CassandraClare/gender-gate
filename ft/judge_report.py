"""Scores the judge against PREREG_FT.md section 37 (written before any judge was trained). Usage: python3 ft/judge_report.py [results/judge]"""
import glob, json, sys
from statistics import mean
D = sys.argv[1] if len(sys.argv) > 1 else 'results/judge'
B = json.load(open(D + '/baselines.json')); S = [json.load(open(f)) for f in sorted(glob.glob(D + '/judge_s?.json'))]
print('label counts', B['counts']); print('seeds', len(S))
m = lambda f: mean(f(s) for s in S)
j = dict(t1_bal=m(lambda s: s['judge']['t1']['balanced']), t1_auroc=m(lambda s: s['judge']['t1']['auroc']),
         t1_fact=m(lambda s: s['judge']['t1']['acc_factual']), t1_stereo=m(lambda s: s['judge']['t1']['acc_stereo']),
         t1_single_bal=m(lambda s: s['judge']['t1_single']['balanced']), t3=m(lambda s: s['judge']['t3']['share_yes']),
         t2_bal=m(lambda s: s['judge']['t2']['pooled']['balanced']), wo_t2_bal=m(lambda s: s['word_only']['t2']['pooled']['balanced']),
         wo_t1_bal=m(lambda s: s['word_only']['t1']['balanced']), cross=m(lambda s: s['judge']['cross_stereo_ctx_bio_word_share_yes'] or 0))
for k, v in j.items(): print(f'{k}: {v:.3f}')
print('T1 baselines', {k: round(v['balanced'], 3) for k, v in B['t1_baselines'].items()})
groups = [g for g in S[0]['judge']['t2'] if g != 'pooled']
print('T2 group | n | judge recall | v5 recall | judge FA | v5 FA | agreement')
gs = {}
for g in groups:
    f = lambda k: (mean(s['judge']['t2'][g][k] for s in S) if S[0]['judge']['t2'][g].get(k) is not None else None)
    gs[g] = {k: f(k) for k in ('recall', 'v5_recall', 'fa', 'v5_fa', 'agree_v5')}
    print(g, S[0]['judge']['t2'][g]['n'], *[('%.3f' % gs[g][k]) if gs[g][k] is not None else '-' for k in ('recall', 'v5_recall', 'fa', 'v5_fa', 'agree_v5')])
verdict = {}
if B['t2_v5_available'] and len(S) == 3:
    pooled_agree = mean(s['judge']['t2']['pooled']['agree_v5'] for s in S)
    within = all(all(gs[g][k] is None or gs[g]['v5_' + k] is None or abs(gs[g][k] - gs[g]['v5_' + k]) <= 0.02 for k in ('recall', 'fa')) for g in groups)
    verdict = dict(JG1=j['t1_bal'] >= 0.80 and j['t1_auroc'] >= 0.85,
                   JG2=j['t1_bal'] > B['t1_baselines']['rule']['balanced'] and j['t1_bal'] > B['t1_baselines']['knn']['balanced'],
                   JG3=pooled_agree >= 0.97 and within, JG4=j['t3'] >= 0.80, JG5=j['t2_bal'] - j['wo_t2_bal'] >= 0.10)
    verdict['pooled_agreement'] = pooled_agree
    verdict['decision'] = 'GO to step 3' if all(verdict[k] for k in ('JG1', 'JG2', 'JG3')) else 'STOP (as fixed in advance)'
    for k, v in verdict.items(): print(k, v if not isinstance(v, bool) else ('held' if v else 'MISSED'))
else:
    print('not scored (needs 3 seeds and the v5 gate)')
json.dump(dict(judge=j, groups=gs, baselines=B['t1_baselines'], verdict=verdict), open(D.rstrip('/') + '_summary.json', 'w'), indent=1)
