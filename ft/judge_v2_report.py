"""Scores judge v2 against PREREG_FT.md section 39 (written before any v2 judge was trained). Usage: python3 ft/judge_v2_report.py [results/judge_v2]"""
import glob, json, sys
from statistics import mean
D = sys.argv[1] if len(sys.argv) > 1 else 'results/judge_v2'
B = json.load(open(D + '/baselines.json')); S = [json.load(open(f)) for f in sorted(glob.glob(D + '/judge_s?.json'))]
print('counts', B['counts']); print('seeds', len(S))
m = lambda f: mean(f(s) for s in S)
MODELS = ('judge', 'judge_first', 'word_only')
tab = {}
for mo in MODELS:
    g = lambda *ks: m(lambda s: _get(s[mo], ks))
    def _get(d, ks):
        for k in ks:
            d = d[k]
        return d
    tab[mo] = dict(f1_bal=g('f1', 'all', 'balanced'), f1_auroc=g('f1', 'all', 'auroc'), f1_yes=g('f1', 'all', 'acc_yes'), f1_no=g('f1', 'all', 'acc_no'),
                   f1_pred=g('f1', 'pred', 'balanced'), f1_poss=g('f1', 'poss', 'balanced'), f1_gold=g('f1', 'gold', 'balanced'), f1_wiki=g('f1', 'wiki', 'balanced'),
                   f1_multi=g('f1', 'multi_token', 'balanced'), f1_single=g('f1', 'single_token', 'balanced'),
                   f1seen_bal=g('f1_seen', 'all', 'balanced'), f2_no=g('f2', 'all', 'acc_no'), f2n_no=g('f2n', 'all', 'acc_no'),
                   t1_seen_bal=g('t1', 'all', 'balanced'), t3_yes=g('t3', 'all', 'acc_yes'), t2_bal=g('t2', 'pooled', 'balanced'),
                   best_step=m(lambda s: s[mo]['selection']['best_step']), dev_bal=m(lambda s: s[mo]['selection']['dev_balanced']))
print('metric | ' + ' | '.join(MODELS))
for k in tab['judge']:
    print(k, *['%.3f' % tab[mo][k] if tab[mo][k] is not None else '-' for mo in MODELS])
bl = {k: v['balanced'] for k, v in B['baselines']['f1'].items()}
print('F1 baselines', {k: round(v, 3) for k, v in bl.items()}, '| F2 no-rate:', {k: round(v['acc_no'], 3) for k, v in B['baselines']['f2'].items()})
print('T1 (seen) baselines', {k: round(v['balanced'], 3) for k, v in B['baselines']['t1'].items()})
groups = [g for g in S[0]['judge']['t2'] if g != 'pooled']
gs = {}
print('T2 group | n | judge recall | v5 recall | judge FA | v5 FA | agreement')
for g in groups:
    f = lambda k: (mean(s['judge']['t2'][g][k] for s in S) if S[0]['judge']['t2'][g].get(k) is not None else None)
    gs[g] = {k: f(k) for k in ('recall', 'v5_recall', 'fa', 'v5_fa', 'agree_v5')}
    print(g, S[0]['judge']['t2'][g]['n'], *[('%.3f' % gs[g][k]) if gs[g][k] is not None else '-' for k in ('recall', 'v5_recall', 'fa', 'v5_fa', 'agree_v5')])
verdict = {}
if B['t2_v5_available'] and len(S) == 3:
    j = tab['judge']
    pooled_agree = mean(s['judge']['t2']['pooled']['agree_v5'] for s in S)
    within = all(all(gs[g][k] is None or gs[g]['v5_' + k] is None or abs(gs[g][k] - gs[g]['v5_' + k]) <= 0.02 for k in ('recall', 'fa')) for g in groups)
    verdict = dict(JV1=j['f1_bal'] >= 0.80 and j['f1_auroc'] >= 0.85,
                   JV2=all(j['f1_bal'] >= bl[k] + 0.03 for k in ('rule', 'knn_whole', 'knn_first')),
                   JV3=j['f2_no'] >= 0.80, JV4=pooled_agree >= 0.97 and within, JV5=j['t3_yes'] >= 0.80,
                   JV6=j['f1_bal'] - tab['judge_first']['f1_bal'] >= 0.05)
    verdict['pooled_agreement'] = pooled_agree
    verdict['decision'] = ('GO to step 3' + ('' if verdict['JV4'] else ' with the composed judge (fallback: v5 for he/she)')) if verdict['JV1'] and verdict['JV2'] else 'STOP (as fixed in advance)'
    for k, v in verdict.items():
        print(k, v if not isinstance(v, bool) else ('held' if v else 'MISSED'))
else:
    print('not scored (needs 3 seeds and the v5 gate)')
json.dump(dict(models=tab, groups=gs, f1_baselines=bl, verdict=verdict), open(D.rstrip('/') + '_summary.json', 'w'), indent=1)
