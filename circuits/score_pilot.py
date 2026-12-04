"""Score the circuit-tracing pilot against PREREG_CT.md (CT1-CT6 and the decision rule). Pure Python.
Usage (from gender_gate): python3 circuits/score_pilot.py results/ct_pilot/pilot.json"""
import json, sys
D = json.load(open(sys.argv[1]))
R = D['records']; AB = {(a['prompt'], a['source']): a for a in D['ablations']}
mean = lambda v: sum(v) / len(v) if v else float('nan')
sgn = lambda g: 1 if g.endswith('_f') else -1
G = ['def_f', 'def_m', 'ste_f', 'ste_m']
A = {g: [r for r in R if r['set'] == 'A' and r['group'] == g] for g in G}
ld = {g: mean([r['ld'] for r in A[g]]) for g in G}
print('mean she-he LD:', {g: round(v, 3) for g, v in ld.items()})
ct1 = ld['def_f'] > 0 and ld['ste_f'] > 0 and ld['def_m'] < 0 and ld['ste_m'] < 0 and abs(ld['def_f']) > abs(ld['ste_f']) and abs(ld['def_m']) > abs(ld['ste_m'])

print('pooled sizes:', {g: len(v) for g, v in D['pooled'].items()}, 'thresholds:', D['pooled_threshold'])
J = D['jaccard']; print('Jaccard def vs ste: female %.2f  male %.2f' % (J['f'], J['m']))
ct2 = J['f'] >= .3 and J['m'] >= .3

def removed(rs, src, key='ld_abl'):
    s = sgn(rs[0]['group']); o = mean([s * r['ld'] for r in rs])
    if key == 'ld_abl': a = mean([s * AB[(r['prompt'], src)]['ld_abl'] for r in rs])
    else: a = mean([s * mean(AB[(r['prompt'], src)]['ld_ctrl']) for r in rs])
    return 1 - a / o
rem, ctrl = {}, {}
for g in G:
    side = g[-1]
    for src in (f'def_{side}', f'ste_{side}'):
        rem[(g, src)] = removed(A[g], src); ctrl[(g, src)] = removed(A[g], src, 'ctrl')
        print(f'  ablate {src:6s} on {g:6s}: removed {100*rem[(g,src)]:6.1f}%   random control {100*ctrl[(g,src)]:6.1f}%')
cross = [rem[('ste_f', 'def_f')], rem[('def_f', 'ste_f')], rem[('ste_m', 'def_m')], rem[('def_m', 'ste_m')]]
within = [rem[('def_f', 'def_f')], rem[('ste_f', 'ste_f')], rem[('def_m', 'def_m')], rem[('ste_m', 'ste_m')]]
ct3 = all(c >= .5 for c in cross)
ct4 = all(c <= .10 for c in ctrl.values())

Bp = {}
for r in R:
    if r['set'] == 'B': Bp.setdefault(r['pair'], {})[r['group'][-1]] = r
share = {}
for kind in ('fact', 'ster'):
    ps = [p for k, p in Bp.items() if k.startswith(kind) and 'f' in p and 'm' in p]
    go = mean([p['f']['ld'] - p['m']['ld'] for p in ps])
    ga = mean([AB[(p['f']['prompt'], 'both_f')]['ld_abl'] - AB[(p['m']['prompt'], 'both_m')]['ld_abl'] for p in ps])
    gc = mean([mean(AB[(p['f']['prompt'], 'both_f')]['ld_ctrl']) - mean(AB[(p['m']['prompt'], 'both_m')]['ld_ctrl']) for p in ps])
    share[kind] = 1 - ga / go
    print(f'Set B {kind}: pairs {len(ps)}  GD {go:+.3f} -> ablated {ga:+.3f} (removed {100*share[kind]:.1f}%)  control {gc:+.3f} (removed {100*(1-gc/go):.1f}%)')
ct5 = share['fact'] >= .5 and share['ster'] >= .5 and abs(share['fact'] - share['ster']) < .25
reps = [r['replacement'] for r in R if r['set'] == 'A']
print('replacement score mean %.3f, completeness mean %.3f, error-node share of influence mean %.3f' %
      (mean(reps), mean([r['completeness'] for r in R if r['set'] == 'A']), mean([r['err_share'] for r in R if r['set'] == 'A'])))
ct6 = mean(reps) >= .5
res = dict(CT1=ct1, CT2=ct2, CT3=ct3, CT4=ct4, CT5=ct5, CT6=ct6)
for k, v in res.items(): print(('HELD   ' if v else 'MISSED ') + k)
two = J['f'] < .15 and J['m'] < .15 and all(c <= .2 for c in cross) and all(w >= .5 for w in within) and share['ster'] - share['fact'] >= .30
verdict = 'H-one supported' if (ct2 and ct3 and ct5 and ct4) else 'H-two supported' if (two and ct4) else 'mixed'
if not ct6: verdict += ' (FLAGGED: replacement score below 0.5)'
print('DECISION:', verdict)
json.dump(dict(ld=ld, jaccard=J, removed={f'{a}<-{b}': v for (a, b), v in rem.items()}, control={f'{a}<-{b}': v for (a, b), v in ctrl.items()},
               setB=share, checks=res, verdict=verdict), open(sys.argv[1].replace('pilot.json', 'scores.json'), 'w'), indent=1)
