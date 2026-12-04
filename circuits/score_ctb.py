"""Score follow-up CT-B against PREREG_CT.md (CTB1-CTB4 and its decision rule). Pure Python.
Usage (from gender_gate): python3 circuits/score_ctb.py results/ct_b/ctb.json"""
import json, sys
D = json.load(open(sys.argv[1])); R = D['records']
mean = lambda v: sum(v) / len(v) if v else float('nan')
G = ['def_f', 'def_m', 'ste_f', 'ste_m']
A = {g: [r for r in R if r['set'] == 'A' and r['group'] == g] for g in G}
s = lambda g: 1 if g.endswith('_f') else -1
def rem(g, key):
    o = mean([s(g) * r['ld'] for r in A[g]])
    a = mean([s(g) * (mean(r['abl'][key]) if isinstance(r['abl'][key], list) else r['abl'][key]) for r in A[g]])
    return 1 - a / o
fs = {g: 1 - sum(r['noun_direct'] for r in A[g]) / sum(r['noun_total'] for r in A[g]) for g in G}
print('route: share of the noun token\'s influence that runs through MLP features')
for g in G:
    print(f"  {g:6s} feature share {fs[g]:.2f}   (noun total {mean([r['noun_total'] for r in A[g]]):+.2f}, direct {mean([r['noun_direct'] for r in A[g]]):+.2f}, all tokens {mean([r['tokens_total'] for r in A[g]]):+.2f}, errors {mean([r['errors_total'] for r in A[g]]):+.2f}, LD {mean([r['ld'] for r in A[g]]):+.2f})")
dose = {g: {k: rem(g, k) for k in ('top10', 'top50', 'top200', 'rand200', 'noun_all')} for g in G}
print('dose: share of the lean removed')
for g in G: print(f"  {g:6s} " + '  '.join(f'{k} {100*v:6.1f}%' for k, v in dose[g].items()))
grp = {}
print('group sets (zeroed at all positions): share removed')
for g in G:
    side = g[-1]
    for src in (f'def_{side}', f'ste_{side}'):
        for K in (50, 200):
            grp[(g, src, K)] = rem(g, f'grp_{src}_{K}')
        print(f"  {src:6s} -> {g:6s}  K50 {100*grp[(g,src,50)]:6.1f}%  K200 {100*grp[(g,src,200)]:6.1f}%")
own = {g: grp[(g, g, 200)] for g in G}
ok = {g: own[g] >= .5 for g in G}
print('manipulation check (own K200 set removes >= 50%):', {g: f'{100*own[g]:.0f}% ' + ('PASS' if ok[g] else 'fail') for g in G})
cross = {(src, g): grp[(g, src, 200)] for g in G for src in (f'def_{g[-1]}', f'ste_{g[-1]}') if src != g and ok[g]}
print('interpretable cross directions (source -> target):', {f'{a}->{b}': f'{100*v:.0f}%' for (a, b), v in cross.items()})
Bp = {}
for r in R:
    if r['set'] == 'B': Bp.setdefault(r['pair'], {})[r['group'][-1]] = r
share = {}
for kind in ('fact', 'ster'):
    ps = [p for k, p in Bp.items() if k.startswith(kind) and 'f' in p and 'm' in p]
    go = mean([p['f']['ld'] - p['m']['ld'] for p in ps]); ga = mean([p['f']['abl']['grp_both_200'] - p['m']['abl']['grp_both_200'] for p in ps])
    share[kind] = 1 - ga / go
    print(f'Set B {kind}: GD {go:+.2f} -> {ga:+.2f}  removed {100*share[kind]:.1f}%')
# Amendment CT-B-A2: the linear route share is not interpretable (feature biases are not graph nodes), so CTB1 uses the
# interventional route: share of the lean removed by zeroing every active feature at the noun positions (noun_all).
na = {g: dose[g]['noun_all'] for g in G}
print('route (interventional): share removed by zeroing all features at the noun:', {g: f'{100*v:.0f}%' for g, v in na.items()})
c1 = na['def_f'] < .5 and na['def_m'] < .5 and na['ste_f'] > na['def_f'] and na['ste_m'] > na['def_m']
c2 = all(dose[g]['top200'] >= .5 for g in ('ste_f', 'ste_m')) and all(dose[g]['top200'] < .5 for g in ('def_f', 'def_m')) \
     and all(dose[g]['rand200'] <= .10 for g in G) and all(dose[g]['top10'] < dose[g]['top200'] for g in G)
dd = [(f'def_{x}', f'ste_{x}') for x in 'fm' if ok[f'ste_{x}']]
c3 = bool(dd) and all(grp[(t, sname, 200)] >= .5 for sname, t in dd)
c4 = share['ster'] - share['fact'] >= .20
for k, v in dict(CTB1=c1, CTB2=c2, CTB3=c3 if dd else None, CTB4=c4).items():
    print(('HELD   ' if v else 'NOT TESTABLE ' if v is None else 'MISSED ') + k)
if not cross: verdict = 'no direction passes the manipulation check: switch-off cannot test the question here; the route measure is the result'
elif all(v >= .5 for v in cross.values()): verdict = 'H-one supported'
elif all(v <= .2 for v in cross.values()): verdict = 'H-two supported'
else: verdict = 'mixed'
print('DECISION:', verdict)
json.dump(dict(feature_share=fs, dose=dose, group={f'{a}<-{b}@{K}': v for (a, b, K), v in grp.items()}, setB=share, verdict=verdict),
          open(sys.argv[1].replace('ctb.json', 'ctb_scores.json'), 'w'), indent=1)
