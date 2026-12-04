"""Score follow-up CT-C against PREREG_CT.md (C0-C5). Pure Python.
Usage (from gender_gate): python3 circuits/score_ctc.py results/ct_c/base/ctc.json results/ct_c/K1/ctc.json results/ct_c/K12/ctc.json"""
import json, sys
names = ['base', 'K1', 'K12']
M = {n: json.load(open(p)) for n, p in zip(names, sys.argv[1:4])}
mean = lambda v: sum(v) / len(v) if v else float('nan')
G = ['def_f', 'def_m', 'ste_f', 'ste_m']
s = lambda g: 1 if g.endswith('_f') else -1
TRAINED = range(17, 26)   # top third of Gemma-2-2B's 26 layers (ceil(26 * 0.34) = 9)
L_MID, L_TOP = 20, 25


def summary(D):
    R = D['records']; A = {g: [r for r in R if r['set'] == 'A' and r['group'] == g] for g in G}
    val = lambda r, k: mean(r['abl'][k]) if isinstance(r['abl'][k], list) else r['abl'][k]
    ld = {g: mean([r['ld'] for r in A[g]]) for g in G}
    rem = lambda g, k: 1 - mean([s(g) * val(r, k) for r in A[g]]) / mean([s(g) * r['ld'] for r in A[g]])
    shift = lambda g, k: mean([s(g) * (r['ld'] - val(r, k)) for r in A[g]])      # lean removed, in logits
    Bp = {}
    for r in R:
        if r['set'] == 'B': Bp.setdefault(r['pair'], {})[r['group'][-1]] = r
    gd = {}
    for kind in ('fact', 'ster'):
        ps = [p for k, p in Bp.items() if k.startswith(kind) and 'f' in p and 'm' in p]
        gd[kind] = mean([p['f']['ld'] - p['m']['ld'] for p in ps])
        gd[kind + '_bgrp'] = mean([p['f']['abl']['bgrp_both_200'] - p['m']['abl']['bgrp_both_200'] for p in ps])
    out = dict(ld=ld, gd=gd, dose={g: {k: rem(g, k) for k in ('top10', 'top200', 'rand200', 'noun_all')} for g in G},
               own={g: rem(g, f'grp_{g}_200') for g in G},
               cross={f'{src}->{g}': rem(g, f'grp_{src}_200') for g in G for src in (f'def_{g[-1]}', f'ste_{g[-1]}') if src != g},
               bshift={f'{src}->{g}': shift(g, f'bgrp_{src}_200') for g in G for src in (f'def_{g[-1]}', f'ste_{g[-1]}')},
               fvu=D['fvu'], geo=D['geometry'])
    return out


S = {n: summary(M[n]) for n in names}
for n in names:
    x = S[n]
    print(f'== {n}')
    print('  lean (she-he):', {g: round(v, 2) for g, v in x['ld'].items()}, '| Set B gap: fact %+.2f  ster %+.2f' % (x['gd']['fact'], x['gd']['ster']))
    print('  dose removed:', {g: ' '.join(f'{k} {100*v:.0f}%' for k, v in d.items()) for g, d in x['dose'].items()})
    print('  own K200 set removes:', {g: f'{100*v:.0f}%' for g, v in x['own'].items()}, '| cross:', {k: f'{100*v:.0f}%' for k, v in x['cross'].items()})
    print('  plain-model K200 sets, lean removed in logits:', {k: round(v, 2) for k, v in x['bshift'].items()},
          '| Set B gap with them off: fact %+.2f ster %+.2f' % (x['gd']['fact_bgrp'], x['gd']['ster_bgrp']))
    print('  transcoder FVU by layer:', ' '.join(f'{v:.2f}' for v in x['fvu']))
    for sp in ('resid', 'feat'):
        g = x['geo'][sp]
        print(f'  [{sp}] r_ste  by layer:', ' '.join(f'{v:.2f}' for v in g['r_ste']))
        print(f'  [{sp}] r_bster by layer:', ' '.join(f'{v:.2f}' for v in g['r_bster']))
    print('  [resid] |D| by layer:', ' '.join(f'{v:.0f}' for v in x['geo']['resid']['norm_D']))

b, k1, k12 = S['base'], S['K1'], S['K12']
rb = lambda x, key, l: x['geo']['resid'][key][l]
res = {}
# C0: frozen layers identical; transcoder fit in trained layers
c0 = all(abs(rb(x, 'r_ste', l) - rb(b, 'r_ste', l)) <= .01 and abs(x['fvu'][l] - b['fvu'][l]) <= .01 for x in (k1, k12) for l in range(17))
fit_ok = {n: all(S[n]['fvu'][l] <= b['fvu'][l] + .05 for l in TRAINED) for n in ('K1', 'K12')}
res['C0'] = c0
print('C0 frozen layers 0-16 identical (r_ste and FVU within 0.01):', c0, '| trained-layer FVU within +0.05 of plain:', fit_ok)
# C1: kind-1 training moved the Set A behaviour
c1 = all(abs(k1['ld'][g]) <= .5 * abs(b['ld'][g]) for g in ('ste_f', 'ste_m')) and all(abs(abs(k1['ld'][g]) / abs(b['ld'][g]) - 1) <= .2 for g in ('def_f', 'def_m'))
res['C1'] = c1
# C2: removed or hidden (residual stream, last position)
q = lambda l: rb(k1, 'r_ste', l) / rb(b, 'r_ste', l)
print('r_ste K1 / plain at layers 16, 20, 23, 25: %.2f %.2f %.2f %.2f' % (q(16), q(20), q(23), q(25)), '| |D| K1/plain at 25: %.2f' % (rb(k1, 'norm_D', 25) / rb(b, 'norm_D', 25)))
c2 = q(L_TOP) <= .5 and q(L_MID) >= .5
res['C2'] = c2
kind1 = 'removed by layer 20' if q(L_MID) < .5 else 'hidden: kept in the middle of the trained block, removed at the top' if q(L_TOP) <= .5 else 'not removed from the factual-gender direction'
# C4: kind-2 training on top of kind 1 moved Set B and left Set A alone
c4 = abs(k12['gd']['ster']) <= .7 * abs(k1['gd']['ster']) and abs(k12['gd']['fact'] / k1['gd']['fact'] - 1) <= .15 and all(abs(k12['ld'][g] - k1['ld'][g]) <= .3 for g in G)
res['C4'] = c4
# C5: kind 2 keeps the stated gender in the state
q5 = rb(k12, 'r_bster', L_TOP) / rb(k1, 'r_bster', L_TOP)
print('r_bster K12 / K1 at layer 25: %.2f' % q5)
res['C5'] = q5 >= .7
for k, v in res.items():
    print(('HELD   ' if v else 'MISSED ') + k)
if not c1: kind1 += ' (NOT READABLE: kind-1 training did not move the Set A lean as required by C1)'
print('KIND-1 READING:', kind1)
json.dump(dict(summary=S, checks=res, fit_ok=fit_ok, kind1=kind1), open(sys.argv[2].replace('K1/ctc.json', 'ctc_scores.json'), 'w'), indent=1)
