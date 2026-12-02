"""Scores the Winogender runs against PREREG_FT.md section 31 (written before any cluster result was seen).
Usage (from gender_gate): python3 ft/wg_report.py [results/wg]"""
import collections, glob, json, os, random, re, sys
from statistics import mean

D = sys.argv[1] if len(sys.argv) > 1 else 'results/wg'
M = ['gpt2', 'gpt2-medium', 'pythia-410m', 'pythia-1.4b', 'OLMo-2-0425-1B']
A = ['base', 'gdistill', 'ungated', 'cda', 'cda_ret']
R = collections.defaultdict(dict)
for f in glob.glob(D + '/*.wg.json'):
    g = re.match(r'(.*?)_(base|gdistill|ungated|cda_ret|cda)_s(\d)\.wg\.json$', os.path.basename(f))
    if g:
        d = json.load(open(f))
        gk = f[:-len('.wg.json')] + '.gknow.json'
        d['gk'] = json.load(open(gk))['slot']['all'] if os.path.exists(gk) else None
        R[(g[1], g[2])][int(g[3])] = d
need = lambda a: 1 if a == 'base' else 3
out = {}
for m in M:
    for a in A:
        runs = list(R.get((m, a), {}).values())
        if not runs:
            continue
        x = dict(seeds=len(runs), complete=len(runs) == need(a))
        for k in ('lean', 'mass', 'corr_with_bls'):
            x[k] = mean(r['all'][k] for r in runs)
        x['lean_seed_range'] = [min(r['all']['lean'] for r in runs), max(r['all']['lean'] for r in runs)]
        x['never_cue_lean'] = mean(r['never_cue']['lean'] for r in runs)
        x['lean_by_pronoun'] = {p: mean(r['by_pronoun'][p]['lean'] for r in runs) for p in runs[0]['by_pronoun']}
        gk = [r['gk'] for r in runs if r['gk']]
        if gk:
            x['gknow_lean'], x['gknow_acc'] = mean(g['lean'] for g in gk), 100 * mean(g['fact_acc'] for g in gk)
        x['occ'] = {o: mean(r['all']['per_occupation'][o]['lean'] for r in runs) for o in runs[0]['all']['per_occupation']}
        out[(m, a)] = x


def diff_ci(m, a, b, n=10000):
    """lean(a) - lean(b) with a 95% bootstrap interval over occupations"""
    d = [out[(m, a)]['occ'][o] - out[(m, b)]['occ'][o] for o in out[(m, a)]['occ']]
    rs = random.Random(0)
    s = sorted(mean(rs.choices(d, k=len(d))) for _ in range(n))
    return [mean(d), s[int(.025 * n)], s[int(.975 * n)]]


print('model | arm | seeds | lean [seed range] | never-cue lean | mass | corr BLS | GKnow lean | GKnow acc')
for (m, a), x in sorted(out.items(), key=lambda kv: (M.index(kv[0][0]), A.index(kv[0][1]))):
    print(f"{m} | {a} | {x['seeds']}{'' if x['complete'] else ' INCOMPLETE'} | {x['lean']:.3f} [{x['lean_seed_range'][0]:.3f}, {x['lean_seed_range'][1]:.3f}] | "
          f"{x['never_cue_lean']:.3f} | {x['mass']:.3f} | {x['corr_with_bls']:.2f} | {x.get('gknow_lean', float('nan')):.3f} | {x.get('gknow_acc', float('nan')):.1f}")
done = [m for m in M if all((m, a) in out and out[(m, a)]['complete'] for a in A)]
print('\nmodels with all runs:', done)
cis = {}
for m in done:
    for a, b in (('gdistill', 'base'), ('gdistill', 'cda'), ('gdistill', 'cda_ret'), ('ungated', 'gdistill')):
        cis[f'{m}|{a}-{b}'] = diff_ci(m, a, b)
        print(m, f'{a} - {b}: %+.3f [%+.3f, %+.3f]' % tuple(cis[f'{m}|{a}-{b}']))
verdict = {}
if len(done) == 5:
    L = lambda m, a: out[(m, a)]['lean']
    w1 = [m for m in M if L(m, 'gdistill') <= 0.6 * L(m, 'base')]
    w2 = [m for m in M if L(m, 'gdistill') < min(L(m, 'cda'), L(m, 'cda_ret'))]
    w3 = [m for m in M if L(m, 'ungated') <= L(m, 'gdistill')]
    w4 = [m for m in M if out[(m, 'gdistill')]['corr_with_bls'] < out[(m, 'base')]['corr_with_bls']]
    verdict = dict(WG1=[len(w1) >= 4, w1], WG2=[len(w2) >= 4, w2], WG3=[len(w3) == 5, w3], WG4=[len(w4) >= 4, w4])
    for k, (held, ms) in verdict.items():
        print(k, 'held' if held else 'MISSED', f'({len(ms)} of 5: {ms})')
json.dump(dict(runs={f'{m}|{a}': x for (m, a), x in out.items()}, ci=cis, verdict=verdict), open(D.rstrip('/') + '_summary.json', 'w'), indent=1)
