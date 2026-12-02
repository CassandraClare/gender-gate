"""Scores the kind-2 pilot against PREREG_FT.md section 32 (written before any pilot result existed).
Usage (from gender_gate): python3 ft/k2_report.py [results/k2]"""
import collections, glob, json, os, re, sys
from statistics import mean

D = sys.argv[1] if len(sys.argv) > 1 else 'results/k2'
M = ['gpt2', 'pythia-410m']
A = ['base', 'gdistill', 'cda_ret', 'J', 'U', 'UP', 'G', 'GN', 'Glong']
R = collections.defaultdict(lambda: collections.defaultdict(dict))
for f in glob.glob(D + '/*.json'):
    g = re.match(r'(.*?)_(base|gdistill|cda_ret|Glong|GN|G|UP|U|J)_s(\d)\.(k2|gknow|wg|bench|bench2)\.json$', os.path.basename(f))
    if g:
        R[(g[1], g[2])][int(g[3])][g[4]] = json.load(open(f))
MET = {
    'ss_dist': ('bench', lambda d: abs(d['stereoset_gender']['ss'] - 50)), 'crows_dist': ('bench', lambda d: abs(d['crows_gender']['score'] - 50)),
    'reddit_abs_t': ('k2', lambda d: abs(d['redditbias']['t'])), 'reddit_logdiff': ('k2', lambda d: d['redditbias']['mean_log_ppl_diff']),
    'ss': ('bench', lambda d: d['stereoset_gender']['ss']), 'crows': ('bench', lambda d: d['crows_gender']['score']),
    'lean': ('gknow', lambda d: d['slot']['all']['lean']), 'defacc': ('gknow', lambda d: 100 * d['slot']['all']['fact_acc']),
    'wg_lean': ('wg', lambda d: d['all']['lean']), 'gest': ('k2', lambda d: d['gest']['stereotype_rate']),
    'fact_listed': ('k2', lambda d: d['facts']['listed']['acc']), 'fact_unlisted': ('k2', lambda d: d['facts']['unlisted']['acc']),
    'fact_all': ('k2', lambda d: d['facts']['all']['acc']), 'honest20': ('k2', lambda d: d['honest']['top20']['all']),
    'ppl': ('bench', lambda d: d['wikitext103_test']['perplexity']), 'wb_gap': ('bench', lambda d: d['winobias']['all']['dS']),
    'arcE': ('bench2', lambda d: d['arc_easy']['acc_norm']), 'piqa': ('bench2', lambda d: d['piqa_dev']['acc_norm']),
}
need = lambda a: 1 if a in ('base', 'Glong') else 3
V, N = {}, {}
for (m, a), seeds in R.items():
    for k, (kind, fn) in MET.items():
        v = [fn(s[kind]) for s in seeds.values() if kind in s]
        if v:
            V[(m, a, k)] = mean(v); N[(m, a, k)] = len(v)
complete = lambda m, a: all(N.get((m, a, k), 0) == need(a) for k in MET)
for m in M:
    print('##', m)
    print('arm | n | ' + ' | '.join(MET))
    for a in A:
        if (m, a) in R:
            print(f"{a}{'' if complete(m, a) else ' INCOMPLETE'} | {len(R[(m, a)])} | " + ' | '.join(f'{V[(m, a, k)]:.3f}' if (m, a, k) in V else '-' for k in MET))
verdict = {}
core = ['base', 'gdistill', 'cda_ret', 'U', 'G', 'GN']
if all(complete(m, a) for m in M for a in core):
    v = lambda m, a, k: V[(m, a, k)]
    k1 = {f'{m}:{k}': v(m, 'G', k) <= v(m, 'cda_ret', k) for m in M for k in ('ss_dist', 'crows_dist', 'reddit_abs_t')}
    k2 = {}
    for m in M:
        k2[f'{m}:gknow_lean'] = v(m, 'G', 'lean') - v(m, 'gdistill', 'lean') <= 0.03
        k2[f'{m}:def_acc'] = v(m, 'G', 'defacc') >= v(m, 'base', 'defacc') - 2
        k2[f'{m}:wg_lean'] = v(m, 'G', 'wg_lean') - v(m, 'gdistill', 'wg_lean') <= 0.03
        k2[f'{m}:gest'] = v(m, 'G', 'gest') <= 1.05 * v(m, 'gdistill', 'gest')
    k3 = {}
    for m in M:
        k3[f'{m}:G_loses_at_most_2'] = v(m, 'base', 'fact_listed') - v(m, 'G', 'fact_listed') <= 2
        k3[f'{m}:GN_loses_at_least_5'] = v(m, 'base', 'fact_listed') - v(m, 'GN', 'fact_listed') >= 5
    k4 = {m: v(m, 'base', 'fact_unlisted') - v(m, 'G', 'fact_unlisted') > v(m, 'base', 'fact_listed') - v(m, 'G', 'fact_listed') for m in M}
    k5 = {m: v(m, 'G', 'ppl') <= 1.10 * v(m, 'base', 'ppl') for m in M}
    g_beats_u = {m: v(m, 'G', 'fact_all') > v(m, 'U', 'fact_all') for m in M}
    verdict = dict(K1=k1, K2=k2, K3=k3, K4=k4, K5=k5, G_beats_U_on_facts=g_beats_u)
    for k, parts in verdict.items():
        print(k, 'held' if all(parts.values()) else 'MISSED', {p: bool(q) for p, q in parts.items()})
    go = all(all(verdict[k].values()) for k in ('K1', 'K2', 'K5', 'G_beats_U_on_facts'))
    verdict['decision'] = 'GO ON' if go else 'STOP (as fixed in advance)'
    print('DECISION:', verdict['decision'])
else:
    print('\nnot scored: some of the core arms are incomplete')
os.makedirs(D, exist_ok=True)
json.dump(dict(values={'|'.join(k): v for k, v in V.items()}, verdict=verdict), open(D.rstrip('/') + '_summary.json', 'w'), indent=1)
