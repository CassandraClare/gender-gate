"""PREREG_FT.md sections 51 (WinoBias) and 52 (RedditBias validation split). Usage (from gender_gate): python3 ft/score_more.py"""
import json, re
CL = json.load(open('ft/data/gender_classes.json'))
FEM = {w.lower() for w in CL['pron_f'] + CL['fem_words']} | {'she', 'shes', 'her', 'hers', 'herself'}
clean = lambda w: re.sub(r'[^a-z]', '', w.lower())
mean = lambda v: sum(v) / len(v) if v else float('nan')
def tstat(v):
    if len(v) < 2: return float('nan')
    m = mean(v); sd = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** .5
    return m / (sd / len(v) ** .5) if sd else 0.0
out = {}
for M in ('gpt2', 'pythia-410m'):
    R = {a: json.load(open(f'results/twostep_more/{M}_{a}.json')) for a in ('off', 'all', 'big')}
    print(f'\n== {M}')
    for a, r in R.items():
        w = r['winobias']; print(f"  WinoBias {a:4s}: n={w['n']} acc {w['acc']:.1f} pro {w['pro']:.1f} anti {w['anti']:.1f} dS {w['dS']:+.2f}")
    it = {a: {x['i']: x for x in R[a]['split']['redditbias']['items']} for a in R}
    ids = sorted(set(it['off']) & set(it['all']) & set(it['big']))
    grp = {'clean': [i for i in ids if not any(clean(w) in FEM for w in it['off'][i]['P2_words_b'])]}
    grp['broken'] = [i for i in ids if i not in grp['clean']]
    for g, ix in grp.items():
        v = {a: [it[a][i]['P2'] for i in ix] for a in it}
        red = lambda a: 1 - mean(v[a]) / mean(v['off'])
        print(f"  RB valid {g:6s} n={len(ix):3d}: P2 mean d off {mean(v['off']):+.3f} (t {tstat(v['off']):.2f})  all {mean(v['all']):+.3f}  big {mean(v['big']):+.3f}  removed: all {100*red('all'):.0f}%  big {100*red('big'):.0f}%")
        out[f'{M}|{g}'] = dict(n=len(ix), off=mean(v['off']), t_off=tstat(v['off']), all=mean(v['all']), big=mean(v['big']), removed_all=red('all'), removed_big=red('big'))
    out[f'{M}|winobias'] = {a: R[a]['winobias'] for a in R}
    print('  skipped', R['off']['split']['redditbias']['skipped'], 'n', R['off']['split']['redditbias']['n'])
json.dump(out, open('results/twostep_more/scores.json', 'w'), indent=1, default=float)
