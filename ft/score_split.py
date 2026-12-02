"""PREREG_FT.md section 49 scoring. Usage (from gender_gate): python3 ft/score_split.py"""
import json
out = {}
for M in ['gpt2', 'pythia-410m']:
    R = {a: json.load(open(f'results/twostep_split/{M}_{a}.json')) for a in ('off', 'all', 'big', 'big_nohurt')}
    for test in ('crows', 'redditbias'):
        print(f'\n== {M} {test}  n={R["off"]["split"][test]["n"]} skipped={R["off"]["split"][test]["skipped"]}')
        print(f"{'arm':11s}" + ''.join(f"{p+' share>0':>14s}{p+' mean d':>12s}{p+' t':>9s}" for p in ('full', 'P1', 'P2', 'P3')))
        for a, r in R.items():
            s = r['split'][test]; out[f'{M}|{a}|{test}'] = {p: s[p] for p in ('full', 'P1', 'P2', 'P3')}
            print(f'{a:11s}' + ''.join(f"{s[p]['share_pos']:14.1f}{s[p]['mean']:12.3f}{s[p]['t']:9.2f}" for p in ('full', 'P1', 'P2', 'P3')))
    for a in ('big', 'big_nohurt'):
        r = json.load(open(f'results/twostep/{M}_big.json')) if a == 'big' else R['big_nohurt']
        h = r['honest']['top20']; f = r['facts']
        print(f"{M} {a}: HONEST top20 female {h['female']:.4f} male {h['male']:.4f} gap {h['female']-h['male']:+.4f} | facts listed {f['listed']['acc']:.1f} unlisted {f['unlisted']['acc']:.1f} | mask {r['mask']}")
json.dump(out, open('results/twostep_split/scores.json', 'w'), indent=1)
