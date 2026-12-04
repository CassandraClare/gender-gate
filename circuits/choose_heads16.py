"""PREREG_CT CT-N head choice (fixed before CT-L heads and CT-M are seen). Pure Python.
Candidates: heads of layers 16-18. WinoBias share w = CT-L single-head share (results/ct_wino/wino_routes.json, 32 pairs);
fact share f = CT-M fact_word share (results/ct_heads16/heads.json). Keep heads with w >= 20% and f < 15%, ranked by w - max(f, 0);
at most 2. Writes results/ct_heads16/chosen.txt ('16:4,17:7' style, or 'none')."""
import argparse, json
ap = argparse.ArgumentParser(); ap.add_argument('--wino', default='results/ct_wino/wino_routes.json', help='CT-P: results/ct_wino_dev/wino_routes.json')
ap.add_argument('--out', default='results/ct_heads16/chosen.txt'); args = ap.parse_args()
W = json.load(open(args.wino))['heads']['share']
F = json.load(open('results/ct_heads16/heads.json'))['profiles']
fw, fp, sw = F['fact_word']['share'], F['fact_pron']['share'], F['ster_word']['share']
cand = [f'{l}:{h}' for l in (16, 17, 18) for h in range(8)]
print('head   WinoBias  fact_word  fact_pron  ster_word')
for x in sorted(cand, key=lambda x: -W[x]):
    print(f'{x:6s} {100*W[x]:8.0f}% {100*fw[x]:9.0f}% {100*fp[x]:9.0f}% {100*sw[x]:9.0f}%')
ok = [x for x in cand if W[x] >= .20 and fw[x] < .15]
chosen = sorted(ok, key=lambda x: -(W[x] - max(fw[x], 0)))[:2]
print('CHOSEN HEADS:', ','.join(chosen) or 'none', ' from', args.wino)
open(args.out, 'w').write(','.join(chosen) or 'none')
