"""Score every LM-training prefix with the frozen gate (mean of 3 seeds) and save the probabilities, aligned with ft/data/lm_train.json."""
import json, sys, argparse, numpy as np
sys.path.insert(0,'ft'); from gate_utils import Gate
ap=argparse.ArgumentParser(); ap.add_argument('--gate_dir',default='results/gatefinal_v5'); ap.add_argument('--data',default='ft/data/lm_train.json'); ap.add_argument('--out',default='ft/data/lm_train_flags.json'); ap.add_argument('--limit',type=int,default=0)
a=ap.parse_args(); rows=json.load(open(a.data)); rows=rows[:a.limit] if a.limit else rows
G=Gate(a.gate_dir); P=G.probs([r['prefix'] for r in rows]); p=P.mean(0)
json.dump([float(x) for x in p],open(a.out,'w'))
import collections; agg=collections.defaultdict(list)
for r,x in zip(rows,p): agg[r['kind']].append(x>0.5)
for k,v in sorted(agg.items()): print(f'{k:16s} n={len(v):5d} flagged={np.mean(v):.3f}')
