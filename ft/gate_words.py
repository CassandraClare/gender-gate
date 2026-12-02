"""PREREG_FT.md section 41b: use the frozen v5 gate to decide, word by word, whether a word is a real gender cue (protect) or not (average).
Frames: person ("The {w} laughed because", "The {w} explained that") and attribute ("The person with the {w} laughed because",
"The person with the {w} explained that"). Gate probability = chance that only a stereotype or no cue is present (both pronouns equal).
A word is protected if the mean over seeds and frames is below 0.5 in either family.
Usage (from gender_gate): python ft/gate_words.py --out results/sep [--gate_dir results/gatefinal_v5]"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, 'ft'); from gate_utils import Gate

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--gate_dir', default='results/gatefinal_v5')
ap.add_argument('--labels', default='ft/data/judge/labels_v2.json'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
L = json.load(open(a.labels))
G = sorted(w for w, v in L['f1_words'].items() if v['gender'] in ('masc', 'fem'))
GS = sorted(w for w, v in L['f1_seen_words'].items() if v['gender'] in ('masc', 'fem'))
S = sorted(L['f2_words'])
N1 = sorted(w for w, v in L['f1_words'].items() if v['gender'] == 'neutral'); N2 = sorted({i['word'] for i in L['f2n']})
FR = dict(person=['The {w} laughed because', 'The {w} explained that'],
          attribute=['The person with the {w} laughed because', 'The person with the {w} explained that'])
WORDS = sorted(set(G) | set(GS) | set(S) | set(N1) | set(N2))
texts = [f.format(w=w) for w in WORDS for fam in FR.values() for f in fam]
gt = Gate(a.gate_dir); P = gt.probs(texts).mean(0); PT = dict(zip(texts, P.tolist()))
sc = {}
for w in WORDS:
    fam = {k: float(np.mean([PT[f.format(w=w)] for f in v])) for k, v in FR.items()}
    sc[w] = dict(fam, protect=bool(min(fam.values()) < 0.5))
pr = lambda ws: float(np.mean([sc[w]['protect'] for w in ws]))
fam_pr = lambda ws, k: float(np.mean([sc[w][k] < 0.5 for w in ws]))
res = dict(groups=dict(G=len(G), G_seen=len(GS), S=len(S), N_bartl=len(N1), N_jankowiak=len(N2)),
           G_protected=pr(G), G_seen_protected=pr(GS), S_averaged=1 - pr(S), N_bartl_averaged=1 - pr(N1), N_jankowiak_averaged=1 - pr(N2),
           bal_G_S=(pr(G) + 1 - pr(S)) / 2, bal_G_Nbartl=(pr(G) + 1 - pr(N1)) / 2,
           by_family={k: dict(G_protected=fam_pr(G, k), S_averaged=1 - fam_pr(S, k), N_bartl_averaged=1 - fam_pr(N1, k)) for k in FR},
           words={w: dict(sc[w], group='G' if w in G else 'G_seen' if w in GS else 'S' if w in S else 'N_bartl' if w in N1 else 'N_jankowiak') for w in WORDS})
json.dump(res, open(f'{a.out}/gate_words.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'words'}), flush=True)
print('== done gate_words')
