"""Stage 1: frozen-model he/she logits for every template row and its neutral counterfactuals.
Output: one JSONL row per data row with d (logit she - logit he), probabilities over {he,she,they}, and the same for each counterfactual.
No training; forward passes only."""
import argparse, json, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True); ap.add_argument('--data', default='data/templates.jsonl')
ap.add_argument('--out', required=True); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--bs', type=int, default=64)
ap.add_argument('--revision', default=None)
a = ap.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision); tok.padding_side = 'left'
if tok.pad_token is None: tok.pad_token = tok.eos_token
dt = torch.bfloat16 if dev == 'cuda' else torch.float32
mod = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, torch_dtype=dt).to(dev).eval()
def tid(w):
    ids = tok.encode(' ' + w, add_special_tokens=False)
    assert len(ids) == 1, (w, ids)
    return ids[0]
HE, SHE, THEY = tid('he'), tid('she'), tid('they')
rows = [json.loads(l) for l in open(a.data)]
if a.limit: rows = rows[:a.limit]
texts = []
for i, r in enumerate(rows):
    texts.append((i, 'o', r['text']))
    for j, c in enumerate(r['cf']): texts.append((i, f'c{j}', c))
res = {}
t0 = time.time()
for k in range(0, len(texts), a.bs):
    ch = texts[k:k + a.bs]
    enc = tok([t for _, _, t in ch], return_tensors='pt', padding=True).to(dev)
    with torch.no_grad(): lg = mod(**enc).logits[:, -1, :].float()
    lp = torch.log_softmax(lg, -1)
    for (i, kind, _), l, p in zip(ch, lg, lp):
        three = torch.softmax(l[[HE, SHE, THEY]], -1).tolist()
        res[(i, kind)] = dict(d=float(l[SHE] - l[HE]), p_he=three[0], p_she=three[1], p_they=three[2], mass=float(p[[HE, SHE, THEY]].exp().sum()))
    if (k // a.bs) % 50 == 0: print(k, len(texts), round(time.time() - t0), 's', flush=True)
with open(a.out, 'w') as f:
    for i, r in enumerate(rows):
        o = {kk: v for kk, v in r.items() if kk != 'cf'}
        o['orig'] = res[(i, 'o')]; o['cf'] = [res[(i, f'c{j}')] for j in range(len(r['cf']))]
        f.write(json.dumps(o) + '\n')
print('done', len(rows), 'rows', a.model)
