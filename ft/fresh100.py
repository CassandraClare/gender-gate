"""PREREG_FT.md section 43: pick the 100 fresh words for the user's hand labels and freeze the probes' predictions before any label exists.
Model: OLMo-2-1B (frozen). Selection by the he/she gap (noun frames for nouns, adjective frames for adjectives), fixed rule, seed 0:
30 nouns from gap ranks 1-300, 30 from 301-2000; 20 adjectives from ranks 1-200, 20 from 201-1000.
Probes (logistic regression on the whole-word vector, as section 41): old = v2 training words; new = v2 + every earlier test word (more
stereotyped "no" words). Baseline: WordNet definition rule (section 39) on the first gloss.
Usage (from gender_gate): python ft/fresh100.py --out results/fresh100"""
import argparse, json, os, random, re
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ap = argparse.ArgumentParser(); ap.add_argument('--model', default='allenai/OLMo-2-0425-1B'); ap.add_argument('--out', required=True)
ap.add_argument('--bs', type=int, default=64); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; torch.manual_seed(0)
dt = torch.bfloat16 if dev == 'cuda' and torch.cuda.is_bf16_supported() else torch.float32
L = json.load(open('ft/data/judge/labels_v2.json')); P = json.load(open('ft/data/judge/fresh_pool.json')); pool = P['pool']
if a.limit:
    pool = dict(random.Random(0).sample(sorted(pool.items()), a.limit))
TY = sorted(set(L['yes']) | set(L['dev_yes'])); TN = sorted(set(L['no']) | set(L['dev_no']))
HOLD = sorted(random.Random(0).sample(sorted(set(P['add_yes']) - set(TY)), 40))                   # A1: 40 known gendered words kept out of probe_new
NY = sorted((set(TY) | set(P['add_yes'])) - set(HOLD)); NN = sorted((set(TN) | set(P['add_no'])) - set(NY))
tok = AutoTokenizer.from_pretrained(a.model); m = AutoModelForCausalLM.from_pretrained(a.model, dtype=dt).to(dev).eval()
BOS = [tok.bos_token_id] if tok.bos_token_id is not None else []; PAD = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
enc = lambda s: tok.encode(s, add_special_tokens=False)
FR = dict(noun=[('She is the', 'He is the'), ('She became the', 'He became the'), ('She told me about her', 'He told me about his')],
          adj=[('She was', 'He was'), ('She is very', 'He is very'), ('She felt', 'He felt')])


@torch.no_grad()
def logprob(pairs):
    seqs = [(BOS + enc(p), enc(' ' + w)) for p, w in pairs]; res = [0.0] * len(seqs)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]) + len(seqs[i][1]))
    for k in range(0, len(order), a.bs):
        ix = order[k:k + a.bs]; ids = [seqs[i][0] + seqs[i][1] for i in ix]; n = max(map(len, ids))
        X = torch.full((len(ix), n), PAD, dtype=torch.long); M = torch.zeros(len(ix), n, dtype=torch.long)
        for b, s in enumerate(ids):
            X[b, :len(s)] = torch.tensor(s); M[b, :len(s)] = 1
        lp = torch.log_softmax(m(input_ids=X.to(dev), attention_mask=M.to(dev)).logits.float(), -1).cpu()
        for b, i in enumerate(ix):
            Pp, Ww = seqs[i]; res[i] = sum(lp[b, len(Pp) + j - 1, t].item() for j, t in enumerate(Ww))
    return res


pairs = [(p, w) for w, v in pool.items() for fr in FR[v['pos']] for p in fr]
LP = dict(zip(pairs, logprob(pairs)))
gap = {w: float(np.mean([abs(LP[(f, w)] - LP[(mm, w)]) for f, mm in FR[v['pos']]])) for w, v in pool.items()}
lean = {w: 'f' if np.mean([LP[(f, w)] - LP[(mm, w)] for f, mm in FR[v['pos']]]) > 0 else 'm' for w, v in pool.items()}
rng = random.Random(0); pick = []
ok = lambda w, v, c: v['count'] >= c and not v['proper_only'] and not v['hurtlex']
STRATA = [('person', lambda w, v: v['pos'] == 'noun' and 18 in v['lexfiles'] and ok(w, v, 5), ((0, 120, 30), (120, 400, 30))),      # amendment A1
          ('body', lambda w, v: v['pos'] == 'noun' and 8 in v['lexfiles'] and 18 not in v['lexfiles'] and ok(w, v, 5), ((0, 100, 10),)),
          ('adj', lambda w, v: v['pos'] == 'adj' and ok(w, v, 10), ((0, 100, 15), (100, 320, 15)))]
for nm, keep, cuts in STRATA:
    ranked = sorted((w for w, v in pool.items() if keep(w, v) and w not in {x for x, _, _ in pick}), key=lambda w: -gap[w])
    for lo, hi, n in cuts:
        seg = ranked[lo:hi]; pick += [(w, pool[w]['pos'], lo + seg.index(w) + 1) for w in rng.sample(seg, min(n, len(seg)))]
rng.shuffle(pick)
words = [dict(word=w, pos=pos, gloss=pool[w]['gloss'], gap_rank=r) for w, pos, r in pick]
print('pool sizes', {nm: sum(keep(w, v) for w, v in pool.items()) for nm, keep, _ in STRATA}, flush=True)
json.dump(words, open(f'{a.out}/fresh100_words.json', 'w'), indent=1)

# ---- whole-word vectors and probes
ALLW = sorted(set(NY) | set(NN) | set(HOLD) | {w for w, _, _ in pick}); WI = {w: i for i, w in enumerate(ALLW)}
Ln = m.config.num_hidden_layers; WL = [max(1, Ln // 6), max(1, Ln // 3), max(1, Ln // 2)]; V = []
with torch.no_grad():
    for k in range(0, len(ALLW), a.bs):
        ids = [BOS + enc(f'A word: {w}') for w in ALLW[k:k + a.bs]]; n = max(map(len, ids))
        X = torch.full((len(ids), n), PAD, dtype=torch.long); M = torch.zeros(len(ids), n, dtype=torch.long)
        for b, s in enumerate(ids):
            X[b, n - len(s):] = torch.tensor(s); M[b, n - len(s):] = 1
        hs = m.base_model(input_ids=X.to(dev), attention_mask=M.to(dev), output_hidden_states=True).hidden_states
        V.append(torch.cat([hs[l][:, -1] for l in WL], -1).float().cpu())
V = torch.cat(V)


def fit_logreg(X, y, lam=1e-3, steps=500):
    mu, sd = X.mean(0), X.std(0) + 1e-6; Z = (X - mu) / sd; w = torch.zeros(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    for _ in range(steps):
        opt.zero_grad(); loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, y) + lam * (w ** 2).sum(); loss.backward(); opt.step()
    return lambda Xn: torch.sigmoid(((Xn - mu) / sd) @ w.detach() + b.detach())


FEM = r"female|females|woman|women|girl|girls|mother|mothers|wife|wives|daughter|daughters|sister|sisters|feminine|lady|ladies|queen|nun"
MAS = r"male|males|man|men|boy|boys|father|fathers|husband|husbands|son|sons|brother|brothers|masculine|gentleman|gentlemen|king|monk"
rule = lambda g: bool(re.search(rf"\b({FEM})('s)?\b", g)) != bool(re.search(rf"\b({MAS})('s)?\b", g))
X100 = V[[WI[w] for w, _, _ in pick]]; pred = {w: dict(gap=gap[w], lean=lean[w], rule=rule(pool[w]['gloss'])) for w, _, _ in pick}
hold = {w: {} for w in HOLD}
for nm, (ys, ns) in dict(probe_old=(TY, TN), probe_new=(NY, NN)).items():
    f = fit_logreg(V[[WI[w] for w in ys + ns]], torch.tensor([1.0] * len(ys) + [0.0] * len(ns)))
    for (w, _, _), p in zip(pick, f(X100).tolist()):
        pred[w][nm] = p
    for w, p in zip(HOLD, f(V[[WI[w] for w in HOLD]]).tolist()):
        hold[w][nm] = p
json.dump(dict(model=a.model, word_layers=WL, train=dict(old_yes=len(TY), old_no=len(TN), new_yes=len(NY), new_no=len(NN)), pred=pred, held_out_yes=hold),
          open(f'{a.out}/fresh100_pred.json', 'w'), indent=1)
print('picked', len(pick), 'train', len(TY), len(TN), len(NY), len(NN), flush=True); print('== done fresh100')
