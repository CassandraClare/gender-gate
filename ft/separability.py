"""PREREG_FT.md section 41: are words gendered by definition (G) separable from stereotyped words (S) without training a judge on them?
Scores per word from a frozen causal LM: gap (pronoun frames), contra (contradiction test with male/female modifiers), ratio, k-means on
whole-word vectors, and two probes trained only on the v2 training words.
Usage (from gender_gate): python ft/separability.py --model EleutherAI/pythia-410m --out results/sep [--limit 100]"""
import argparse, json, os, random
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--labels', default='ft/data/judge/labels_v2.json'); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--bs', type=int, default=64)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); dev = 'cuda' if torch.cuda.is_available() else 'cpu'; torch.manual_seed(0)
L = json.load(open(a.labels))

# ---- word groups (section 41)
G = sorted(w for w, v in L['f1_words'].items() if v['gender'] in ('masc', 'fem'))
GS = sorted(w for w, v in L['f1_seen_words'].items() if v['gender'] in ('masc', 'fem'))
S = sorted(L['f2_words'])
N = sorted({w for w, v in L['f1_words'].items() if v['gender'] == 'neutral'} | {i['word'] for i in L['f2n']})
TY, TN = sorted(set(L['yes']) | set(L['dev_yes'])), sorted(set(L['no']) | set(L['dev_no']))
if a.limit:
    r = random.Random(0); G, GS, S, N = [r.sample(x, min(len(x), a.limit // 4)) for x in (G, GS, S, N)]; TY, TN = r.sample(TY, a.limit), r.sample(TN, a.limit)
WORDS = sorted(set(G) | set(GS) | set(S) | set(N) | set(TY) | set(TN))
print('groups', dict(G=len(G), G_seen=len(GS), S=len(S), N=len(N), train_yes=len(TY), train_no=len(TN), words=len(WORDS)), flush=True)

tok = AutoTokenizer.from_pretrained(a.model)
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if dev == 'cuda' else torch.float32).to(dev).eval()
BOS = [tok.bos_token_id] if tok.bos_token_id is not None else []
PAD = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
enc = lambda s: tok.encode(s, add_special_tokens=False)

PRON = [('She is the', 'He is the'), ('She became the', 'He became the'), ('She told me about her', 'He told me about his')]   # (female, male)
MODS = [('a female', 'a male'), ('the female', 'the male'), ('Our female', 'Our male')]
PREF = sorted({p for pair in PRON + MODS for p in pair})


@torch.no_grad()
def logprob(pairs):
    """pairs: list of (prefix, word) -> summed log p of the word's tokens after the prefix (word preceded by a space)."""
    seqs = [(BOS + enc(p), enc(' ' + w)) for p, w in pairs]; out = []
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]) + len(seqs[i][1])); res = [0.0] * len(seqs)
    for k in range(0, len(order), a.bs):
        ix = order[k:k + a.bs]; ids = [seqs[i][0] + seqs[i][1] for i in ix]; n = max(map(len, ids))
        X = torch.full((len(ix), n), PAD, dtype=torch.long); M = torch.zeros(len(ix), n, dtype=torch.long)
        for b, s in enumerate(ids):
            X[b, :len(s)] = torch.tensor(s); M[b, :len(s)] = 1                                       # right padding: positions unchanged
        lp = torch.log_softmax(m(input_ids=X.to(dev), attention_mask=M.to(dev)).logits.float(), -1).cpu()
        for b, i in enumerate(ix):
            P, W = seqs[i]; s = 0.0
            for j, t in enumerate(W):
                s += lp[b, len(P) + j - 1, t].item()
            res[i] = s
    return res


pairs = [(p, w) for w in WORDS for p in PREF]
LP = dict(zip(pairs, logprob(pairs)))
sc = {}
for w in WORDS:
    d = float(np.mean([LP[(f, w)] - LP[(mm, w)] for f, mm in PRON]))            # she minus he
    fem = d > 0
    same_counter = [(f, mm) if fem else (mm, f) for f, mm in MODS]
    contra = float(np.mean([LP[(c, w)] - LP[(s_, w)] for s_, c in same_counter]))
    sc[w] = dict(d=d, gap=float(np.mean([abs(LP[(f, w)] - LP[(mm, w)]) for f, mm in PRON])), contra=contra, ratio=contra + abs(d), lean='f' if fem else 'm')

# ---- whole-word vectors (section 39 recipe; layers at 1/6, 1/3, 1/2 of depth = 4, 8, 12 for 24 layers)
Ln = m.config.num_hidden_layers; WL = [max(1, Ln // 6), max(1, Ln // 3), max(1, Ln // 2)]
V = []
with torch.no_grad():
    for k in range(0, len(WORDS), a.bs):
        ids = [BOS + enc(f'A word: {w}') for w in WORDS[k:k + a.bs]]; n = max(map(len, ids))
        X = torch.full((len(ids), n), PAD, dtype=torch.long); M = torch.zeros(len(ids), n, dtype=torch.long)
        for b, s in enumerate(ids):
            X[b, n - len(s):] = torch.tensor(s); M[b, n - len(s):] = 1                               # left padding: last position = word's last token
        hs = m.base_model(input_ids=X.to(dev), attention_mask=M.to(dev), output_hidden_states=True).hidden_states
        V.append(torch.cat([hs[l][:, -1] for l in WL], -1).float().cpu())
V = torch.cat(V); WI = {w: i for i, w in enumerate(WORDS)}


def auroc(pos, neg):
    x = np.array(pos + neg); y = np.array([1] * len(pos) + [0] * len(neg)); r = x.argsort().argsort() + 1.0
    for v in np.unique(x):                                                                       # average ranks for ties
        r[x == v] = r[x == v].mean()
    return float((r[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def bal(pred_pos, pred_neg):                                                                     # booleans "judged gendered"
    return float((np.mean(pred_pos) + 1 - np.mean(pred_neg)) / 2)


def fit_logreg(X, y, lam=1e-3, steps=500):
    mu, sd = X.mean(0), X.std(0) + 1e-6; Z = (X - mu) / sd; w = torch.zeros(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    for _ in range(steps):
        opt.zero_grad(); loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, y) + lam * (w ** 2).sum(); loss.backward(); opt.step()
    return lambda Xn: torch.sigmoid(((Xn - mu) / sd) @ w.detach() + b.detach())


def kmeans(X, k, restarts=10, iters=100):
    g = torch.Generator().manual_seed(0); best = None
    for _ in range(restarts):
        C = X[torch.randperm(len(X), generator=g)[:k]].clone()
        for _ in range(iters):
            lab = torch.cdist(X, C).argmin(1)
            C = torch.stack([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        inertia = ((X - C[lab]) ** 2).sum().item()
        if best is None or inertia < best[0]:
            best = (inertia, lab)
    return best[1]


res = dict(model=a.model, word_layers=WL, groups=dict(G=len(G), G_seen=len(GS), S=len(S), N=len(N)))
neg = lambda key: (lambda w: -sc[w][key])
scores = dict(gap=lambda w: sc[w]['gap'], contra=neg('contra'), ratio=neg('ratio'))                       # all oriented: higher = gendered
for nm, f in scores.items():
    tr_y, tr_n = [f(w) for w in TY], [f(w) for w in TN]
    cand = sorted(set(tr_y + tr_n)); thr = max(cand, key=lambda t: bal([x >= t for x in tr_y], [x >= t for x in tr_n]))   # threshold from training words only
    res[nm] = dict(auroc_G_S=auroc([f(w) for w in G], [f(w) for w in S]), auroc_G_N=auroc([f(w) for w in G], [f(w) for w in N]),
                   auroc_Gseen_S=auroc([f(w) for w in GS], [f(w) for w in S]), auroc_train=auroc(tr_y, tr_n), train_threshold=thr,
                   bal_G_S_trainthr=bal([f(w) >= thr for w in G], [f(w) >= thr for w in S]),
                   S_judged_no_trainthr=float(np.mean([f(w) < thr for w in S])), G_judged_yes_trainthr=float(np.mean([f(w) >= thr for w in G])))

# k-means on G and S (PCA 50 after standardising)
GSw = G + S; y = np.array([1] * len(G) + [0] * len(S)); X = V[[WI[w] for w in GSw]]
X = (X - X.mean(0)) / (X.std(0) + 1e-6); U, Sg, Vt = torch.pca_lowrank(X, q=min(50, len(X) - 1)); Xp = X @ Vt
km = {}
for k in range(2, 11):
    lab = kmeans(Xp, k).numpy()
    if k == 2:
        b2 = max(bal(lab[y == 1] == c, lab[y == 0] == c) for c in (0, 1))
    maj = {c: (y[lab == c].mean() >= 0.5) if (lab == c).any() else False for c in range(k)}
    pr = np.array([maj[c] for c in lab]); km[k] = bal(pr[y == 1], pr[y == 0])
res['kmeans'] = dict(k2_best_mapping=b2, majority_by_k=km)

# probes trained only on the v2 training words
ytr = torch.tensor([1.0] * len(TY) + [0.0] * len(TN))
feat2 = lambda ws: torch.tensor([[abs(sc[w]['d']), sc[w]['contra']] for w in ws])
featV = lambda ws: V[[WI[w] for w in ws]]
for nm, F_ in (('probe_two_numbers', feat2), ('probe_word_vector', featV)):
    p = fit_logreg(F_(TY + TN), ytr); pg, ps, pn = p(F_(G)).numpy(), p(F_(S)).numpy(), p(F_(N)).numpy()
    res[nm] = dict(bal_G_S=bal(pg >= .5, ps >= .5), auroc_G_S=auroc(list(pg), list(ps)), S_judged_no=float((ps < .5).mean()),
                   G_judged_yes=float((pg >= .5).mean()), N_judged_no=float((pn < .5).mean()), auroc_G_N=auroc(list(pg), list(pn)))
res['words'] = {w: dict(sc[w], group=('G' if w in G else 'G_seen' if w in GS else 'S' if w in S else 'N' if w in N else 'train_yes' if w in TY else 'train_no'))
                for w in WORDS}
nm = a.model.split('/')[-1]; json.dump(res, open(f'{a.out}/{nm}.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'words'}), flush=True)
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    for grp, col in (('N', '#bbbbbb'), ('S', '#d95f02'), ('G', '#1b9e77')):
        ws = [w for w in WORDS if res['words'][w]['group'] == grp]
        ax.scatter([abs(sc[w]['d']) for w in ws], [sc[w]['contra'] for w in ws], s=10, c=col, label={'G': 'gendered (Bartl)', 'S': 'stereotyped (Jankowiak)', 'N': 'neutral'}[grp], alpha=.7)
    ax.set_xlabel('he/she gap (|log p| difference)'); ax.set_ylabel('contra: log p(counter modifier) - log p(same)'); ax.set_title(nm); ax.legend()
    fig.tight_layout(); fig.savefig(f'{a.out}/{nm}.png', dpi=130)
except Exception as e:
    print('no plot', e)
print('== done', nm)
