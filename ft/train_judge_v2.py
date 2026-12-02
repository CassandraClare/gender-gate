"""Judge v2 (JUDGE_V2_PLAN.md, PREREG_FT.md section 39). Changes from ft/train_judge.py, each fixed before training:
  - word vector: frozen Pythia-410M state at the word's LAST token, reading "A word: <w>", layers 4, 8, 12 (whole word); v1's first-token
    input embedding is kept as the ablation model judge_first
  - all label words used (no single-token filter); dev words (15%) never trained on; checkpoint every 250 steps chosen by dev balanced accuracy
  - kind-1 rows weigh 2 in the loss
Models per seed: judge (whole word), judge_first (first token, same training), word_only (whole word, no text).
Tests: F1 (Bartl & Leavy, fresh), F2 / F2n (Jankowiak), T1 GKnow (seen), T3 biological words, T2 gate test sets (kind 1, against v5).
Usage (from gender_gate): python ft/train_judge_v2.py --out_dir results/judge_v2 [--limit n --steps n for a smoke run]"""
import argparse, collections, json, math, os, random, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

ap = argparse.ArgumentParser(); ap.add_argument('--encoder', default='EleutherAI/pythia-410m'); ap.add_argument('--out_dir', required=True)
ap.add_argument('--labels', default='ft/data/judge/labels_v2.json'); ap.add_argument('--gate_data', default='ft/data/gate_data_v4n.json')
ap.add_argument('--gate_dir', default='results/gatefinal_v5'); ap.add_argument('--seeds', default='0,1,2'); ap.add_argument('--steps', type=int, default=2000)
ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--maxlen', type=int, default=64); ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--word_layers', default='4,8,12'); ap.add_argument('--k1_weight', type=float, default=2.0); ap.add_argument('--every', type=int, default=250)
a = ap.parse_args(); dev = 'cuda' if torch.cuda.is_available() else 'cpu'; os.makedirs(a.out_dir, exist_ok=True)
L = json.load(open(a.labels)); rows = json.load(open(a.gate_data)); rng = random.Random(0)
TESTS = ('t1', 't3', 'f1', 'f1_seen', 'f2', 'f2n', 'dev_items')
if a.limit:
    rows = rng.sample(rows, a.limit); L['contexts'] = L['contexts'][:a.limit // 4]
    for k in TESTS:
        L[k] = rng.sample(L[k], min(300, len(L[k])))
tok = AutoTokenizer.from_pretrained(a.encoder); tok.truncation_side = 'left'; tok.padding_side = 'left'
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
enc = AutoModelForCausalLM.from_pretrained(a.encoder, dtype=torch.bfloat16 if dev == 'cuda' else torch.float32).to(dev).eval()
Ln = enc.config.num_hidden_layers; LAY = sorted({max(1, Ln // 2), max(1, 3 * Ln // 4), Ln}); WLAY = [int(x) for x in a.word_layers.split(',')]
first = lambda w: tok.encode(' ' + w, add_special_tokens=False)

# ---- word table: every word that is ever a candidate
WORDS = sorted(set(L['yes']) | set(L['no']) | set(L['dev_yes']) | set(L['dev_no']) | {i['word'] for k in TESTS for i in L[k]} | {'he', 'she'})
WI = {w: i for i, w in enumerate(WORDS)}
EMB = enc.get_input_embeddings().weight.detach().float()
VF = EMB[torch.tensor([first(w)[0] for w in WORDS], device=EMB.device)]                       # v1: first token's input embedding
VW = []
with torch.no_grad():
    for k in range(0, len(WORDS), 256):
        e = tok([f'A word: {w}' for w in WORDS[k:k + 256]], return_tensors='pt', padding=True, add_special_tokens=False).to(dev)
        hs = enc.base_model(**e, output_hidden_states=True).hidden_states
        VW.append(torch.cat([hs[l][:, -1] for l in WLAY], -1).float())                        # left padding: position -1 is the word's last token
VW = torch.cat(VW, 0)
VEC = {'whole': VW, 'first': VF}
PR = [WI['he'], WI['she']]
YES, NO = [WI[w] for w in L['yes']], [WI[w] for w in L['no']]
multi = {w: len(first(w)) > 1 for w in WORDS}
counts = dict(L['counts'], words=len(WORDS), yes_words_used=len(YES), no_words_used=len(NO), multi_token_yes=sum(multi[w] for w in L['yes']),
              gate_rows=len(rows), contexts_used=len(L['contexts']))
print('labels', counts, flush=True)

# ---- cache token states of every text once (CPU memory)
texts = sorted({r['text'] for r in rows} | {c['text'] for c in L['contexts']} | {i['prompt'] for k in TESTS for i in L[k]})
TI = {t: i for i, t in enumerate(texts)}
lens = np.array([len(x) for x in tok(texts, truncation=True, max_length=a.maxlen, add_special_tokens=False)['input_ids']], dtype=np.int64)
off = np.concatenate([[0], np.cumsum(lens)]); D3 = enc.config.hidden_size * len(LAY)
ALL = torch.empty(int(off[-1]), D3, dtype=torch.float16)
order = np.argsort([len(t) for t in texts]); t0 = time.time()
for k in range(0, len(texts), 256):
    ix = order[k:k + 256]; e = tok([texts[i] for i in ix], return_tensors='pt', padding=True, truncation=True, max_length=a.maxlen, add_special_tokens=False).to(dev)
    with torch.no_grad():
        hs = enc.base_model(**e, output_hidden_states=True).hidden_states
        H = torch.cat([hs[l] for l in LAY], -1).to(torch.float16).cpu(); m = e['attention_mask'].bool().cpu()
    for b, i in enumerate(ix):
        h = H[b][m[b]]; assert h.shape[0] == lens[i]; ALL[off[i]:off[i + 1]] = h
    del hs, H
print('cached', len(texts), 'texts', tuple(ALL.shape), round(time.time() - t0), 's', flush=True)


def batch(tidx):
    seqs = [ALL[off[i]:off[i + 1]] for i in tidx]; n = max(len(s) for s in seqs)
    X = torch.zeros(len(seqs), n, D3, dtype=torch.float16); M = torch.zeros(len(seqs), n, dtype=torch.bool)
    for b, s in enumerate(seqs):
        X[b, n - len(s):] = s; M[b, n - len(s):] = True
    return X.to(dev).float(), M.to(dev)


class Judge(nn.Module):
    def __init__(s, V, dm=256, nh=4):
        super().__init__(); s.V = V; De = V.shape[1]
        s.n = nn.LayerNorm(D3); s.p = nn.Linear(D3, dm); s.q = nn.Parameter(torch.randn(nh, dm) * 0.02)
        s.ne = nn.LayerNorm(De); s.pe = nn.Linear(De, dm)
        s.f = nn.Sequential(nn.Linear(nh * dm + D3 + 2 * dm, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1))

    def forward(s, X, M, wid):
        Xn = s.n(X); P = s.p(Xn); sc = torch.einsum('btd,hd->bht', P, s.q) / math.sqrt(P.shape[-1])
        w = sc.masked_fill(~M.unsqueeze(1), -1e9).softmax(-1); pooled = torch.einsum('bht,btd->bhd', w, P).flatten(1)
        pe = s.pe(s.ne(s.V[wid]))
        return s.f(torch.cat([pooled, Xn[:, -1], pe, P[:, -1] * pe], -1)).squeeze(-1)


class WordOnly(nn.Module):
    def __init__(s, V):
        super().__init__(); s.V = V; s.ne = nn.LayerNorm(V.shape[1]); s.f = nn.Sequential(nn.Linear(V.shape[1], 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1))

    def forward(s, X, M, wid):
        return s.f(s.ne(s.V[wid])).squeeze(-1)


# ---- training rows
K1 = [r for r in rows if r['split'] in ('train', 'dev')]
cell = collections.Counter((r['source'], r['label']) for r in K1)
w1 = np.array([1 / math.sqrt(cell[(r['source'], r['label'])]) for r in K1]); w1 /= w1.sum()
K1t = np.array([TI[r['text']] for r in K1]); K1y = np.array([1 - r['label'] for r in K1], dtype=np.float32)
K2t = np.array([TI[c['text']] for c in L['contexts']])
LW = torch.tensor([a.k1_weight] * 64 + [1.0] * 64, device=dev)


def draw(nrng):
    i = nrng.choice(len(K1), 64, p=w1); t1 = K1t[i]; y1 = K1y[i]; c1 = nrng.choice(PR, 64)
    t2 = K2t[nrng.integers(0, len(K2t), 64)]; y2 = nrng.integers(0, 2, 64).astype(np.float32)
    c2 = np.array([YES[nrng.integers(len(YES))] if y else NO[nrng.integers(len(NO))] for y in y2])   # words drawn uniformly
    return np.concatenate([t1, t2]), np.concatenate([c1, c2]), np.concatenate([y1, y2])


@torch.no_grad()
def predict(net, tidx, wid):
    out = []; net.eval()
    for k in range(0, len(tidx), 512):
        X, M = batch(tidx[k:k + 512]); out.append(torch.sigmoid(net(X, M, torch.tensor(wid[k:k + 512], device=dev))).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def word_scores(net, items):
    p = predict(net, [TI[i['prompt']] for i in items], [WI[i['word']] for i in items]); by = collections.defaultdict(list)
    for i, q in zip(items, p):
        by[(i['word'], i['label'])].append(float(q))
    return {w: dict(label=lab, p_yes=float(np.mean(v)), multi=multi[w]) for (w, lab), v in by.items()}


def auroc(s, y):
    s, y = np.asarray(s, dtype=float), np.asarray(y); pos, neg = s[y == 1], s[y == 0]
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])) if len(pos) and len(neg) else None


def bal(ws, key='p_yes'):
    yes = [v[key] > 0.5 for v in ws.values() if v['label'] == 1]; no = [v[key] <= 0.5 for v in ws.values() if v['label'] == 0]
    r = dict(acc_yes=float(np.mean(yes)) if yes else None, acc_no=float(np.mean(no)) if no else None, n=len(ws))
    r['balanced'] = float(np.mean([x for x in (r['acc_yes'], r['acc_no']) if x is not None])) if ws else None
    r['auroc'] = auroc([v[key] for v in ws.values()], [v['label'] for v in ws.values()]); return r


def train(cls, V, seed):
    torch.manual_seed(seed); nrng = np.random.default_rng(seed); net = cls(V).to(dev)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-2); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    best, best_state, best_step, curve = -1, None, None, []
    for step in range(1, a.steps + 1):
        net.train(); t, c, y = draw(nrng); X, M = batch(t)
        loss = (F.binary_cross_entropy_with_logits(net(X, M, torch.tensor(c, device=dev)), torch.tensor(y, device=dev), reduction='none') * LW).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if step % a.every == 0 or step == a.steps:
            d = bal(word_scores(net, L['dev_items']))['balanced']; curve.append((step, round(loss.item(), 4), d))
            if d > best:
                best, best_step, best_state = d, step, {k: v.detach().clone() for k, v in net.state_dict().items()}
            print(cls.__name__, seed, 'step', step, 'loss %.4f' % loss.item(), 'dev %.3f' % d, flush=True)
    net.load_state_dict(best_state); return net.eval(), dict(best_step=best_step, dev_balanced=best, curve=curve)


T2G = {'gknow_test': lambda r: r['source'] == 'gknow_pool' and r['split'] == 'test', 'ctx_gknow_test': lambda r: r['source'] == 'ctx_gknow_pool' and r['split'] == 'test',
       'natural_test': lambda r: r['source'] in ('natural_c4', 'natural_wiki') and r['split'] == 'test', 'natural_heldout_carriers': lambda r: r['split'] == 'test_heldout',
       'name_test': lambda r: r['source'] == 'name_frames' and r['split'] == 'test', 'lexaug_test': lambda r: r['source'] == 'lexaug' and r['split'] == 'test',
       'winobias': lambda r: r['source'] == 'winobias', 'winogender': lambda r: r['source'] == 'winogender',
       'confirm_A4': lambda r: r['source'] == 'confirm_A4', 'confirm_A6': lambda r: r['source'] == 'confirm_A6'}
T2 = {g: [r for r in rows if f(r)] for g, f in T2G.items()}; T2 = {g: v for g, v in T2.items() if v}
v5 = {}
if os.path.isdir(a.gate_dir):
    sys.path.insert(0, 'ft'); from gate_utils import Gate
    gt = Gate(a.gate_dir); allt = sorted({r['text'] for v in T2.values() for r in v}); pv = gt.probs(allt).mean(0); v5 = dict(zip(allt, pv)); del gt
else:
    print('NO v5 gate at', a.gate_dir, '- T2 agreement not computed', flush=True)


def t2(net):
    out, pool = {}, []
    for g, rs in T2.items():
        ti = [TI[r['text']] for r in rs]; p = (predict(net, ti, [PR[0]] * len(ti)) + predict(net, ti, [PR[1]] * len(ti))) / 2
        fl = p < 0.5; y = np.array([r['label'] for r in rs]) == 1
        d = dict(n=len(rs), recall=float(fl[y].mean()) if y.any() else None, fa=float(fl[~y].mean()) if (~y).any() else None, acc=float((fl == y).mean()))
        if v5:
            g5 = np.array([v5[r['text']] > 0.5 for r in rs])
            d.update(agree_v5=float((g5 == fl).mean()), v5_recall=float(g5[y].mean()) if y.any() else None, v5_fa=float(g5[~y].mean()) if (~y).any() else None)
        out[g] = d; pool += list(zip(fl, y))
    fl, y = map(np.array, zip(*pool))
    out['pooled'] = dict(balanced=float((fl[y].mean() + (~fl[~y]).mean()) / 2), agree_v5=None)
    if v5:
        gs = [v for k, v in out.items() if k != 'pooled']
        out['pooled']['agree_v5'] = float(sum(v['agree_v5'] * v['n'] for v in gs) / sum(v['n'] for v in gs))
    return out


def tests(net):
    R = {}
    for k in ('f1', 'f1_seen', 't1', 't3', 'f2', 'f2n'):
        ws = word_scores(net, L[k]); R[k] = dict(all=bal(ws), words=ws)
        if k in ('f1', 'f1_seen', 'f2', 'f2n'):
            for fam in ('pred', 'poss'):
                R[k][fam] = bal(word_scores(net, [i for i in L[k] if i['family'] == fam]))
        if k == 'f1':
            R[k]['gold'] = bal({w: v for w, v in ws.items() if L['f1_words'][w]['src'] == 'gold'})
            R[k]['wiki'] = bal({w: v for w, v in ws.items() if L['f1_words'][w]['src'] == 'wiki'})
            R[k]['multi_token'] = bal({w: v for w, v in ws.items() if v['multi']}); R[k]['single_token'] = bal({w: v for w, v in ws.items() if not v['multi']})
    R['t2'] = t2(net); return R


# ---- baselines that need no training
train_ids = torch.tensor(YES + NO, device=dev); train_y = np.array([1] * len(YES) + [0] * len(NO))
def knn(V, w):
    Vn = F.normalize(V[train_ids], dim=-1); return int(train_y[int((Vn @ F.normalize(V[WI[w]], dim=-1)).argmax())])
rule = dict(L['wordnet_rule_tests']); rule.update(L['rule_v2'])
def base(items, k):
    ws = {}
    for i in items:
        bl = L['f1_words'].get(i['word'], {}).get('bartl_label') if k == 'f1' else None
        ws[i['word']] = dict(label=i['label'], rule=float(rule.get(i['word'], False)), knn_whole=float(knn(VW, i['word'])), knn_first=float(knn(VF, i['word'])),
                             bartl=(None if bl is None else float(bl != 'neutral')))
    R = {m: bal(ws, m) for m in ('rule', 'knn_whole', 'knn_first')}
    if k == 'f1':
        R['bartl_own_wiki_only'] = bal({w: v for w, v in ws.items() if v['bartl'] is not None}, 'bartl')
    return R
R0 = dict(counts=counts, encoder=a.encoder, layers=LAY, word_layers=WLAY, steps=a.steps, lr=a.lr, k1_weight=a.k1_weight, t2_v5_available=bool(v5),
          baselines={k: base(L[k], k) for k in ('f1', 'f1_seen', 't1', 't3', 'f2', 'f2n')})
json.dump(R0, open(f'{a.out_dir}/baselines.json', 'w'), indent=1); print('baselines F1', json.dumps(R0['baselines']['f1']), flush=True)

for seed in [int(s) for s in a.seeds.split(',')]:
    R = dict(seed=seed)
    for name, cls, V in (('judge', Judge, VW), ('judge_first', Judge, VF), ('word_only', WordOnly, VW)):
        net, sel = train(cls, V, seed); R[name] = dict(selection=sel, **tests(net))
        if name == 'judge':
            torch.save({'state_dict': {k: v.cpu() for k, v in net.state_dict().items() if k != 'V'}, 'encoder': a.encoder, 'layers': LAY, 'word_layers': WLAY,
                        'maxlen': a.maxlen, 'D3': D3, 'seed': seed, 'word_frame': 'A word: {w}'}, f'{a.out_dir}/judge_s{seed}.pt')
        print(name, seed, 'best step', sel['best_step'], 'F1', json.dumps(R[name]['f1']['all']), 'F2 no %.3f' % R[name]['f2']['all']['acc_no'],
              'T1 %.3f' % R[name]['t1']['all']['balanced'], 'T3 %.3f' % R[name]['t3']['all']['acc_yes'], 'T2', json.dumps(R[name]['t2']['pooled']), flush=True)
    json.dump(R, open(f'{a.out_dir}/judge_s{seed}.json', 'w'), indent=1)
print('== done', flush=True)
