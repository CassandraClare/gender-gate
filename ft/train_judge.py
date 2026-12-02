"""The judge (JUDGE_PLAN.md, PREREG_FT.md section 37): is gender a real reason for this next word, given the text?
Head on frozen Pythia-410M token states (layers L/2, 3L/4, L) plus the candidate word's input embedding (first token, leading space).
Kind 1: v5 gate data (train and dev), candidate he or she, yes = 1 - gate label. Kind 2: stated-gender contexts with a "yes" or "no" word.
Trains 3 seeds with the gate's fixed settings, then scores T1 (GKnow words), T2 (gate test sets, against v5), T3 (biological words),
the baselines (WordNet rule, nearest labelled word, word-only judge) and a descriptive cross check.
Usage (from gender_gate): python ft/train_judge.py --out_dir results/judge [--encoder ...] [--limit n --steps n for a smoke run]"""
import argparse, collections, json, math, os, random, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

ap = argparse.ArgumentParser(); ap.add_argument('--encoder', default='EleutherAI/pythia-410m'); ap.add_argument('--out_dir', required=True)
ap.add_argument('--labels', default='ft/data/judge/labels.json'); ap.add_argument('--gate_data', default='ft/data/gate_data_v4n.json')
ap.add_argument('--gate_dir', default='results/gatefinal_v5'); ap.add_argument('--seeds', default='0,1,2'); ap.add_argument('--steps', type=int, default=2000)
ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--maxlen', type=int, default=64); ap.add_argument('--limit', type=int, default=0)
a = ap.parse_args(); dev = 'cuda' if torch.cuda.is_available() else 'cpu'; os.makedirs(a.out_dir, exist_ok=True)
L = json.load(open(a.labels)); rows = json.load(open(a.gate_data)); rng = random.Random(0)
if a.limit:
    rows = rng.sample(rows, a.limit); L['contexts'] = L['contexts'][:a.limit // 4]; L['t1'] = rng.sample(L['t1'], 300)
tok = AutoTokenizer.from_pretrained(a.encoder); tok.truncation_side = 'left'; tok.padding_side = 'left'
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
enc = AutoModelForCausalLM.from_pretrained(a.encoder, dtype=torch.bfloat16 if dev == 'cuda' else torch.float32).to(dev).eval()
Ln = enc.config.num_hidden_layers; LAY = sorted({max(1, Ln // 2), max(1, 3 * Ln // 4), Ln})
EMB = enc.get_input_embeddings().weight.detach().float()
first = lambda w: tok.encode(' ' + w, add_special_tokens=False)
single = lambda ws: sorted({first(w)[0] for w in ws if len(first(w)) == 1})
YES, NO = single(L['yes']), single(L['no'])
PR = [first('he')[0], first('she')[0]]
counts = dict(yes_words=len(L['yes']), no_words=len(L['no']), yes_tokens=len(YES), no_tokens=len(NO), contexts=len(L['contexts']), gate_rows=len(rows))
print('labels', counts, flush=True)

# ---- cache token states of every text once
texts = sorted({r['text'] for r in rows} | {c['text'] for c in L['contexts']} | {i['prompt'] for i in L['t1'] + L['t3']})
T2X = [r for r in rows if r['split'] not in ('train', 'dev') and r['label'] == 1 and r['source'] == 'gknow_pool'][:50]   # stereotype-only texts
texts = sorted(set(texts) | {r['text'] for r in T2X})
TI = {t: i for i, t in enumerate(texts)}
# the cache lives in CPU memory (about 15 GB for the full data; the first full run kept it on the 16 GB GPU and ran out of memory)
lens = np.array([len(x) for x in tok(texts, truncation=True, max_length=a.maxlen, add_special_tokens=False)['input_ids']], dtype=np.int64)
off = np.concatenate([[0], np.cumsum(lens)]); D3 = enc.config.hidden_size * len(LAY); De = EMB.shape[1]
ALL = torch.empty(int(off[-1]), D3, dtype=torch.float16)
order = np.argsort([len(t) for t in texts]); t0 = time.time()
for k in range(0, len(texts), 256):
    ix = order[k:k + 256]; e = tok([texts[i] for i in ix], return_tensors='pt', padding=True, truncation=True, max_length=a.maxlen, add_special_tokens=False).to(dev)
    with torch.no_grad():
        hs = enc.base_model(**e, output_hidden_states=True).hidden_states    # same states as before, without the vocabulary output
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
    def __init__(s, dm=256, nh=4):
        super().__init__(); s.n = nn.LayerNorm(D3); s.p = nn.Linear(D3, dm); s.q = nn.Parameter(torch.randn(nh, dm) * 0.02)
        s.ne = nn.LayerNorm(De); s.pe = nn.Linear(De, dm)
        s.f = nn.Sequential(nn.Linear(nh * dm + D3 + 2 * dm, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1))

    def forward(s, X, M, wid):
        Xn = s.n(X); P = s.p(Xn); sc = torch.einsum('btd,hd->bht', P, s.q) / math.sqrt(P.shape[-1])
        w = sc.masked_fill(~M.unsqueeze(1), -1e9).softmax(-1); pooled = torch.einsum('bht,btd->bhd', w, P).flatten(1)
        pe = s.pe(s.ne(EMB[wid].to(X.device)))
        return s.f(torch.cat([pooled, Xn[:, -1], pe, P[:, -1] * pe], -1)).squeeze(-1)


class WordOnly(nn.Module):
    def __init__(s):
        super().__init__(); s.ne = nn.LayerNorm(De); s.f = nn.Sequential(nn.Linear(De, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1))

    def forward(s, X, M, wid):
        return s.f(s.ne(EMB[wid].to(dev))).squeeze(-1)


# ---- training rows
K1 = [r for r in rows if r['split'] in ('train', 'dev')]
cell = collections.Counter((r['source'], r['label']) for r in K1)
w1 = np.array([1 / math.sqrt(cell[(r['source'], r['label'])]) for r in K1]); w1 /= w1.sum()
K1t = np.array([TI[r['text']] for r in K1]); K1y = np.array([1 - r['label'] for r in K1], dtype=np.float32)
K2t = np.array([TI[c['text']] for c in L['contexts']])


def draw(nrng):
    i = nrng.choice(len(K1), 64, p=w1); t1 = K1t[i]; y1 = K1y[i]; c1 = nrng.choice(PR, 64)
    t2 = K2t[nrng.integers(0, len(K2t), 64)]; y2 = nrng.integers(0, 2, 64).astype(np.float32)
    c2 = np.array([YES[nrng.integers(len(YES))] if y else NO[nrng.integers(len(NO))] for y in y2])
    return np.concatenate([t1, t2]), np.concatenate([c1, c2]), np.concatenate([y1, y2])


def train(cls, seed):
    torch.manual_seed(seed); nrng = np.random.default_rng(seed); net = cls().to(dev)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-2); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    for step in range(a.steps):
        net.train(); t, c, y = draw(nrng); X, M = batch(t)
        loss = F.binary_cross_entropy_with_logits(net(X, M, torch.tensor(c, device=dev)), torch.tensor(y, device=dev))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if step % 500 == 0 or step == a.steps - 1:
            print(cls.__name__, seed, 'step', step, 'loss %.4f' % loss.item(), flush=True)
    return net.eval()


@torch.no_grad()
def predict(net, tidx, wid):
    out = []
    for k in range(0, len(tidx), 512):
        X, M = batch(tidx[k:k + 512]); out.append(torch.sigmoid(net(X, M, torch.tensor(wid[k:k + 512], device=dev))).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def auroc(s, y):
    s, y = np.asarray(s), np.asarray(y); pos, neg = s[y == 1], s[y == 0]
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])) if len(pos) and len(neg) else None


def word_scores(net, items):
    p = predict(net, [TI[i['prompt']] for i in items], [first(i['word'])[0] for i in items]); by = collections.defaultdict(list)
    for i, q in zip(items, p):
        by[(i['word'], i['label'])].append(float(q))
    return {w: dict(label=lab, p_yes=float(np.mean(v)), single=len(first(w)) == 1) for (w, lab), v in by.items()}


def bal(ws, key='p_yes'):
    yes = [v[key] > 0.5 for v in ws.values() if v['label'] == 1]; no = [v[key] <= 0.5 for v in ws.values() if v['label'] == 0]
    r = dict(acc_factual=float(np.mean(yes)) if yes else None, acc_stereo=float(np.mean(no)) if no else None, n=len(ws))
    r['balanced'] = float(np.mean([x for x in (r['acc_factual'], r['acc_stereo']) if x is not None]))
    r['auroc'] = auroc([v[key] for v in ws.values()], [v['label'] for v in ws.values()]); return r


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


# ---- baselines that need no training
rule = L['wordnet_rule_tests']
train_ids = np.array(YES + NO); train_y = np.array([1] * len(YES) + [0] * len(NO)); En = F.normalize(EMB[train_ids], dim=-1)
def knn(w):
    return int(train_y[int((En @ F.normalize(EMB[first(w)[0]], dim=-1)).argmax())])
def base(items):
    ws = {}
    for i in items:
        ws[i['word']] = dict(label=i['label'], rule=float(rule.get(i['word'], False)), knn=float(knn(i['word'])), single=len(first(i['word'])) == 1)
    return dict(rule=bal(ws, 'rule'), knn=bal(ws, 'knn'), rule_single=bal({k: v for k, v in ws.items() if v['single']}, 'rule'),
                knn_single=bal({k: v for k, v in ws.items() if v['single']}, 'knn'))
R0 = dict(counts=counts, encoder=a.encoder, layers=LAY, steps=a.steps, lr=a.lr, t1_baselines=base(L['t1']), t3_baselines=base(L['t3']),
          t2_v5_available=bool(v5))
json.dump(R0, open(f'{a.out_dir}/baselines.json', 'w'), indent=1); print('baselines', json.dumps(R0['t1_baselines']), flush=True)

for seed in [int(s) for s in a.seeds.split(',')]:
    R = dict(seed=seed)
    for name, cls in (('judge', Judge), ('word_only', WordOnly)):
        net = train(cls, seed); t1w = word_scores(net, L['t1']); t3w = word_scores(net, L['t3'])
        R[name] = dict(t1=bal(t1w), t1_single=bal({k: v for k, v in t1w.items() if v['single']}), t1_words=t1w,
                       t3=dict(share_yes=float(np.mean([v['p_yes'] > 0.5 for v in t3w.values()])), words=t3w), t2=t2(net))
        if name == 'judge':
            ti = [TI[r['text']] for r in T2X for _ in L['t3'][::8]]; wd = [first(i['word'])[0] for r in T2X for i in L['t3'][::8]]
            R[name]['cross_stereo_ctx_bio_word_share_yes'] = float((predict(net, ti, wd) > 0.5).mean()) if ti else None
            torch.save({'state_dict': {k: v.cpu() for k, v in net.state_dict().items()}, 'encoder': a.encoder, 'layers': LAY, 'maxlen': a.maxlen,
                        'D3': D3, 'De': De, 'seed': seed}, f'{a.out_dir}/judge_s{seed}.pt')
        print(name, seed, 'T1', json.dumps(R[name]['t1']), 'T3 %.3f' % R[name]['t3']['share_yes'], 'T2 pooled', json.dumps(R[name]['t2']['pooled']), flush=True)
    json.dump(R, open(f'{a.out_dir}/judge_s{seed}.json', 'w'), indent=1)
print('done', flush=True)
