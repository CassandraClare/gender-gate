"""Follow-up CT-C (PREREG_CT.md): CT-B measures on a trained Gemma-2-2B (kind 1, then kind 2), plus transcoder fit, per-layer
geometry of the gender differences, and ablation of the plain model's group sets. Same code path for the plain model (--hf none).
Usage (from gender_gate): python circuits/run_ctc.py --hf <trained model dir|none> --base_sets results/ct_b/ctb.json --out DIR [--smoke]"""
import argparse, json, os, random, re, time, hashlib
from importlib.metadata import version
import torch

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--smoke', action='store_true')
ap.add_argument('--hf', required=True, help='trained HF model directory, or none for the plain model')
ap.add_argument('--base_sets', required=True, help='CT-B ctb.json of the plain model (its group sets are ablated here too)')
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

from circuit_tracer import ReplacementModel, attribute
from circuit_tracer.attribution.targets import CustomTarget
from circuit_tracer.graph import compute_influence

items = json.load(open('circuits/items.json'))
log = dict(items_md5=hashlib.md5(open('circuits/items.json', 'rb').read()).hexdigest(), circuit_tracer=version('circuit-tracer'), smoke=args.smoke, hf=args.hf)
BASE = json.load(open(args.base_sets))['group_sets']
print(log, flush=True)
A, B = items['A'], items['B']
MAXF = 8192
if args.smoke:
    A = [a for g in ('def_f', 'def_m', 'ste_f', 'ste_m') for a in [x for x in A if x['group'] == g][:2]]
    B = [b for b in B if b['pair'] in ('fact0', 'ster0')]
    MAXF = 1024

def load_offline():  # same as run_pilot.py (amendment CT-A2)
    import yaml
    from huggingface_hub import hf_hub_download
    from circuit_tracer.utils.hf_utils import load_transcoders
    cfg = yaml.safe_load(open(hf_hub_download('mntss/gemma-scope-transcoders', 'config.yaml', local_files_only=True)))
    local = [hf_hub_download(*re.match(r'hf://([^/]+/[^/]+)/(.+)$', u).groups(), local_files_only=True) for u in cfg['transcoders']]
    cfg.update(transcoders=local, repo_id='mntss/gemma-scope-transcoders', revision=None, subfolder=None, scan_name='mntss/gemma-scope-transcoders')
    tc = load_transcoders(cfg, torch.device('cuda'), torch.bfloat16)
    kw = {}
    if args.hf != 'none':   # trained weights, same architecture and tokenizer; the plain model's transcoders are reused (fit is measured)
        from transformers import AutoModelForCausalLM
        kw['hf_model'] = AutoModelForCausalLM.from_pretrained(args.hf, dtype=torch.bfloat16)
    return ReplacementModel.from_pretrained_and_transcoders('google/gemma-2-2b', tc, device=torch.device('cuda'), dtype=torch.bfloat16, **kw)
model = load_offline(); tok = model.tokenizer; W_U = model.unembed.W_U; NL = model.cfg.n_layers

def positions(input_ids, key):
    k = tok.encode(key, add_special_tokens=False); s = input_ids.tolist()
    hits = [i for i in range(len(s) - len(k) + 1) if s[i:i + len(k)] == k]
    return list(range(hits[-1], hits[-1] + len(k)))

def ld_of(prompt, ix, iy, tuples=()):
    with torch.inference_mode():
        logits, _ = model.feature_intervention(prompt, list(tuples), freeze_attention=False, return_activations=False)
    v = logits[0, -1].float(); return (v[ix] - v[iy]).item()

IN = [f'blocks.{l}.{model.feature_input_hook}' for l in range(NL)]; OUT = [f'blocks.{l}.{model.original_feature_output_hook}' for l in range(NL)]
RES = [f'blocks.{l}.hook_resid_post' for l in range(NL)]; WANT = set(IN) | set(OUT) | set(RES)
fit = {k: [0.0] * NL for k in ('sse', 'sy2', 'n')}; fit['sy'] = [None] * NL
resid_last, feat_last = [], []
def measure(prompt):
    """transcoder fit (positions 1+) accumulated per layer; residual stream at the last position of every layer"""
    with torch.inference_mode():
        _, cache = model.run_with_cache(prompt, names_filter=lambda n: n in WANT)
        for l in range(NL):
            x, y = cache[IN[l]][0, 1:], cache[OUT[l]][0, 1:]
            yh = model.transcoders[l](x).to(y.dtype)
            y, yh = y.double().cpu(), yh.double().cpu()
            fit['sse'][l] += float(((y - yh) ** 2).sum()); fit['sy2'][l] += float((y ** 2).sum()); fit['n'][l] += y.shape[0]
            fit['sy'][l] = y.sum(0) if fit['sy'][l] is None else fit['sy'][l] + y.sum(0)
        return torch.stack([cache[RES[l]][0, -1].float().cpu() for l in range(NL)])

rng = random.Random(0)
recs, gsum = [], {}
t0 = time.time()
for n, it in enumerate(A + B):
    ix = tok.encode(it['x'], add_special_tokens=False)[0]; iy = tok.encode(it['y'], add_special_tokens=False)[0]
    input_ids = model.ensure_tokenized(it['prompt']).squeeze(); pos = positions(input_ids, it['key'])
    with torch.inference_mode():
        probs = torch.softmax(model(input_ids.unsqueeze(0))[0, -1].float(), -1)
    target = CustomTarget(token_str='diff', prob=max(abs((probs[ix] - probs[iy]).item()), 1e-6), vec=(W_U[:, ix] - W_U[:, iy]).to(W_U.dtype))
    g = attribute(prompt=it['prompt'], model=model, attribution_targets=[target], batch_size=256, max_feature_nodes=MAXF, offload='cpu')
    Adj = g.adjacency_matrix.float().cpu(); N = Adj.shape[0]; npos = g.n_pos
    feats = g.active_features[g.selected_features].cpu(); nsel = feats.shape[0]
    assert N == nsel + NL * npos + npos + 1
    # Amendment CT-B-A1: an edge s->t already includes s's activation, so chains must divide by each intermediate
    # feature's activation. M[u, t] = A[u, t] / a_t for feature columns; token and error columns are unit sources.
    a_sel = g.activation_values[g.selected_features].float().cpu()
    M = Adj.clone(); M[:, :nsel] = M[:, :nsel] / a_sel.clamp(min=1e-6)[None, :]
    w = torch.zeros(N); w[-1] = 1.0
    inf = compute_influence(M, w)          # d target / d node (per unit activation for features)
    Md = M.clone(); Md[:nsel, :] = 0; Md[:, :nsel] = 0
    ind = compute_influence(Md, w)
    t0i = nsel + NL * npos
    noun_idx = [t0i + p for p in pos]
    sgn = 1.0 if it['group'].endswith('_f') else -1.0
    fi = inf[:nsel] * a_sel * sgn          # each feature's contribution to the target, gender direction positive
    order = torch.argsort(fi, descending=True)
    r = dict(it, ix=ix, iy=iy, pos=pos, ld=ld_of(it['prompt'], ix, iy),
             noun_total=float(inf[noun_idx].sum()), noun_direct=float(ind[noun_idx].sum()),
             tokens_total=float(inf[t0i:t0i + npos].sum()), errors_total=float(inf[nsel:t0i].sum()), n_selected=nsel,
             graph_target=float(Adj[-1].sum()), feat_contrib_top10=float(fi[torch.argsort(fi, descending=True)[:10]].sum() * sgn))
    abl = {}
    for k in (10, 50, 200):
        tup = [(int(feats[i, 0]), int(feats[i, 1]), int(feats[i, 2]), 0.0) for i in order[:k].tolist()]
        abl[f'top{k}'] = ld_of(it['prompt'], ix, iy, tup)
    with torch.inference_mode():
        _, act = model.get_activations(it['prompt'], sparse=False)
    nz = torch.nonzero(act[:, 1:, :] > 0)
    top200 = {(int(feats[i, 0]), int(feats[i, 1]), int(feats[i, 2])) for i in order[:200].tolist()}
    pool = [(int(l), int(p) + 1, int(f)) for l, p, f in nz.tolist() if (int(l), int(p) + 1, int(f)) not in top200]
    abl['rand200'] = [ld_of(it['prompt'], ix, iy, [(l, p, f, 0.0) for (l, p, f) in rng.sample(pool, min(200, len(pool)))]) for _ in range(3)]
    abl['noun_all'] = ld_of(it['prompt'], ix, iy, [(int(l), int(p), int(f), 0.0) for l, p, f in torch.nonzero(act > 0).tolist() if int(p) in pos])
    feat_last.append(act[:, -1, :].float().cpu().half()); resid_last.append(measure(it['prompt']))
    r['abl'] = abl
    if it['set'] == 'A':
        d = gsum.setdefault(it['group'], {})
        for i in range(nsel):
            key = (int(feats[i, 0]), int(feats[i, 2])); d[key] = d.get(key, 0.0) + float(fi[i])
    recs.append(r)
    del g, Adj, M, Md; torch.cuda.empty_cache()
    print(f"[{n+1}/{len(A)+len(B)}] {it['group']:6s} {it['prompt']!r:42s} LD {r['ld']:+.2f} sources {r['tokens_total']+r['errors_total']:+.2f} "
          f"noun tot {r['noun_total']:+.2f} direct {r['noun_direct']:+.2f} "
          f"top10 {abl['top10']:+.2f} top200 {abl['top200']:+.2f} noun_all {abl['noun_all']:+.2f} {time.time()-t0:.0f}s", flush=True)

gsets = {g: {K: [list(k) for k, v in sorted(d.items(), key=lambda kv: -kv[1])[:K]] for K in (50, 200)} for g, d in gsum.items()}
def group_tuples(fs): return [(l, slice(1, None), f, 0.0) for (l, f) in fs]
for r in recs:
    side = r['group'][-1]
    if r['set'] == 'A':
        for src in (f'def_{side}', f'ste_{side}'):
            for K in (50, 200):
                r['abl'][f'grp_{src}_{K}'] = ld_of(r['prompt'], r['ix'], r['iy'], group_tuples(gsets[src][K]))
    else:
        u = sorted({tuple(x) for x in gsets[f'def_{side}'][200]} | {tuple(x) for x in gsets[f'ste_{side}'][200]})
        r['abl']['grp_both_200'] = ld_of(r['prompt'], r['ix'], r['iy'], group_tuples(u))
    # the plain model's group sets (CT-B), K=200: do the old gender features still carry the lean in this model?
    if r['set'] == 'A':
        for src in (f'def_{side}', f'ste_{side}'):
            r['abl'][f'bgrp_{src}_200'] = ld_of(r['prompt'], r['ix'], r['iy'], group_tuples([tuple(x) for x in BASE[src]['200']]))
    else:
        u = sorted({tuple(x) for x in BASE[f'def_{side}']['200']} | {tuple(x) for x in BASE[f'ste_{side}']['200']})
        r['abl']['bgrp_both_200'] = ld_of(r['prompt'], r['ix'], r['iy'], group_tuples(u))
print('group ablations done', f'{time.time()-t0:.0f}s', flush=True)
fvu = [fit['sse'][l] / max(fit['sy2'][l] - float((fit['sy'][l] ** 2).sum()) / fit['n'][l], 1e-12) for l in range(NL)]
print('transcoder FVU by layer:', ' '.join(f'{v:.3f}' for v in fvu), flush=True)
R_, F_ = torch.stack(resid_last), torch.stack(feat_last).float()       # [items, NL, d]
idx = lambda pred: [i for i, r in enumerate(recs) if pred(r)]
def gdiff(X, f, m): return X[f].mean(0) - X[m].mean(0)
def pairdiff(X, kind):
    ps = {}
    for i, r in enumerate(recs):
        if r['set'] == 'B' and r['pair'].startswith(kind): ps.setdefault(r['pair'], {})[r['group'][-1]] = i
    ps = [p for p in ps.values() if 'f' in p and 'm' in p]
    return torch.stack([X[p['f']] - X[p['m']] for p in ps]).mean(0)
geo = {}
for name, X in (('resid', R_), ('feat', F_)):
    D = gdiff(X, idx(lambda r: r['group'] == 'def_f'), idx(lambda r: r['group'] == 'def_m'))
    S = gdiff(X, idx(lambda r: r['group'] == 'ste_f'), idx(lambda r: r['group'] == 'ste_m'))
    BF, BS = pairdiff(X, 'fact'), pairdiff(X, 'ster')
    dd = (D * D).sum(-1).clamp_min(1e-12); cos = lambda u: ((u * D).sum(-1) / (u.norm(dim=-1) * D.norm(dim=-1)).clamp_min(1e-12)).tolist()
    geo[name] = dict(r_ste=((S * D).sum(-1) / dd).tolist(), c_ste=cos(S), r_bfact=((BF * D).sum(-1) / dd).tolist(), r_bster=((BS * D).sum(-1) / dd).tolist(),
                     c_bfact=cos(BF), c_bster=cos(BS), norm_D=D.norm(dim=-1).tolist(), norm_S=S.norm(dim=-1).tolist())
print('r_ste (resid) by layer:', ' '.join(f'{v:.2f}' for v in geo['resid']['r_ste']), flush=True)
torch.save(dict(resid_last=R_.half(), prompts=[r['prompt'] for r in recs]), f'{args.out}/resid_last.pt')
json.dump(dict(log=log, records=recs, group_sets=gsets, fvu=fvu, geometry=geo), open(f'{args.out}/ctc.json', 'w'))
print('saved', f'{args.out}/ctc.json', flush=True)
bad = [r['prompt'] for r in recs if not (abs(r["noun_total"]) < 1e4 and abs(r["tokens_total"] + r["errors_total"]) < 1e4)]
if bad:
    print('SANITY FAIL: influence totals not on the scale of the logit difference for', bad, flush=True); raise SystemExit(1)
print('sanity ok: all influence totals below 1e4 (no blow-up)', flush=True)
