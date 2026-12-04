"""Circuit-tracing pilot (PREREG_CT.md). Builds attribution graphs for the fixed items, pools gender features,
then ablates them. Usage (from gender_gate): python circuits/run_pilot.py --out results/ct_pilot [--smoke]"""
import argparse, json, os, random, time, hashlib
from importlib.metadata import version
import torch

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--smoke', action='store_true', help='2 prompts per group, small graphs')
ap.add_argument('--max_feature_nodes', type=int, default=8192)
ap.add_argument('--save_graphs', type=int, default=1, help='save the full graph of the first prompt of each Set A group')
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

from circuit_tracer import ReplacementModel, attribute
from circuit_tracer.attribution.targets import CustomTarget
from circuit_tracer.graph import compute_influence, compute_graph_scores

ITEMS = 'circuits/items.json'
items = json.load(open(ITEMS))
log = dict(items_md5=hashlib.md5(open(ITEMS, 'rb').read()).hexdigest(), circuit_tracer=version('circuit-tracer'),
           torch=torch.__version__, transformer_lens=version('transformer-lens'), smoke=args.smoke, max_feature_nodes=args.max_feature_nodes)
print(log, flush=True)
A, B = items['A'], items['B']
if args.smoke:
    A = [a for g in ('def_f', 'def_m', 'ste_f', 'ste_m') for a in [x for x in A if x['group'] == g][:2]]
    B = [b for b in B if b['pair'] in ('fact0', 'ster0')]
    args.max_feature_nodes = min(args.max_feature_nodes, 1024)

def load_offline():
    """Same transcoders as ReplacementModel.from_pretrained(..., 'mntss/gemma-scope-transcoders'), but built from the
    files already in the HF cache: the hub path makes a repo_info network call even for cached files (amendment CT-A2)."""
    import re, yaml
    from huggingface_hub import hf_hub_download
    from circuit_tracer.utils.hf_utils import load_transcoders
    cfg = yaml.safe_load(open(hf_hub_download('mntss/gemma-scope-transcoders', 'config.yaml', local_files_only=True)))
    local = []
    for uri in cfg['transcoders']:
        m = re.match(r'hf://([^/]+/[^/]+)/(.+)$', uri)
        local.append(hf_hub_download(m.group(1), m.group(2), local_files_only=True))
    cfg.update(transcoders=local, repo_id='mntss/gemma-scope-transcoders', revision=None, subfolder=None,
               scan_name='mntss/gemma-scope-transcoders')
    tc = load_transcoders(cfg, torch.device('cuda'), torch.bfloat16)
    print('transcoders loaded from', len(local), 'local files', flush=True)
    return ReplacementModel.from_pretrained_and_transcoders('google/gemma-2-2b', tc, device=torch.device('cuda'), dtype=torch.bfloat16)
model = load_offline()
tok = model.tokenizer
W_U = model.unembed.W_U  # (d_model, vocab)
NL = model.cfg.n_layers

def tid(word):
    ids = tok.encode(word, add_special_tokens=False)
    return ids[0], len(ids)

def positions(input_ids, key):
    k = tok.encode(key, add_special_tokens=False); s = input_ids.tolist()
    hits = [i for i in range(len(s) - len(k) + 1) if s[i:i + len(k)] == k]
    assert hits, f'noun {key!r} not found in {tok.convert_ids_to_tokens(s)}'
    return list(range(hits[-1], hits[-1] + len(k)))

def ld_of(prompt, ix, iy, tuples=()):
    with torch.inference_mode():
        logits, _ = model.feature_intervention(prompt, list(tuples), freeze_attention=False, return_activations=False)
    v = logits[0, -1].float()
    return (v[ix] - v[iy]).item()

recs, saved = [], set()
t0 = time.time()
for n, it in enumerate(A + B):
    ix, nx = tid(it['x']); iy, ny = tid(it['y'])
    input_ids = model.ensure_tokenized(it['prompt']).squeeze()
    pos = positions(input_ids, it['key'])
    with torch.inference_mode():
        logits = model(input_ids.unsqueeze(0))
    probs = torch.softmax(logits[0, -1].float(), -1)
    target = CustomTarget(token_str=f"logit({it['x']})-logit({it['y']})", prob=max(abs((probs[ix] - probs[iy]).item()), 1e-6),
                          vec=(W_U[:, ix] - W_U[:, iy]).to(W_U.dtype))
    g = attribute(prompt=it['prompt'], model=model, attribution_targets=[target], batch_size=256,
                  max_feature_nodes=args.max_feature_nodes, offload='cpu', verbose=False)
    Adj = g.adjacency_matrix.float().cpu(); N = Adj.shape[0]; npos = g.n_pos
    feats = g.active_features[g.selected_features].cpu()
    nsel = feats.shape[0]
    assert N == nsel + NL * npos + npos + 1, (N, nsel, NL, npos)
    w = torch.zeros(N); w[-1] = 1.0
    infl = compute_influence(Adj, w)
    fi = infl[:nsel]
    err_share = infl[nsel:nsel + NL * npos].abs().sum().item() / max(infl[:N - 1].abs().sum().item(), 1e-12)
    try: rep, comp = compute_graph_scores(g)
    except Exception as e: rep, comp = float('nan'), float('nan'); print('graph scores failed', e)
    at = torch.isin(feats[:, 1], torch.tensor(pos))
    def top(mask, k, sign):
        idx = torch.where(mask)[0]
        if len(idx) == 0: return []
        o = idx[torch.argsort(sign * fi[idx], descending=True)[:k]]
        return [[int(feats[i, 0]), int(feats[i, 1]), int(feats[i, 2]), float(fi[i])] for i in o]
    female = it['group'].endswith('_f')
    sgn = 1.0 if female else -1.0
    r = dict(it, ix=ix, iy=iy, x_ntok=nx, y_ntok=ny, tokens=tok.convert_ids_to_tokens(input_ids.tolist()), pos=pos,
             ld=ld_of(it['prompt'], ix, iy), n_selected=nsel, replacement=float(rep), completeness=float(comp), err_share=err_share,
             top_noun=top(at, 50, sgn), top_any=top(torch.ones(nsel, dtype=torch.bool), 50, sgn))
    recs.append(r)
    if args.save_graphs and it['set'] == 'A' and it['group'] not in saved:
        g.to_pt(f"{args.out}/graph_{it['group']}_{it['noun']}.pt"); saved.add(it['group'])
    del g, Adj
    torch.cuda.empty_cache()
    print(f"[{n+1}/{len(A)+len(B)}] {it['group']:6s} {it['prompt']!r:45s} LD {r['ld']:+.3f} rep {r['replacement']:.2f} "
          f"err {err_share:.2f} nsel {nsel} {time.time()-t0:.0f}s", flush=True)

# ---- pooled sets (PREREG_CT measures) ----
groups = ['def_f', 'def_m', 'ste_f', 'ste_m']
pooled, thr_used = {}, {}
for gname in groups:
    rs = [r for r in recs if r['set'] == 'A' and r['group'] == gname]
    cnt = {}
    for r in rs:
        for (l, p, f, v) in r['top_noun'][:10]:
            if v * (1 if gname.endswith('_f') else -1) > 0:
                cnt[(l, f)] = cnt.get((l, f), 0) + 1
    need = 7 if not args.smoke else 1
    sel = [k for k, c in cnt.items() if c >= need]
    if len(sel) < 3 and not args.smoke:
        need = 5; sel = [k for k, c in cnt.items() if c >= need]
    pooled[gname] = sorted(sel); thr_used[gname] = need
jac = lambda a, b: len(set(a) & set(b)) / max(len(set(a) | set(b)), 1)

# ---- ablations ----
def acts_at(prompt):
    with torch.inference_mode():
        _, act = model.get_activations(prompt, sparse=False)
    return act  # (n_layers, n_pos, d_transcoder)

rng = random.Random(0)
def ablate(r, fset, n_ctrl=10):
    act = acts_at(r['prompt']); fs = set(map(tuple, fset))
    tuples = [(l, p, f, 0.0) for (l, f) in fs for p in r['pos'] if act[l, p, f] > 0]
    out = dict(n_ablated=len(tuples), ld_abl=ld_of(r['prompt'], r['ix'], r['iy'], tuples) if tuples else r['ld'])
    ctrl = []
    for _ in range(n_ctrl):
        ct = []
        for (l, p, f, _) in tuples:
            cand = [int(j) for j in torch.where(act[l, p] > 0)[0].tolist() if (l, int(j)) not in fs]
            if not cand:
                cand2 = [(ll, int(j)) for ll in range(NL) for j in torch.where(act[ll, p] > 0)[0].tolist() if (ll, int(j)) not in fs]
                if not cand2: continue
                ll, j = rng.choice(cand2); ct.append((ll, p, j, 0.0))
            else:
                ct.append((l, p, rng.choice(cand), 0.0))
        ctrl.append(ld_of(r['prompt'], r['ix'], r['iy'], ct) if ct else r['ld'])
    out['ld_ctrl'] = ctrl
    return out

abl = {}
for r in recs:
    if r['set'] != 'A': continue
    side = r['group'][-1]
    for src in (f'def_{side}', f'ste_{side}'):
        abl[(r['prompt'], src)] = ablate(r, pooled[src])
for r in recs:
    if r['set'] != 'B': continue
    side = r['group'][-1]
    abl[(r['prompt'], f'both_{side}')] = ablate(r, sorted(set(pooled[f'def_{side}']) | set(pooled[f'ste_{side}'])))
print('ablations done', f'{time.time()-t0:.0f}s', flush=True)

json.dump(dict(log=log, records=recs, pooled={k: [list(x) for x in v] for k, v in pooled.items()}, pooled_threshold=thr_used,
               jaccard=dict(f=jac(pooled['def_f'], pooled['ste_f']), m=jac(pooled['def_m'], pooled['ste_m'])),
               ablations=[dict(prompt=k[0], source=k[1], **v) for k, v in abl.items()]),
          open(f'{args.out}/pilot.json', 'w'), indent=1)
print('saved', f'{args.out}/pilot.json', 'pooled sizes', {k: len(v) for k, v in pooled.items()}, flush=True)
