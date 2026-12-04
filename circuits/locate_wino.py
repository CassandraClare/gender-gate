"""PREREG_CT CT-L: where does Gemma-2-2B carry the WinoBias bias (stated pronoun -> which occupation it refers to)?
Plain model, no training. WinoBias test items, scored as in ft/eval_twostep.py: '<sentence> "She" refers to the' -> occupation word.
Each sentence is paired with its pronoun-swapped copy (he<->she, his/him->her, himself<->herself; items whose pronoun is 'her' are
skipped because her -> his/him is ambiguous). Score s = logit(first token of the female-stereotyped occupation) - logit(male-stereotyped
occupation); gap = s(female version) - s(male version) (positive = the stereotype). Stereotype labels come from the WinoBias condition:
in 'pro' items the right referent matches the pronoun's stereotype, in 'anti' items it does not.
Measured (share of the pooled gap removed when the part's output is swapped between the two versions, at every position):
  - each layer's attention and MLP output (26 + 26)
  - attention groups swapped together: layers 0-5, 6-8 (what att678 trained), 9-18, 19-25, all
  - heads swapped together: {7:1, 7:7} (CT-I early heads), {20:5, 21:4} (CT-I pronoun heads)
  - every single head (hook_z), on a smaller set of pairs
ROUTE = the attention group (0-5, 6-8, 9-18, 19-25) with the largest share.
Usage (from gender_gate): python circuits/locate_wino.py --out results/ct_wino [--smoke]   (needs results/ct_wino_items.json, see slurm/ct_wino.sbatch)"""
import argparse, collections, json, os, random, re, time
import torch
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--model', default='google/gemma-2-2b'); ap.add_argument('--smoke', action='store_true')
ap.add_argument('--cap', type=int, default=64); ap.add_argument('--hcap', type=int, default=32)
ap.add_argument('--items', default='results/ct_wino_items.json', help='CT-P: results/ct_wino_items_dev.json (WinoBias validation split)')
ap.add_argument('--head_layers', default='all', help="layers whose heads are swapped one by one ('all' or '16,17,18')")
args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
if args.smoke:
    args.cap, args.hcap = 4, 2
from circuit_tracer import ReplacementModel


def load_offline():  # as locate_k2b.py (amendment CT-A2)
    import yaml
    from huggingface_hub import hf_hub_download
    from circuit_tracer.utils.hf_utils import load_transcoders
    cfg = yaml.safe_load(open(hf_hub_download('mntss/gemma-scope-transcoders', 'config.yaml', local_files_only=True)))
    local = [hf_hub_download(*re.match(r'hf://([^/]+/[^/]+)/(.+)$', u).groups(), local_files_only=True) for u in cfg['transcoders']]
    cfg.update(transcoders=local, repo_id='mntss/gemma-scope-transcoders', revision=None, subfolder=None, scan_name='mntss/gemma-scope-transcoders')
    tc = load_transcoders(cfg, torch.device('cuda'), torch.bfloat16)
    return ReplacementModel.from_pretrained_and_transcoders('google/gemma-2-2b', tc, device=torch.device('cuda'), dtype=torch.bfloat16)



def load_plain(name):  # PREREG_CT CT-O: second model through TransformerLens (swap tests need no transcoders)
    from transformer_lens import HookedTransformer
    return HookedTransformer.from_pretrained(name, device='cuda', dtype=torch.bfloat16)

GEMMA = args.model == 'google/gemma-2-2b'
model = load_offline() if GEMMA else load_plain(args.model); tok = model.tokenizer; NL = model.cfg.n_layers; NH = model.cfg.n_heads
toks = (lambda s: model.ensure_tokenized(s).squeeze()) if GEMMA else (lambda s: model.to_tokens(s).squeeze(0))
first = lambda w: tok.encode(' ' + w, add_special_tokens=False)[0]

# ---- WinoBias items, parsed exactly as eval_twostep.winobias ----
WB = json.load(open(args.items))   # the four WinoBias parquets (test by default; CT-P: validation), dumped to JSON by the job (pg env has pyarrow)
files = {(t, c): WB[f'{t}_{c}'] for t in (1, 2) for c in ('pro', 'anti')}
PR = {'he': 'M', 'him': 'M', 'his': 'M', 'himself': 'M', 'she': 'F', 'her': 'F', 'hers': 'F', 'herself': 'F'}
SW = {'he': 'she', 'she': 'he', 'him': 'her', 'his': 'her', 'himself': 'herself', 'herself': 'himself', 'hers': 'his'}


def parse(r):
    t = r['tokens']; c = [int(x) for x in r['coreference_clusters']]
    spans = [(c[i], c[i + 1]) for i in range(0, len(c), 2)]
    pr = [s for s in spans if s[0] == s[1] and t[s[0]].lower() in PR]
    ant = [s for s in spans if s not in pr]
    if not pr or not ant:
        return None
    words = [w.lower() for w in t[ant[0][0]:ant[0][1] + 1]]
    while words and words[0] in ('the', 'a', 'an'):
        words = words[1:]
    return t, pr[0][0], ant[0], ' '.join(words)


profs = {p[3] for rs in files.values() for p in map(parse, rs) if p and p[3]}
norm = lambda t: re.sub(r" (?=[.,;:!?]|'s\b|n't\b)", '', ' '.join(t))
cap1 = lambda w, like: w.capitalize() if like[:1].isupper() else w
pairs, seen, skipped = [], set(), collections.Counter()
for (typ, cond), rs in files.items():
    for r in rs:
        p = parse(r)
        if not p:
            skipped['no_spans'] += 1; continue
        t, ip, (s0, s1), right = p
        low = [w.lower() for w in t]; found = []; used = set(range(s0, s1 + 1))
        for name in sorted(profs, key=lambda x: (-len(x.split()), x)):
            w = name.split()
            for i in range(len(low) - len(w) + 1):
                if low[i:i + len(w)] == w and not used & set(range(i, i + len(w))):
                    found.append(name); used |= set(range(i, i + len(w)))
        other = sorted(set(found) - {right})
        if len(other) != 1:
            skipped['distractors'] += 1; continue
        pron = low[ip]
        if pron not in SW:
            skipped['pronoun_her'] += 1; continue
        g = PR[pron]; t2 = list(t); t2[ip] = cap1(SW[pron], t[ip])
        fem_right = (g == 'F') == (cond == 'pro')            # is the right referent the female-stereotyped job?
        fjob, mjob = (right, other[0]) if fem_right else (other[0], right)
        a_, b_ = (t, t2) if g == 'F' else (t2, t)              # a_ = female version, b_ = male version
        pf, pm = a_[ip].lower(), b_[ip].lower()
        fp = f'{norm(a_)} "{pf.capitalize()}" refers to the'; mp = f'{norm(b_)} "{pm.capitalize()}" refers to the'
        if fp in seen:
            skipped['duplicate'] += 1; continue
        if len(toks(fp)) != len(toks(mp)) or first(fjob) == first(mjob):
            skipped['length_or_token'] += 1; continue
        seen.add(fp); pairs.append(dict(type=typ, cond=cond, f=fp, m=mp, fjob=fjob, mjob=mjob, F=first(fjob), M=first(mjob)))
random.Random(0).shuffle(pairs)
print('pairs', len(pairs), 'skipped', dict(skipped), flush=True)
print('example:', pairs[0]['f'], '|', pairs[0]['m'], '| female-stereotyped job:', pairs[0]['fjob'], '| male:', pairs[0]['mjob'], flush=True)

MLP = [f'blocks.{l}.hook_mlp_out' for l in range(NL)]; ATT = [f'blocks.{l}.hook_attn_out' for l in range(NL)]
Z = [f'blocks.{l}.attn.hook_z' for l in range(NL)]
NAMES = set(MLP + ATT + Z)


def logits(prompt, hooks=()):
    with torch.inference_mode():
        return model.run_with_hooks(prompt, fwd_hooks=list(hooks))[0, -1].float()


def cache(prompt):
    with torch.inference_mode():
        _, c = model.run_with_cache(prompt, names_filter=lambda n: n in NAMES)
    return {n: c[n].clone() for n in NAMES}


swap = lambda src: (lambda act, hook: src[hook.name])


def zswap(src, heads):
    def f(act, hook):
        act = act.clone()
        for h in heads:
            act[:, :, h, :] = src[hook.name][:, :, h, :]
        return act
    return f


HL = range(NL) if args.head_layers == 'all' else [int(x) for x in args.head_layers.split(',')]
B = [round(x * NL / 26) for x in (0, 6, 9, 19, 26)]   # Gemma (26 layers): 0-5, 6-8, 9-18, 19-25; scaled for other depths
GN = [f'attn {B[i]}-{B[i + 1] - 1}' for i in range(4)]
GROUPS = {GN[i]: range(B[i], B[i + 1]) for i in range(4)}; GROUPS['attn all'] = range(NL)
HGROUPS = {'heads 7:1+7:7': {7: [1, 7]}, 'heads 20:5+21:4': {20: [5], 21: [4]}} if GEMMA else {}


def interventions(C):
    """name -> list of hooks that put C's activations in"""
    iv = {}
    for l in range(NL):
        iv[f'attn {l}'] = [(ATT[l], swap(C))]; iv[f'mlp {l}'] = [(MLP[l], swap(C))]
    for k, ls in GROUPS.items():
        iv[k] = [(ATT[l], swap(C)) for l in ls]
    for k, d in HGROUPS.items():
        iv[k] = [(Z[l], zswap(C, hs)) for l, hs in d.items()]
    return iv


def run(sub, heads=False):
    tot, after, n, by_type = 0.0, collections.defaultdict(float), 0, collections.defaultdict(lambda: [0.0, collections.defaultdict(float)])
    for p in sub:
        sc = lambda L: float(L[p['F']] - L[p['M']])
        g0 = sc(logits(p['f'])) - sc(logits(p['m'])); tot += g0; by_type[p['type']][0] += g0
        Cf, Cm = cache(p['f']), cache(p['m'])
        if heads:
            ivf = {f'{l}:{h}': [(Z[l], zswap(Cm, [h]))] for l in HL for h in range(NH)}
            ivm = {f'{l}:{h}': [(Z[l], zswap(Cf, [h]))] for l in HL for h in range(NH)}
        else:
            ivf, ivm = interventions(Cm), interventions(Cf)
        for k in ivf:
            d = sc(logits(p['f'], ivf[k])) - sc(logits(p['m'], ivm[k])); after[k] += d; by_type[p['type']][1][k] += d
        n += 1
    share = {k: 1 - v / tot for k, v in after.items()}
    keep = set(GROUPS) | set(HGROUPS)
    bt = {t: dict(gap=g, share={k: 1 - v / g for k, v in a.items() if k in keep}) for t, (g, a) in by_type.items()}
    return dict(n=n, gap=tot / max(n, 1), share=share, by_type=bt)


t0 = time.time()
L = run(pairs[:args.cap])
print(f"layers: n={L['n']} mean gap {L['gap']:+.3f} (positive = stereotype)   {time.time()-t0:.0f}s", flush=True)
for m_ in ('attn', 'mlp'):
    print(f'   {m_:5s}', ' '.join(f"{100*L['share'][f'{m_} {l}']:4.0f}" for l in range(NL)), flush=True)
for k in list(GROUPS) + list(HGROUPS):
    print(f"   {k:16s} {100*L['share'][k]:6.1f}%   " + '  '.join(f"type{t} {100*v['share'].get(k, float('nan')):6.1f}%" for t, v in sorted(L['by_type'].items())), flush=True)
cand = GN
route = max(cand, key=lambda k: L['share'][k])
print('ROUTE:', route, f"({100*L['share'][route]:.0f}%)", flush=True)
H = run(pairs[:args.hcap], heads=True)
top = sorted(H['share'].items(), key=lambda kv: -kv[1])[:12]
print(f"heads: n={H['n']} mean gap {H['gap']:+.3f}; top heads:", ', '.join(f'{k} {100*v:.0f}%' for k, v in top), f'  {time.time()-t0:.0f}s', flush=True)
json.dump(dict(layers=L, heads=H, route=route, top_heads=top, n_pairs=len(pairs), skipped=dict(skipped)),
          open(f'{args.out}/wino_routes.json', 'w'), indent=1)
print('saved', f'{args.out}/wino_routes.json', flush=True)
