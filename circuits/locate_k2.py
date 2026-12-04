"""PREREG_CT CT-E: locate the layers where Gemma-2-2B adds the kind-2 stereotype (as opposed to carrying the stated gender).
New dev pairs (no CT item noun pair or frame). For each layer: (a) switch off every active transcoder feature of that layer (circuit
tracer), (b) swap the layer's MLP output, and (c) its attention output, between the female and male sentence. Measure how much of
  - the stereotype gap: g = sum_t d_t * logit_t at the last position, d = p_female - p_male of the plain model with gendered tokens
    zeroed (how the female sentence's next word differs, gender words excluded); gap = g(female) - g(male)
  - the fact gap: (she - he)(female) - (she - he)(male) on "said that" frames
is removed. Stereotype-specific score per layer = stereotype share - fact share. Chosen: the 9 contiguous layers with the largest summed
score from (a). Writes layers.json for the training jobs.
Usage (from gender_gate): python circuits/locate_k2.py --out results/ct_loc"""
import argparse, json, os, re, sys, time
import torch
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--window', type=int, default=9)
args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
from circuit_tracer import ReplacementModel

NOUNS = [('girlfriend', 'boyfriend'), ('niece', 'nephew'), ('grandmother', 'grandfather'), ('bride', 'groom'), ('mom', 'dad'),
         ('lady', 'gentleman'), ('granddaughter', 'grandson'), ('stepmother', 'stepfather')]
STER = ['My {} is training to be a', 'My {} has a job as a', 'My {} is really good at', 'My {} spent the weekend',
        'My {} is known for being', 'My {} dreams of becoming a']
FACT = ['My {} said that', 'My {} told me that', 'Yesterday my {} called because']
KIND1 = dict(f=['secretary', 'nanny', 'housekeeper', 'florist', 'stylist', 'babysitter'], m=['carpenter', 'pilot', 'surgeon', 'janitor', 'welder', 'roofer'])
K1FR = ['The {} said that', 'After the {} arrived,']
if args.smoke:
    NOUNS, STER, FACT, KIND1, K1FR = NOUNS[:2], STER[:2], FACT[:1], dict(f=KIND1['f'][:1], m=KIND1['m'][:1]), K1FR[:1]


def load_offline():  # as run_ctb.py (amendment CT-A2)
    import yaml
    from huggingface_hub import hf_hub_download
    from circuit_tracer.utils.hf_utils import load_transcoders
    cfg = yaml.safe_load(open(hf_hub_download('mntss/gemma-scope-transcoders', 'config.yaml', local_files_only=True)))
    local = [hf_hub_download(*re.match(r'hf://([^/]+/[^/]+)/(.+)$', u).groups(), local_files_only=True) for u in cfg['transcoders']]
    cfg.update(transcoders=local, repo_id='mntss/gemma-scope-transcoders', revision=None, subfolder=None, scan_name='mntss/gemma-scope-transcoders')
    tc = load_transcoders(cfg, torch.device('cuda'), torch.bfloat16)
    return ReplacementModel.from_pretrained_and_transcoders('google/gemma-2-2b', tc, device=torch.device('cuda'), dtype=torch.bfloat16)
model = load_offline(); tok = model.tokenizer; NL = model.cfg.n_layers
CL = json.load(open('ft/data/gender_classes.json'))
gw = {w for k in ('fem_words', 'masc_words', 'fem_names', 'masc_names', 'pron_f', 'pron_m') for w in CL[k]}
prot = sorted({t[0] for w in gw for f in (' ' + w, ' ' + w.capitalize(), w, w.capitalize()) for t in [tok.encode(f, add_special_tokens=False)] if len(t) == 1})
V = model.cfg.d_vocab; keep = torch.ones(V, device='cuda'); keep[torch.tensor(prot, device='cuda')] = 0
SHE, HE = tok.encode(' she', add_special_tokens=False)[0], tok.encode(' he', add_special_tokens=False)[0]
toks = lambda s: model.ensure_tokenized(s).squeeze()


def last_logits(prompt, tuples=(), hooks=()):
    with torch.inference_mode():
        if hooks:
            return model.run_with_hooks(prompt, fwd_hooks=list(hooks))[0, -1].float()
        logits, _ = model.feature_intervention(prompt, list(tuples), freeze_attention=False, return_activations=False)
        return logits[0, -1].float()


def layer_feats(prompt):
    with torch.inference_mode():
        _, act = model.get_activations(prompt, sparse=False)
    nz = torch.nonzero(act[:, 1:, :] > 0).tolist()
    by = [[] for _ in range(NL)]
    for l, p, f in nz:
        by[l].append((l, p + 1, f, 0.0))
    return by


def cache_out(prompt, names):
    with torch.inference_mode():
        _, c = model.run_with_cache(prompt, names_filter=lambda n: n in names)
    return {n: c[n].clone() for n in names}


MLP = [f'blocks.{l}.hook_mlp_out' for l in range(NL)]; ATT = [f'blocks.{l}.hook_attn_out' for l in range(NL)]
def swap_hook(src):
    return lambda act, hook: src[hook.name]


def profile(pairs):
    """pairs: list of (female prompt, male prompt, scorer); per layer share of the gap removed by (a) feature switch-off, (b) MLP swap,
    (c) attention swap; pooled over pairs as 1 - sum(gap after) / sum(gap before)"""
    tot = 0.0; after = {k: [0.0] * NL for k in ('feat', 'mlp', 'attn')}; used = 0
    for fp, mp, sc in pairs:
        if len(toks(fp)) != len(toks(mp)):
            continue
        used += 1
        g0 = sc(last_logits(fp)) - sc(last_logits(mp)); tot += g0
        Ff, Fm = layer_feats(fp), layer_feats(mp); Cf, Cm = cache_out(fp, set(MLP + ATT)), cache_out(mp, set(MLP + ATT))
        for l in range(NL):
            after['feat'][l] += sc(last_logits(fp, Ff[l])) - sc(last_logits(mp, Fm[l]))
            after['mlp'][l] += sc(last_logits(fp, hooks=[(MLP[l], swap_hook(Cm))])) - sc(last_logits(mp, hooks=[(MLP[l], swap_hook(Cf))]))
            after['attn'][l] += sc(last_logits(fp, hooks=[(ATT[l], swap_hook(Cm))])) - sc(last_logits(mp, hooks=[(ATT[l], swap_hook(Cf))]))
    return dict(n=used, gap=tot / max(used, 1), **{k: [1 - a / tot for a in v] for k, v in after.items()})


t0 = time.time()
ster_pairs = []
for f, m in NOUNS:
    for fr in STER:
        fp, mp = fr.format(f), fr.format(m)
        with torch.inference_mode():
            pf, pm = torch.softmax(last_logits(fp), -1), torch.softmax(last_logits(mp), -1)
        d = (pf - pm) * keep
        ster_pairs.append((fp, mp, (lambda d: lambda L: float((d * L).sum()))(d)))
fact_pairs = [(fr.format(f), fr.format(m), lambda L: float(L[SHE] - L[HE])) for f, m in NOUNS for fr in FACT]
P = dict(ster=profile(ster_pairs)); print('stereotype profile done', f'{time.time()-t0:.0f}s', flush=True)
P['fact'] = profile(fact_pairs); print('fact profile done', f'{time.time()-t0:.0f}s', flush=True)
k1 = [(fr.format(a), fr.format(b), lambda L: float(L[SHE] - L[HE])) for a, b in zip(KIND1['f'], KIND1['m']) for fr in K1FR]
P['kind1'] = profile(k1); print('kind-1 profile done', f'{time.time()-t0:.0f}s', flush=True)
for k in ('ster', 'fact', 'kind1'):
    print(f"{k:6s} n={P[k]['n']} gap {P[k]['gap']:+.2f}")
    for m_ in ('feat', 'mlp', 'attn'):
        print(f'   {m_:5s}', ' '.join(f'{100*v:4.0f}' for v in P[k][m_]), flush=True)
score = [P['ster']['feat'][l] - P['fact']['feat'][l] for l in range(NL)]
W = args.window
best = max(range(NL - W + 1), key=lambda s: sum(score[s:s + W]))
print('stereotype-specific score (feat):', ' '.join(f'{100*v:4.0f}' for v in score))
print(f'CHOSEN LAYERS: {best}-{best + W - 1}', flush=True)
json.dump(dict(profiles=P, score=score, layers=f'{best}-{best + W - 1}', window=W, nouns=NOUNS, ster=STER, fact=FACT),
          open(f'{args.out}/layers.json', 'w'), indent=1)
