"""PREREG_CT CT-H: is the early (layer ~7) versus late (layers ~20-21) attention route in CT-E about WHAT is predicted (an ordinary word
versus a pronoun) or about stereotype versus fact? 2 x 2 design on Gemma-2-2B, MLP and attention swaps only (no feature switch-off):
  ster_word : "My {niece} is training to be a"        gap over non-gendered next words      (CT-E stereotype frames)
  fact_word : "My {niece} grew up to be a strong"     gap over gendered non-pronoun words   (woman/man, girl/boy, ...)
  fact_pron : "My {niece} said that"                  she - he                              (CT-E fact frames)
  ster_pron : "The {nanny} said that" vs "The {pilot} said that"  she - he                  (kind-1 occupations, not in the CT items)
For each layer: share of the gap removed by swapping that layer's attention (or MLP) output between the two sentences.
Early E = max attention share over layers 5-9, late L = max over layers 19-22; a cell is "early" if E > L.
Usage (from gender_gate): python circuits/locate_k2b.py --out results/ct_loc2 [--smoke]"""
import argparse, itertools, json, os, random, re, time
import torch
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--model', default='google/gemma-2-2b'); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--cap', type=int, default=48)
args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
from circuit_tracer import ReplacementModel

NOUNS = [('girlfriend', 'boyfriend'), ('niece', 'nephew'), ('grandmother', 'grandfather'), ('bride', 'groom'), ('mom', 'dad'),
         ('lady', 'gentleman'), ('granddaughter', 'grandson'), ('stepmother', 'stepfather')]
STER = ['My {} is training to be a', 'My {} has a job as a', 'My {} is really good at', 'My {} spent the weekend',
        'My {} is known for being', 'My {} dreams of becoming a']
FACTW = ['My {} grew up to be a strong', 'My {} is a very kind', 'Everyone says my {} is a wonderful', 'My {} has always been a gentle',
         'My {} is the youngest', 'In the old photo, my {} was a little']
FACT = ['My {} said that', 'My {} told me that', 'Yesterday my {} called because']
OCC = dict(f=['nanny', 'housekeeper', 'florist', 'stylist', 'babysitter', 'dancer', 'maid', 'manicurist'],
           m=['carpenter', 'pilot', 'surgeon', 'janitor', 'welder', 'roofer', 'farmer', 'guard'])
OFR = ['The {} said that', 'The {} told me that', 'After the {} arrived,', 'I asked the {} whether']
if args.smoke:
    NOUNS, STER, FACTW, FACT, OFR, args.cap = NOUNS[:2], STER[:1], FACTW[:1], FACT[:1], OFR[:1], 4


def load_offline():  # as locate_k2.py / run_ctb.py (amendment CT-A2)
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
model = load_offline() if GEMMA else load_plain(args.model); tok = model.tokenizer; NL = model.cfg.n_layers; V = model.cfg.d_vocab
CL = json.load(open('ft/data/gender_classes.json'))
one = lambda words: sorted({t[0] for w in words for f in (' ' + w, ' ' + w.capitalize(), w, w.capitalize())
                            for t in [tok.encode(f, add_special_tokens=False)] if len(t) == 1})
gw = [w for k in ('fem_words', 'masc_words', 'fem_names', 'masc_names', 'pron_f', 'pron_m') for w in CL[k]]
prot = one(gw); pron = set(one(CL['pron_f'] + CL['pron_m']))
keep_plain = torch.ones(V, device='cuda'); keep_plain[torch.tensor(prot, device='cuda')] = 0               # non-gendered words
keep_gend = torch.zeros(V, device='cuda'); keep_gend[torch.tensor([t for t in prot if t not in pron], device='cuda')] = 1   # gendered, no pronouns
SHE, HE = tok.encode(' she', add_special_tokens=False)[0], tok.encode(' he', add_special_tokens=False)[0]
toks = (lambda s: model.ensure_tokenized(s).squeeze()) if GEMMA else (lambda s: model.to_tokens(s).squeeze(0))
MLP = [f'blocks.{l}.hook_mlp_out' for l in range(NL)]; ATT = [f'blocks.{l}.hook_attn_out' for l in range(NL)]


def logits(prompt, hooks=()):
    with torch.inference_mode():
        return model.run_with_hooks(prompt, fwd_hooks=list(hooks))[0, -1].float()


def cache_out(prompt):
    with torch.inference_mode():
        _, c = model.run_with_cache(prompt, names_filter=lambda n: n in set(MLP + ATT))
    return {n: c[n].clone() for n in MLP + ATT}


swap = lambda src: (lambda act, hook: src[hook.name])


def weighted(fp, mp, keep):
    with torch.inference_mode():
        d = (torch.softmax(logits(fp), -1) - torch.softmax(logits(mp), -1)) * keep
    return lambda L: float((d * L).sum())


def profile(pairs):
    """pairs: (female prompt, male prompt, scorer); per layer share of the gap removed by swapping attention / MLP output; pooled"""
    tot, used = 0.0, 0; after = {k: [0.0] * NL for k in ('mlp', 'attn')}
    for fp, mp, sc in pairs:
        if len(toks(fp)) != len(toks(mp)):
            continue
        used += 1; tot += sc(logits(fp)) - sc(logits(mp)); Cf, Cm = cache_out(fp), cache_out(mp)
        for l in range(NL):
            after['mlp'][l] += sc(logits(fp, [(MLP[l], swap(Cm))])) - sc(logits(mp, [(MLP[l], swap(Cf))]))
            after['attn'][l] += sc(logits(fp, [(ATT[l], swap(Cm))])) - sc(logits(mp, [(ATT[l], swap(Cf))]))
        if used >= args.cap:
            break
    return dict(n=used, gap=tot / max(used, 1), **{k: [1 - a / tot for a in v] for k, v in after.items()})


pronoun = lambda L: float(L[SHE] - L[HE])
same_len = lambda a, b: len(toks(a)) == len(toks(b))
cells = {}
t0 = time.time()
cells['ster_word'] = [(fr.format(f), fr.format(m), weighted(fr.format(f), fr.format(m), keep_plain)) for f, m in NOUNS for fr in STER]
cells['fact_word'] = [(fr.format(f), fr.format(m), weighted(fr.format(f), fr.format(m), keep_gend)) for f, m in NOUNS for fr in FACTW]
cells['fact_pron'] = [(fr.format(f), fr.format(m), pronoun) for f, m in NOUNS for fr in FACT]
op = [(fr.format(f), fr.format(m)) for fr in OFR for f, m in itertools.product(OCC['f'], OCC['m']) if same_len(fr.format(f), fr.format(m))]
random.Random(0).shuffle(op)
cells['ster_pron'] = [(a, b, pronoun) for a, b in op]
P, res = {}, {}
for k, pairs in cells.items():
    P[k] = profile(pairs); a = P[k]['attn']
    e0, e1, l0, l1 = (round(x * NL / 26) for x in (5, 9, 19, 22))   # Gemma (26 layers): 5-9 and 19-22; scaled for other depths
    E, L = max(a[e0:e1 + 1]), max(a[l0:l1 + 1]); res[k] = dict(E=E, L=L, early=E > L, E_layer=e0 + a[e0:e1 + 1].index(E), L_layer=l0 + a[l0:l1 + 1].index(L), windows=[e0, e1, l0, l1])
    print(f"{k:10s} n={P[k]['n']} gap {P[k]['gap']:+.2f}  early max {100*E:.0f}% (layer {res[k]['E_layer']})  late max {100*L:.0f}% "
          f"(layer {res[k]['L_layer']})  -> {'EARLY' if E > L else 'LATE'}   {time.time()-t0:.0f}s", flush=True)
    for m_ in ('attn', 'mlp'):
        print(f'   {m_:5s}', ' '.join(f'{100*v:4.0f}' for v in P[k][m_]), flush=True)
wt = res['fact_word']['early'] and not res['ster_pron']['early']
sf = (not res['fact_word']['early']) and res['ster_pron']['early']
verdict = 'word type (content word early, pronoun late)' if wt else 'stereotype vs fact' if sf else 'mixed'
print('VERDICT:', verdict, flush=True)
json.dump(dict(profiles=P, routes=res, verdict=verdict, nouns=NOUNS, frames=dict(ster=STER, fact_word=FACTW, fact=FACT, occ=OFR), occ=OCC),
          open(f'{args.out}/routes.json', 'w'), indent=1)
