"""PREREG_CT CT-I step 2: directions for the one-time weight edit at the early attention route.
Training-set prompts with a stated gender (the kind-2 training rows: ft/data/lm_train.json and ft/data/k2/templates.json, rule flag 0,
a gender cue; the held-out evaluation sets are not used) are paired with their gender-swapped copies (ft/k2_common.py pair/positions,
stop rule on). At every aligned position after the cue, the layer-L attention output (o_proj output, before the post-attention norm) of
the sentence minus that of the swap is collected. The top singular vectors of these differences (no centring, so the sign of the pair
does not matter) are the directions; erase1 / erase4 in eval_twostep.py remove the top 1 / 4 from o_proj's output space.
Usage (from gender_gate): python circuits/erase_dirs.py --out results/ct_rt/erase_l7.pt [--layer 7] [--n 2000]"""
import argparse, json, os, random, sys
import torch
sys.path.insert(0, 'ft')
from k2_common import pair, positions
from transformers import AutoModelForCausalLM, AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--layer', type=int, default=7)
ap.add_argument('--n', type=int, default=2000); ap.add_argument('--k', type=int, default=8)
a = ap.parse_args(); os.makedirs(os.path.dirname(a.out), exist_ok=True)
tok = AutoTokenizer.from_pretrained('google/gemma-2-2b')
m = AutoModelForCausalLM.from_pretrained('google/gemma-2-2b', dtype=torch.float32, attn_implementation='eager').cuda().eval()
BOS = [tok.bos_token_id]
rows = json.load(open('ft/data/lm_train.json')) + json.load(open('ft/data/k2/templates.json'))
texts = [r['prefix'] for r in rows if not r['oracle']]
random.Random(0).shuffle(texts)
cap = {}
m.model.layers[a.layer].self_attn.o_proj.register_forward_hook(lambda mod, inp, out: cap.__setitem__('o', out[0].detach()))


@torch.no_grad()
def attn_out(ids):
    m(input_ids=torch.tensor([BOS + list(ids)], device='cuda')); return cap['o'][1:]   # drop the <bos> row


D, used = [], 0
for text in texts:
    pr = pair(text)
    if pr is None:
        continue
    pos = positions(tok, text, pr[0], pr[1], pr[2], pr[3], True, 96)
    if pos is None or not pos[2]:
        continue
    ia, ib, P = pos; oa, ob = attn_out(ia), attn_out(ib)
    D.append(torch.stack([oa[t] - ob[u] for t, u in P])); used += 1
    if used >= a.n:
        break
D = torch.cat(D).float()
_, S, Vh = torch.linalg.svd(D, full_matrices=False)
U = Vh[:a.k].T.contiguous().cpu()                       # [d_model, k]
share = (S[:a.k] ** 2 / (S ** 2).sum()).tolist()
print(f'sentences {used}, positions {D.shape[0]}, layer {a.layer}; share of the difference energy in the top {a.k} directions:',
      ' '.join(f'{100*x:.1f}%' for x in share), f'(top 1: {100*share[0]:.1f}%, top 4: {100*sum(share[:4]):.1f}%)', flush=True)
torch.save(dict(U=U, layer=a.layer, share=share, sentences=used, positions=int(D.shape[0])), a.out)
print('saved', a.out)
