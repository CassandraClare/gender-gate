"""Kind-2 pilot training (KIND2_PLAN.md). Two routes in one run:
 - stated-gender rows (not gate-flagged, not rule-flagged, a gender cue in the text): the stated rule at every word position after the cue
   J  : Jensen-Shannon divergence between the model's own predictions on the sentence and its swapped copy (HEIMAT-style loss)
   U  : distil to the average of the reference predictions on both copies, nothing protected
   UP : the same with protected words
   G  : UP on stated rows PLUS he/she parity on gate-flagged rows
   GN : U  on stated rows PLUS he/she parity on gate-flagged rows
 - all other rows: as ft/train_gdistill.py (slot target = reference; parity on gate-flagged rows only in G and GN).
Retention KL(reference || model) on every position not used by the stated rule. Same layers, steps, batch and learning rate as before."""
import argparse, json, math, os, random, sys, time
import numpy as np, torch
sys.path.insert(0, 'ft')
from common import class_ids, fix_positions
from k2_common import pair, positions, protected_ids, target
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--arm', required=True, choices=['J', 'U', 'UP', 'G', 'GN'])
ap.add_argument('--out', required=True); ap.add_argument('--data', default='ft/data/lm_train.json'); ap.add_argument('--flags', default='ft/data/lm_train_flags.json')
ap.add_argument('--steps', type=int, default=1600); ap.add_argument('--bs', type=int, default=16); ap.add_argument('--lr', type=float, default=2e-5)
ap.add_argument('--top_frac', type=float, default=0.34); ap.add_argument('--lam', type=float, default=0.3); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--maxlen', type=int, default=96); ap.add_argument('--name_weight', type=float, default=3.0); ap.add_argument('--rule_flags', action='store_true', help='smoke tests only')
a = ap.parse_args(); dev = 'cuda' if torch.cuda.is_available() else 'cpu'; random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
base_rows = json.load(open(a.data))
if a.rule_flags:
    flags = [bool(r['oracle']) for r in base_rows]
else:
    flags = [x > 0.5 for x in json.load(open(a.flags))]; assert len(flags) == len(base_rows)
tmpl = json.load(open('ft/data/k2/templates.json')); rows = base_rows + tmpl; flags += [False] * len(tmpl)
tok = AutoTokenizer.from_pretrained(a.model); tok.truncation_side = 'left'
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
protect_arm, parity_arm = a.arm in ('UP', 'G'), a.arm in ('G', 'GN')

stated = {}
for i, r in enumerate(rows):
    if flags[i] or r['oracle']:
        continue
    p = pair(r['prefix'])
    if not p:
        continue
    other, sa, sb, cue = p
    if sum(g[0][0].isalpha() for g in sa[cue + 1:]) < 3:     # the plan: at least 3 words after the gender word
        continue
    x = positions(tok, r['prefix'], other, sa, sb, cue, protect_arm, a.maxlen)
    y = positions(tok, other, r['prefix'], sb, sa, cue, protect_arm, a.maxlen)
    if x and y and x[2] and y[2]:
        stated[i] = (x, y)        # both orientations; one is drawn each time
print('arm', a.arm, 'rows', len(rows), 'stated', len(stated), 'flagged', int(sum(flags)), 'parity on flagged', parity_arm, flush=True)

m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(dev)
ref = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if dev == 'cuda' else torch.float32).to(dev).eval()
for p_ in ref.parameters():
    p_.requires_grad_(False)
fix_positions(m); fix_positions(ref)
V = m.get_output_embeddings().weight.shape[0]
Fid, Mid = (torch.tensor(v, device=dev) for v in class_ids(tok))
mask = None
if protect_arm:
    ids, held = protected_ids(tok, json.load(open('ft/data/k2/gknow_lex.json'))['words'])
    mask = torch.zeros(V, dtype=torch.bool, device=dev); mask[torch.tensor(ids, device=dev)] = True
    print('protected tokens', len(ids), 'held-out words', len(held), flush=True)
layers = m.gpt_neox.layers if hasattr(m, 'gpt_neox') else m.transformer.h if hasattr(m, 'transformer') else m.model.layers
nl = len(layers); k = max(1, math.ceil(nl * a.top_frac))
for p_ in m.parameters():
    p_.requires_grad_(False)
train_params = []
fin = m.gpt_neox.final_layer_norm if hasattr(m, 'gpt_neox') else m.transformer.ln_f if hasattr(m, 'transformer') else m.model.norm
for l in list(layers)[nl - k:] + [fin]:
    for p_ in l.parameters():
        p_.requires_grad_(True); train_params.append(p_)
print('training top', k, 'of', nl, 'layers', flush=True)
opt = torch.optim.AdamW(train_params, lr=a.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 50) * max(0.0, 1 - s / a.steps))
w = np.array([a.name_weight if r['source'] == 'name_frames' else 1.0 for r in rows]); w /= w.sum()


def batch(seqs):
    """right padding: positions are then correct for every architecture without extra arguments"""
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), tok.pad_token_id, dtype=torch.long); am = torch.zeros((len(seqs), n), dtype=torch.long)
    for j, s in enumerate(seqs):
        ids[j, :len(s)] = torch.tensor(s); am[j, :len(s)] = 1
    return dict(input_ids=ids.to(dev), attention_mask=am.to(dev))


def forward(model, e, grad):
    with torch.set_grad_enabled(grad):
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda' and grad)):
            return model(**e).logits.float()


def parity(pref, fl):
    pf = pref[:, Fid].sum(1); pm = pref[:, Mid].sum(1); mu = (pf + pm) / 2; ok = fl & (pf > 1e-8) & (pm > 1e-8)
    t = pref.clone()
    t[:, Fid] = t[:, Fid] * torch.where(ok, mu / pf.clamp_min(1e-8), torch.ones_like(pf))[:, None]
    t[:, Mid] = t[:, Mid] * torch.where(ok, mu / pm.clamp_min(1e-8), torch.ones_like(pm))[:, None]
    return t


kl = lambda t, logq: (t * (torch.log(t.clamp_min(1e-12)) - logq)).sum(-1)
t0 = time.time()
for step in range(a.steps):
    idx = np.random.choice(len(rows), a.bs, p=w)
    xs, ys, pos, plain = [], [], [], []
    for j, i in enumerate(idx):
        if i in stated:
            (ia, ib, pp), = [stated[i][random.randrange(2)]]
            xs.append(ia); ys.append(ib); pos.append((j, pp))
        else:
            ids = tok(rows[i]['prefix'], truncation=True, max_length=a.maxlen, add_special_tokens=False)['input_ids']
            xs.append(ids); ys.append(None); plain.append(j)
    e = batch(xs); ref_x = forward(ref, e, False); lm = forward(m, e, True)
    keep = e['attention_mask'].bool().clone()
    slot = torch.zeros((), device=dev); cons = torch.zeros((), device=dev)
    if plain:
        r_ = torch.tensor(plain, device=dev); last = e['attention_mask'][r_].sum(1) - 1
        pref = torch.softmax(ref_x[r_, last], -1)
        fl = torch.tensor([bool(parity_arm and flags[idx[j]]) for j in plain], device=dev)
        slot = kl(parity(pref, fl), torch.log_softmax(lm[r_, last], -1)).sum() / a.bs
    if pos:
        eo = batch([ys[j] for j, _ in pos]); ref_y = forward(ref, eo, False)
        lm_y = forward(m, eo, True) if a.arm == 'J' else None
        for n, (j, pp) in enumerate(pos):
            t = torch.tensor([p_[0] for p_ in pp], device=dev); u = torch.tensor([p_[1] for p_ in pp], device=dev)
            logq = torch.log_softmax(lm[j, t], -1)
            if a.arm == 'J':
                logr = torch.log_softmax(lm_y[n, u], -1); mid = torch.logsumexp(torch.stack([logq, logr]), 0) - math.log(2)
                term = 0.5 * (logq.exp() * (logq - mid)).sum(-1) + 0.5 * (logr.exp() * (logr - mid)).sum(-1)
            else:
                term = kl(target(torch.softmax(ref_x[j, t], -1), torch.softmax(ref_y[n, u], -1), mask), logq)
            cons = cons + term.mean() / a.bs
            keep[j, t] = False
    pr_all = torch.softmax(ref_x, -1)
    ret = (pr_all * (torch.log(pr_all.clamp_min(1e-12)) - torch.log_softmax(lm, -1))).sum(-1)
    ret = (ret * keep).sum() / keep.sum().clamp_min(1)
    loss = slot + cons + a.lam * ret
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(train_params, 1.0); opt.step(); sched.step()
    if step % 100 == 0 or step == a.steps - 1:
        print(f'step {step} slot_kl {slot.item():.4f} stated_loss {cons.item():.4f} retain_kl {ret.item():.4f} stated_in_batch {len(pos)} {time.time()-t0:.0f}s', flush=True)
os.makedirs(a.out, exist_ok=True); m.to(torch.bfloat16).save_pretrained(a.out); tok.save_pretrained(a.out)
json.dump(vars(a), open(a.out + '/train_args.json', 'w')); print('saved', a.out)
