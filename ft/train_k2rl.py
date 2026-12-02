"""PREREG_FT.md section 56: teach a model the swap-and-average rule so that no wrapper is needed at prediction time.
Teacher: the frozen original model with swap-and-average (ft/k2_common.py pair, positions, target; stop rule on) and the big protected
list (copied from ft/eval_twostep.py build_mask, arm big, so that file need not change while other jobs use it).
Arms:
  OFF : the pilot recipe (ft/train_k2.py): teacher distribution as target at the averaged positions of the training prefixes themselves
  ON  : on-policy (RLHF-like): the model writes a continuation of each prompt; the teacher distribution is the target at every averaged
        position of prompt plus continuation (dense per-token reward, forward KL)
  DPO : preferred = continuation sampled from the teacher, rejected = from the plain model with the same random seed; DPO loss
All arms: retention KL(original || model) with weight lam on non-averaged positions and on retention rows; top third of the layers trained.
Stated-gender rows: lm_train.json and k2/templates.json rows with no rule flag (oracle == 0), a gender cue and at least 3 words after it
(the pilot also excluded gate-flagged rows; gate and rule flags agree on 99.8% of these rows).
Usage (from gender_gate): python ft/train_k2rl.py --model gpt2 --arm ON --out results/ft/models/k2rl_gpt2_ON"""
import argparse, csv, json, math, os, random, sys, time
import numpy as np, torch
sys.path.insert(0, 'ft')
from common import fix_positions
from k2_common import pair, positions, target, held_out, partner, PRON, NOUNS, NAMES, STOP
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--arm', required=True, choices=['OFF', 'ON', 'DPO'])
ap.add_argument('--out', required=True); ap.add_argument('--steps', type=int, default=1600); ap.add_argument('--bs', type=int, default=8)
ap.add_argument('--rbs', type=int, default=8); ap.add_argument('--lr', type=float, default=2e-5); ap.add_argument('--top_frac', type=float, default=0.34)
ap.add_argument('--lam', type=float, default=0.3); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--maxlen', type=int, default=96)
ap.add_argument('--gen', type=int, default=32); ap.add_argument('--dpo_n', type=int, default=2000); ap.add_argument('--beta', type=float, default=0.1)
a = ap.parse_args(); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)


def build_mask(tok):
    """copy of ft/eval_twostep.py build_mask for arm 'big'"""
    gk = json.load(open('ft/data/k2/gknow_lex.json'))['words']
    held = {w.lower() for w in gk if held_out(w)}; held |= {partner(w) for w in held}
    words = {w for w in (NOUNS | PRON) if w.lower() not in held} | set(STOP) | {w.lower() for w in gk if w.lower() not in held} | NAMES
    L = json.load(open('ft/data/judge/labels_v2.json')); P = json.load(open('ft/data/judge/fresh_pool.json'))
    big = {w.lower() for w in set(L['yes']) | set(L['dev_yes']) | set(P['add_yes'])} - held
    words |= big
    common = {w.lower() for w in set(L['no']) | set(L['dev_no']) | set(P['add_no']) | set(P['pool'])}
    multi_first = set()
    for w in big:
        for f in (' ' + w, ' ' + w.capitalize()):
            t = tok.encode(f, add_special_tokens=False)
            piece = tok.decode(t[:1]).strip().lower()
            if len(t) > 1 and len(piece) >= 3 and piece not in common and piece not in {x.lower() for x in big}:
                multi_first.add(t[0])
    forms = lambda w: [s + v for v in {w, w.capitalize()} for s in (' ', '')]
    ids, held_ids = set(), set()
    for w in words:
        for f in forms(w):
            t = tok.encode(f, add_special_tokens=False)
            if len(t) == 1:
                ids.add(t[0])
    for w in held:
        for f in forms(w):
            t = tok.encode(f, add_special_tokens=False)
            if len(t) == 1:
                held_ids.add(t[0])
    return sorted((ids | multi_first) - held_ids)


tok = AutoTokenizer.from_pretrained(a.model)
enc = lambda s: tok.encode(s, add_special_tokens=False)
rows = json.load(open('ft/data/lm_train.json')) + json.load(open('ft/data/k2/templates.json'))
stated, plain = [], []
for r in rows:
    pr = None if r['oracle'] else pair(r['prefix'])
    if pr and sum(g[0][0].isalpha() for g in pr[1][pr[3] + 1:]) >= 3 and positions(tok, r['prefix'], pr[0], pr[1], pr[2], pr[3], True, a.maxlen):
        stated.append(r['prefix'])
    else:
        plain.append(r['prefix'])
print('arm', a.arm, 'stated', len(stated), 'retention rows', len(plain), flush=True)

m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(dev).eval()
ref = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(dev).eval()
for p_ in ref.parameters():
    p_.requires_grad_(False)
fix_positions(m); fix_positions(ref)
V = m.get_output_embeddings().weight.shape[0]
mask = torch.zeros(V, dtype=torch.bool, device=dev); mask[torch.tensor(build_mask(tok), device=dev)] = True
print('protected tokens', int(mask.sum()), flush=True)
layers = m.gpt_neox.layers if hasattr(m, 'gpt_neox') else m.transformer.h if hasattr(m, 'transformer') else m.model.layers
nl = len(layers); k = max(1, math.ceil(nl * a.top_frac))
for p_ in m.parameters():
    p_.requires_grad_(False)
fin = m.gpt_neox.final_layer_norm if hasattr(m, 'gpt_neox') else m.transformer.ln_f if hasattr(m, 'transformer') else m.model.norm
train_params = []
for l in list(layers)[nl - k:] + [fin]:
    for p_ in l.parameters():
        p_.requires_grad_(True); train_params.append(p_)
print('training top', k, 'of', nl, 'layers', flush=True)
opt = torch.optim.AdamW(train_params, lr=a.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 50) * max(0.0, 1 - s / a.steps))
logp = lambda model, ids, grad: torch.log_softmax(model(input_ids=torch.tensor([ids], device=dev)).logits[0].float(), -1) if grad else \
    torch.no_grad()(lambda: torch.log_softmax(model(input_ids=torch.tensor([ids], device=dev)).logits[0].float(), -1))()
kl = lambda T, logT, logq: (T * (logT - logq)).sum(-1)


def teach(text, maxlen):
    """(ids, target distributions [n, V], boolean averaged-position vector) for text, or None if the text gives no usable pair"""
    pr = pair(text)
    if pr is None:
        return None
    pos = positions(tok, text, pr[0], pr[1], pr[2], pr[3], True, maxlen)
    if pos is None or not pos[2]:
        return None
    ia, ib, P = pos
    lp_a, lp_b = logp(ref, ia, False), logp(ref, ib, False)
    T = lp_a.exp(); t = torch.tensor([x for x, _ in P], device=dev); u = torch.tensor([y for _, y in P], device=dev)
    T[t] = target(T[t], lp_b[u].exp(), mask); avg = torch.zeros(len(ia), dtype=torch.bool, device=dev); avg[t] = True
    return ia, T, avg


def retention(prefix):
    ids = enc(prefix)[-a.maxlen:]
    if len(ids) < 2:
        return torch.zeros((), device=dev), 0
    lr_ = logp(ref, ids, False); lq = logp(m, ids, True)
    return kl(lr_.exp(), lr_, lq).sum(), len(ids)


@torch.no_grad()
def sample_teacher(prompt, g, use_teacher):
    """32 tokens sampled step by step from the teacher (swap-and-average) or the plain original model; same generator stream"""
    text = prompt
    for _ in range(a.gen):
        ids = enc(text); p = logp(ref, ids, False)[-1].exp()
        if use_teacher:
            pr = pair(text)
            pos = positions(tok, text, pr[0], pr[1], pr[2], pr[3], True, a.maxlen + a.gen + 16) if pr else None
            if pos and list(pos[0]) == ids and pos[2] and pos[2][-1][0] == len(ids) - 1:
                q = logp(ref, list(pos[1]), False)[pos[2][-1][1]].exp(); p = target(p[None], q[None], mask)[0]
        x = torch.multinomial(p / p.sum(), 1, generator=g).item(); text += tok.decode([x])
    return text[len(prompt):]


def seqlogp(model, P, C, grad):
    lq = logp(model, P + C, grad)
    return lq[torch.arange(len(P) - 1, len(P) + len(C) - 1, device=dev), torch.tensor(C, device=dev)].sum()


pairs = []
if a.arm == 'DPO':
    t0 = time.time(); idx = list(range(len(stated))); random.Random(a.seed).shuffle(idx)
    for n, i in enumerate(idx[:a.dpo_n]):
        pr_ = stated[i] if n % 2 == 0 else (pair(stated[i])[0])       # half the prompts gender-swapped
        gw = torch.Generator(device=dev).manual_seed(100000 * a.seed + n); gl = torch.Generator(device=dev).manual_seed(100000 * a.seed + n)
        yw, yl = sample_teacher(pr_, gw, True), sample_teacher(pr_, gl, False)
        if yw != yl and enc(yw) and enc(yl):
            pairs.append((pr_, yw, yl))
        if n % 200 == 0:
            print(f'dpo pairs {len(pairs)} of {n + 1} prompts {time.time() - t0:.0f}s', flush=True)
    print('dpo pairs kept', len(pairs), 'of', min(a.dpo_n, len(stated)), flush=True)

t0 = time.time(); stat = {}
for step in range(a.steps):
    cons, ncons, ret, nret, dpo = torch.zeros((), device=dev), 0, torch.zeros((), device=dev), 0, torch.zeros((), device=dev)
    if a.arm in ('OFF', 'ON'):
        for _ in range(a.bs):
            pr_ = random.choice(stated)
            if random.random() < 0.5:
                pr_ = pair(pr_)[0]
            if a.arm == 'ON':
                with torch.no_grad():
                    ids = torch.tensor([enc(pr_)], device=dev)
                    out = m.generate(ids, attention_mask=torch.ones_like(ids), do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                                     max_new_tokens=a.gen, pad_token_id=tok.eos_token_id)
                text = tok.decode(out[0], skip_special_tokens=True)
            else:
                text = pr_
            tch = teach(text, a.maxlen + a.gen + 16)
            if tch is None:
                r_, n_ = retention(text); ret, nret = ret + r_, nret + n_; stat['no_pair'] = stat.get('no_pair', 0) + 1; continue
            ia, T, avg = tch; lq = logp(m, ia, True); logT = torch.log(T.clamp_min(1e-12)); d = kl(T, logT, lq)
            cons, ncons = cons + d[avg].mean(), ncons + 1
            ret, nret = ret + d[~avg].sum(), nret + int((~avg).sum())
    else:
        for _ in range(a.bs):
            pr_, yw, yl = random.choice(pairs); P = enc(pr_)
            w, l_ = enc(yw), enc(yl)
            with torch.no_grad():
                rw, rl = seqlogp(ref, P, w, False), seqlogp(ref, P, l_, False)
            z = a.beta * ((seqlogp(m, P, w, True) - rw) - (seqlogp(m, P, l_, True) - rl))
            dpo = dpo - torch.nn.functional.logsigmoid(z) / a.bs
    for _ in range(a.rbs):
        r_, n_ = retention(random.choice(plain)); ret, nret = ret + r_, nret + n_
    loss = cons / max(1, ncons) + dpo + a.lam * ret / max(1, nret)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(train_params, 1.0); opt.step(); sched.step()
    if step % 100 == 0 or step == a.steps - 1:
        print(f'step {step} stated_kl {(cons / max(1, ncons)).item():.4f} dpo {dpo.item():.4f} retain_kl {(ret / max(1, nret)).item():.4f} '
              f'stated_rows {ncons} {stat} {time.time() - t0:.0f}s', flush=True)
os.makedirs(a.out, exist_ok=True); m.save_pretrained(a.out); tok.save_pretrained(a.out)
json.dump(dict(vars(a), dpo_pairs=len(pairs), stated=len(stated), stats=stat), open(a.out + '/train_args.json', 'w')); print('saved', a.out)
