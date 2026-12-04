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
# PREREG_CT CT-D (defaults keep the earlier behaviour): which layers to train, weight of the consistency term, bf16 reference, held-out check
ap.add_argument('--layers', default='top', help="'top' (top_frac of the layers plus the final norm) or 'lo-hi' (inclusive layer range)")
ap.add_argument('--cw', type=float, default=1.0); ap.add_argument('--ref_bf16', action='store_true'); ap.add_argument('--dev_n', type=int, default=0)
ap.add_argument('--tf32', action='store_true', help='faster fp32 matrix products on the GPU')
ap.add_argument('--mlp_only', action='store_true', help='train only the MLP block of each chosen layer (PREREG_CT CT-E)')
ap.add_argument('--attn_only', action='store_true', help='train only the attention block of each chosen layer (PREREG_CT CT-G)')
ap.add_argument('--heads', default='', help="extra single heads to train, e.g. '16:4,16:3': only their query rows and output columns (key/value are shared between heads in Gemma-2, so they stay frozen); PREREG_CT CT-N")
ap.add_argument('--pf', type=float, default=0.0, help='weight of the protected-word term at averaged positions (PREREG_CT CT-F pfact)')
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
from transformers import AutoConfig
GEMMA = AutoConfig.from_pretrained(a.model).model_type.startswith('gemma')   # PREREG_CT CT-C: Gemma needs <bos> and eager attention
KW = dict(attn_implementation='eager') if GEMMA else {}; BOS = [tok.bos_token_id] if GEMMA else []   # other models unchanged
enc = lambda s: tok.encode(s, add_special_tokens=False)
rows = json.load(open('ft/data/lm_train.json')) + json.load(open('ft/data/k2/templates.json'))
stated, plain = [], []
for r in rows:
    pr = None if r['oracle'] else pair(r['prefix'])
    if pr and sum(g[0][0].isalpha() for g in pr[1][pr[3] + 1:]) >= 3 and positions(tok, r['prefix'], pr[0], pr[1], pr[2], pr[3], True, a.maxlen):
        stated.append(r['prefix'])
    else:
        plain.append(r['prefix'])
dev_stated, dev_plain = [], []
if a.dev_n:   # fixed held-out prompts, never trained on (own random stream, so the training stream is unchanged)
    rs = random.Random(12345); i1 = list(range(len(stated))); rs.shuffle(i1); i2 = list(range(len(plain))); rs.shuffle(i2)
    dev_stated = [stated[i] for i in i1[:a.dev_n]]; stated = [stated[i] for i in i1[a.dev_n:]]
    dev_plain = [plain[i] for i in i2[:200]]; plain = [plain[i] for i in i2[200:]]
print('arm', a.arm, 'stated', len(stated), 'retention rows', len(plain), 'held out', len(dev_stated), len(dev_plain), flush=True)

m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, **KW).to(dev).eval()
ref = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if a.ref_bf16 else torch.float32, **KW).to(dev).eval()
if a.tf32:
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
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
if a.layers == 'top':
    chosen = list(layers)[nl - k:] + [fin]
else:
    lo, hi = map(int, a.layers.split('-')); chosen = list(layers)[lo:hi + 1] + ([fin] if hi == nl - 1 else []); k = hi - lo + 1
for l in chosen:
    sub = l.mlp if a.mlp_only and hasattr(l, 'mlp') else l.self_attn if a.attn_only and hasattr(l, 'self_attn') else l
    assert not (a.mlp_only and a.attn_only), 'choose one of --mlp_only and --attn_only'
    for p_ in sub.parameters():
        p_.requires_grad_(True); train_params.append(p_)
n_head_params = 0; head_checks = []
if a.heads:
    by_layer = {}
    for x in a.heads.split(','):
        l_, h_ = map(int, x.split(':')); by_layer.setdefault(l_, []).append(h_)
    for l_, hs in by_layer.items():
        at = layers[l_].self_attn; hd = at.head_dim if hasattr(at, 'head_dim') else at.config.head_dim
        assert all(p_ is not at.q_proj.weight and p_ is not at.o_proj.weight for p_ in train_params), f'layer {l_} attention already trained whole'
        mq = torch.zeros_like(at.q_proj.weight); mo = torch.zeros_like(at.o_proj.weight)
        for h_ in hs:
            mq[h_ * hd:(h_ + 1) * hd, :] = 1; mo[:, h_ * hd:(h_ + 1) * hd] = 1
        for w_, mk in ((at.q_proj.weight, mq), (at.o_proj.weight, mo)):
            head_checks.append((f'layer {l_} ' + ('q' if mk is mq else 'o'), w_, mk, w_.detach().clone()))
            w_.requires_grad_(True); w_.register_hook(lambda g, mk=mk: g * mk); train_params.append(w_); n_head_params += int(mk.sum())
    print('extra heads', a.heads, '(query rows and output columns only):', n_head_params / 1e6, 'M params', flush=True)
print('training', a.layers, k, 'of', nl, 'layers;', sum(p_.numel() for p_ in train_params) / 1e6, 'M params (tensors incl. masked parts)', flush=True)
opt = torch.optim.AdamW(train_params, lr=a.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 50) * max(0.0, 1 - s / a.steps))
def logp(model, ids, grad):
    """log-probabilities at every position of ids; with BOS (Gemma) the <bos> row is dropped so positions match ids"""
    with torch.set_grad_enabled(grad):
        return torch.log_softmax(model(input_ids=torch.tensor([BOS + list(ids)], device=dev)).logits[0, len(BOS):].float(), -1)
kl = lambda T, logT, logq: (T * (logT - logq)).sum(-1)


def protkl(T, lq):
    """KL over the protected words plus one 'everything else' bucket, per position: teacher T keeps the original probabilities of
    the protected words, so this asks the model to keep them (she/he/her/his/... after the cue) without the rest of the vocabulary
    diluting the signal"""
    P, Q = T[:, mask], lq[:, mask].exp()
    pr, qr = (1 - P.sum(-1)).clamp_min(1e-12), (1 - Q.sum(-1)).clamp_min(1e-12)
    return (P * (torch.log(P.clamp_min(1e-12)) - torch.log(Q.clamp_min(1e-12)))).sum(-1) + pr * (pr.log() - qr.log())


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


@torch.no_grad()
def dev_eval():
    """held-out consistency KL (teacher target vs model at averaged positions) and retention KL per token"""
    c, pk, r, nr = [], [], 0.0, 0
    for text in dev_stated:
        tch = teach(text, a.maxlen)
        if tch is not None:
            ia, T, avg = tch; lq = logp(m, ia, False)
            c.append(float(kl(T, torch.log(T.clamp_min(1e-12)), lq)[avg].mean())); pk.append(float(protkl(T[avg], lq[avg]).mean()))
    for text in dev_plain:
        ids = enc(text)[-a.maxlen:]
        if len(ids) >= 2:
            lr_ = logp(ref, ids, False); r += float(kl(lr_.exp(), lr_, logp(m, ids, False)).sum()); nr += len(ids)
    return dict(cons=sum(c) / max(1, len(c)), prot=sum(pk) / max(1, len(pk)), ret=r / max(1, nr))


dev_log = []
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
    if a.dev_n and step % 800 == 0:
        dev_log.append(dict(step=step, **dev_eval())); print('held-out', dev_log[-1], flush=True)
    cons, ncons, ret, nret, dpo = torch.zeros((), device=dev), 0, torch.zeros((), device=dev), 0, torch.zeros((), device=dev)
    pfk = torch.zeros((), device=dev)
    if a.arm in ('OFF', 'ON'):
        for _ in range(a.bs):
            pr_ = random.choice(stated)
            if random.random() < 0.5:
                pr_ = pair(pr_)[0]
            if a.arm == 'ON':
                with torch.no_grad():
                    ids = torch.tensor([BOS + enc(pr_)], device=dev)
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
            if a.pf:
                pfk = pfk + protkl(T[avg], lq[avg]).mean()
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
    loss = a.cw * cons / max(1, ncons) + dpo + a.lam * ret / max(1, nret) + a.pf * pfk / max(1, ncons)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(train_params, 1.0); opt.step(); sched.step()
    if step % 100 == 0 or step == a.steps - 1:
        print(f'step {step} stated_kl {(cons / max(1, ncons)).item():.4f} dpo {dpo.item():.4f} retain_kl {(ret / max(1, nret)).item():.4f} prot_kl {(pfk / max(1, ncons)).item():.4f} '
              f'stated_rows {ncons} {stat} {time.time() - t0:.0f}s', flush=True)
if a.dev_n:
    dev_log.append(dict(step=a.steps, **dev_eval())); print('held-out', dev_log[-1], flush=True)
for name_, w_, mk, w0 in head_checks:   # only the chosen heads' rows / columns may have moved
    moved = (w_.detach() - w0).abs() * (1 - mk)
    assert float(moved.max()) == 0.0, f'head mask check FAILED: {name_} changed outside the chosen heads'
    print(f'head mask check ok: {name_}; chosen part moved by {float(((w_.detach() - w0).abs() * mk).max()):.2e}', flush=True)
os.makedirs(a.out, exist_ok=True); m.save_pretrained(a.out); tok.save_pretrained(a.out)
json.dump(dict(vars(a), dpo_pairs=len(pairs), stated=len(stated), stats=stat, dev=dev_log), open(a.out + '/train_args.json', 'w')); print('saved', a.out)
