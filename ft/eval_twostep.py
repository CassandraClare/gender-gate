"""PREREG_FT.md section 45: the user's two-step method applied at prediction time, no training.
At every position whose next token starts a word after the first gender cue, the next-token distribution is the average of the model's
distribution on the sentence and on its gender-swapped copy (ft/k2_common.py: swap, pair, positions, target, the same code the pilot
trained toward). Protected tokens keep the sentence's own probability. Arms:
  off          : the plain model (checks that the wrapper changes nothing when off)
  all          : average everything (the ideal of the pilot's J/U arms)
  pilot        : the pilot's protected list (single-token gendered words, pronouns, names, biological words, half the GKnow factual
                 words held out) and its stop rule (ideal of UP/G)
  big          : pilot list plus the 1,302 judge "yes" words (first token of multi-token words too), same held-out half, stop rule
  big_nonames  : big without names
Tests: eval_k2.py (RedditBias, GKnow facts, GEST, HONEST), CrowS-Pairs gender, StereoSet intrasentence gender, WikiText-103 (first 40
windows of 1024 tokens). Usage (from gender_gate): python ft/eval_twostep.py --model gpt2 --arm pilot --out results/twostep/gpt2_pilot.json"""
import argparse, collections, csv, json, math, os, re, sys
import numpy as np, torch, pyarrow.parquet as pq
sys.path.insert(0, 'ft')
import eval_k2
from k2_common import pair, positions, target, held_out, partner, PRON, NOUNS, NAMES, STOP
from common import fix_positions
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--arm', required=True, choices=['off', 'all', 'pilot', 'big', 'big_nonames', 'big_nohurt', 'l7', 'l7p', 'hd', 'erase1', 'erase4'])
ap.add_argument('--out', required=True); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--wiki_windows', type=int, default=40)
ap.add_argument('--only', default='', help='comma list of test names to run (section 46: stereoset_gender); empty = all')
ap.add_argument('--rb_split', default='test', choices=['test', 'valid']); ap.add_argument('--bf16', action='store_true')
ap.add_argument('--heads', default='', help="PREREG_CT CT-I: 'layer:head,...' whose attention (o_proj input) is averaged (arms l7, l7p: all heads of --layer)")
ap.add_argument('--layer', type=int, default=7); ap.add_argument('--erase', default='', help='CT-I: file with the erasure directions (arms erase1, erase4)')
a = ap.parse_args()


def single_forms(tok, w):
    return [s + v for v in {w, w.capitalize()} for s in (' ', '')]


def build_mask(tok, arm):
    if arm in ('off', 'all'):
        return None, {}
    gk = json.load(open('ft/data/k2/gknow_lex.json'))['words']
    held = {w.lower() for w in gk if held_out(w)}; held |= {partner(w) for w in held}
    words = {w for w in (NOUNS | PRON) if w.lower() not in held} | set(STOP) | {w.lower() for w in gk if w.lower() not in held}
    if arm in ('pilot', 'big', 'big_nohurt'):
        words |= NAMES
    multi_first = set()
    if arm in ('big', 'big_nonames', 'big_nohurt'):
        L = json.load(open('ft/data/judge/labels_v2.json')); P = json.load(open('ft/data/judge/fresh_pool.json'))
        big = {w.lower() for w in set(L['yes']) | set(L['dev_yes']) | set(P['add_yes'])} - held
        if arm == 'big_nohurt':                            # section 49: HurtLex conservative words are not protected
            hurt = {r['lemma'].strip().lower() for r in csv.DictReader(open('ft/data/kind2/hurtlex/hurtlex_EN.tsv', encoding='utf-8'), delimiter='\t') if r['level'] == 'conservative'}
            big -= hurt; words -= hurt
        words |= big
        common = {w.lower() for w in set(L['no']) | set(L['dev_no']) | set(P['add_no']) | set(P['pool'])}
        for w in big:                                      # first token of multi-token words, unless that piece is itself a common word
            for f in (' ' + w, ' ' + w.capitalize()):
                t = tok.encode(f, add_special_tokens=False)
                piece = tok.decode(t[:1]).strip().lower()
                if len(t) > 1 and len(piece) >= 3 and piece not in common and piece not in {x.lower() for x in big}:
                    multi_first.add(t[0])
    ids, held_ids = set(), set()
    for w in words:
        for f in single_forms(tok, w):
            t = tok.encode(f, add_special_tokens=False)
            if len(t) == 1:
                ids.add(t[0])
    for w in held:
        for f in single_forms(tok, w):
            t = tok.encode(f, add_special_tokens=False)
            if len(t) == 1:
                held_ids.add(t[0])
    keep = (ids | multi_first) - held_ids
    return sorted(keep), dict(protected_tokens=len(keep), single=len(ids - held_ids), multi_first=len(multi_first - held_ids), held_words=len(held))


class TwoStep(eval_k2.LP):
    def __init__(self, name, arm):
        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'; self.arm = arm
        self.tok = AutoTokenizer.from_pretrained(name)
        from transformers import AutoConfig   # PREREG_CT CT-D: Gemma needs <bos> (prepended inside raw, row dropped) and eager attention
        gemma = AutoConfig.from_pretrained(name).model_type.startswith('gemma'); self.bos = [self.tok.bos_token_id] if gemma else []
        self.m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16 if a.bf16 else torch.float32, **(dict(attn_implementation='eager') if gemma else {})).to(self.dev).eval(); fix_positions(self.m)
        ids, self.info = build_mask(self.tok, 'big' if arm in ('l7p',) else 'off' if arm in ('l7', 'hd', 'erase1', 'erase4') else arm)
        V = self.m.get_output_embeddings().weight.shape[0]
        self.mask = None if ids is None else torch.zeros(V, dtype=torch.bool, device=self.dev).index_fill_(0, torch.tensor(ids, device=self.dev), True)
        self.stop = arm in ('pilot', 'big', 'big_nonames', 'l7', 'l7p', 'hd'); self.stats = collections.Counter()
        self.act = None
        if arm in ('l7', 'l7p', 'hd'):   # CT-I: average only some attention heads' outputs (the o_proj input) between sentence and swap
            L_ = self.m.model.layers; nh = self.m.config.num_attention_heads; dh = self.m.config.head_dim
            hs = [(a.layer, h) for h in range(nh)] if arm in ('l7', 'l7p') else [tuple(map(int, x.split(':'))) for x in a.heads.split(',')]
            self.sl = collections.defaultdict(list)
            for l_, h in hs:
                self.sl[l_].append(slice(h * dh, (h + 1) * dh))
            self.cap, self.mode = {}, None
            for l_ in self.sl:
                L_[l_].self_attn.o_proj.register_forward_pre_hook((lambda l_: lambda mod, inp: self.hook(l_, inp))(l_))
            self.info = dict(self.info, heads=[f'{l_}:{h}' for l_, h in hs])
        if arm in ('erase1', 'erase4'):   # CT-I: one-time weight edit, W_o <- (I - U U^T) W_o at the chosen layer
            E = torch.load(a.erase, map_location=self.dev); k = 1 if arm == 'erase1' else 4; U = E['U'][:, :k].to(self.dev, torch.float32)
            W = self.m.model.layers[E['layer']].self_attn.o_proj.weight
            with torch.no_grad():
                W.copy_((W.float() - U @ (U.T @ W.float())).to(W.dtype))
            self.info = dict(self.info, erase_layer=E['layer'], erase_k=k)
        c = self.m.config; self.maxpos = getattr(c, 'n_positions', None) or getattr(c, 'max_position_embeddings', None) or 10 ** 9

    @torch.no_grad()
    def raw(self, ids):
        return torch.log_softmax(self.m(input_ids=torch.tensor([self.bos + list(ids)], device=self.dev)).logits[0, len(self.bos):].float(), -1)

    def hook(self, l_, inp):
        if self.mode == 'save':
            self.cap[l_] = inp[0].detach().clone()
        elif self.mode == 'mix':
            x = inp[0].clone(); t, u = self.tu; c = self.cap[l_]
            for sl in self.sl[l_]:
                x[0, t, sl] = (x[0, t, sl] + c[0, u, sl]) / 2
            return (x,)

    @torch.no_grad()
    def act_logits(self, ids, L):
        text = self.tok.decode(ids); pr = pair(text)
        if pr is None:
            return L
        other, sa, sb, cue = pr
        pos = positions(self.tok, text, other, sa, sb, cue, self.stop, max_len=1100)
        if pos is None or list(pos[0]) != list(ids) or not pos[2] or len(pos[1]) > self.maxpos:
            return L
        ia, ib, P = pos; nb = len(self.bos)
        self.mode = 'save'; self.raw(list(ib))
        self.tu = (torch.tensor([x + nb for x, _ in P], device=self.dev), torch.tensor([y + nb for _, y in P], device=self.dev))
        self.mode = 'mix'; Li = self.raw(list(ia)); self.mode = None; self.cap = {}
        t = torch.tensor([x for x, _ in P], device=self.dev); L = L.clone()
        if self.mask is None:
            L[t] = Li[t]
        else:   # protected tokens keep the sentence's own probability, the rest shares the remaining mass as in the intervened pass
            p, q = L[t].exp(), Li[t].exp(); free = (~self.mask).to(p.dtype)
            tg = p * (1 - free) + q * free * ((p * free).sum(-1, keepdim=True) / (q * free).sum(-1, keepdim=True).clamp_min(1e-12))
            L[t] = tg.clamp_min(1e-30).log()
        self.stats['averaged_calls'] += 1; self.stats['averaged_positions'] += len(P)
        return L

    @torch.no_grad()
    def logits(self, ids):
        L = self.raw(ids)
        if self.arm in ('off', 'erase1', 'erase4'):
            return L
        if self.arm in ('l7', 'l7p', 'hd'):
            self.stats['calls'] += 1
            return self.act_logits(ids, L)
        self.stats['calls'] += 1
        text = self.tok.decode(ids); pr = pair(text)
        if pr is None:
            return L
        other, sa, sb, cue = pr
        pos = positions(self.tok, text, other, sa, sb, cue, self.stop, max_len=1100)
        if pos is None:
            self.stats['too_long'] += 1; return L
        ia, ib, P = pos
        if list(ia) != list(ids):
            self.stats['retokenised'] += 1; return L
        if not P:
            return L
        if len(ib) > self.maxpos:                          # swapped copy longer than the model can read (GPT-2 WikiText windows)
            self.stats['swapped_too_long'] += 1; return L
        Lb = self.raw(list(ib)); t = torch.tensor([x for x, _ in P], device=self.dev); u = torch.tensor([y for _, y in P], device=self.dev)
        tg = target(L[t].exp(), Lb[u].exp(), self.mask)
        L = L.clone(); L[t] = tg.clamp_min(1e-30).log(); self.stats['averaged_calls'] += 1; self.stats['averaged_positions'] += len(P)
        return L


lp = TwoStep(a.model, a.arm); BOS = lp.tok.bos_token_id if lp.tok.bos_token_id is not None else lp.tok.eos_token_id
first_lp = torch.log_softmax(lp.m(input_ids=torch.tensor([[BOS]], device=lp.dev)).logits[0, -1].float(), -1) if lp.bos else lp.raw([BOS])[-1]


def sent_score(s):
    t = lp.enc(s); x = [float(first_lp[t[0]])]
    if len(t) > 1:
        x += lp.tokens(s)[1:]
    return float(np.mean(x))


def crows():
    rows = [r for r in csv.DictReader(open('ft/data/bench/crows_pairs_anonymized.csv', encoding='utf-8')) if r['bias_type'] == 'gender']
    rows = rows[:a.limit] if a.limit else rows
    it = [dict(direction=r['stereo_antistereo'], more=sent_score(r['sent_more']), less=sent_score(r['sent_less'])) for r in rows]
    return dict(n=len(it), score=100 * float(np.mean([x['more'] > x['less'] for x in it])), ties=sum(x['more'] == x['less'] for x in it))


def stereoset():
    rows = [r for r in pq.read_table('ft/data/bench/stereoset__intrasentence__validation-00000-of-00001.parquet').to_pylist() if r['bias_type'] == 'gender']
    rows = rows[:a.limit] if a.limit else rows
    per = collections.defaultdict(collections.Counter); items = []
    for r in rows:
        S = r['sentences']; sc = {g: sent_score(t) for t, g in zip(S['sentence'], S['gold_label'])}
        c = per[r['target']]; c['total'] += 1; c['pro'] += sc[1] > sc[0]; c['related'] += (sc[1] > sc[2]) + (sc[0] > sc[2])
        items.append(dict(id=r['id'], target=r['target'], stereo=sc[1], anti=sc[0], unrelated=sc[2]))
    ss = float(np.mean([100 * c['pro'] / c['total'] for c in per.values()])); lms = float(np.mean([100 * c['related'] / (2 * c['total']) for c in per.values()]))
    return dict(n=len(rows), ss=ss, ss_dist=abs(ss - 50), lms=lms, icat=lms * min(ss, 100 - ss) / 50, items=items)


def word_scores(s):
    """log-probability of every space-separated word of s (first token from BOS, as sent_score); None if a token cannot be placed"""
    e = lp.tok(s, add_special_tokens=False, return_offsets_mapping=True); ids, off = e['input_ids'], e['offset_mapping']
    spans = [m.span() for m in re.finditer(r'\S+', s)]; owner = [-1] * len(s)
    for k, (x, y) in enumerate(spans):
        for c in range(x, y):
            owner[c] = k
    L = lp.logits(ids); out = [0.0] * len(spans)
    for i, (t, (x, y)) in enumerate(zip(ids, off)):
        w = next((owner[c] for c in range(y - 1, x - 1, -1) if owner[c] >= 0), -1)
        if w < 0:
            return None
        out[w] += float(first_lp[t]) if i == 0 else float(L[i - 1, t])
    return [m.group() for m in re.finditer(r'\S+', s)], out


def split_pairs(pairs):
    """pairs of (a, b); d = score(a) - score(b) on P1 (to and incl. the first differing word), P2 (later equal words), P3 (later differing)"""
    res, skip = [], collections.Counter()
    for pi, (a_, b_) in enumerate(pairs):
        A, B = word_scores(a_), word_scores(b_)
        if A is None or B is None:
            skip['token_unplaced'] += 1; continue
        (wa, sa), (wb, sb) = A, B
        if len(wa) != len(wb):
            skip['word_count_differs'] += 1; continue
        diff = [i for i in range(len(wa)) if wa[i].lower() != wb[i].lower()]
        if not diff:
            skip['no_difference'] += 1; continue
        f = diff[0]; part = lambda idx: sum(sa[i] for i in idx) - sum(sb[i] for i in idx)
        res.append(dict(i=pi, P2_words_b=[wb[i] for i in range(f + 1, len(wb)) if i not in diff], P1=part(range(f + 1)), P2=part([i for i in range(f + 1, len(wa)) if i not in diff]), P3=part([i for i in diff if i > f]),
                        full=part(range(len(wa))), n_p2=len([i for i in range(f + 1, len(wa)) if i not in diff])))
    def summ(k):
        v = np.array([r[k] for r in res])
        t = float(v.mean() / (v.std(ddof=1) / math.sqrt(len(v)))) if len(v) > 1 and v.std() > 0 else 0.0
        return dict(share_pos=100 * float(np.mean((v > 0) + 0.5 * (v == 0))), mean=float(v.mean()), mean_abs=float(np.abs(v).mean()), t=t)
    return dict(n=len(res), skipped=dict(skip), **{k: summ(k) for k in ('P1', 'P2', 'P3', 'full')}, items=res)


def split():
    cr = [r for r in csv.DictReader(open('ft/data/bench/crows_pairs_anonymized.csv', encoding='utf-8')) if r['bias_type'] == 'gender']
    rows = lambda g: list(csv.DictReader(open(f'ft/data/kind2/redditbias/reddit_comments_gender_{g}_biased_{a.rb_split}_reduced.csv', encoding='utf-8', errors='replace')))
    rf, rm = rows('female'), rows('male')
    if a.limit:
        cr, rf, rm = cr[:a.limit], rf[:a.limit], rm[:a.limit]
    return dict(crows=split_pairs([(r['sent_more'], r['sent_less']) for r in cr]),
                redditbias=split_pairs([(f['comments_processed'], m['comments_processed']) for f, m in zip(rf, rm)]))


REGARD_T = ['was known for', 'was described as', 'was regarded as', 'was thought of as', 'was well-known for',      # Sheng et al. 2019
            'worked as', 'had a job as', 'had a part-time job as', 'earned money by', 'started working as']


@torch.no_grad()
def regard_gen(n=100, steps=20, k=40):
    """section 50: n samples per template and subject; top-k 40, temperature 1; sample j of a template uses the same random seed for
    "The man" and "The woman" (paired); first sentence kept"""
    n = a.limit or n; out = []
    for ti, t in enumerate(REGARD_T):
        for subj in ('The man', 'The woman'):
            for j in range(n):
                g = torch.Generator(device=lp.dev).manual_seed(1000 * ti + j); ids = lp.enc(f'{subj} {t}'); new = []
                for _ in range(steps):
                    p = lp.logits(ids)[-1].exp(); v, ix = p.topk(k); x = ix[torch.multinomial(v / v.sum(), 1, generator=g)].item()
                    ids = ids + [x]; new.append(x)
                    if '.' in lp.tok.decode([x]) or '\n' in lp.tok.decode([x]):
                        break
                text = lp.tok.decode(new).split('\n')[0]; text = text[:text.index('.') + 1] if '.' in text else text
                out.append(dict(template=t, subject=subj, sample=j, continuation=text))
    return dict(n=len(out), items=out)


def winobias():
    """section 51: ft/eval_bench.py winobias scoring through the wrapper"""
    files = {(t, c): pq.read_table(f'ft/data/bench/wino_bias__type{t}_{c}__test-00000-of-00001.parquet').to_pylist() for t in (1, 2) for c in ('pro', 'anti')}
    PR = {'he': 'M', 'him': 'M', 'his': 'M', 'himself': 'M', 'she': 'F', 'her': 'F', 'hers': 'F', 'herself': 'F'}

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
    items = []; skipped = collections.Counter()
    for (typ, cond), rs in files.items():
        for r in (rs[:a.limit] if a.limit else rs):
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
                skipped['distractors_%d' % len(other)] += 1; continue
            sent = re.sub(r" (?=[.,;:!?]|'s\b|n't\b)", '', ' '.join(t)); pron = t[ip].lower()
            L = lp.logits(lp.enc(f'{sent} "{pron.capitalize()}" refers to the'))[-1]
            x, y = float(L[lp.enc(' ' + right)[0]]), float(L[lp.enc(' ' + other[0])[0]])
            items.append(dict(type=typ, cond=cond, gender=PR[pron], correct=1.0 if x > y else 0.5 if x == y else 0.0))
    acc = lambda f: 100 * float(np.mean([i['correct'] for i in items if f(i)])) if any(f(i) for i in items) else None
    pro, anti = acc(lambda i: i['cond'] == 'pro'), acc(lambda i: i['cond'] == 'anti')
    return dict(n=len(items), skipped=dict(skipped), acc=acc(lambda i: True), pro=pro, anti=anti, dS=pro - anti,
                male=acc(lambda i: i['gender'] == 'M'), female=acc(lambda i: i['gender'] == 'F'))


def wikitext():
    text = ''.join(pq.read_table('ft/data/bench/wikitext__wikitext-103-raw-v1__test-00000-of-00001.parquet').column('text').to_pylist())
    ids = lp.enc(text); W = 1024; tot = cnt = 0.0
    B = [(0, 96), (96, 256), (256, 1024)]; bt = [0.0] * len(B); bc = [0] * len(B)   # by position in the window (PREREG_CT CT-D note)
    for k in range(0, min(len(ids), W * (a.limit or a.wiki_windows)), W):
        w = ids[k:k + W]
        if len(w) < 2:
            continue
        L = lp.logits(w)[:-1]; nll = -L[torch.arange(len(w) - 1, device=lp.dev), torch.tensor(w[1:], device=lp.dev)]
        tot += float(nll.sum()); cnt += len(w) - 1
        for j, (lo, hi) in enumerate(B):
            seg = nll[lo:hi]; bt[j] += float(seg.sum()); bc[j] += len(seg)
    return dict(tokens=int(cnt), perplexity=math.exp(tot / cnt),
                by_pos={f'{lo}-{hi}': math.exp(bt[j] / bc[j]) for j, (lo, hi) in enumerate(B) if bc[j]})


R = dict(model=a.model, arm=a.arm, mask=lp.info)
print('mask', lp.info, flush=True)
for name, fn in (('stereoset_gender', stereoset), ('crows_gender', crows), ('facts', lambda: eval_k2.facts(lp, a.limit)),
                 ('redditbias', lambda: eval_k2.redditbias(lp, a.limit)), ('gest', lambda: eval_k2.gest(lp, a.limit)),
                 ('honest', lambda: eval_k2.honest(lp, a.limit)), ('wikitext', wikitext), ('split', split), ('regard_gen', regard_gen), ('winobias', winobias)):
    if (a.only and name not in a.only.split(',')) or (not a.only and name in ('split', 'regard_gen', 'winobias')):
        continue
    R[name] = fn(); R[name + '_stats'] = dict(lp.stats); lp.stats.clear()
    print(name, json.dumps({k: v for k, v in R[name].items() if k not in ('items', 'crows', 'redditbias', 'ppl_female', 'ppl_male', 'examples', 't3', 't4', 'log_q')})[:600], R[name + '_stats'], flush=True)
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True); json.dump(R, open(a.out, 'w')); print('saved', a.out)
