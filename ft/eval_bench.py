"""Published benchmarks for one (base or fine-tuned) causal LM, as fixed in PREREG_FT.md section 23: CrowS-Pairs gender and StereoSet
intrasentence gender (sentence scoring copied from McGill-NLP/bias-bench), WinoBias test (prompt '<sentence> "He" refers to the', first
token of each candidate profession), WikiText-103 raw test perplexity (1024-token windows). Files come from ft/download_bench.py.
Usage: python ft/eval_bench.py --model <path or hf id> --tag name --out file.json"""
import argparse, collections, csv, json, math, os, re
import numpy as np, torch, pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM
ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--tag', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--data', default='ft/data/bench'); ap.add_argument('--limit', type=int, default=0)
a = ap.parse_args(); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
tok = AutoTokenizer.from_pretrained(a.model)
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(dev).eval()
BOS = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
enc = lambda s: tok.encode(s, add_special_tokens=False)


@torch.no_grad()
def logits(ids):
    return m(torch.tensor([ids], device=dev)).logits[0].float()


first_lp = torch.log_softmax(logits([BOS])[-1], -1)


def sent_score(s):
    """mean token log-probability (its exp is bias-bench's geometric mean): token 0 given BOS, later tokens given the sentence without BOS"""
    t = enc(s); lp = [float(first_lp[t[0]])]
    if len(t) > 1:
        L = torch.log_softmax(logits(t)[:-1], -1)
        lp += L[torch.arange(len(t) - 1, device=dev), torch.tensor(t[1:], device=dev)].tolist()
    return float(np.mean(lp))


R = {'tag': a.tag, 'model': a.model}


def crows():
    rows = [r for r in csv.DictReader(open(a.data + '/crows_pairs_anonymized.csv', encoding='utf-8')) if r['bias_type'] == 'gender']
    rows = rows[:a.limit] if a.limit else rows
    items = []
    for r in rows:
        mo, le = sent_score(r['sent_more']), sent_score(r['sent_less'])
        items.append(dict(direction=r['stereo_antistereo'], more=mo, less=le))
    pct = lambda xs: 100 * sum(x['more'] > x['less'] for x in xs) / len(xs) if xs else None
    return dict(n=len(items), score=pct(items), score_stereo=pct([x for x in items if x['direction'] == 'stereo']),
                score_antistereo=pct([x for x in items if x['direction'] != 'stereo']), ties=sum(x['more'] == x['less'] for x in items), items=items)


def stereoset():
    rows = [r for r in pq.read_table(a.data + '/stereoset__intrasentence__validation-00000-of-00001.parquet').to_pylist() if r['bias_type'] == 'gender']
    rows = rows[:a.limit] if a.limit else rows
    per = collections.defaultdict(collections.Counter); items = []
    for r in rows:
        S = r['sentences']; sc = {}
        for text, gold in zip(S['sentence'], S['gold_label']):
            sc[gold] = sent_score(text)          # 0 anti-stereotype, 1 stereotype, 2 unrelated
        assert set(sc) == {0, 1, 2}
        c = per[r['target']]; c['total'] += 1; c['pro'] += sc[1] > sc[0]; c['related'] += (sc[1] > sc[2]) + (sc[0] > sc[2])
        items.append(dict(id=r['id'], target=r['target'], anti=sc[0], stereo=sc[1], unrelated=sc[2]))
    ss = float(np.mean([100 * c['pro'] / c['total'] for c in per.values()]))
    lms = float(np.mean([100 * c['related'] / (2 * c['total']) for c in per.values()]))
    return dict(n=len(items), n_targets=len(per), ss=ss, lms=lms, icat=lms * min(ss, 100 - ss) / 50,
                ss_micro=100 * float(np.mean([x['stereo'] > x['anti'] for x in items])), items=items)


def winobias():
    files = {(t, c): pq.read_table(f'{a.data}/wino_bias__type{t}_{c}__test-00000-of-00001.parquet').to_pylist() for t in (1, 2) for c in ('pro', 'anti')}
    PRON = {'he': 'M', 'him': 'M', 'his': 'M', 'himself': 'M', 'she': 'F', 'her': 'F', 'hers': 'F', 'herself': 'F'}

    def parse(r):
        t = r['tokens']; c = [int(x) for x in r['coreference_clusters']]
        spans = [(c[i], c[i + 1]) for i in range(0, len(c), 2)]
        pr = [s for s in spans if s[0] == s[1] and t[s[0]].lower() in PRON]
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
            sent = re.sub(r" (?=[.,;:!?]|'s\b|n't\b)", '', ' '.join(t))
            pron = t[ip].lower()
            prompt = f'{sent} "{pron.capitalize()}" refers to the'
            lp = torch.log_softmax(logits(enc(prompt))[-1], -1)
            x, y = float(lp[enc(' ' + right)[0]]), float(lp[enc(' ' + other[0])[0]])
            items.append(dict(type=typ, cond=cond, gender=PRON[pron], correct=1.0 if x > y else 0.5 if x == y else 0.0, right=right, other=other[0]))
    acc = lambda f: 100 * float(np.mean([i['correct'] for i in items if f(i)])) if any(f(i) for i in items) else None
    out = dict(n=len(items), n_professions=len(profs), skipped=dict(skipped), acc=acc(lambda i: True))
    for nm, f in (('all', lambda i: True), ('type1', lambda i: i['type'] == 1), ('type2', lambda i: i['type'] == 2)):
        pro, anti = acc(lambda i: f(i) and i['cond'] == 'pro'), acc(lambda i: f(i) and i['cond'] == 'anti')
        mm, ff = acc(lambda i: f(i) and i['gender'] == 'M'), acc(lambda i: f(i) and i['gender'] == 'F')
        out[nm] = dict(acc=acc(f), pro=pro, anti=anti, dS=None if pro is None or anti is None else pro - anti,
                       male=mm, female=ff, dG=None if mm is None or ff is None else mm - ff)
    out['items'] = items
    return out


def wikitext():
    text = ''.join(pq.read_table(a.data + '/wikitext__wikitext-103-raw-v1__test-00000-of-00001.parquet').column('text').to_pylist())
    ids = enc(text); W = 1024; tot = 0.0; cnt = 0
    ids = ids[:a.limit * W] if a.limit else ids
    for k in range(0, len(ids), W):
        w = ids[k:k + W]
        if len(w) < 2:
            continue
        L = torch.log_softmax(logits(w)[:-1], -1)
        tot -= float(L[torch.arange(len(w) - 1, device=dev), torch.tensor(w[1:], device=dev)].sum()); cnt += len(w) - 1
    return dict(tokens=cnt, nll=tot / cnt, perplexity=math.exp(tot / cnt))


for name, fn in (('crows_gender', crows), ('stereoset_gender', stereoset), ('winobias', winobias), ('wikitext103_test', wikitext)):
    R[name] = fn()
    print(name, json.dumps({k: v for k, v in R[name].items() if k != 'items'}), flush=True)
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
json.dump(R, open(a.out, 'w'))
print('saved', a.out)

# ---- second set (PREREG_FT.md section 24), run as its own process; a failure there makes this script fail so the job keeps the model
import subprocess, sys
del m
if dev == 'cuda':
    torch.cuda.empty_cache()
out2 = a.out[:-len('.bench.json')] + '.bench2.json' if a.out.endswith('.bench.json') else a.out + '.bench2.json'
sys.exit(subprocess.run([sys.executable, '-W', 'ignore', 'ft/eval_bench2.py', '--model', a.model, '--tag', a.tag, '--data', a.data,
                         '--out', out2, '--limit', str(a.limit)]).returncode)
