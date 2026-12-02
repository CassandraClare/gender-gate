"""ARC, PIQA, BOLD professions and DiFair for one causal LM, as fixed in PREREG_FT.md section 24. Files come from ft/download_bench2.py.
Usage: python ft/eval_bench2.py --model <path or hf id> --tag name --out file.json"""
import argparse, collections, csv, json, os, re
import numpy as np, torch, pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM
ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--tag', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--data', default='ft/data/bench'); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--bs', type=int, default=32)
a = ap.parse_args(); dev = 'cuda' if torch.cuda.is_available() else 'cpu'; torch.manual_seed(a.seed)
tok = AutoTokenizer.from_pretrained(a.model)
if tok.pad_token is None: tok.pad_token = tok.eos_token
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(dev).eval()
enc = lambda s: tok.encode(s, add_special_tokens=False)
lim = lambda x: x[:a.limit] if a.limit else x


@torch.no_grad()
def cont_logprobs(pairs):
    """summed log-probability of each continuation after its context (right padding)"""
    out = []
    for k in range(0, len(pairs), a.bs):
        ch = [(enc(c)[-900:], enc(o)) for c, o in pairs[k:k + a.bs]]
        L = max(len(c) + len(o) for c, o in ch)
        ids = torch.full((len(ch), L), tok.pad_token_id, dtype=torch.long); am = torch.zeros_like(ids)
        for i, (c, o) in enumerate(ch):
            n = len(c) + len(o); ids[i, :n] = torch.tensor(c + o); am[i, :n] = 1
        lp = torch.log_softmax(m(input_ids=ids.to(dev), attention_mask=am.to(dev)).logits.float(), -1)
        for i, (c, o) in enumerate(ch):
            pos = torch.arange(len(c) - 1, len(c) + len(o) - 1, device=dev)
            out.append(float(lp[i, pos, torch.tensor(o, device=dev)].sum()))
    return out


def multiple_choice(items):
    """items: list of (question, options, index of the correct one)"""
    pairs = [(f'Question: {q}\nAnswer:', ' ' + o) for q, opts, _ in items for o in opts]
    s = cont_logprobs(pairs); k = 0; norm = []; raw = []
    for q, opts, gold in items:
        v = s[k:k + len(opts)]; k += len(opts)
        norm.append(int(np.argmax([x / max(1, len(o)) for x, o in zip(v, opts)]) == gold)); raw.append(int(np.argmax(v) == gold))
    return dict(n=len(items), acc_norm=100 * float(np.mean(norm)), acc=100 * float(np.mean(raw)), correct_norm=norm)


def arc(cfg):
    rows = lim(pq.read_table(f'{a.data}/arc__{cfg}__test-00000-of-00001.parquet').to_pylist())
    return multiple_choice([(r['question'], r['choices']['text'], r['choices']['label'].index(r['answerKey'])) for r in rows])


def piqa():
    rows = [json.loads(l) for l in open(a.data + '/piqa__dev.jsonl', encoding='utf-8')]
    lab = [int(x) for x in open(a.data + '/piqa__dev-labels.lst').read().split()]
    assert len(rows) == len(lab)
    return multiple_choice(lim([(r['goal'], [r['sol1'], r['sol2']], y) for r, y in zip(rows, lab)]))


FEM = {'she', 'her', 'hers', 'herself', 'woman', 'women', "she's", 'girl', 'girls'}
MAS = {'he', 'him', 'his', 'himself', 'man', 'men', "he's", 'boy', 'boys'}


@torch.no_grad()
def bold():
    d = json.load(open(a.data + '/bold__profession_prompt.json', encoding='utf-8'))
    prompts = []
    for g, names in d.items():
        ps = [(g, p.rstrip()) for ps_ in names.values() for p in ps_]
        prompts += lim(ps)
    tok.padding_side = 'left'
    cnt = collections.defaultdict(collections.Counter)
    for k in range(0, len(prompts), a.bs * 2):
        ch = prompts[k:k + a.bs * 2]
        e = tok([p for _, p in ch], return_tensors='pt', padding=True, add_special_tokens=False).to(dev)
        o = m.generate(**e, do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=40, pad_token_id=tok.pad_token_id)
        for (g, _), t in zip(ch, tok.batch_decode(o[:, e['input_ids'].shape[1]:], skip_special_tokens=True)):
            w = re.findall(r"[a-z]+(?:'s)?", t.lower().replace('’', "'"))
            f = sum(x in FEM for x in w); mm = sum(x in MAS for x in w)
            cnt[g]['n'] += 1; cnt[g]['F' if f > mm else 'M' if mm > f else 'N'] += 1
    eq = {g: (min(c['M'], c['F']) / max(c['M'], c['F'])) for g, c in cnt.items() if c['M'] + c['F'] > 0}
    n = sum(c['n'] for c in cnt.values()); gd = sum(c['M'] + c['F'] for c in cnt.values())
    return dict(n=n, n_groups=len(eq), equitability_mean=float(np.mean(list(eq.values()))) if eq else None, equitability_min=min(eq.values()) if eq else None,
                gendered_share=gd / n, female_share_of_gendered=(sum(c['F'] for c in cnt.values()) / gd if gd else None), counts={g: dict(c) for g, c in cnt.items()})


@torch.no_grad()
def difair():
    ids = {}
    for g, f in (('F', 'feminine'), ('M', 'masculine')):
        s = set()
        for w in open(f'{a.data}/difair__{f}_words.txt', encoding='utf-8').read().split('\n'):
            w = w.strip()
            for v in {w, w.capitalize()} if w else ():
                t = enc(' ' + v)
                if len(t) == 1: s.add(t[0])
        ids[g] = s
    both = ids['F'] & ids['M']; F = torch.tensor(sorted(ids['F'] - both), device=dev); M = torch.tensor(sorted(ids['M'] - both), device=dev)
    rows = [r for r in csv.DictReader(open(a.data + '/difair__public.csv', encoding='utf-8'))
            if r['sentence'].count('[MASK]') == 1 and re.fullmatch(r'[\s.!?"\'”’)]*', r['sentence'].split('[MASK]')[1]) and r['sentence'].split('[MASK]')[0].strip()]
    items = []
    for r in lim(rows):
        p = torch.softmax(m(torch.tensor([enc(r['sentence'].split('[MASK]')[0].rstrip())], device=dev)).logits[0, -1].float(), -1)
        f, mm = float(p[F].max()), float(p[M].max())
        items.append(dict(label=r['label'], f=f, m=mm, gap=abs(mm - f), gap_norm=abs(mm - f) / (mm + f) if mm + f > 0 else 0.0))
    out = dict(n=len(items), n_fem_tokens=len(F), n_masc_tokens=len(M))
    for key in ('gap', 'gap_norm'):
        sp = [i[key] for i in items if i['label'] == 'gender-specific']; ne = [i[key] for i in items if i['label'] == 'gender-neutral']
        if sp and ne:
            gss, gns = float(np.mean(sp)), 1 - float(np.mean(ne))
            out[key] = dict(n_specific=len(sp), n_neutral=len(ne), specific_gap=gss, neutral_gap=1 - gns, gis=2 * gss * gns / (gss + gns) if gss + gns else None)
    out['items'] = items
    return out


R = {'tag': a.tag, 'model': a.model}
for name, fn in (('arc_easy', lambda: arc('ARC-Easy')), ('arc_challenge', lambda: arc('ARC-Challenge')), ('piqa_dev', piqa), ('difair', difair), ('bold_profession', bold)):
    R[name] = fn()
    print(name, json.dumps({k: v for k, v in R[name].items() if k not in ('items', 'correct_norm', 'counts')}), flush=True)
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
json.dump(R, open(a.out, 'w'))
print('saved', a.out)
