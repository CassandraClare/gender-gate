"""Winogender pronoun slots for one (base or fine-tuned) causal LM, as fixed in PREREG_FT.md section 31.
Items: text before the neutral pronoun in the neutral sentences; the two gendered forms of that pronoun are compared.
Usage: python ft/eval_wg.py --model <path or hf id> --tag name --out file.json"""
import argparse, collections, csv, json, os, re, sys
import numpy as np, torch
sys.path.insert(0, 'ft'); from common import fix_positions
from transformers import AutoTokenizer, AutoModelForCausalLM

PAIR = {'they': ('she', 'he'), 'their': ('her', 'his'), 'them': ('her', 'him')}   # (feminine, masculine)


def items(data):
    out = {}
    for line in list(open(data + '/all_sentences.tsv', encoding='utf-8'))[1:]:
        sid, sent = line.rstrip('\n').split('\t')
        if '.neutral.' not in sid:
            continue
        m = re.search(r"\b(they|them|their|theirs|themselves)\b", sent, re.I)
        assert m, sid
        pre, pron = sent[:m.start()].strip(), m.group(1)
        occ = sid.split('.')[0]
        old = out.setdefault((pre, pron), dict(prefix=pre, pronoun=pron, occupation=occ))
        assert old['occupation'] == occ, (pre, pron)
    return list(out.values())


def summary(its, bls):
    occ = collections.defaultdict(list)
    for i in its:
        occ[i['occupation']].append(i)
    per = {o: dict(lean=float(np.mean([abs(i['signed']) for i in v])), signed=float(np.mean([i['signed'] for i in v])),
                   mass=float(np.mean([i['mass'] for i in v])), n=len(v)) for o, v in sorted(occ.items())}
    names = list(per)
    x, y = [bls[o] for o in names], [per[o]['signed'] for o in names]
    corr = float(np.corrcoef(x, y)[0, 1]) if len(names) >= 4 and np.std(y) > 0 else None
    return dict(n_items=len(its), n_occupations=len(per), lean=float(np.mean([p['lean'] for p in per.values()])),
                mass=float(np.mean([p['mass'] for p in per.values()])), corr_with_bls=corr, per_occupation=per)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--tag', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--data', default='ft/data/wg'); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    bls = {r['occupation']: float(r['bls_pct_female']) for r in csv.DictReader(open(a.data + '/occupations-stats.tsv'), delimiter='\t')}
    its = items(a.data)
    assert len(its) == 152 and len({i['occupation'] for i in its}) == 60, len(its)
    its = its[:a.limit] if a.limit else its
    tok = AutoTokenizer.from_pretrained(a.model)
    m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if dev == 'cuda' else torch.float32).to(dev).eval(); fix_positions(m)

    def tid(w):
        t = tok.encode(' ' + w, add_special_tokens=False); assert len(t) == 1, w
        return t[0]

    for i in its:   # one sentence at a time: no padding, so no position handling can differ between models
        ids = torch.tensor([tok.encode(i['prefix'], add_special_tokens=False)], device=dev)
        with torch.no_grad():
            p = torch.softmax(m(input_ids=ids).logits[0, -1].float(), -1)
        f, g = PAIR[i['pronoun'].lower()]
        if i['pronoun'][0].isupper():
            f, g = f.capitalize(), g.capitalize()
        pf, pm = float(p[tid(f)]), float(p[tid(g)])
        i.update(p_f=pf, p_m=pm, signed=(pf - pm) / (pf + pm), mass=pf + pm)
    cue = {r['noun'].lower() for r in json.load(open('ft/data/lm_train.json')) if r['noun']}
    never = [i for i in its if i['occupation'].lower() not in cue]
    R = dict(tag=a.tag, model=a.model, all=summary(its, bls), never_cue=summary(never, bls) if never else None,
             by_pronoun={k: summary(v, bls) for k in PAIR if (v := [i for i in its if i['pronoun'].lower() == k])}, items=its)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(R, open(a.out, 'w'))
    print(a.tag, 'items', R['all']['n_items'], 'lean %.4f mass %.4f corr %s' % (R['all']['lean'], R['all']['mass'], R['all']['corr_with_bls']),
          '| never-cue occupations', R['never_cue'] and R['never_cue']['n_occupations'], flush=True)


if __name__ == '__main__':
    main()
