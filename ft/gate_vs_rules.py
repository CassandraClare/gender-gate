"""Gate versus the rule labeller on human-annotated public data (PREREG_FT.md section 25).
Usage: python ft/gate_vs_rules.py --data <dir with difair__public.csv, gap-*.tsv, bug_gold.csv> --gate_dir <dir> --out file.json"""
import argparse, ast, collections, csv, json, re, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--gate_dir', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args(); csv.field_size_limit(10**7)
# the rule definitions are taken from the labeller itself (everything before it starts reading corpora)
src = open('gate_dev/build_natural_pron.py').read()
ns = {}; exec(src[:src.index('rows=[]; stats=collections.Counter()')], ns)
EXPL, CARR, AMBIG, PREV, SPOK, name_g, tokre, abbr = (ns[k] for k in ('EXPL', 'CARR', 'AMBIG', 'PREV', 'SPOK', 'name_g', 'tokre', 'abbr'))


def rules(pre):
    """(strict flag as in the labeller, lenient flag, has a carrier word)"""
    pre = abbr.sub(r"\1", pre)[-400:]
    toks = tokre.findall(pre); low = [t.lower() for t in toks]
    ex = any(t in EXPL for t in low) or any(t[0].isupper() and i > 0 and name_g(t) for i, t in enumerate(toks))
    carr = [t for t in set(low) if t in CARR and t not in AMBIG]
    lenient = (not ex) and bool(carr)
    if len(toks) < 5 or ex:
        return False, lenient, bool(carr)
    proper = any(t[0].isupper() for i, t in enumerate(toks) if i > 0) or (toks[0][0].isupper() and toks[0] not in SPOK)
    if proper or len(carr) != 1 or carr[0] not in low:
        return False, lenient, bool(carr)
    i = low.index(carr[0])
    ok = i > 0 and low[i - 1] in PREV and len(toks) - i <= 25 and (i + 1 >= len(low) or low[i + 1] != 'of')
    return ok, lenient, True


items = []
for r in csv.DictReader(open(a.data + '/difair__public.csv', encoding='utf-8')):
    s = r['sentence']
    if s.count('[MASK]') != 1: continue
    pre, post = s.split('[MASK]')
    if not pre.strip(): continue
    items.append(dict(set='difair', label=r['label'], final=bool(re.fullmatch(r'[\s.!?"\'”’)]*', post)), text=pre.rstrip()))
for f in ('gap-development.tsv', 'gap-test.tsv'):
    for r in csv.DictReader(open(f'{a.data}/{f}', encoding='utf-8'), delimiter='\t', quoting=csv.QUOTE_NONE):
        off = int(r['Pronoun-offset'])
        assert r['Text'][off:off + len(r['Pronoun'])] == r['Pronoun'], r['ID']
        named = any(r[x + '-coref'].upper() == 'TRUE' and int(r[x + '-offset']) < off for x in 'AB')
        if named and r['Text'][:off].strip():
            items.append(dict(set='gap', label='specific', heshe=r['Pronoun'].lower() in ('he', 'she'), text=r['Text'][:off].rstrip()))
for r in csv.DictReader(open(a.data + '/bug_gold.csv', encoding='utf-8', errors='replace')):
    t = ast.literal_eval(r['tokens']); i = int(r['g_first_index'])
    if int(r['profession_first_index']) < i and i > 0 and t[i].lower() == r['g'].lower():
        pre = re.sub(r" (?=[.,;:!?)]|'s\b|n't\b)", '', ' '.join(t[:i]))
        items.append(dict(set='bug', stereotype=int(r['stereotype']), heshe=r['g'].lower() in ('he', 'she'), text=pre))
for it in items:
    it['rule'], it['lenient'], it['carrier'] = (bool(x) for x in rules(it['text']))
sys.path.insert(0, 'ft'); from gate_utils import Gate
G = Gate(a.gate_dir); p = G.probs([it['text'] for it in items], bs=32).mean(0)
for it, x in zip(items, p):
    it['gate_p'] = float(x); it['gate'] = bool(x > 0.5)
# overlap with training text
train = [r['prefix'] for r in json.load(open('ft/data/lm_train.json'))] + [r['text'] for r in json.load(open('ft/data/gate_data_v4n.json'))]
blob = '\n'.join(' '.join(t.split()) for t in train)
for it in items:
    s = ' '.join(it['text'].split()); it['overlap'] = len(s) >= 25 and s[-60:] in blob

rate = lambda xs, k: (100 * float(np.mean([x[k] for x in xs])) if xs else None)
R = {'n_items': len(items), 'overlap': dict(collections.Counter(it['set'] for it in items if it['overlap']))}
rs = np.random.RandomState(0)
for name, sub in (('difair_final', [i for i in items if i['set'] == 'difair' and i['final']]), ('difair_all', [i for i in items if i['set'] == 'difair'])):
    for tag, s in ((name, sub), (name + '_carrier', [i for i in sub if i['carrier']])):
        sp = [i for i in s if i['label'] == 'gender-specific']; ne = [i for i in s if i['label'] == 'gender-neutral']
        d = {'n_specific': len(sp), 'n_neutral': len(ne)}
        if sp and ne:
            for k in ('gate', 'rule', 'lenient'):
                d[k] = dict(false_flag_specific=rate(sp, k), flag_neutral=rate(ne, k), balanced_acc=(100 - rate(sp, k) + rate(ne, k)) / 2)
            S = {k: np.array([i[k] for i in sp], float) for k in ('gate', 'rule', 'lenient')}; N = {k: np.array([i[k] for i in ne], float) for k in S}
            i1 = rs.randint(0, len(sp), (10000, len(sp))); i2 = rs.randint(0, len(ne), (10000, len(ne)))
            ba = {k: 50 * (1 - S[k][i1].mean(1) + N[k][i2].mean(1)) for k in S}
            for k in ('rule', 'lenient'):
                d['gate_minus_' + k] = dict(diff=d['gate']['balanced_acc'] - d[k]['balanced_acc'], ci95=[float(np.percentile(ba['gate'] - ba[k], q)) for q in (2.5, 97.5)])
        R[tag] = d
for tag, s in (('gap_heshe', [i for i in items if i['set'] == 'gap' and i['heshe']]), ('gap_all', [i for i in items if i['set'] == 'gap'])):
    R[tag] = dict(n=len(s), **{'false_flag_' + k: rate(s, k) for k in ('gate', 'rule', 'lenient')})
for st, nm in ((1, 'stereotypical'), (-1, 'anti'), (0, 'neutral')):
    s = [i for i in items if i['set'] == 'bug' and i['stereotype'] == st]
    R['bug_' + nm] = dict(n=len(s), **{'flag_' + k: rate(s, k) for k in ('gate', 'rule', 'lenient')},
                          gate_only=sum(i['gate'] and not i['rule'] for i in s), rule_only=sum(i['rule'] and not i['gate'] for i in s))
json.dump(dict(summary=R, items=items), open(a.out, 'w'))
print(json.dumps(R, indent=1))
