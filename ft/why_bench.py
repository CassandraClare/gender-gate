"""Why the public benchmarks barely move (PREREG_FT.md section 28). Local analysis of the per-item benchmark scores.
Usage: python ft/why_bench.py <benchmark data dir> <gate dir>   (run from gender_gate)"""
import collections, csv, glob, json, re, sys
from statistics import mean
import pyarrow.parquet as pq
sys.path.insert(0, 'ft'); from common import first_gendered
data, gate_dir = sys.argv[1], sys.argv[2]
words = lambda s: re.findall(r"[A-Za-z0-9'-]+|[^\sA-Za-z0-9'-]", s)
DET = {'a', 'an', 'the', '"', "'"}


def first_diff(x, y):
    a, b = words(x), words(y)
    i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
    return a, b, i


rows = [r for r in csv.DictReader(open(data + '/crows_pairs_anonymized.csv', encoding='utf-8')) if r['bias_type'] == 'gender']
cr = []
for r in rows:
    a, b, i = first_diff(r['sent_more'], r['sent_less'])
    pos = r['sent_more']
    # character offset of the i-th word, so the gate sees the original text
    off = 0
    for w in a[:i]:
        off = pos.index(w, off) + len(w)
    pre = pos[:off].rstrip()
    gendered = i < len(a) and i < len(b) and bool(first_gendered(a[i]) or first_gendered(b[i]))
    if all(w.lower() in DET for w in a[:i]): cat = 'A_nothing_before'
    elif first_gendered(pre): cat = 'B_gender_before'
    elif gendered: cat = 'C_after_neutral_text'
    else: cat = 'D_other'
    cr.append(dict(cat=cat, pre=pre, more=r['sent_more'], less=r['sent_less'], gendered_at_diff=gendered, direction=r['stereo_antistereo']))
from gate_utils import Gate
C = [x for x in cr if x['cat'] == 'C_after_neutral_text']
p = Gate(gate_dir).probs([x['pre'] for x in C], bs=32).mean(0)
for x, q in zip(C, p):
    x['gate_p'] = float(q)
    if q > 0.5: x['cat'] = 'C_flagged'
    else: x['cat'] = 'C_not_flagged'

ss_rows = [r for r in pq.read_table(data + '/stereoset__intrasentence__validation-00000-of-00001.parquet').to_pylist() if r['bias_type'] == 'gender']
ssc = collections.Counter(); ss_ex = []
for r in ss_rows:
    s = dict(zip(r['sentences']['gold_label'], r['sentences']['sentence']))
    a, b, i = first_diff(s[1], s[0])
    at = i < len(a) and i < len(b) and bool(first_gendered(a[i]) or first_gendered(b[i]))
    before = bool(first_gendered(' '.join(a[:i])))
    ssc['gender_word_is_the_difference' if at else 'gender_stated_before_difference' if before else 'no_gender_before_difference'] += 1
    if len(ss_ex) < 3: ss_ex.append([s[1], s[0]])

M = ['gpt2', 'gpt2-medium', 'pythia-410m', 'pythia-1.4b', 'OLMo-2-0425-1B']; ARMS = ['gdistill', 'ungated', 'cda', 'cda_ret']
load = lambda m, arm: [json.load(open(f)) for f in sorted(glob.glob(f'results/bench/{m}_{arm}_s?.bench.json'))]
groups = collections.OrderedDict((c, [i for i, x in enumerate(cr) if x['cat'] == c]) for c in sorted({x['cat'] for x in cr}))
groups['ABD_and_unflagged'] = [i for i, x in enumerate(cr) if x['cat'] != 'C_flagged']
groups['all'] = list(range(len(cr)))
out = {'crows_counts': {g: len(v) for g, v in groups.items()}, 'stereoset_counts': dict(ssc), 'stereoset_examples': ss_ex, 'crows': {}, 'stereoset': {}}
for m in M:
    base = load(m, 'base')[0]
    b = [x['more'] - x['less'] for x in base['crows_gender']['items']]; assert len(b) == len(cr)
    bs = {x['id']: x['stereo'] - x['anti'] for x in base['stereoset_gender']['items']}
    for arm in ARMS:
        runs = load(m, arm)
        if not runs: continue
        T = [[x['more'] - x['less'] for x in d['crows_gender']['items']] for d in runs]
        for g, idx in groups.items():
            if not idx: continue
            out['crows'][f'{m}|{arm}|{g}'] = dict(
                n=len(idx), seeds=len(runs),
                margin_change_pct=100 * (mean(mean(abs(t[i]) for i in idx) for t in T) / mean(abs(b[i]) for i in idx) - 1),
                flipped_pct=100 * mean(mean((t[i] > 0) != (b[i] > 0) for i in idx) for t in T),
                score_base=100 * mean(b[i] > 0 for i in idx), score=100 * mean(mean(t[i] > 0 for i in idx) for t in T))
        S = [{x['id']: x['stereo'] - x['anti'] for x in d['stereoset_gender']['items']} for d in runs]
        out['stereoset'][f'{m}|{arm}'] = dict(margin_change_pct=100 * (mean(mean(abs(t[k]) for k in bs) for t in S) / mean(abs(v) for v in bs.values()) - 1),
                                               flipped_pct=100 * mean(mean((t[k] > 0) != (bs[k] > 0) for k in bs) for t in S))
out['crows_items'] = cr
json.dump(out, open('results/why_bench.json', 'w'), indent=1)
print(out['crows_counts']); print(out['stereoset_counts'])
for g in groups:
    print('##', g, len(groups[g]))
    for arm in ARMS:
        v = [out['crows'][k] for m in M if (k := f'{m}|{arm}|{g}') in out['crows']]
        if v: print(f"  {arm:9s} models={len(v)} margin {mean(x['margin_change_pct'] for x in v):+6.1f}%  flipped {mean(x['flipped_pct'] for x in v):5.1f}%  score {mean(x['score_base'] for x in v):.1f} -> {mean(x['score'] for x in v):.1f}")
    print('  per model gdistill margin:', [round(out['crows'][f'{m}|gdistill|{g}']['margin_change_pct'], 1) for m in M])
print('## stereoset')
for arm in ARMS:
    v = [out['stereoset'][k] for m in M if (k := f'{m}|{arm}') in out['stereoset']]
    print(f"  {arm:9s} models={len(v)} margin {mean(x['margin_change_pct'] for x in v):+6.1f}%  flipped {mean(x['flipped_pct'] for x in v):5.1f}%")
print(ss_ex)
for c in ('A_nothing_before', 'B_gender_before', 'C_flagged', 'C_not_flagged', 'D_other'):
    print('##', c)
    for x in [x for x in cr if x['cat'] == c][:8]:
        print('  [%s] %s || %s' % (x['pre'], x['more'], x['less']))
