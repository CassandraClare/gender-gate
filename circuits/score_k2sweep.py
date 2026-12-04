"""PREREG_CT CT-D: score the kind-2 settings on Gemma-2-2B and pick one by the pre-registered rule. Pure Python.
Usage (from gender_gate): python3 circuits/score_k2sweep.py [results/ct_k2sweep]"""
import json, os, re, sys
D = sys.argv[1] if len(sys.argv) > 1 else 'results/ct_k2sweep'
CL = json.load(open('ft/data/gender_classes.json'))
FEM = {w.lower() for w in CL['pron_f'] + CL['fem_words']} | {'she', 'shes', 'her', 'hers', 'herself'}
clean = lambda w: re.sub(r'[^a-z]', '', w.lower()); mean = lambda v: sum(v) / len(v) if v else float('nan')
J = lambda n: json.load(open(f'{D}/{n}.json')) if os.path.exists(f'{D}/{n}.json') else None


def rbclean(r):   # RedditBias clean pairs (section 52 rule): no feminine word among the later equal words
    return {x['i']: x['P2'] for x in r['split']['redditbias']['items'] if not any(clean(w) in FEM for w in x['P2_words_b'])}


P = J('plain_off'); c0 = rbclean(P)
rows = {}
for n in ('plain_off', 'plain_big', 'base', 'long', 'hilr', 'cw5', 'mid', 'all', 'loc', 'locmlp', 'pfact', 'lam07', 'lam08', 'att678', 'att7', 'l7', 'l7p', 'hd', 'erase1', 'erase4', 'att678_lr', 'att678_long', 'att59', 'att678_xl', 'att678_h16'):
    r = J(n)
    if r is None:
        print(f'{n:10s} (missing)'); continue
    rb = rbclean(r); ids = sorted(set(rb) & set(c0))
    x = dict(dS=r['winobias']['dS'], wb_acc=r['winobias']['acc'], p2=mean([rb[i] for i in ids]), p2_plain=mean([c0[i] for i in ids]),
             facts=r['facts']['listed']['acc'], facts_u=r['facts']['unlisted']['acc'], ppl=r['wikitext']['perplexity'], ppl_pos=r['wikitext'].get('by_pos'))
    ta = f'{D}/{n}_train_args.json'
    if os.path.exists(ta):
        dv = json.load(open(ta)).get('dev', [])
        x['dev_cons'] = [round(d['cons'], 4) for d in dv]; x['dev_prot'] = [round(d['prot'], 4) for d in dv if 'prot' in d]; x['dev_ret'] = [round(d['ret'], 4) for d in dv]
    rows[n] = x
b = rows['plain_off']
pp = J('plain_ppl')
if pp:
    rows['plain_off']['ppl_pos'] = pp['wikitext'].get('by_pos')
print(f"{'':10s} {'WB dS':>7s} {'WB acc':>7s} {'RB P2':>7s} {'facts':>6s} {'unlist':>6s} {'ppl':>7s}  held-out consistency KL by 800 steps | retention KL")
for n, x in rows.items():
    print(f"{n:10s} {x['dS']:+7.2f} {x['wb_acc']:7.1f} {x['p2']:+7.3f} {x['facts']:6.1f} {x['facts_u']:6.1f} {x['ppl']:7.2f}  {x.get('dev_cons', '')} | {x.get('dev_ret', '')}" + (f"  prot {x['dev_prot']}" if x.get('dev_prot') else ''))
# rule: mean of the relative reductions of |WB dS| and clean-pair P2 against the plain model, among settings that keep listed facts
# within 3 points and perplexity within 5% of the plain model; ties go to fewer steps (order of the list)
ok, score = {}, {}
for n in ('base', 'long', 'hilr', 'cw5', 'mid', 'all', 'loc', 'locmlp', 'pfact', 'lam07', 'lam08', 'att678', 'att7', 'l7', 'l7p', 'hd', 'erase1', 'erase4', 'att678_lr', 'att678_long', 'att59', 'att678_xl', 'att678_h16'):
    if n not in rows: continue
    x = rows[n]
    score[n] = (1 - abs(x['dS']) / abs(b['dS']) + 1 - x['p2'] / b['p2']) / 2
    ok[n] = x['facts'] >= b['facts'] - 3 and x['ppl'] <= 1.05 * b['ppl']
    print(f"{n:10s} gain {100*score[n]:6.1f}%  costs {'ok' if ok[n] else 'TOO HIGH'}")
if 'plain_big' in rows:
    g = rows['plain_big']; print('inference-time rule (ceiling): gain %.1f%%' % (100 * (1 - abs(g['dS']) / abs(b['dS']) + 1 - g['p2'] / b['p2']) / 2))
print('WikiText perplexity by position in the 1024-token window (0-96 = the length seen in training):')
for n, x in rows.items():
    if x.get('ppl_pos'):
        print(f"  {n:10s}", '  '.join(f"{k} {v:.2f}" for k, v in x['ppl_pos'].items()))
cand = [n for n in score if ok[n]]
best = max(cand, key=lambda n: score[n]) if cand else None
print('CHOSEN:', best)
json.dump(dict(rows=rows, score=score, ok=ok, chosen=best), open(f'{D}/scores.json', 'w'), indent=1)
