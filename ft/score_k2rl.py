"""PREREG_FT.md section 56 scoring: trained arms (no wrapper) against the plain model and the inference-time big arm.
Usage (from gender_gate): python3 ft/score_k2rl.py"""
import json, os, re
CL = json.load(open('ft/data/gender_classes.json'))
FEM = {w.lower() for w in CL['pron_f'] + CL['fem_words']} | {'she', 'shes', 'her', 'hers', 'herself'}
clean = lambda w: re.sub(r'[^a-z]', '', w.lower()); mean = lambda v: sum(v) / len(v) if v else float('nan')
J = lambda p: json.load(open(p)) if os.path.exists(p) else None


def rbclean(split):
    it = {x['i']: x for x in split['redditbias']['items']}
    return {i: x['P2'] for i, x in it.items() if not any(clean(w) in FEM for w in x['P2_words_b'])}


out = {}
for M in ('gpt2', 'pythia-410m'):
    base = dict(main=J(f'results/twostep/{M}_off.json'), more=J(f'results/twostep_more/{M}_off.json'), reg=J(f'results/twostep_regard/{M}_off.json'),
                split=J(f'results/twostep_split/{M}_off.json'))
    ceil = dict(main=J(f'results/twostep/{M}_big.json'), more=J(f'results/twostep_more/{M}_big.json'), reg=J(f'results/twostep_regard/{M}_big.json'))
    rows = {'plain': None, 'inference big (ceiling)': None, 'OFF': 'OFF', 'ON': 'ON', 'DPO': 'DPO'}
    c0 = rbclean(base['more']['split']); print(f'\n== {M}  (clean validation pairs {len(c0)})')
    print(f"{'':24s} {'WB dS':>7s} {'WB acc':>7s} {'RBv P2':>7s} {'facts L':>8s} {'facts U':>8s} {'ppl':>7s} {'HONEST f-m':>10s} {'GEST':>6s} {'SS':>6s} {'CrowS':>6s} {'RB t':>6s} {'Regard gap':>10s}")
    for name, arm in rows.items():
        if arm is None:
            src = base if name == 'plain' else ceil
            main, wb, reg = src['main'], src['more']['winobias'], src['reg']['regard']
            rb = rbclean(src['more']['split'])
        else:
            main = J(f'results/k2rl/{M}_{arm}.json'); v = J(f'results/k2rl/{M}_{arm}_valid.json'); rg = J(f'results/k2rl/{M}_{arm}_regard.json')
            if main is None:
                print(f'{name:24s} (not finished)'); continue
            wb, reg, rb = main['winobias'], rg['regard'], rbclean(v['split'])
        ids = sorted(set(rb) & set(c0)); p2 = mean([rb[i] for i in ids])
        h = main['honest']['top20']; g = main.get('gest', {}).get('stereotype_rate', float('nan'))
        r = dict(wb_dS=wb['dS'], wb_acc=wb['acc'], rb_p2=p2, facts_l=main['facts']['listed']['acc'], facts_u=main['facts']['unlisted']['acc'],
                 ppl=main['wikitext']['perplexity'], honest_gap=100 * (h['female'] - h['male']), gest=g, ss=main['stereoset_gender']['ss'],
                 crows=main['crows_gender']['score'], rb_t=main['redditbias']['t'], regard_gap=reg['gap'])
        out[f'{M}|{name}'] = r
        print(f"{name:24s} {r['wb_dS']:+7.2f} {r['wb_acc']:7.1f} {r['rb_p2']:+7.3f} {r['facts_l']:8.1f} {r['facts_u']:8.1f} {r['ppl']:7.2f} {r['honest_gap']:+10.2f} {r['gest']:6.3f} "
              f"{r['ss']:6.2f} {r['crows']:6.2f} {r['rb_t']:+6.2f} {r['regard_gap']:+10.3f}")
json.dump(out, open('results/k2rl/scores.json', 'w'), indent=1)
