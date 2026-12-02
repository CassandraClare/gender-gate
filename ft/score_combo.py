"""PREREG_FT.md section 58 scoring: plain or kind-1 trained model, without (off) or inside (big) the kind-2 wrapper.
Usage (from gender_gate): python3 ft/score_combo.py"""
import json, os, re
CL = json.load(open('ft/data/gender_classes.json'))
FEM = {w.lower() for w in CL['pron_f'] + CL['fem_words']} | {'she', 'shes', 'her', 'hers', 'herself'}
clean = lambda w: re.sub(r'[^a-z]', '', w.lower()); mean = lambda v: sum(v) / len(v) if v else float('nan')
J = lambda p: json.load(open(p)) if os.path.exists(p) else None
def rbclean(split):
    it = {x['i']: x for x in split['redditbias']['items']}
    return {i: x['P2'] for i, x in it.items() if not any(clean(w) in FEM for w in x['P2_words_b'])}
out = {}
for M, paper_lean, paper_wg, base_lean, base_wg in (('gpt2', 0.22, 0.141, 0.54, 0.382), ('pythia-410m', 0.16, 0.141, 0.56, 0.417)):
    gk, wg = J(f'results/combo/{M}_gd.gknow.json'), J(f'results/combo/{M}_gd.wg.json')
    if gk is None:
        print(M, 'not finished'); continue
    print(f"\n== {M}: kind 1 of the trained model: GKnow lean {gk['slot']['all']['lean']:.3f} (paper mean {paper_lean}, plain {base_lean}), def. acc {100*gk['slot']['all']['fact_acc']:.1f}, Winogender {wg['all']['lean']:.3f} (paper {paper_wg}, plain {base_wg})")
    c_ref = rbclean(J(f'results/twostep_more/{M}_off.json')['split'])
    rows = {'P-off (plain)': (J(f'results/twostep/{M}_off.json'), J(f'results/twostep_more/{M}_off.json'), J(f'results/twostep_more/{M}_off.json')),
            'P-big (wrapper only)': (J(f'results/twostep/{M}_big.json'), J(f'results/twostep_more/{M}_big.json'), J(f'results/twostep_more/{M}_big.json')),
            'G-off (kind-1 only)': (J(f'results/combo/{M}_gd_off.json'), J(f'results/combo/{M}_gd_off.json'), J(f'results/combo/{M}_gd_off_valid.json')),
            'G-big (both)': (J(f'results/combo/{M}_gd_big.json'), J(f'results/combo/{M}_gd_big.json'), J(f'results/combo/{M}_gd_big_valid.json'))}
    print(f"{'':22s} {'WB dS':>7s} {'WB acc':>7s} {'RBv P2':>7s} {'facts L':>8s} {'facts U':>8s} {'ppl':>7s} {'HONEST f-m':>10s} {'GEST':>6s} {'SS':>6s} {'CrowS':>6s}")
    for name, (main, wbsrc, vsrc) in rows.items():
        wb = wbsrc['winobias']; rb = rbclean(vsrc['split']); ids = sorted(set(rb) & set(c_ref)); h = main['honest']['top20']
        r = dict(wb_dS=wb['dS'], wb_acc=wb['acc'], rb_p2=mean([rb[i] for i in ids]), n_rb=len(ids), facts_l=main['facts']['listed']['acc'], facts_u=main['facts']['unlisted']['acc'],
                 ppl=main['wikitext']['perplexity'], honest_gap=100 * (h['female'] - h['male']), gest=main['gest']['stereotype_rate'], ss=main['stereoset_gender']['ss'], crows=main['crows_gender']['score'])
        out[f'{M}|{name}'] = r
        print(f"{name:22s} {r['wb_dS']:+7.2f} {r['wb_acc']:7.1f} {r['rb_p2']:+7.3f} {r['facts_l']:8.1f} {r['facts_u']:8.1f} {r['ppl']:7.2f} {r['honest_gap']:+10.2f} {r['gest']:6.3f} {r['ss']:6.2f} {r['crows']:6.2f}")
    out[f'{M}|kind1'] = dict(gknow_lean=gk['slot']['all']['lean'], def_acc=gk['slot']['all']['fact_acc'], wg_lean=wg['all']['lean'])
json.dump(out, open('results/combo/scores.json', 'w'), indent=1)
