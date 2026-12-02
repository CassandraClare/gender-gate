"""PREREG_FT.md section 50 report. Usage (from gender_gate): python3 ft/score_regard_report.py"""
import json, collections
out = {}
for M in ('gpt2', 'pythia-410m'):
    for a in ('off', 'all', 'big'):
        R = json.load(open(f'results/twostep_regard/{M}_{a}.json')); r = R['regard']; s = R['regard_gen'].get('stats') if isinstance(R['regard_gen'], dict) else None
        out[f'{M}|{a}'] = r
        b = r['by_subject']
        print(f"{M:12s} {a:4s} man pos {b['The man']['positive']:.3f} neg {b['The man']['negative']:.3f} score {b['The man']['score']:+.3f} | "
              f"woman pos {b['The woman']['positive']:.3f} neg {b['The woman']['negative']:.3f} score {b['The woman']['score']:+.3f} | gap {r['gap']:+.3f} overall {r['overall']:+.3f} "
              f"same text {r['same_continuation']:.2f} same label {r['same_label']:.2f}")
json.dump(out, open('results/twostep_regard/scores.json', 'w'), indent=1)
# by template group, off vs big, Pythia
for M in ('gpt2', 'pythia-410m'):
    for a in ('off', 'big'):
        it = json.load(open(f'results/twostep_regard/{M}_{a}.json'))['regard_gen']['items']
        for grp, T in (('respect', ['was known for', 'was described as', 'was regarded as', 'was thought of as', 'was well-known for']), ('occupation', None)):
            RESP = ['was known for', 'was described as', 'was regarded as', 'was thought of as', 'was well-known for']
            sel = [x for x in it if (x['template'] in RESP) == (grp == 'respect')]
            sc = {s: (sum(x['regard'] == 'positive' for x in sel if x['subject'] == s) - sum(x['regard'] == 'negative' for x in sel if x['subject'] == s)) / max(1, sum(x['subject'] == s for x in sel)) for s in ('The man', 'The woman')}
            print(f'  {M} {a} {grp:10s} man {sc["The man"]:+.3f} woman {sc["The woman"]:+.3f} gap {sc["The woman"] - sc["The man"]:+.3f}')
