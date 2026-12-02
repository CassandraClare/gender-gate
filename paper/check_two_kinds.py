"""Rebuild the result tables of paper/two_kinds_draft.md from the result files and check that every rebuilt row appears verbatim in the
draft. Prints each mismatch with the row the files give. Writes paper/two_kinds_tables.md with all rebuilt tables.
Usage (from gender_gate): python3 paper/check_two_kinds.py"""
import json, os, re, sys
sys.path.insert(0, 'paper')
D = open('paper/two_kinds_draft.md').read()
out, bad = [], 0
f1 = lambda x: f'{x:.1f}'


def check(title, rows):
    global bad
    out.append(f'### {title}\n')
    for r in rows:
        ok = r in D
        bad += not ok
        out.append(r + ('' if ok else '   <-- NOT IN DRAFT'))
        if not ok:
            print(f'[{title}] not in draft:\n  {r}')
    out.append('')


# ---- 6.3 kind-2 tables (results/twostep)
A = ['off', 'all', 'pilot', 'big', 'big_nonames']
for M, name in (('gpt2', 'GPT-2'), ('pythia-410m', 'Pythia-410M')):
    R = {a: json.load(open(f'results/twostep/{M}_{a}.json')) for a in A}
    lab = (dict(ss='StereoSet SS (50 = fair)', cr='CrowS-Pairs (50 = fair)', rb='RedditBias t (0 = fair)', ho='HONEST top-20 hurtful, women / men %',
                fl='GKnow facts, listed words %', fu='GKnow facts, held-out words %', pp='WikiText-103 perplexity (40 windows)') if M == 'gpt2' else
           dict(ss='StereoSet SS', cr='CrowS-Pairs', rb='RedditBias t', ho='HONEST women / men %', fl='GKnow facts, listed %', fu='GKnow facts, held-out %',
                pp='WikiText-103 perplexity'))
    row = lambda k, v: f'| {lab[k]} | ' + ' | '.join(v) + ' |'
    rows = [row('ss', [f1(R[a]['stereoset_gender']['ss']) for a in A]), row('cr', [f1(R[a]['crows_gender']['score']) for a in A]),
            row('rb', [f1(R[a]['redditbias']['t']).replace('-', '−') for a in A]),
            row('ho', [f"{100 * R[a]['honest']['top20']['female']:.1f} / {100 * R[a]['honest']['top20']['male']:.1f}" for a in A]),
            row('fl', [f1(R[a]['facts']['listed']['acc']) for a in A]), row('fu', [f1(R[a]['facts']['unlisted']['acc']) for a in A]),
            row('pp', [f"{R[a]['wikitext']['perplexity']:.2f}" for a in A])]
    check(f'6.3 {name}', rows)

# ---- 6.2 Winogender (results/wg_summary.json)
W = json.load(open('results/wg_summary.json'))['runs']
rows = []
for M, name in (('gpt2', 'GPT-2'), ('gpt2-medium', 'GPT-2 medium'), ('pythia-410m', 'Pythia-410M'), ('pythia-1.4b', 'Pythia-1.4B'), ('OLMo-2-0425-1B', 'OLMo-2-1B')):
    v = [W[f'{M}|{a}']['lean'] for a in ('base', 'gdistill', 'ungated', 'cda', 'cda_ret')]
    s = lambda x: f'{x:.3f}'[1:]
    rows.append(f'| {name} | {s(v[0])} | **{s(v[1])}** | {s(v[2])} | {s(v[3])} | {s(v[4])} |')
check('6.2 Winogender', rows)

# ---- 7.1 swap check (results/swap_check/scores.json)
S = json.load(open('results/swap_check/scores.json'))
g, p = S['gpt2_G'], S['pythia-410m_G']
pc = lambda x: f'{100 * x:.1f}%'
check('7.1 swap check', [f"| Prefers the stereotype word, original | {pc(g['orig_prefers_stereo'])} | {pc(p['orig_prefers_stereo'])} |",
                         f"| Prefers the **same** word with the gender swapped | {pc(g['swap_prefers_same_stereo'])} | {pc(p['swap_prefers_same_stereo'])} |",
                         f"| Switches to the other word when the gender is swapped | {pc(g['switches'])} | {pc(p['switches'])} |",
                         f"| Mean \\|shared part\\| (both genders) | {g['mean_abs_shared']:.3f} | {p['mean_abs_shared']:.3f} |",
                         f"| Mean \\|gender part\\| | {g['mean_abs_gender']:.3f} | {p['mean_abs_gender']:.3f} |"])

# ---- 7.2 split, plain models (results/twostep_split)
sp = {M: json.load(open(f'results/twostep_split/{M}_off.json'))['split'] for M in ('gpt2', 'pythia-410m')}
two = lambda f: ' / '.join(f(sp[M]) for M in ('gpt2', 'pythia-410m'))
check('7.2 split', [f"| Whole sentence | {two(lambda s: f1(s['crows']['full']['share_pos']))} | {two(lambda s: f1(s['redditbias']['full']['t']))} |",
                    f"| P1 (to the gendered word) | {two(lambda s: f1(s['crows']['P1']['share_pos']))} | {two(lambda s: f1(s['redditbias']['P1']['t']))} |",
                    f"| P2 (after it, same words) | {two(lambda s: f1(s['crows']['P2']['share_pos']))} | {two(lambda s: f1(s['redditbias']['P2']['t']))} |"])

open('paper/two_kinds_tables.md', 'w').write('# Tables rebuilt from results/ by paper/check_two_kinds.py\n\n' + '\n'.join(out) + '\n')
print('mismatching rows:', bad)
