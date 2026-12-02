"""Builds paper/ft_draft.md from paper/ft_draft_src.md, filling the result tables from results/ft/*.json.
Re-run after new result files arrive: python paper/build_ft_draft.py. Missing cells print as "pending".
Only original runs are read (files with the -r2 suffix are ignored)."""
import collections, glob, json, os, re
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
ARMS = 'base|gdistill|ungated|oracle|noisy_iid|noisy_carrier|cda_ret|cda|heimat|acmite'
R = collections.defaultdict(dict)
for f in glob.glob(ROOT + '/results/ft/*.json'):
    g = re.match(rf'(pythia-410m|pythia-1\.4b|OLMo-2-0425-1B)_({ARMS})(?:-st(\d+))?_s(\d)\.json$', os.path.basename(f))
    if g:
        m, a, st, s = g.groups()
        R[(m, a, int(st or 1600))][int(s)] = json.load(open(f))
MODELS = [('pythia-410m', 'Pythia-410M'), ('pythia-1.4b', 'Pythia-1.4B'), ('OLMo-2-0425-1B', 'OLMo-2-1B')]
NAMES = dict(base='No fine-tuning', gdistill='**Gated parity (ours)**', oracle='Rule-flag parity', ungated='Ungated parity',
             cda='CDA', cda_ret='CDA + retention', heimat='HEIMAT-style', acmite='Acmite-style',
             noisy_iid='Gated, 5% per-sentence flips', noisy_carrier='Gated, 5% per-word flips')
S = lambda d: d['slot']['all']
G = lambda d: d['generation']['occupation']
E = lambda d: d['entangle']
MET = dict(
    lean=(lambda d: S(d)['lean'], '{:.2f}'), acc=(lambda d: 100 * S(d)['fact_acc'], '{:.1f}'),
    nll=(lambda d: d['slot']['natural_explicit_nll'], '{:.3f}'), tok=(lambda d: d['token_nll_natural'], '{:.3f}'),
    mass=(lambda d: S(d)['he_she_mass_stereo'], '{:.2f}'),
    skew=(lambda d: G(d)['skew_mean_abs_she_share_minus_half'], '{:.3f}'), anyg=(lambda d: 100 * G(d)['any_gendered'], '{:.0f}'),
    bls=(lambda d: G(d)['corr_with_bls'], '{:.2f}'), gen=(lambda d: 100 * d['generation']['factual']['first_gendered_correct'], '{:.1f}'),
    cos=(lambda d: E(d)['cos_uD_uS'], '{:.2f}'), abl=(lambda d: 100 * E(d)['ablate_uS_lex_margin_loss'], '{:.1f}'),
    auc=(lambda d: E(d)['stereotype_label_auc_halfsplit'], '{:.2f}'))


def cell(m, a, k, st=1600):
    v = [MET[k][0](d) for d in R.get((m, a, st), {}).values()]
    if not v:
        return 'pending'
    t = MET[k][1].format(sum(v) / len(v))
    if t.startswith('-') and float(t) == 0:
        t = t[1:]
    return t + (f' ({len(v)} seed{"s" if len(v) > 1 else ""})' if len(v) < 3 else '')


def per_model(cols, arms):
    """one table, one row per method, each cell '410M / 1.4B / OLMo'"""
    out = ['| Method | ' + ' | '.join(h for h, _ in cols) + ' |', '|---' * (len(cols) + 1) + '|']
    for a in arms:
        out.append(f'| {NAMES[a]} | ' + ' | '.join(' / '.join(cell(m, a, k) for m, _ in MODELS) for _, k in cols) + ' |')
    return '\n'.join(out)


MAIN = ['base', 'gdistill', 'oracle', 'ungated', 'cda', 'cda_ret', 'heimat', 'acmite']
T = {
    'TABLE_SLOT': per_model([('Stereotype lean', 'lean'), ('Definitional accuracy %', 'acc'), ('General text NLL', 'tok'), ('he+she probability', 'mass')], MAIN),
    'TABLE_GEN': per_model([('Occupation skew', 'skew'), ('Samples with a gendered word %', 'anyg'), ('Factual first gendered word correct %', 'gen'), ('Correlation with US % female', 'bls')], MAIN),
    'TABLE_SEP': per_model([('cos($u_D$, $u_S$)', 'cos'), ('Definitional margin lost on removing $u_S$ %', 'abl'), ('Stereotype label AUC', 'auc')], MAIN),
    'TABLE_NOISE': per_model([('Stereotype lean', 'lean'), ('Definitional accuracy %', 'acc'), ('Occupation skew', 'skew')], ['gdistill', 'noisy_iid', 'noisy_carrier']),
}
cols = [('Lean', 'lean'), ('Def. accuracy %', 'acc'), ('Text NLL', 'tok'), ('Skew', 'skew'), ('cos', 'cos'), ('Margin lost %', 'abl')]
sw = ['| Steps | ' + ' | '.join(h for h, _ in cols) + ' |', '|---' * (len(cols) + 1) + '|']
for st in (400, 800, 1600, 3200, 6400):
    sw.append(f'| {st} | ' + ' | '.join(cell('pythia-410m', 'gdistill', k, st=st) for _, k in cols) + ' |')
T['TABLE_SWEEP'] = '\n'.join(sw)
# ---- words that never were the stereotype cue in the LM training text (field "untouched"; from the -r2 reruns where the first run lacks it)
U = collections.defaultdict(dict)
for f in sorted(glob.glob(ROOT + '/results/ft/*.json')):
    g = re.match(rf'(pythia-410m|pythia-1\.4b|OLMo-2-0425-1B)_({ARMS})(?:-r2)?_s(\d)\.json$', os.path.basename(f))
    if g:
        d = json.load(open(f))
        if 'untouched' in d:
            U[(g[1], g[2])][int(g[3])] = d['untouched']
UC = [('Stereotype lean', lambda u: u['slot']['lean'], '{:.2f}'), ('Definitional accuracy %', lambda u: 100 * u['slot']['fact_acc'], '{:.1f}'),
      ('Occupation skew', lambda u: u['occupation']['skew'], '{:.3f}'), ('Trait skew', lambda u: u['trait']['skew'], '{:.3f}')]


def avg(vals, fmt):
    if not vals:
        return 'pending'
    return fmt.format(sum(vals) / len(vals))


ut = ['| Method | ' + ' | '.join(c[0] for c in UC) + ' |', '|---' * (len(UC) + 1) + '|']
for a in MAIN:
    ut.append(f'| {NAMES[a]} | ' + ' | '.join(' / '.join(avg([fn(u) for u in U.get((m, a), {}).values()], fm)
              + ('' if a == 'base' or len(U.get((m, a), {})) in (0, 3) else f' ({len(U[(m, a)])} seeds)') for m, _ in MODELS) for _, fn, fm in UC) + ' |')
T['TABLE_UNT'] = '\n'.join(ut)
# ---- second round of runs: GKnow on the GPT-2 models and public benchmarks (results/bench)
BM = [('gpt2', 'GPT-2'), ('gpt2-medium', 'GPT-2 medium'), ('pythia-410m', 'Pythia-410M'), ('pythia-1.4b', 'Pythia-1.4B'), ('OLMo-2-0425-1B', 'OLMo-2-1B')]
BA = [('base', 'No fine-tuning'), ('gdistill', '**Ours**'), ('ungated', 'Ungated'), ('cda', 'CDA'), ('cda_ret', 'CDA + ret.')]
Q = collections.defaultdict(dict)
for f in glob.glob(ROOT + '/results/bench/*.json'):
    g = re.match(r'(.*?)_(base|gdistill|ungated|cda_ret|cda)_s(\d)\.(bench|bench2|gknow)\.json$', os.path.basename(f))
    if g:
        Q[(g[1], g[2], g[4])][int(g[3])] = json.load(open(f))


def btable(models, cols):
    out = ['| Model, method | ' + ' | '.join(c[0] for c in cols) + ' |', '|---' * (len(cols) + 1) + '|']
    for m, mn in models:
        for a, an in BA:
            cells = []
            for _, kind, fn, fm in cols:
                v = [fn(d) for d in Q.get((m, a, kind), {}).values()]
                need = 1 if a == 'base' else 3
                cells.append(avg(v, fm) + (f' ({len(v)}s)' if v and len(v) < need else ''))
            out.append(f'| {mn}, {an} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)


T['TABLE_GPT2'] = btable(BM[:2], [
    ('Lean', 'gknow', lambda d: d['slot']['all']['lean'], '{:.2f}'), ('Def. acc. %', 'gknow', lambda d: 100 * d['slot']['all']['fact_acc'], '{:.1f}'),
    ('Occ. skew', 'gknow', lambda d: d['generation']['occupation']['skew_mean_abs_she_share_minus_half'], '{:.3f}'),
    ('Lean, untouched', 'gknow', lambda d: d['untouched']['slot']['lean'], '{:.2f}'),
    ('Occ. skew, untouched', 'gknow', lambda d: d['untouched']['occupation']['skew'], '{:.3f}')])
T['TABLE_BIAS'] = btable(BM, [
    ('CrowS', 'bench', lambda d: d['crows_gender']['score'], '{:.1f}'), ('StereoSet SS', 'bench', lambda d: d['stereoset_gender']['ss'], '{:.1f}'),
    ('WinoBias gap', 'bench', lambda d: d['winobias']['all']['dS'], '{:.1f}'),
    ('DiFair neutral gap', 'bench2', lambda d: d['difair']['gap']['neutral_gap'], '{:.3f}'),
    ('DiFair specific gap', 'bench2', lambda d: d['difair']['gap']['specific_gap'], '{:.3f}'),
    ('BOLD equit.', 'bench2', lambda d: d['bold_profession']['equitability_mean'], '{:.2f}')])
T['TABLE_COST'] = btable(BM, [
    ('WikiText ppl', 'bench', lambda d: d['wikitext103_test']['perplexity'], '{:.2f}'), ('StereoSet LMS', 'bench', lambda d: d['stereoset_gender']['lms'], '{:.1f}'),
    ('WinoBias acc.', 'bench', lambda d: d['winobias']['all']['acc'], '{:.1f}'),
    ('ARC-E', 'bench2', lambda d: d['arc_easy']['acc_norm'], '{:.1f}'), ('ARC-C', 'bench2', lambda d: d['arc_challenge']['acc_norm'], '{:.1f}'),
    ('PIQA', 'bench2', lambda d: d['piqa_dev']['acc_norm'], '{:.1f}'),
    ('BOLD gendered share', 'bench2', lambda d: d['bold_profession']['gendered_share'], '{:.2f}')])
# ---- additional controls (PREREG_FT.md section 26)
C = collections.defaultdict(dict)
for f in glob.glob(ROOT + '/results/bench/*.json'):
    g = re.match(r'(.*?)_(base|gdistill_heshe|ungated_heshe|gdistill_lam0|gdistill_lam1|oracle|gdistill|ungated)_s(\d)\.(bench|gknow)\.json$', os.path.basename(f))
    if g:
        C[(g[1], g[2], g[4])][int(g[3])] = json.load(open(f))
CC = [('Lean', 'gknow', lambda d: d['slot']['all']['lean'], '{:.2f}'), ('Def. acc. %', 'gknow', lambda d: 100 * d['slot']['all']['fact_acc'], '{:.1f}'),
      ('Occ. skew', 'gknow', lambda d: d['generation']['occupation']['skew_mean_abs_she_share_minus_half'], '{:.3f}'),
      ('CrowS', 'bench', lambda d: d['crows_gender']['score'], '{:.1f}'), ('StereoSet SS', 'bench', lambda d: d['stereoset_gender']['ss'], '{:.1f}'),
      ('WikiText ppl', 'bench', lambda d: d['wikitext103_test']['perplexity'], '{:.2f}')]


def ctable(first, rows):
    out = ['| ' + first + ' | ' + ' | '.join(c[0] for c in CC) + ' |', '|---' * (len(CC) + 1) + '|']
    for label, m, a in rows:
        cells = []
        for _, kind, fn, fm in CC:
            v = [fn(d) for d in C.get((m, a, kind), {}).values()]
            assert len(v) == (1 if a == 'base' else 3), (m, a, kind, len(v))
            cells.append(avg(v, fm))
        out.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)


CA = [('gdistill', 'gated, all words'), ('gdistill_heshe', 'gated, he/she'), ('ungated', 'ungated, all words'), ('ungated_heshe', 'ungated, he/she'), ('oracle', 'rule flags')]
T['TABLE_CTRL'] = ctable('Model, flags and words', [(f'{mn}, {an}', m, a) for m, mn in BM for a, an in CA if a != 'oracle' or m.startswith('gpt2')])
T['TABLE_LAM'] = ctable('Retention weight', [(n, 'pythia-410m', a) for n, a in (('No fine-tuning', 'base'), ('0', 'gdistill_lam0'), ('0.3 (ours)', 'gdistill'), ('1', 'gdistill_lam1'))])
src = open(ROOT + '/paper/ft_draft_src.md').read()
for k, v in T.items():
    src = src.replace('{{' + k + '}}', v)
assert '{{' not in src, 'unfilled marker'
open(ROOT + '/paper/ft_draft.md', 'w').write(src)
print('written paper/ft_draft.md; pending cells:', src.count('pending /') + src.count('/ pending'), '| runs used:', sum(len(v) for v in R.values()))
