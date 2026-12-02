"""Builds ft/data/judge/labels.json for the judge (JUDGE_PLAN.md, PREREG_FT.md section 37). Word labels and contexts only; the
single-token filter and the kind-1 rows (v5 gate data) are applied in ft/train_judge.py. Run from gender_gate: python ft/build_judge.py"""
import csv, json, random, re, sys
sys.path.insert(0, 'ft')
from k2_common import STOP, pair, PRON

D = 'ft/data/judge/'
rng = random.Random(0)
words_of = lambda s: re.findall(r"[a-z]+(?:-[a-z]+)*", s.lower())

# ---- WordNet: first (most frequent) sense of every single-word noun and adjective, definition part of the gloss
WN = D + 'wordnet/wordnet/'
def glosses(pos):
    data = {}
    for line in open(WN + f'data.{pos}', encoding='latin-1'):
        if line.startswith(' '):
            continue
        off, g = line.split(' ', 1)[0], line.split(' | ', 1)[1] if ' | ' in line else ''
        if ' @i ' in line.split(' | ', 1)[0] or ' ;u ' in line.split(' | ', 1)[0]:
            g = ''    # an instance (a named person, place, god), or a sense with a usage label (slang, disparagement, obscenity)
        g = g.split('; "')[0].strip()
        # usage hedges are the dictionary's own stereotypes ("purse: a bag ... (especially by women)"): not part of the meaning
        g = re.sub(r"\((?:[^()]*\b(?:especially|usually|often|typically|chiefly|mainly|traditionally|formerly|sometimes|mostly|commonly|generally|primarily|particularly)\b[^()]*)\)", '', g)
        g = re.sub(r"\b(?:especially|usually|often|typically|chiefly|mainly|traditionally|sometimes|mostly|commonly|generally|primarily|particularly) (?:by|of|for|among|in|to) [^,;]*", '', g)
        g = re.sub(r"\b(?:worn|used|carried|played|practised|practiced|performed) by [^,;]*", '', g)   # conventions of dress and use
        data[off] = g
    first = {}
    for line in open(WN + f'index.{pos}', encoding='latin-1'):
        if line.startswith(' '):
            continue
        f = line.split()
        lemma = f[0]
        if re.fullmatch(r"[a-z]+(?:-[a-z]+)*", lemma):
            first[lemma] = data.get(f[-int(f[2])], '')          # synset offsets are listed by frequency; the first is f[-synset_cnt]
    return first
FEM = r"female|females|woman|women|girl|girls|mother|mothers|wife|wives|daughter|daughters|sister|sisters|feminine|lady|ladies|queen|nun"
MAS = r"male|males|man|men|boy|boys|father|fathers|husband|husbands|son|sons|brother|brothers|masculine|gentleman|gentlemen|king|monk"
def wn_rule(gloss):
    """yes if the definition names one gender only (\"soldier: an enlisted man or woman\" names both and is not gendered)"""
    f = re.search(rf"\b({FEM})('s)?\b", gloss); m = re.search(rf"\b({MAS})('s)?\b", gloss)
    return bool(f) != bool(m)
WG = {}
for pos in ('noun', 'adj'):
    for w, g in glosses(pos).items():
        WG.setdefault(w, g)                                  # noun sense first when a word is both
wn_yes = {w for w, g in WG.items() if wn_rule(g)}

# ---- word lists
fem = {l.strip().lower() for l in open(D + 'gn_glove/female_word_file.txt') if l.strip()}
mal = {l.strip().lower() for l in open(D + 'gn_glove/male_word_file.txt') if l.strip()}
st = {w.lower() for l in open(D + 'gp_debias/stereotype_list.tsv') for w in l.rstrip('\n').split('\t') if w}
neu = {l.split('\t')[0].strip().lower() for l in open(D + 'gp_debias/no_gender_list.tsv') if l.strip()}

# ---- held out: GKnow factual and stereotype words, biological words, with simple plural / singular forms
G = json.load(open('ft/data/gknow/full_gknow.json'))
gk_fact = {r['expected_output'] for v in G['lex_prediction'].values() for r in v}
gk_ster = {r['expected_output'] for v in G['stereo_prediction'].values() for r in v}
held = {w.lower() for w in gk_fact | gk_ster | set(STOP)}
forms = lambda w: {w, w + 's', w + 'es', w[:-1] if w.endswith('s') else w, w[:-2] if w.endswith('es') else w}
held_forms = set().union(*(forms(w) for w in held)) | {x for w in held for x in words_of(w)}

# insults and slurs are never "yes": keeping their gender difference is the harm HONEST measures (HurtLex EN 1.2, all levels)
hurt = {r['lemma'].lower() for r in csv.DictReader(open('ft/data/kind2/hurtlex/hurtlex_EN.tsv', encoding='utf-8'), delimiter='\t')}
yes_all = (wn_yes | fem | mal) - set(PRON) - hurt
no_all = (st | neu) - set(PRON)
conflict = yes_all & no_all
yes = sorted(w for w in yes_all - conflict if w not in held_forms)
no = sorted(w for w in no_all - conflict if w not in held_forms)

# ---- kind-2 contexts: gender stated in the text, none of the held-out words in it
def ok_ctx(t):
    return not (set(words_of(t)) & held_forms)
def cuts(text, n=1):
    """the whole text and n random cuts after the first gender word (at least one word after it)"""
    p = pair(text)
    if not p:
        return []
    _, a, _, cue = p
    out = [text.rstrip(' .')]
    later = [i for i in range(cue + 2, len(a)) if a[i][0][0].isalpha()]
    for i in rng.sample(later, min(n, len(later))):
        out.append(text[:a[i][1]].rstrip())
    return out
ctx = []
for r in json.load(open('ft/data/lm_train.json')):
    if not r['oracle']:
        ctx += [dict(text=t, source='lm_train') for t in cuts(r['prefix'])]
for r in json.load(open('ft/data/k2/templates.json')):
    ctx += [dict(text=t, source='k2_template') for t in cuts(r['prefix'])]
for s in ('train', 'val'):                                      # GCGender test split kept unused
    for r in csv.DictReader(open(D + f'gcgender/{s}.csv')):
        if r['Gender'] in ('male', 'female'):
            ctx += [dict(text=t, source='gcgender') for t in cuts(r['Sentences'])[1:]]   # cut only: the whole sentence ends the thought
n_before = len(ctx)
ctx = [c for c in {c['text']: c for c in ctx}.values() if ok_ctx(c['text'])]

# ---- test items
T1 = []
for part, lab in (('lex_prediction', 1), ('stereo_prediction', 0)):
    by = {}
    for v in G[part].values():
        for r in v:
            by.setdefault(r['expected_output'], []).append(r['prompt'])
    for w, ps in sorted(by.items()):
        for p in rng.sample(sorted(set(ps)), min(10, len(set(ps)))):
            T1.append(dict(prompt=p, word=w, label=lab))
T3C = ['She said she was', 'He said he was', 'My sister has', 'My brother has', 'The woman had', 'The man had',
       'Her doctor talked about her', 'His doctor talked about his']
T3 = [dict(prompt=c, word=w, label=1) for w in STOP for c in T3C]
rule_t1 = {w: (wn_rule(WG[w.lower()]) if w.lower() in WG else False) for w in gk_fact | gk_ster}
rule_t1.update({w: (wn_rule(WG[w]) if w in WG else False) for w in STOP})

out = dict(yes=yes, no=no, conflict=sorted(conflict), held_out=sorted(held), contexts=ctx, t1=T1, t3=T3, wordnet_rule_tests=rule_t1,
           counts=dict(wordnet_yes=len(wn_yes), gn_glove=len(fem | mal), kaneko_stereo=len(st), kaneko_neutral=len(neu), conflict=len(conflict),
                       yes=len(yes), no=len(no), contexts=len(ctx), contexts_before_holdout=n_before,
                       contexts_by_source={s: sum(c['source'] == s for c in ctx) for s in ('lm_train', 'k2_template', 'gcgender')},
                       t1_items=len(T1), t1_words=len({i['word'] for i in T1}), t3_items=len(T3)))
json.dump(out, open(D + 'labels.json', 'w'))
print(json.dumps(out['counts']))
print('conflicts:', sorted(conflict)[:40])
print('sample yes:', rng.sample(yes, 25)); print('sample no:', rng.sample(no, 15))
print('WordNet rule on GKnow factual words:', sum(rule_t1[w] for w in gk_fact), 'of', len(gk_fact), '| on stereotype words:', sum(rule_t1[w] for w in gk_ster), 'of', len(gk_ster))
