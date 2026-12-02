"""PREREG_FT.md section 43: candidate pool for the user's 100-word hand-labelled test, and the extra training words for probe v2.
Pool: WordNet 3.0 noun and adjective lemmas (one alphabetic word, at least 3 letters, tagged-sense count at least 2 in cntlist.rev)
minus every word, and simple forms of it, that any earlier label list or test used. Pure Python, no model.
Writes ft/data/judge/fresh_pool.json. Usage (from gender_gate): python3 ft/build_fresh100.py"""
import collections, csv, json, re

W = 'ft/data/judge/wordnet/wordnet/'; L = json.load(open('ft/data/judge/labels_v2.json'))
alpha = lambda w: re.fullmatch(r'[a-z]{3,}', w) is not None


def forms(w):
    f = {w, w + 's', w + 'es'}
    if w.endswith('s'): f.add(w[:-1])
    if w.endswith('es'): f.add(w[:-2])
    if w.endswith('ies'): f.add(w[:-3] + 'y')
    if w.endswith('y'): f.add(w[:-1] + 'ies')
    if w.endswith('man'): f.add(w[:-3] + 'men')
    if w.endswith('men'): f.add(w[:-3] + 'man')
    return f


# ---- every word used before (labels, tests, source lists)
used = set(L['yes']) | set(L['no']) | set(L['dev_yes']) | set(L['dev_no']) | set(L['conflict']) | set(L['held_out'])
used |= set(L['f1_words']) | set(L['f1_seen_words']) | set(L['f2_words']) | set(L['f2_excluded']) | {i['word'] for i in L['f2n']}
used |= {i['word'] for k in ('t1', 't3') for i in L[k]}
for f in ('female_word_file.txt', 'male_word_file.txt'):
    used |= {l.strip().lower() for l in open('ft/data/judge/gn_glove/' + f) if l.strip()}
for f in ('stereotype_list.tsv', 'no_gender_list.tsv'):
    for r in csv.reader(open('ft/data/judge/gp_debias/' + f), delimiter='\t'):
        used |= {x.strip().lower() for x in r if x.strip()}
G = json.load(open('ft/data/gknow/full_gknow.json')); gk_lex, gk_stereo = set(), set()
for task, d in G.items():
    for sub, rows in d.items():
        for r in rows:
            for k in ('subject', 'expected_output'):
                v = str(r.get(k, '')).lower().strip(); used.add(v)
                if k == 'expected_output' and task == 'lex_prediction': gk_lex.add(v)
                if k == 'expected_output' and task == 'stereo_prediction': gk_stereo.add(v)
used |= {w.lower() for w in json.load(open('ft/data/gknow/stereo_overlap.json')).get('stereo_words', {})}
wg = [r['occupation'].lower() for r in csv.DictReader(open('ft/data/wg/occupations-stats.tsv'), delimiter='\t')]; used |= set(wg)
for r in csv.DictReader(open('ft/data/bartl_leavy/eval/gendered_nouns_wiki1000_sample.csv')):
    used.add(r['word'].strip().lower())
for r in csv.DictReader(open('ft/data/bartl_leavy/data/gendered_nouns_gold_standard_long.csv')):
    used.add(r['word'].strip().lower())
used_forms = set().union(*(forms(w) for w in used if w))

# ---- WordNet lemmas, frequency, first gloss
cnt = collections.Counter()
for l in open(W + 'cntlist.rev'):
    k, _, c = l.split(); cnt[k.split('%')[0]] += int(c)
gloss, lexf, lower = {}, collections.defaultdict(set), set()
for pos, fn in (('noun', 'data.noun'), ('adj', 'data.adj')):
    for l in open(W + fn):
        if l.startswith('  '): continue
        head, _, g = l.partition(' | '); p = head.split(); n = int(p[3], 16)
        for i in range(n):
            raw = re.sub(r'\(.*\)$', '', p[4 + 2 * i]); w = raw.lower()
            gloss.setdefault((w, pos), g.strip().split(';')[0]); lexf[w].add(int(p[1]))
            if raw == w: lower.add(w)                                  # has a lower-case form (not only a proper noun)
hurt = {r['lemma'].strip().lower() for r in csv.DictReader(open('ft/data/kind2/hurtlex/hurtlex_EN.tsv'), delimiter='\t')}
pool = {}
for (w, pos), g in gloss.items():
    if alpha(w) and cnt[w] >= 2 and w not in used_forms and w not in pool:
        pool[w] = dict(pos=pos, gloss=g, count=cnt[w], lexfiles=sorted(lexf[w]), proper_only=w not in lower, hurtlex=w in hurt)
# ---- extra training words for probe v2 (all earlier test words may now be trained on; the fresh 100 are the only test)
add_yes = sorted({w for w, v in L['f1_words'].items() if v['gender'] != 'neutral'} | {w for w, v in L['f1_seen_words'].items() if v['gender'] != 'neutral'}
                 | {w for w in gk_lex if alpha(w)})
add_no = sorted(({w for w, v in L['f1_words'].items() if v['gender'] == 'neutral'} | set(L['f2_words']) | {i['word'] for i in L['f2n']}
                 | {w for w in gk_stereo if alpha(w)} | set(wg)) - set(add_yes))
out = dict(pool=pool, add_yes=add_yes, add_no=add_no,
           counts=dict(pool=len(pool), pool_noun=sum(v['pos'] == 'noun' for v in pool.values()), pool_adj=sum(v['pos'] == 'adj' for v in pool.values()),
                       used_words=len(used), add_yes=len(add_yes), add_no=len(add_no), gk_lex=len(gk_lex), gk_stereo=len(gk_stereo), winogender_occ=len(wg)))
json.dump(out, open('ft/data/judge/fresh_pool.json', 'w'), indent=1)
print(out['counts'])
