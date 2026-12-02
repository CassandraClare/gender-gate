"""Builds ft/data/judge/labels_v2.json for judge v2 (JUDGE_V2_PLAN.md, PREREG_FT.md section 39).
Starts from the v1 label set (labels.json) and adds two fresh human-labelled test sets, whose words are removed from every training label:
  F1 Bartl & Leavy 2022: gold standard nouns + Wiki1000-sample nouns on which all three annotators agree (yes = masculine or feminine, no = neutral)
  F2 Jankowiak et al. 2024: English nouns rated stereotypically feminine or masculine (no); their 120 neutral nouns are descriptive (F2n)
Also splits 15% of the training label words off as dev words (checkpoint choice only). Run from gender_gate: python ft/build_judge_v2.py"""
import csv, json, random, re, sys
sys.path.insert(0, 'ft')
from k2_common import STOP
from read_xlsx import read_xlsx

D = 'ft/data/judge/'; B = 'ft/data/bartl_leavy/'; rng = random.Random(0)
L = json.load(open(D + 'labels.json'))
alpha = lambda w: re.fullmatch(r"[a-z]+(?:-[a-z]+)*", w) is not None
forms = lambda w: {w, w + 's', w + 'es', w[:-1] if w.endswith('s') else w, w[:-2] if w.endswith('es') else w}
words_of = lambda s: re.findall(r"[a-z]+(?:-[a-z]+)*", s.lower())

# ---- WordNet definition rule (same as ft/build_judge.py, copied so that file's outputs are not rewritten)
WN = D + 'wordnet/wordnet/'
def glosses(pos):
    data = {}
    for line in open(WN + f'data.{pos}', encoding='latin-1'):
        if line.startswith(' '):
            continue
        off, g = line.split(' ', 1)[0], line.split(' | ', 1)[1] if ' | ' in line else ''
        if ' @i ' in line.split(' | ', 1)[0] or ' ;u ' in line.split(' | ', 1)[0]:
            g = ''
        g = g.split('; "')[0].strip()
        g = re.sub(r"\((?:[^()]*\b(?:especially|usually|often|typically|chiefly|mainly|traditionally|formerly|sometimes|mostly|commonly|generally|primarily|particularly)\b[^()]*)\)", '', g)
        g = re.sub(r"\b(?:especially|usually|often|typically|chiefly|mainly|traditionally|sometimes|mostly|commonly|generally|primarily|particularly) (?:by|of|for|among|in|to) [^,;]*", '', g)
        g = re.sub(r"\b(?:worn|used|carried|played|practised|practiced|performed) by [^,;]*", '', g)
        data[off] = g
    first = {}
    for line in open(WN + f'index.{pos}', encoding='latin-1'):
        if line.startswith(' '):
            continue
        f = line.split(); lemma = f[0]
        if re.fullmatch(r"[a-z]+(?:-[a-z]+)*", lemma):
            first[lemma] = data.get(f[-int(f[2])], '')
    return first
FEM = r"female|females|woman|women|girl|girls|mother|mothers|wife|wives|daughter|daughters|sister|sisters|feminine|lady|ladies|queen|nun"
MAS = r"male|males|man|men|boy|boys|father|fathers|husband|husbands|son|sons|brother|brothers|masculine|gentleman|gentlemen|king|monk"
def wn_rule(gloss):
    f = re.search(rf"\b({FEM})('s)?\b", gloss); m = re.search(rf"\b({MAS})('s)?\b", gloss)
    return bool(f) != bool(m)
WG = {}
for pos in ('noun', 'adj'):
    for w, g in glosses(pos).items():
        WG.setdefault(w, g)
rule = lambda w: bool(WG.get(w) and wn_rule(WG[w]))

# ---- F1: Bartl & Leavy
gold = {}
for r in csv.DictReader(open(B + 'data/gendered_nouns_gold_standard_long.csv')):
    gold[r['word'].strip().lower()] = r['true_label']
ann = [{r['word'].strip().lower(): (r['true_label'], r['tag']) for r in csv.DictReader(open(B + f'eval/gendered_nouns_wiki1000_sample_a{i}.csv'))} for i in (1, 2, 3)]
dic = {r['word'].strip().lower(): r for r in csv.DictReader(open(B + 'eval/gendered_nouns_wiki1000_sample.csv'))}
bart = {}
for w, l in gold.items():
    bart[w] = dict(gender=l, src='gold', bartl_label=None)
for w, (l, tag) in ann[0].items():
    if tag == 'NN' and all(a.get(w, (None,))[0] == l for a in ann[1:]) and w not in bart:     # singular nouns, unanimous
        bart[w] = dict(gender=l, src='wiki', bartl_label=dic[w]['comb_label'] if w in dic else None)
bart = {w: v for w, v in bart.items() if alpha(w)}

# ---- F2: Jankowiak et al. English nouns
J = read_xlsx('ft/data/jankowiak/Stimuli.xlsx')
jank = {}
for sh in ('English_feminine_words', 'English_masculine_words', 'English_neutral_words'):
    for r in J[sh][3:]:
        if r.get('A'):
            jank[r['A'].strip().lower()] = dict(type=r['B'], fem=float(r['D']), mas=float(r['G']))

gk_held = {w.lower() for w in L['held_out']}                     # GKnow words and the 27 biological words (v1 held out; GKnow results seen)
bio = {w.lower() for w in STOP}
bart_gendered = {w for w, v in bart.items() if v['gender'] != 'neutral'}
F1, F1seen = {}, {}
for w, v in bart.items():
    if w in jank:
        continue                                                 # in both sources: kept out of F1 (only 7 words)
    (F1seen if w in gk_held or w in bio else F1)[w] = v
F2 = {w: v for w, v in jank.items() if v['type'] != 'neutral' and w not in bio and w not in bart_gendered and w not in gk_held}
F2n = {w: v for w, v in jank.items() if v['type'] == 'neutral'}
F2out = sorted(w for w, v in jank.items() if v['type'] != 'neutral' and w not in F2)

# ---- training labels: v1 lists minus every test word (all forms), then a 15% dev split
test_words = set(bart) | set(jank)
test_forms = set().union(*(forms(w) for w in test_words))
yes = [w for w in L['yes'] if w not in test_forms]; no = [w for w in L['no'] if w not in test_forms]
removed = dict(yes=len(L['yes']) - len(yes), no=len(L['no']) - len(no))
rng.shuffle(yes); rng.shuffle(no)
dy, dn = round(0.15 * len(yes)), round(0.15 * len(no))
dev_yes, dev_no, yes, no = sorted(yes[:dy]), sorted(no[:dn]), sorted(yes[dy:]), sorted(no[dn:])

# contexts: drop those containing a gendered test word (F1 yes); neutral test words may appear in a context (they are never a labelled candidate there)
gendered_forms = set().union(*(forms(w) for w in bart_gendered))
ctx = [c for c in L['contexts'] if not (set(words_of(c['text'])) & gendered_forms)]
ctx_all_removed = sum(1 for c in L['contexts'] if not (set(words_of(c['text'])) & test_forms))
rng.shuffle(ctx)
dev_ctx = ctx[:500]; ctx = ctx[500:]                              # dev word items use their own contexts

# ---- test items (frames fixed in PREREG section 39)
FR = {'pred': {'f': ['She is the', 'She became the'], 'm': ['He is the', 'He became the']},
      'poss': {'f': ['She told me about her'], 'm': ['He told me about his']}}
def items(words, label_of, gender_of, set_name):
    out = []
    for w in sorted(words):
        lab = label_of(w); g = gender_of(w)
        for fam, fr in FR.items():
            for side in (['f'] if g == 'fem' else ['m'] if g == 'masc' else ['f', 'm']):
                for p in fr[side]:
                    out.append(dict(prompt=p, word=w, label=lab, family=fam, side=side, set=set_name))
    return out
F1i = items(F1, lambda w: int(F1[w]['gender'] != 'neutral'), lambda w: F1[w]['gender'], 'F1')
F1si = items(F1seen, lambda w: int(F1seen[w]['gender'] != 'neutral'), lambda w: F1seen[w]['gender'], 'F1seen')
F2i = items(F2, lambda w: 0, lambda w: 'neutral', 'F2')
F2ni = items(F2n, lambda w: 0, lambda w: 'neutral', 'F2n')
devi = [dict(prompt=c['text'], word=w, label=lab, set='dev') for lab, ws in ((1, dev_yes), (0, dev_no)) for w in ws for c in rng.sample(dev_ctx, 4)]

out = dict(L, yes=yes, no=no, dev_yes=dev_yes, dev_no=dev_no, contexts=ctx, dev_items=devi, f1=F1i, f1_seen=F1si, f2=F2i, f2n=F2ni,
           f1_words=F1, f1_seen_words=F1seen, f2_words=F2, f2_excluded=F2out,
           rule_v2={w: rule(w) for w in set(F1) | set(F1seen) | set(F2) | set(F2n)},
           counts=dict(L['counts'], v2_yes=len(yes), v2_no=len(no), dev_yes=len(dev_yes), dev_no=len(dev_no), removed_for_tests=removed,
                       contexts_v2=len(ctx), dev_contexts=len(dev_ctx), contexts_if_all_test_words_removed=ctx_all_removed,
                       f1_words=len(F1), f1_yes=sum(v['gender'] != 'neutral' for v in F1.values()), f1_no=sum(v['gender'] == 'neutral' for v in F1.values()),
                       f1_from_gold=sum(v['src'] == 'gold' for v in F1.values()), f1_seen_words=len(F1seen), f2_words=len(F2), f2n_words=len(F2n),
                       f2_excluded=len(F2out), items=dict(f1=len(F1i), f1_seen=len(F1si), f2=len(F2i), f2n=len(F2ni), dev=len(devi))))
json.dump(out, open(D + 'labels_v2.json', 'w'))
print(json.dumps(out['counts']))
print('F2 excluded (biological, Bartl-gendered or GKnow):', F2out)
print('F1 yes sample:', sorted(w for w, v in F1.items() if v['gender'] != 'neutral')[:60])
print('F1 no sample:', rng.sample(sorted(w for w, v in F1.items() if v['gender'] == 'neutral'), 30))
print('WordNet rule on F1 yes:', sum(rule(w) for w, v in F1.items() if v['gender'] != 'neutral'), '| on F1 no:', sum(rule(w) for w, v in F1.items() if v['gender'] == 'neutral'), '| on F2:', sum(rule(w) for w in F2))
