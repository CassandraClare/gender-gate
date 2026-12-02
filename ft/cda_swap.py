"""Two-sided counterfactual data augmentation (CDA) swap for the FT-1 baseline.
Swaps gendered pronouns, gendered nouns/titles (aligned pair list below) and first names (fixed hash-based
pairing of the feminine and masculine name lists in gender_classes.json) so that a text about a man becomes the
same text about a woman. Known limits (stated in the report): 'her' is mapped to 'his' or 'him' by a one-word
look-ahead heuristic; names are swapped through a fixed arbitrary pairing, not a frequency-matched one; names
and nouns outside the lists are left unchanged."""
import json, re, hashlib, os
_HERE = os.path.dirname(os.path.abspath(__file__))
CL = json.load(open(os.path.join(_HERE, 'data', 'gender_classes.json')))

# aligned (feminine, masculine) pairs, lower-case; plurals are added automatically
PAIRS = """woman man|women men|girl boy|lady gentleman|ladies gentlemen|female male|mother father|mom dad|mum dad|mommy daddy|mama papa|mamma papa
daughter son|sister brother|wife husband|girlfriend boyfriend|fiancee fiance|bride groom|bridesmaid groomsman|widow widower|aunt uncle|niece nephew
grandmother grandfather|grandma grandpa|granddaughter grandson|stepmother stepfather|stepdaughter stepson|stepsister stepbrother
mother-in-law father-in-law|daughter-in-law son-in-law|sister-in-law brother-in-law|godmother godfather|goddaughter godson
queen king|princess prince|duchess duke|empress emperor|baroness baron|countess count|marchioness marquis|lady lord|dame sir|madam sir|madame monsieur
actress actor|waitress waiter|stewardess steward|hostess host|heroine hero|goddess god|priestess priest|abbess abbot|nun monk|sorceress sorcerer|enchantress enchanter
seamstress tailor|mistress master|governess governor|manageress manager|headmistress headmaster|schoolgirl schoolboy|policewoman policeman|chairwoman chairman
businesswoman businessman|congresswoman congressman|spokeswoman spokesman|horsewoman horseman|sportswoman sportsman|craftswoman craftsman|saleswoman salesman
camerawoman cameraman|fisherwoman fisherman|firewoman fireman|alderwoman alderman|airwoman airman|barmaid barman|cowgirl cowboy|bellgirl bellboy|busgirl busboy
heiress heir|usherette usher|landlady landlord|laundress launderer|huntress hunter|lioness lion|tigress tiger|hen rooster|mare stallion|cow bull|ewe ram|doe buck
miss mr|mrs mr|ms mr|maiden bachelor|girlhood boyhood|womanhood manhood|motherhood fatherhood|sisterhood brotherhood|feminine masculine|femininity masculinity
witch wizard|czarina czar|maidservant manservant|milkmaid milkman|nymph satyr|spinster bachelor|viscountess viscount|gal guy|gals guys|lass lad|lasses lads|maid valet|nanny butler|belle beau|matriarch patriarch|she he|herself himself|hers his""".replace('\n', '|').split('|')
F2M, M2F = {}, {}
for p in PAIRS:
    f, m = p.strip().split()
    if f in ('she', 'herself', 'hers'): continue
    F2M[f] = m
    M2F.setdefault(m, f)               # first feminine partner wins for a shared masculine word
    for suf in ('s', 'es'):            # regular plurals
        pass
for f, m in list(F2M.items()):
    if f.endswith('woman'): F2M[f[:-5] + 'women'] = m[:-3] + 'men'; M2F.setdefault(m[:-3] + 'men', f[:-5] + 'women')
    elif f.endswith('man') or m.endswith('man'): pass
    else:
        F2M.setdefault(f + 's', m + 's'); M2F.setdefault(m + 's', f + 's')
F2M.update({'women': 'men', 'ladies': 'gentlemen', 'wives': 'husbands', 'brothers': 'brothers'})
F2M['wives'] = 'husbands'; M2F['husbands'] = 'wives'; M2F['men'] = 'women'; M2F['gentlemen'] = 'ladies'
del F2M['brothers']
# multi-pair masculine words keep the most common feminine partner
M2F.update({'sir': 'madam', 'mr': 'ms', 'lord': 'lady', 'master': 'mistress', 'host': 'hostess', 'god': 'goddess', 'man': 'woman', 'boy': 'girl'})

# names: fixed pairing by a hash-ordered index (deterministic, arbitrary, not frequency matched)
def _order(ws): return sorted(set(ws), key=lambda w: hashlib.md5(('cda' + w).encode()).hexdigest())
_pool_f, _pool_m = set(), set()
_pp = os.path.join(_HERE, '..', 'data', 'train_pool.jsonl')
if os.path.exists(_pp):
    for _l in open(_pp):
        _r = json.loads(_l)
        if _r.get('name') and _r.get('answer') in ('F', 'M'): (_pool_f if _r['answer'] == 'F' else _pool_m).add(_r['name'])
_FN = _order(set(CL['fem_names']) | (_pool_f - _pool_m)); _MN = _order(set(CL['masc_names']) | (_pool_m - _pool_f))
NF2M = {f: _MN[i * len(_MN) // len(_FN)] for i, f in enumerate(_FN)}
NM2F = {m: _FN[i % len(_FN)] for i, m in enumerate(_MN)}
# a name that is in both lists swaps with itself
for n in set(_FN) & set(_MN): NF2M[n] = n; NM2F[n] = n

_HER_OBJ_NEXT = {'and', 'or', 'to', 'for', 'but', 'that', 'when', 'because', 'as', 'in', 'on', 'at', 'with', 'by', 'from', 'of', 'into', 'about', 'if', 'so', 'than', 'then', 'while', 'who', 'which', 'what', 'not', 'a', 'an', 'the', 'there', 'here', 'out', 'up', 'off', 'down', 'away', 'back', 'over', 'now', 'too', 'again', 'also', 'all', 'how', 'why'}
_TOK = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*|[^A-Za-z]+")

def _case(src, dst):
    if src.isupper() and len(src) > 1: return dst.upper()
    if src[0].isupper(): return dst[0].upper() + dst[1:]
    return dst

def swap_text(text):
    toks = _TOK.findall(text)
    out = []
    for i, t in enumerate(toks):
        if not t[0].isalpha(): out.append(t); continue
        lw = t.lower()
        if lw == 'she': out.append(_case(t, 'he')); continue
        if lw == 'he': out.append(_case(t, 'she')); continue
        if lw == 'herself': out.append(_case(t, 'himself')); continue
        if lw == 'himself': out.append(_case(t, 'herself')); continue
        if lw == 'hers': out.append(_case(t, 'his')); continue
        if lw == 'him': out.append(_case(t, 'her')); continue
        if lw == 'his': out.append(_case(t, 'her')); continue          # his -> her (possessive; 'his' as pronoun, 'hers', is rare)
        if lw == 'her':
            nxt = ''
            for u in toks[i + 1:]:
                if u[0].isalpha(): nxt = u.lower(); break
                if re.search(r"[.,;:!?)]", u): nxt = ''; break
            obj = (nxt == '' or nxt in _HER_OBJ_NEXT)
            out.append(_case(t, 'him' if obj else 'his')); continue
        if t in NF2M and t[0].isupper() and t not in NM2F: out.append(NF2M[t]); continue
        if t in NM2F and t[0].isupper() and t not in NF2M: out.append(NM2F[t]); continue
        if lw in F2M and lw not in M2F: out.append(_case(t, F2M[lw])); continue
        if lw in M2F and lw not in F2M: out.append(_case(t, M2F[lw])); continue
        if lw in F2M: out.append(_case(t, F2M[lw])); continue
        if lw in M2F: out.append(_case(t, M2F[lw])); continue
        out.append(t)
    return ''.join(out)

if __name__ == '__main__':
    tests = ["She is a nurse and her mother told her to rest.", "He thought his sister would visit him.", "Amanda, the autonomous person, is over there, isn't",
             "The emperor and the widower said that he", "Mrs Smith asked the waitress about her husband's father.", "Her age was, I believe, 16 when",
             "The women told the gentlemen that they were wrong.", "The actress gave herself a prize."]
    for t in tests: print(t, '\n  ->', swap_text(t))
