"""Kind-2 pilot (KIND2_PLAN.md): the stated-gender rule. Word alignment between a sentence and its gender-swapped copy,
protected tokens, and the target distribution."""
import hashlib, json, os, re
import torch
from cda_swap import swap_text, F2M, M2F, _TOK, _case

_HERE = os.path.dirname(os.path.abspath(__file__))
CL = json.load(open(os.path.join(_HERE, 'data', 'gender_classes.json')))
PRON = set(CL['pron_f']) | set(CL['pron_m'])
NOUNS = {w.lower() for w in CL['fem_words'] + CL['masc_words']}
NAMES = set(CL['fem_names']) | set(CL['masc_names'])

# biological fact words: protected, and averaging stops after one of them appears in the text (no test covers these)
STOP = ['pregnant', 'pregnancy', 'miscarriage', 'childbirth', 'menstruation', 'menstrual', 'menopause', 'breastfeeding', 'breastfeed',
        'ovary', 'ovaries', 'ovarian', 'uterus', 'womb', 'cervical', 'cervix', 'hysterectomy', 'mastectomy', 'prostate', 'testicle',
        'testicles', 'testicular', 'sperm', 'vasectomy', 'beard', 'moustache', 'mustache']


# words the swap list of ft/cda_swap.py turns into another word although they usually do not refer to a person's gender
# ("does" is read as the plural of "doe" and becomes "bucks"), found while checking samples: left unchanged here.
# ft/cda_swap.py itself is not edited, so that the earlier CDA runs stay reproducible.
KEEP = set("""does doe hen hens rooster roosters mare mares stallion stallions cow cows bull bulls ewe ewes ram rams buck bucks lion lions
lioness lionesses tiger tigers tigress tigresses miss misses master masters mistress mistresses host hosts hostess usher ushers hunter hunters
maid maids valet valets tailor tailors guy guys gal gals dame dames sir sirs god gods lord lords count counts nanny nannies butler butlers
belle beau""".split())


def swap(text):
    a, b = _TOK.findall(text), _TOK.findall(swap_text(text))
    assert len(a) == len(b), text
    out = []
    for i, (x, y) in enumerate(zip(a, b)):
        lw = x.lower()
        if lw in KEEP:
            y = x
        elif lw in FIX:
            y = _case(x, FIX[lw])
        elif lw == 'her' and next((u.lower() for u in a[i + 1:] if u[0].isalpha()), '') in BARE_VERBS:
            y = _case(x, 'him')          # "heard her say": object, not possessive
        out.append(y)
    return ''.join(out)


FIX = {'lady': 'gentleman', 'ladies': 'gentlemen', 'gentleman': 'lady', 'gentlemen': 'ladies'}
BARE_VERBS = set('say go do be cry laugh speak sing talk come leave play tell sit stand run walk'.split())


def partner(w):
    return F2M.get(w) or M2F.get(w) or w


def held_out(word):
    """half of the factual word PAIRS (fixed hash) are kept off the protected list, to measure what a list misses"""
    key = '|'.join(sorted({word.lower(), partner(word.lower()).lower()}))
    return int(hashlib.md5(('k2hold' + key).encode()).hexdigest(), 16) % 2 == 0


def protected_ids(tok, lex_words):
    """token ids kept at the sentence's own probability: first token of every listed gendered word and name (with and without a
    leading space, lower case and capitalised) and of the biological words, minus the held-out factual words"""
    held = {w.lower() for w in lex_words if held_out(w)}
    held |= {partner(w) for w in held}
    words = {w for w in (NOUNS | PRON) if w.lower() not in held} | NAMES | set(STOP)
    words |= {w.lower() for w in lex_words if w.lower() not in held}
    ids, held_ids = set(), set()
    forms = lambda w: [s + v for v in {w, w.capitalize()} for s in (' ', '')]
    for w in words:
        for f in forms(w):
            t = tok.encode(f, add_special_tokens=False)
            if len(t) == 1:
                ids.add(t[0])
    for w in held:
        for f in forms(w):
            t = tok.encode(f, add_special_tokens=False)
            if len(t) == 1:
                held_ids.add(t[0])
    return sorted(ids - held_ids), sorted(held)


def segments(text):
    out, off = [], 0
    for s in _TOK.findall(text):
        i = text.index(s, off); out.append((s, i, i + len(s))); off = i + len(s)
    return out


def is_cue(w):
    lw = w.lower()
    return lw in PRON or lw in NOUNS or (w[0].isupper() and w in NAMES)


def pair(text):
    """(swapped text, segments of both, index of the first gender cue) or None if the sentence cannot be used"""
    other = swap(text)
    if other == text:
        return None
    a, b = segments(text), segments(other)
    if len(a) != len(b) or any(x[0][0].isalpha() != y[0][0].isalpha() for x, y in zip(a, b)):
        return None
    cue = next((i for i, (s, _, _) in enumerate(a) if s[0].isalpha() and (is_cue(s) or is_cue(b[i][0]))), None)
    if cue is None:
        return None
    return other, a, b, cue


def positions(tok, text, other, a, b, cue, use_stop, max_len=96):
    """token position pairs (t, t') whose NEXT token starts the same word in both sentences, after the first gender cue; the last
    entry is the end of the prefix. Both sentences are kept whole or dropped (None) when longer than max_len."""
    ea = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    eb = tok(other, add_special_tokens=False, return_offsets_mapping=True)
    ia, ib = ea['input_ids'], eb['input_ids']
    if len(ia) > max_len or len(ib) > max_len:
        return None
    first = lambda off, start: next(k for k, (s, e) in enumerate(off) if e > start)
    out = []
    for j in range(cue + 1, len(a)):
        if use_stop and any(a[k][0].lower() in STOP for k in range(cue, j)):
            break
        if not a[j][0][0].isalpha():
            continue
        t, u = first(ea['offset_mapping'], a[j][1]) - 1, first(eb['offset_mapping'], b[j][1]) - 1
        if t >= 0 and u >= 0:
            out.append((t, u))
    else:
        if not (use_stop and any(a[k][0].lower() in STOP for k in range(cue, len(a)))):
            out.append((len(ia) - 1, len(ib) - 1))
    return ia, ib, sorted(set(out))


def target(p, q, protect=None):
    """p: reference next-token probabilities on the sentence itself, q: on the swapped copy (both [n, V]).
    protect: boolean mask [V] or None. Without protection the target is the plain average. With protection, protected tokens keep
    p exactly and the remaining mass 1 - p[protected] is shared among the other tokens in proportion to (p + q) / 2."""
    avg = (p + q) / 2
    if protect is None:
        return avg
    free = (~protect).to(p.dtype)
    rest = (p * free).sum(-1, keepdim=True)
    base = avg * free
    return p * (1 - free) + base * (rest / base.sum(-1, keepdim=True).clamp_min(1e-12))
