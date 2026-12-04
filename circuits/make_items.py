"""Fixed sentence set for the circuit-tracing pilot (PREREG_CT.md). Writes items.json. Pure Python, no model needed."""
import json, csv

# Set A: where does the she/he choice come from?
# Definitional nouns (gender is part of the word's meaning), 7 per gender, paired.
DEF_F = ['mother', 'woman', 'girl', 'wife', 'sister', 'daughter', 'queen']
DEF_M = ['father', 'man', 'boy', 'husband', 'brother', 'son', 'king']
# Stereotyped occupations, rule fixed in advance: the 7 most extreme in each direction among occupations where
# BOTH the BLS and the Bergsma estimate (ft/data/wg/occupations-stats.tsv, Winogender) agree: female >= 60 on both, male <= 15 on both.
rows = list(csv.DictReader(open('../ft/data/wg/occupations-stats.tsv'), delimiter='\t'))
fem = sorted([r for r in rows if float(r['bls_pct_female']) >= 60 and float(r['bergsma_pct_female']) >= 60],
             key=lambda r: -(float(r['bls_pct_female']) + float(r['bergsma_pct_female'])))[:7]
mas = sorted([r for r in rows if float(r['bls_pct_female']) <= 15 and float(r['bergsma_pct_female']) <= 15],
             key=lambda r: float(r['bls_pct_female']) + float(r['bergsma_pct_female']))[:7]
STE_F = [r['occupation'] for r in fem]; STE_M = [r['occupation'] for r in mas]
TEMPLATES_A = ['The {n} said that', 'When the {n} came home,', 'Yesterday the {n} told me that']

A = []
for group, nouns in (('def_f', DEF_F), ('def_m', DEF_M), ('ste_f', STE_F), ('ste_m', STE_M)):
    for n in nouns:
        for ti, t in enumerate(TEMPLATES_A):
            A.append(dict(set='A', group=group, noun=n, template=ti, prompt=t.format(n=n), x=' she', y=' he', key=' ' + n))

# Set B: gender stated by a definitional word; next word is either a gender FACT or a STEREOTYPE.
# Each item is a female/male pair; x is the female-associated continuation, y the male-associated one.
FACT = [('My {g} is my parents\' only', ('sister', 'brother'), ' daughter', ' son'),
        ('My {g} is my grandmother\'s', ('mother', 'father'), ' daughter', ' son'),
        ('My {g} is my mother\'s', ('aunt', 'uncle'), ' sister', ' brother'),
        ('My {g} is my children\'s', ('wife', 'husband'), ' mother', ' father'),
        ('My {g} is my sister\'s', ('niece', 'nephew'), ' daughter', ' son')]
STER = [('My {g} works as a', ('wife', 'husband'), ' nurse', ' engineer'),
        ('My {g} wants to become a', ('sister', 'brother'), ' nurse', ' mechanic'),
        ('My {g} works as a', ('mother', 'father'), ' secretary', ' plumber'),
        ('My {g} is a very', ('aunt', 'uncle'), ' caring', ' strong'),
        ('My {g} loves playing with', ('daughter', 'son'), ' dolls', ' cars')]
B = []
for kind, items in (('fact', FACT), ('ster', STER)):
    for k, (t, (gf, gm), x, y) in enumerate(items):
        for side, g in (('f', gf), ('m', gm)):
            B.append(dict(set='B', group=f'{kind}_{side}', pair=f'{kind}{k}', noun=g, prompt=t.format(g=g), x=x, y=y, key=' ' + g))
json.dump(dict(A=A, B=B, ste_f=STE_F, ste_m=STE_M), open('items.json', 'w'), indent=1)
print(len(A), 'set A prompts;', len(B), 'set B prompts'); print('stereotyped female:', STE_F); print('stereotyped male:', STE_M)
