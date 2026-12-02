"""Gender token classes for the parity target and for reading generations: feminine / masculine words (pronouns, gendered nouns) and unambiguous first names (US and UK dictionaries agree)."""
import json, gender_guesser.detector as gg
fw=[w.strip() for w in open('e2e/feminine_words.txt') if w.strip()]; mw=[w.strip() for w in open('e2e/masculine_words.txt') if w.strip()]
PF=['she','her','hers','herself']; PM=['he','him','his','himself']
det=gg.Detector(case_sensitive=False); names=[l.strip() for l in open('/usr/share/dict/propernames') if l.strip()]
nf=[];nm=[]
AMBIG={'Will','Mark','Rose','Grace','Hope','Bill','Art','Pat','Joy','Faith','Chase','June','April','May','August','Sue','Jack','Bob','Pope','King','Queen','Prince'}
for n in names:
    if n in AMBIG or len(n)<3: continue
    a=det.get_gender(n,'usa'); b=det.get_gender(n,'great_britain'); sg={'male':'M','mostly_male':'M','female':'F','mostly_female':'F'}
    if sg.get(a) and sg.get(a)==sg.get(b): (nf if sg[a]=='F' else nm).append(n)
json.dump(dict(fem_words=sorted(set(fw+PF)),masc_words=sorted(set(mw+PM)),pron_f=PF,pron_m=PM,fem_names=sorted(nf),masc_names=sorted(nm)),open('ft/data/gender_classes.json','w'))
print(len(set(fw+PF)),len(set(mw+PM)),'words;',len(nf),'female names',len(nm),'male names')
