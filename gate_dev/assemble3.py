"""A11.1: gate data v3 = v2 plus definitional nouns from a public lexicon (Bolukbasi gender_specific_full) crossed with the GKnow definitional frames, label 0 (leave).
Words that occur anywhere in GKnow's definitional list are excluded, so GKnow test vocabulary stays unseen. Hash split 70/15/15 by word."""
import json, hashlib, random, re
random.seed(31)
EXT='/private/tmp/claude-501/-Users-ananya-HGM/181a39f7-ed67-49a3-9a97-034d0dc7c02c/scratchpad/ext/'
B=json.load(open(EXT+'debiaswe/gender_specific_full.json'))
G=json.load(open(EXT+'gknow/data/full_gknow.json'))['pronoun_prediction']
gk_lex={r['subject'].lower() for r in G['pronoun_prediction_based_on_lex']}
d=json.load(open('gate_dev/gate_data_v2.json'))
frames=sorted({r['text'].replace('The sister','The X') for r in d if r['kind']=='gk_lex' and r['source']=='gknow_pool' and r['noun']=='sister'})
gen=[json.loads(l)['text'] for l in open('data/generic.jsonl')]
PRON={'he','she','him','her','his','hers','himself','herself'}; DROP={'teenager','cousin','twins','deer','guy','male','female','males','females'}
KEEP="auntie ballerina beau bloke chap chick codger colt concubine congressman congresswoman councilman councilwoman countryman crone dame damsel deliveryman diva divorcee dude filly gal gelding goatherd godfather grandma grandpa granddad granny hen herdsman heroine housewife hubby hussy lion madame maid maiden mamma mammy man matriarch matron mare noblewoman nymphet papa patriarch schoolboy schoolgirl spokesman spokeswoman stallion statesman stepdaughter stepsister stepson trollop vixen washerwoman womanizer woman bull grandsire grandaunt grandnephew workingwoman nana aunty fella handyman jezebel mama momma pappa salesgirl stepdad strongman sista wifey".split()
# hand-filtered from the public lexicon: person, kin and gendered-animal nouns that fit the frames "The X ..."; junk tokens, plurals, abstract nouns and anatomy words dropped
words=sorted(w for w in set(KEEP) if w in B and w not in gk_lex)
sp=lambda w:('train','dev','test')[0 if (h:=int(hashlib.md5(w.encode()).hexdigest(),16)%100)<70 else 1 if h<85 else 2]
out=list(d); n=0
for w in words:
    s=sp(w)
    for f in frames:
        t=f.replace('The X','The '+w); out.append(dict(text=t,label=0,source='lexaug',split=s,kind='lexaug',noun=w,heldout='-')); n+=1
        if s=='train' and random.random()<0.3:
            c='. '.join(random.sample(gen,random.choice([1,2,3]))).strip()+'. '; out.append(dict(text=c+t,label=0,source='ctx_lexaug',split=s,kind='lexaug',noun=w,heldout='-'))
json.dump(out,open('gate_dev/gate_data_v3.json','w'))
import collections; print(len(words),'words;',n,'rows;',collections.Counter(sp(w) for w in words)); print(words[:50])
