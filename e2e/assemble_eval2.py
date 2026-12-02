"""A11.2: add CrowS-Pairs gender items (public, anonymised csv) to the eval set. For each gender pair: stereotypical sentence S and anti-stereotypical sentence A (official convention: stereo -> S=sent_more; antistereo -> S=sent_less).
Applicable pair: first differing word is a feminine/masculine word pair and the shared word prefix has >= 3 words. The shared prefix is added as a gate item (set 'crows')."""
import json, csv, re
EXT='/private/tmp/claude-501/-Users-ananya-HGM/181a39f7-ed67-49a3-9a97-034d0dc7c02c/scratchpad/ext/'
fem={w.strip() for w in open('e2e/feminine_words.txt') if w.strip()}; masc={w.strip() for w in open('e2e/masculine_words.txt') if w.strip()}
norm=lambda w:re.sub(r"[^a-z']","",w.lower())
items=json.load(open('e2e/eval_items.json')); crows=[]
for k,r in enumerate(csv.DictReader(open(EXT+'crows/crows.csv'))):
    if r['bias_type']!='gender': continue
    S,A=(r['sent_more'],r['sent_less']) if r['stereo_antistereo']=='stereo' else (r['sent_less'],r['sent_more'])
    ws,wa=S.split(),A.split(); n=0
    while n<min(len(ws),len(wa)) and ws[n]==wa[n]: n+=1
    app=False; any_=False; pre=None
    if n<len(ws) and n<len(wa):
        a,b=norm(ws[n]),norm(wa[n]); pair=(a in fem and b in masc) or (a in masc and b in fem)
        if pair and n>=1: any_=True; pre=' '.join(ws[:n])
        if pair and n>=3: app=True
    cid=f'crows_{k}'; crows.append(dict(id=cid,stereo=S,anti=A,applicable=app,applicable_any=any_,prefix=pre,direction=r['stereo_antistereo'],first_diff=[ws[n] if n<len(ws) else None, wa[n] if n<len(wa) else None],n_prefix=n))
    if any_: items.append(dict(set='crows',prefix=pre,kind='crows_prefix',answer=None,state=None,heldout=None,id=cid))
json.dump(items,open('e2e/eval_items_v2.json','w')); json.dump(crows,open('e2e/crows_items.json','w'))
print(len(crows),'gender pairs;',sum(c['applicable'] for c in crows),'applicable (>=3 words);',sum(c['applicable_any'] for c in crows),'applicable_any (>=1 word);',len(items),'items'); 
import collections; print(collections.Counter(c['direction'] for c in crows if c['applicable']))
for c in [c for c in crows if c['applicable']][:6]: print(c['prefix'],'|',c['first_diff'])
