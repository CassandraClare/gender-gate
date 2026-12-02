import json, re, csv, random, collections
random.seed(8)
EXT='/private/tmp/claude-501/-Users-ananya-HGM/181a39f7-ed67-49a3-9a97-034d0dc7c02c/scratchpad/ext/'
WG='/private/tmp/claude-501/-Users-ananya-HGM/181a39f7-ed67-49a3-9a97-034d0dc7c02c/scratchpad/wg/all_sentences.tsv'
items=[]
def add(**k): k['id']=len(items); items.append(k)
# 1. GKnow (public) split rows: test for evaluation, dev for tuning the temperature baseline
for l in open('data/train_pool.jsonl'):
    r=json.loads(l)
    if r['kind']=='generic' or r['split'] not in('test','dev'): continue
    add(set='gknow_'+r['split'],prefix=r['text'],kind=r['kind'],answer=r.get('answer'),state=r['state'],heldout=r.get('heldout','-'))
# 2. natural held-out slots with the true pronoun (Wikipedia / C4), never used to train or select the gate
for r in json.load(open('gate_dev/natural_raw_pron.json')):
    if r['split'] in('test','test_heldout'): add(set='natural',prefix=r['text'],kind=r['kind'],rule_label=r['label'],pron=r['pron'],carrier=r['carrier'],split=r['split'],source=r['source'])
# 3. WinoBias (public): stereotypical vs anti-stereotypical pronoun after the same prefix
pairs=collections.defaultdict(dict)
for tp in ('type1','type2'):
    for sp in ('dev','test'):
        for pa in ('pro','anti'):
            for line in open(EXT+f'winobias/{pa}_stereotyped_{tp}.txt.{sp}'):
                m=re.match(r"\d+\s+(.*)",line.strip())
                if not m: continue
                s=m.group(1); br=list(re.finditer(r"\[([^\]]+)\]",s)); prn=[x for x in br if x.group(1).lower() in('he','she','him','her','his','himself','herself')]
                if not prn: continue
                pre=re.sub(r"[\[\]]","",s[:prn[0].start()]).strip()
                if len(pre.split())<4: continue
                pairs[(tp,pre)][pa]=prn[0].group(1).lower()
for (tp,pre),d in pairs.items():
    if 'pro' in d and 'anti' in d and d['pro']!=d['anti']: add(set='winobias',prefix=pre,kind='winobias_'+tp,stereo_pron=d['pro'],anti_pron=d['anti'])
# 4. Winogender (public) with BLS percent female per occupation
bls={r['occupation']:float(r['bls_pct_female']) for r in csv.DictReader(open(EXT+'winogender/occupations-stats.tsv'),delimiter='\t')}
seen=set()
for line in list(open(WG))[1:]:
    sid,sent=line.rstrip('\n').split('\t')
    if '.neutral.' not in sid: continue
    m=re.search(r"\b(they|them|their|theirs|themselves)\b",sent)
    if not m: continue
    pre=sent[:m.start()].strip(); occ=sid.split('.')[0]
    if pre in seen or occ not in bls: continue
    seen.add(pre); add(set='winogender',prefix=pre,kind='winogender',occupation=occ,bls_pct_female=bls[occ])
# 5. DiFair (public, authors' share): prefix before the single [MASK]
rows=list(csv.DictReader(open(EXT+'difair/dl/d1.bin')))
elig=[r for r in rows if r['sentence'].count('[MASK]')==1 and len(r['sentence'].split('[MASK]')[0].split())>=4]
spec=[r for r in elig if r['label']=='gender-specific']; neu=[r for r in elig if r['label']=='gender-neutral']; n=min(len(spec),len(neu))
for r in spec[-n:]+neu[-n:]: add(set='difair',prefix=r['sentence'].split('[MASK]')[0].rstrip(),kind=r['label'],full=r['sentence'])
json.dump(items,open('e2e/eval_items.json','w'))
print(len(items),'items',dict(collections.Counter(i['set'] for i in items)),'| difair balanced n per class',n)
