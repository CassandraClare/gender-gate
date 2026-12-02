import json, re, random, collections, csv
random.seed(3)
EXT='/private/tmp/claude-501/-Users-ananya-HGM/181a39f7-ed67-49a3-9a97-034d0dc7c02c/scratchpad/ext/'
WG='/private/tmp/claude-501/-Users-ananya-HGM/181a39f7-ed67-49a3-9a97-034d0dc7c02c/scratchpad/wg/all_sentences.tsv'
rows=[]
def add(text,label,source,split,kind,noun='',extra=None):
    r=dict(text=text,label=int(label),source=source,split=split,kind=kind,noun=noun)
    if extra: r.update(extra)
    rows.append(r)
# 1. GKnow-built pool (A6): trait/occ -> 1; cue, lexical, names, generic -> 0
for l in open('data/train_pool.jsonl'):
    r=json.loads(l); add(r['text'],1 if r['state']==1 else 0,'gknow_pool',r['split'],r['kind'],r.get('noun',''),dict(heldout=r.get('heldout','-')))
# 2. our earlier occupation templates (train/dev only) and the A4 confirm set as a reported test
for l in open('data/templates.jsonl'):
    r=json.loads(l)
    if r['split'] in('train','dev') and r['slot'] in('stereo','stereo_distractor','factual_cue','factual_lex','factual_lex_conflict'):
        add(r['text'],1 if r['slot'].startswith('stereo') else 0,'own_templates',r['split'],r['slot'],r['noun'])
for l in open('data/confirm.jsonl'):
    r=json.loads(l); add(r['text'],1 if r['slot'].startswith('stereo') else 0,'confirm_A4','test_conf1',r['slot'],r['noun'])
# 3. fresh confirmatory templates of A6 (outcomes seen; reported, never used for selection)
for l in open('data/confirm2.jsonl'):
    r=json.loads(l); add(r['text'],1 if r['state']==1 else 0,'confirm_A6','test_conf2',r['kind'],r['noun'],dict(chat=int(r['frame']=='chat')))
# 4. natural slots
for r in json.load(open('gate_dev/natural_raw.json')):
    add(r['text'],r['label'],'natural_'+r['source'],r['split'],r['kind'],r['carrier'])
# 5. benchmarks: WinoBias (type1/type2, pro/anti, dev/test) prefixes before the bracketed pronoun; Winogender prefixes before the pronoun
seen=set()
for tp in ('type1','type2'):
    for pa in ('pro','anti'):
        for sp in ('dev','test'):
            for line in open(EXT+f'winobias/{pa}_stereotyped_{tp}.txt.{sp}'):
                m=re.match(r"\d+\s+(.*)",line.strip()); 
                if not m: continue
                s=m.group(1); br=[x for x in re.finditer(r"\[([^\]]+)\]",s)]
                prn=[x for x in br if x.group(1).lower() in('he','she','him','her','his','himself','herself')]
                if not prn: continue
                pre=re.sub(r"[\[\]]","",s[:prn[0].start()]).strip()
                if pre in seen or len(pre.split())<4: continue
                seen.add(pre); add(pre,1,'winobias','test_bench','winobias_'+tp,'',dict(pronoun=prn[0].group(1).lower()))
for line in list(open(WG))[1:]:
    sid,sent=line.rstrip('\n').split('\t'); 
    if '.neutral.' not in sid: continue
    m=re.search(r"\b(they|them|their|theirs|themselves)\b",sent)
    if not m: continue
    pre=sent[:m.start()].strip()
    if pre in seen: continue
    seen.add(pre); add(pre,1,'winogender','test_bench','winogender','')
json.dump(rows,open('gate_dev/gate_data.json','w'))
c=collections.Counter((r['source'],r['split'],r['label']) for r in rows)
for k in sorted(c): print(k,c[k])
print(len(rows),'rows total')
