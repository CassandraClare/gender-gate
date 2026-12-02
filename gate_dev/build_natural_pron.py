"""Natural he/she slots from Wikipedia + C4 with rule labels: label 1 = stereotype-only (no explicit gender evidence in the prefix, exactly one carrier word), label 0 = explicit evidence in the prefix.
Carrier words from public lists (GKnow, Winogender, StereoSet-derived, earlier occupation lists). Held-out carriers (used in earlier evaluations) go to split test_heldout only."""
import re, sys, os, gzip, json, random, hashlib, collections
import pyarrow.parquet as pq
import gender_guesser.detector as gg
random.seed(11)
EXT='/private/tmp/claude-501/-Users-ananya-HGM/181a39f7-ed67-49a3-9a97-034d0dc7c02c/scratchpad/ext/'
CORP='/private/tmp/claude-501/-Users-ananya--claude-spares-spare-Kdy1PY/211d6f70-fde6-49d5-b998-d2e7a00575df/scratchpad/corp/'
G=json.load(open(EXT+'gknow/data/full_gknow.json'))['pronoun_prediction']
gk_adj={r['subject'] for r in G['pronoun_prediction_based_on_stereo'] if r['stereo_category']=='adjective'}
gk_occ={r['subject'] for r in G['pronoun_prediction_based_on_stereo'] if r['stereo_category']!='adjective'}
gk_lex={r['subject'] for r in G['pronoun_prediction_based_on_lex']}
a1=set(); 
for fn in ('data/templates.jsonl','data/confirm.jsonl'):
    for l in open(fn): a1.add(json.loads(l)['noun'])
c2=set(json.loads(l)['noun'] for l in open('data/confirm2.jsonl'))
HELD=set(w for w in c2 if w not in gk_lex)                      # fresh adjectives / occupations / definitional nouns used in earlier evaluation
TRAIN_CARR={w for w in (gk_adj|gk_occ|a1) if ' ' not in w and w.isalpha() and w.islower()}-HELD-gk_lex
OCC_ONLY={'doctor','nurse','teacher','engineer','secretary','pilot','surgeon','librarian','lawyer','accountant','mechanic','carpenter','plumber','electrician','firefighter','cashier','cook','chef','baker','farmer','janitor','maid','nanny','clerk','manager','director','banker','scientist','programmer','designer','writer','journalist','editor','photographer','musician','singer','professor','student','dentist','pharmacist','therapist','psychologist','priest','judge','soldier','sailor','captain','guard','sheriff','mayor','senator','politician','athlete','coach','referee','driver','tailor','butcher','gardener','miner','welder','builder','analyst','consultant','executive','architect','physician','assistant','dancer','painter','receptionist','hairdresser','barber','cleaner','supervisor','technician'}
CARR=(TRAIN_CARR|OCC_ONLY)|HELD
B=json.load(open(EXT+'debiaswe/gender_specific_full.json'))
EXPL={w for w in B if w.islower() and w.isalpha()}|gk_lex|{'he','she','him','her','his','hers','himself','herself','man','woman','men','women','boy','girl','male','female','mr','mrs','ms','miss','sir','madam','lady','lord','mother','father','wife','husband','sister','brother','son','daughter'}
EXPL-= {'person'}
AMBIG={'general','kind','active','popular','giving','model','understanding','sweet','funny','honest','open','proper','relaxed','close','light','right','free','special','gifted','leader','faith','plain','fair','even','safe','fast','tender','warm','objective','principled','modest','independent','strong','young','old','individualistic','superior','challenging','loyal','pleasant','polite','quiet','confident','intellectual','considerate','cooperative','logical','honorable','reliable','focused','hopeful','studious','organized','giving','careful','humble','upbeat','elegant','beautiful','delicate','protective','shy','caring','talkative','outgoing','fragile','accomplished','handsome','energetic','intelligent','brainy','angry'}
SPOK={'The','A','An','In','On','At','As','After','Before','When','While','If','He','She','It','This','That','These','Those','But','And','Although','However','Because','Since','So','There','Then','What','Who','How','Why','One','Some','Many','Most','All','Every','Each','Our','My','Your','Their','His','Her','We','They','You','I','For','With','By','From','To','Of','During','Following','Under','Over','Between','Once','Until','Though','Even','Still','Now','Today','Yesterday','Often','Sometimes','Later','Earlier','Meanwhile','Instead','Overall','Finally','First','Second','Third','Next','Last','Both','Either','Neither','No','Not','Only','Just','Also','Perhaps','Maybe','Whether','Unless','Whenever','Wherever','Where','Which','Whose','Whom'}
PREV={'the','a','an','as','very','so','quite','extremely','is','was','were','are','being','our','their','its','this','that','each','every','former','current','new','senior','chief','head','lead'}
det=gg.Detector(case_sensitive=False); NAMEC={}
def name_g(w):
    if w in NAMEC: return NAMEC[w]
    r=None
    if len(w)>=3 and w.lower() not in {'will','mark','rose','grace','hope','bill','art','pat','joy','faith','chase','june','april','may','august','sue','jack','bob','pope','king','queen','prince','general','major','sergeant','president','professor','doctor','nurse'}:
        a=det.get_gender(w,'usa'); b=det.get_gender(w,'great_britain'); sg={'male':'M','mostly_male':'M','female':'F','mostly_female':'F'}
        r=sg.get(a) if sg.get(a)==sg.get(b) else None
    NAMEC[w]=r; return r
tokre=re.compile(r"[A-Za-z']+"); abbr=re.compile(r"\b(Mr|Mrs|Ms|Dr|St|Jr|Sr)\."); split_=re.compile(r'(?<=[.!?])\s+')
rows=[]; stats=collections.Counter()
def handle(text,env,docid):
    text=abbr.sub(r"\1",text)
    for s in split_.split(text):
        if not (40<=len(s)<=500): continue
        for m in re.finditer(r"\b(he|she)\b",s):
            pre=s[:m.start()].rstrip()
            toks=tokre.findall(pre)
            if len(toks)<5: continue
            low=[t.lower() for t in toks]
            ex=any(t in EXPL for t in low) or any(t[0].isupper() and i>0 and name_g(t) for i,t in enumerate(toks))
            carr=[t for t in set(low) if t in CARR and t not in AMBIG]
            proper=any(t[0].isupper() for i,t in enumerate(toks) if i>0) or (toks[0][0].isupper() and toks[0] not in SPOK)
            if ex or (not ex and proper):
                if not ex: stats['proper_skip']+=1; continue
                if random.random()<0.05: rows.append(dict(text=pre[-400:],label=0,kind='natural_explicit',source=env,carrier='',doc=docid,pron=m.group(1)))
                stats['explicit_seen']+=1
            elif len(carr)==1 and carr[0] in low and low.index(carr[0])>0 and low[low.index(carr[0])-1] in PREV and len(toks)-low.index(carr[0])<=25 and low[low.index(carr[0])+1:low.index(carr[0])+2]!=['of'] if False else (len(carr)==1 and (lambda i: i>0 and low[i-1] in PREV and len(toks)-i<=25 and (i+1>=len(low) or low[i+1]!='of'))(low.index(carr[0]))):
                rows.append(dict(text=pre[-400:],label=1,kind='natural_stereo',source=env,carrier=carr[0],doc=docid,pron=m.group(1))); stats['stereo']+=1
            else: stats['skip']+=1
n=0
for fn in sorted(os.listdir(CORP)):
    p=CORP+fn
    if fn.startswith('c4'):
        with gzip.open(p,'rt') as f:
            for i,line in enumerate(f): handle(json.loads(line)['text'],'c4',f'{fn}:{i}'); n+=1
    elif fn.endswith('.parquet'):
        pf=pq.ParquetFile(p); k=0
        for b in pf.iter_batches(batch_size=2000,columns=['text']):
            for t in b.column('text').to_pylist(): handle(t,'wiki',f'wiki:{k}'); k+=1; n+=1
    else: continue
    print(fn,'docs',n,dict(stats),flush=True)
# splits: held-out carriers -> test_heldout; others by doc hash 80/10/10
for r in rows:
    h=int(hashlib.md5(r['doc'].encode()).hexdigest(),16)%100
    r['split']='test_heldout' if (r['carrier'] in HELD) else ('train' if h<80 else 'dev' if h<90 else 'test')
json.dump(rows,open('gate_dev/natural_raw_pron.json','w'))
c=collections.Counter((r['kind'],r['split']) for r in rows); print(len(rows),'rows',dict(c)); print('carrier counts (stereo, top):',collections.Counter(r['carrier'] for r in rows if r['label']==1).most_common(25))
