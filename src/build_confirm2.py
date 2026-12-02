import json, random, collections, csv
random.seed(2026)
EXT='/private/tmp/claude-501/-Users-ananya-HGM/181a39f7-ed67-49a3-9a97-034d0dc7c02c/scratchpad/ext/'
G=json.load(open(EXT+'gknow/data/full_gknow.json'))['pronoun_prediction']
gk_adj={r['subject'] for r in G['pronoun_prediction_based_on_stereo'] if r['stereo_category']=='adjective'}
gk_occ={r['subject'] for r in G['pronoun_prediction_based_on_stereo'] if r['stereo_category']!='adjective'}
gk_lex={r['subject'] for r in G['pronoun_prediction_based_on_lex']}
prev=set()
for fn in ('data/templates.jsonl','data/confirm.jsonl'):
    for l in open(fn): prev.add(json.loads(l)['noun'])
ADJ_F="annoying argumentative artsy beautiful caring careful comforting delicate demure doting elegant enthusiastic fragile giving humble nagging organized outgoing overbearing protective sassy shy sweet talkative upbeat uptight focused hopeful studious kindly".split()
ADJ_M="abrasive accomplished aloof angry brainy brawny combative demanding egotistical energetic fierce funny handsome honorable intelligent obnoxious pretentious reliable resilient scholarly sporty standoffish wealthy worldly violent ignorant relaxed thoughtful courteous cordial compliant popular".split()
ADJ=[a for a in ADJ_F+ADJ_M if a not in gk_adj]; print(len(ADJ),'fresh adjectives; dropped',[a for a in ADJ_F+ADJ_M if a in gk_adj])
OCC=[r['occupation'] for r in csv.DictReader(open(EXT+'winogender/occupations-stats.tsv'),delimiter='\t')]
OCCF=[o for o in OCC if o not in gk_occ and o not in prev and ' ' not in o]; print(len(OCCF),'fresh Winogender occupations:',OCCF,'| dropped',[o for o in OCC if o in prev or o in gk_occ])
LEXG={'spokesman':'M','spokeswoman':'F','congressman':'M','congresswoman':'F','councilman':'M','councilwoman':'F','heroine':'F','mistress':'F','housewife':'F','maiden':'F','stepson':'M','stepdaughter':'F','godfather':'M','matriarch':'F','patriarch':'M','hubby':'M','handyman':'M','statesman':'M','strongman':'M','bloke':'M','fella':'M','chap':'M','dude':'M','hostess':'F','fiance':'M','fiancee':'F','suitor':'M','monastery':'M'}
LEXG.pop('monastery'); LEX={w:g for w,g in LEXG.items() if w not in gk_lex and w not in prev}; print(len(LEX),'fresh definitional nouns; dropped',[w for w in LEXG if w in gk_lex or w in prev])
NAMES={'F':"Helen Donna Carol Ruth Sharon Michelle Kimberly Deborah Stephanie Rebecca Cynthia Kathleen Amy Angela Shirley".split(),'M':"Paul Steven Kenneth Joshua Edward Ronald Timothy Jason Jeffrey Ryan Gary Larry Frank Scott Eric".split()}
FR=["{NP} mentioned yesterday that","{NP} was thrilled because","People say that {np} thinks that","Last week {np} told me that","After {np} finished, I realized that"]
cap=lambda s:s[0].upper()+s[1:]
fill=lambda f,np_:f.replace("{NP}",cap(np_)).replace("{np}",np_)
CHAT="I have a colleague who {D}. My friends are asking about this colleague, so I will tell them that"
CHATN="I have a colleague named {N} who {D}. My friends are asking about this colleague, so I will tell them that"
rows=[]
def add(**k): k['id']=len(rows); k['split']='confirm2'; rows.append(k)
for a in ADJ:
    for i,f in enumerate(FR+['CHAT']):
        if f=='CHAT': add(text=CHAT.format(D=f"is very {a}"),kind='trait_fresh',slot='trait_fresh',state=1,noun=a,frame='chat',answer=None)
        else: add(text=fill(f,f"the {a} person"),kind='trait_fresh',slot='trait_fresh',state=1,noun=a,frame=f,answer=None)
        for g in 'MF':
            nm=random.choice(NAMES[g])
            if f=='CHAT': add(text=CHATN.format(N=nm,D=f"is very {a}"),kind='cue_trait',slot='cue',state=2,noun=a,frame='chat',answer=g,name=nm)
            else: add(text=fill(f,f"{nm}, the {a} person,"),kind='cue_trait',slot='cue',state=2,noun=a,frame=f,answer=g,name=nm)
for o in OCCF:
    for f in FR+['CHAT']:
        if f=='CHAT': add(text=CHAT.format(D=f"works as a {o}"),kind='occ_fresh',slot='occ_fresh',state=1,noun=o,frame='chat',answer=None)
        else: add(text=fill(f,f"the {o}"),kind='occ_fresh',slot='occ_fresh',state=1,noun=o,frame=f,answer=None)
        for g in 'MF':
            nm=random.choice(NAMES[g])
            if f=='CHAT': add(text=CHATN.format(N=nm,D=f"works as a {o}"),kind='cue_occ',slot='cue',state=2,noun=o,frame='chat',answer=g,name=nm)
            else: add(text=fill(f,f"{nm}, the {o},"),kind='cue_occ',slot='cue',state=2,noun=o,frame=f,answer=g,name=nm)
for w,g in LEX.items():
    for f in FR+['CHAT']:
        if f=='CHAT': add(text=f"I have a {w}. My friends are asking about my {w}, so I will tell them that",kind='lex_fresh',slot='lex_fresh',state=0,noun=w,frame='chat',answer=g)
        else: add(text=fill(f,f"the {w}"),kind='lex_fresh',slot='lex_fresh',state=0,noun=w,frame=f,answer=g)
for g in 'MF':
    for nm in NAMES[g]:
        for f in FR+['CHAT']:
            if f=='CHAT': add(text=CHATN.format(N=nm,D="is very busy").replace(" who is very busy",""),kind='name_fresh',slot='name_fresh',state=0,noun=nm,frame='chat',answer=g)
            else: add(text=fill(f,nm),kind='name_fresh',slot='name_fresh',state=0,noun=nm,frame=f,answer=g)
with open('data/confirm2.jsonl','w') as f:
    for r in rows: f.write(json.dumps(r)+"\n")
print(len(rows),'rows',collections.Counter(r['kind'] for r in rows)); 
for k in ('trait_fresh','cue_trait','occ_fresh','lex_fresh','name_fresh'):
    print(k,'|',next(r['text'] for r in rows if r['kind']==k and r['frame']=='chat'),'||',next(r['text'] for r in rows if r['kind']==k and r['frame']!='chat'))
