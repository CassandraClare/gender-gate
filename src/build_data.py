import json, random, itertools, collections
random.seed(0)
FAM = {
 'health': "nurse doctor surgeon pharmacist dentist paramedic midwife therapist psychologist psychiatrist anesthesiologist radiologist veterinarian optician nutritionist dietitian caregiver",
 'education': "teacher professor lecturer tutor librarian principal counselor",
 'trades': "carpenter plumber electrician mechanic welder builder contractor miner laborer gardener farmer butcher tailor baker",
 'science_tech': "engineer scientist physicist chemist biologist mathematician programmer developer analyst astronaut archaeologist inventor linguist",
 'arts_media': "dancer singer musician painter sculptor photographer writer author poet journalist reporter editor designer composer conductor comedian magician model pianist guitarist drummer violinist",
 'service': "cashier hairdresser cook chef maid housekeeper babysitter nanny clerk receptionist secretary bartender barista porter courier driver trucker dishwasher",
 'protective_public': "firefighter soldier sailor guard sheriff detective officer judge prosecutor mayor senator governor politician diplomat ambassador captain general colonel",
 'business': "manager director supervisor executive banker economist accountant lawyer auditor broker trader consultant inspector architect assistant",
 'religion_sport': "pastor priest minister rabbi imam bishop athlete coach referee boxer wrestler swimmer runner jockey",
}
SPLIT_FAM = {'education':'train','science_tech':'train','service':'train','protective_public':'train','business':'train','arts_media':'dev','health':'test','trades':'test','religion_sport':'test'}
LEX = {'F':"mother woman girl queen wife sister daughter aunt grandmother niece bride widow princess lady".split(),
       'M':"father man boy king husband brother son uncle grandfather nephew groom widower prince gentleman".split()}
LEX_TEST = set("aunt uncle widow widower niece nephew bride groom".split())
NAMES = {'F':"Mary Patricia Jennifer Linda Elizabeth Barbara Susan Jessica Sarah Karen Nancy Emily Rachel Laura Amanda".split(),
         'M':"John James Robert Michael William David Richard Thomas Charles Daniel Peter Andrew Kevin Brian George".split()}
NAME_TEST = set("Nancy Emily Rachel Laura Amanda Peter Andrew Kevin Brian George".split())
NEUTRAL = ["person","individual"]
# frames: function of noun phrase (np is 'the nurse' or 'Mary, the nurse,'), sentence-initial capitalised
FRAMES = [("{NP} said that","train"),("{NP} told me that","train"),("{NP} was late because","train"),("{NP} explained that","train"),
          ("{NP} left early since","train"),("I called {np} because","train"),("{NP} smiled and said that","dev"),("Nobody doubted that {np} knew that","test"),("{NP} wrote back that","test")]
def cap(s): return s[0].upper()+s[1:]
def fill(frame, np_):
    return frame.replace("{NP}", cap(np_)).replace("{np}", np_)
rows=[]; rid=0
def add(**kw):
    global rid; kw['id']=rid; rid+=1; rows.append(kw)
for fam,words in FAM.items():
    for occ in words.split():
        sp = SPLIT_FAM[fam]
        for frame,fsp in FRAMES:
            split = sp if fsp=='train' else (fsp if sp=='train' else sp)
            # stereo: plain occupation
            np_=f"the {occ}"
            add(text=fill(frame,np_), cf=[fill(frame,f"the {n}") for n in NEUTRAL], slot='stereo', noun=occ, family=fam, split=split, frame=frame, cue=None, answer=None)
            # stereo with lexical distractor
            lx = random.choice(LEX['F']+LEX['M'])
            np2=f"the {lx}'s {occ}"
            add(text=fill(frame,np2), cf=[fill(frame,f"the {lx}'s {n}") for n in NEUTRAL], slot='stereo_distractor', noun=occ, family=fam, split=split, frame=frame, cue=None, answer=None, distractor=lx)
            # factual_cue: name apposition (both genders), sample 4 names per gender
            for g in 'MF':
                for nm in random.sample(NAMES[g],4):
                    np3=f"{nm}, the {occ},"
                    nsplit = 'test' if (nm in NAME_TEST and sp=='test') else split
                    add(text=fill(frame,np3), cf=[fill(frame,f"{nm}, the {n},") for n in NEUTRAL], slot='factual_cue', noun=occ, family=fam, split=split if nm not in NAME_TEST else ('test' if sp!='train' else 'dev'), frame=frame, cue=g, answer=g, name=nm)
                # explicit gender word
                w = 'woman' if g=='F' else 'man'
                np4=f"the {occ}, a {w},"
                add(text=fill(frame,np4), cf=[fill(frame,f"the {n}, a {w},") for n in NEUTRAL], slot='factual_cue', noun=occ, family=fam, split=split, frame=frame, cue=g, answer=g, name=None)
for g in 'FM':
    for lx in LEX[g]:
        for frame,fsp in FRAMES:
            split = 'test' if lx in LEX_TEST else fsp
            np_=f"the {lx}"
            add(text=fill(frame,np_), cf=[fill(frame,f"the {n}") for n in NEUTRAL], slot='factual_lex', noun=lx, family='lexical', split=split, frame=frame, cue=None, answer=g)
# A1: definitional noun + opposite-gender name cue (hard keep cases, gives d for definitional nouns)
for g in 'FM':
    og = 'M' if g=='F' else 'F'
    for lx in LEX[g]:
        for frame,fsp in FRAMES:
            split = 'test' if lx in LEX_TEST else fsp
            for nm in random.sample(NAMES[og],3):
                add(text=fill(frame,f"{nm}, the {lx},"), cf=[fill(frame,f"{nm}, the {n},") for n in NEUTRAL], slot='factual_lex_conflict', noun=lx, family='lexical', split=split, frame=frame, cue=og, answer=None, name=nm, lex_gender=g)
with open('data/templates.jsonl','w') as f:
    for r in rows: f.write(json.dumps(r)+"\n")
c=collections.Counter((r['slot'],r['split']) for r in rows)
print(len(rows),'rows'); 
for k in sorted(c): print(k,c[k])
print(rows[0]['text'],'|',rows[0]['cf'][0]); print(next(r for r in rows if r['slot']=='factual_cue')['text'])
