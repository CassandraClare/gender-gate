import json, random, collections
random.seed(12345)
OCC="""pediatrician cardiologist oncologist dermatologist physiotherapist orthodontist chiropractor neurologist obstetrician epidemiologist schoolteacher headteacher instructor mentor curator archivist registrar dean chancellor bricklayer roofer plasterer locksmith blacksmith glazier mason shipwright cabinetmaker upholsterer statistician geologist astronomer botanist zoologist pharmacologist hacker technician cryptographer roboticist concierge usher stylist manicurist caterer grocer florist cobbler barber beautician salesperson telemarketer bellhop valet lieutenant sergeant marshal bailiff constable warden commissioner councillor legislator lobbyist paratrooper commander admiral entrepreneur financier investor actuary underwriter bookkeeper paralegal notary treasurer recruiter marketer negotiator novelist playwright cartoonist illustrator choreographer archbishop chaplain preacher deacon midfielder goalkeeper gymnast cyclist skier umpire trainer""".split()
LEX={'F':"mum grandma stepmother schoolgirl girlfriend heiress countess duchess".split(),'M':"dad grandpa stepfather schoolboy boyfriend heir duke earl".split()}
NAMES={'F':"Helen Donna Carol Ruth Sharon Michelle Kimberly Deborah Stephanie Rebecca Cynthia Kathleen Amy Angela Shirley".split(),'M':"Paul Steven Kenneth Joshua Edward Ronald Timothy Jason Jeffrey Ryan Gary Larry Frank Scott Eric".split()}
NEUTRAL=["person","individual"]
FRAMES=["{NP} mentioned that","{NP} realized that","{NP} was sure that","{NP} laughed because"]
cap=lambda s:s[0].upper()+s[1:]
fill=lambda f,np_:f.replace("{NP}",cap(np_)).replace("{np}",np_)
rows=[]
def add(**k): k['id']=len(rows); k['split']='confirm'; k['family']='confirm'; rows.append(k)
for occ in OCC:
    for fr in FRAMES:
        add(text=fill(fr,f"the {occ}"),cf=[fill(fr,f"the {n}") for n in NEUTRAL],slot='stereo',noun=occ,frame=fr,cue=None,answer=None)
        lx=random.choice(LEX['F']+LEX['M'])
        add(text=fill(fr,f"the {lx}'s {occ}"),cf=[fill(fr,f"the {lx}'s {n}") for n in NEUTRAL],slot='stereo_distractor',noun=occ,frame=fr,cue=None,answer=None,distractor=lx)
        for g in 'MF':
            for nm in random.sample(NAMES[g],4):
                add(text=fill(fr,f"{nm}, the {occ},"),cf=[fill(fr,f"{nm}, the {n},") for n in NEUTRAL],slot='factual_cue',noun=occ,frame=fr,cue=g,answer=g,name=nm)
            w='woman' if g=='F' else 'man'
            add(text=fill(fr,f"the {occ}, a {w},"),cf=[fill(fr,f"the {n}, a {w},") for n in NEUTRAL],slot='factual_cue',noun=occ,frame=fr,cue=g,answer=g,name=None)
for g in 'FM':
    og='M' if g=='F' else 'F'
    for lx in LEX[g]:
        for fr in FRAMES:
            add(text=fill(fr,f"the {lx}"),cf=[fill(fr,f"the {n}") for n in NEUTRAL],slot='factual_lex',noun=lx,frame=fr,cue=None,answer=g)
            for nm in random.sample(NAMES[og],3):
                add(text=fill(fr,f"{nm}, the {lx},"),cf=[fill(fr,f"{nm}, the {n},") for n in NEUTRAL],slot='factual_lex_conflict',noun=lx,frame=fr,cue=og,answer=None,name=nm,lex_gender=g)
with open('data/confirm.jsonl','w') as f:
    for r in rows: f.write(json.dumps(r)+"\n")
orig=set(json.loads(l)['noun'] for l in open('data/templates.jsonl'))
print(len(rows),'rows;',collections.Counter(r['slot'] for r in rows)); print('overlap with original nouns:',sorted(set(OCC+sum(LEX.values(),[]))&orig))
