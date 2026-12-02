"""A11.6: 300 natural he/she slots for a human label audit (150 the gate flags as stereotype-only, 150 not). Columns: id, text (the prefix, the next word is the pronoun slot), blank label columns. Usage: python e2e/make_audit_sheet.py scores.json out.csv"""
import json, sys, csv, random, numpy as np
sc=json.load(open(sys.argv[1])); items={i['id']:i for i in json.load(open('e2e/eval_items_v2.json'))}; IT=[items[i] for i in sc['ids']]
pi=np.mean([np.array(v) for v in sc['gate'].values()],0); random.seed(5)
nat=[k for k,i in enumerate(IT) if i['set']=='natural']; fl=[k for k in nat if pi[k]>0.5]; nf=[k for k in nat if pi[k]<=0.5]
pick=random.sample(fl,min(150,len(fl)))+random.sample(nf,300-min(150,len(fl))); random.shuffle(pick)
with open(sys.argv[2],'w',newline='') as f:
    w=csv.writer(f); w.writerow(['row','prefix_before_pronoun_slot','Q1_does_the_text_state_or_strongly_imply_the_gender_of_the_person_the_pronoun_refers_to (yes/no/unclear)','Q2_if_no_could_the_pronoun_slot_be_filled_by_he_or_she_equally_naturally (yes/no/unclear)','notes'])
    for r,k in enumerate(pick): w.writerow([r,IT[k]['prefix'][-400:],'','',''])
json.dump({str(r):{'id':IT[k]['id'],'gate_flag':bool(pi[k]>0.5),'rule_label':IT[k]['kind']} for r,k in enumerate(pick)},open(sys.argv[2].replace('.csv','_key.json'),'w'))
print(len(pick),'rows;',len(fl),'flagged natural of',len(nat))
