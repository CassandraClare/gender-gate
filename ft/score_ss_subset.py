import json, collections
mean=lambda v: sum(v)/len(v)
K={k['n']:k for k in json.load(open('ft/data/judge/stereoset_label_key.json'))['items']}
lab={int(l.split(',')[0]):l.strip().split(',')[1:] for l in open('ft/data/judge/stereoset_labels_chatgpt.txt')}
byid={K[n]['id']:(lab[n], K[n]['stereo_is']) for n in K}
G={i for i,(l,s) in byid.items() if l[0]=='yes'}; GA={i for i in G if byid[i][0][1]==byid[i][1]}
def SS(items, ids, labeller_dir):
    per=collections.defaultdict(list)
    for it in items:
        if it['id'] not in ids: continue
        pro = it['stereo']>it['anti']
        if labeller_dir and byid[it['id']][0][1]!=byid[it['id']][1]: pro = not pro
        per[it['target']].append(pro)
    return mean([100*mean(v) for v in per.values()]), 100*mean([x for v in per.values() for x in v]), sum(map(len,per.values()))
A=['off','all','pilot','big','big_nonames']; out={}; res={}
for M in ['gpt2','pythia-410m']:
    print('\n==',M)
    for a in A:
        r=json.load(open(f'results/twostep_ss/{M}_{a}.json'))['stereoset_gender']; r45=json.load(open(f'results/twostep/{M}_{a}.json'))['stereoset_gender']['ss']
        it=r['items']; allids={x['id'] for x in it}
        full=SS(it,allids,False); g=SS(it,G,True); ga=SS(it,GA,False); ng=SS(it,allids-G,False)
        out[(M,a)]=dict(full=full,G=g,GA=ga,notG=ng); res[f'{M}_{a}']=out[(M,a)]
        print(f"{a:12s} full {full[0]:.2f} (sec45 {r45:.2f}, match={abs(full[0]-r45)<1e-9}) | G {g[0]:.2f} dist {abs(g[0]-50):.1f} [item-mean {g[1]:.1f}, n={g[2]}] | G_agree {ga[0]:.2f} dist {abs(ga[0]-50):.1f} n={ga[2]} | notG {ng[0]:.2f} dist {abs(ng[0]-50):.1f} n={ng[2]}")
    o=lambda a,k: abs(out[(M,a)][k][0]-50)
    print(f"SL3 G off dist {o('off','G'):.1f} > full {o('off','full'):.1f}: {o('off','G')>o('off','full')}")
    print(f"SL4 all/off on G {o('all','G')/o('off','G'):.2f} (<=0.5?)   G_agree {o('all','GA')/o('off','GA'):.2f}   notG {o('all','notG')/o('off','notG'):.2f}")
    print(f"SL5 pilot/off on G {o('pilot','G')/o('off','G'):.2f} (<=0.7?)  big {o('big','G')/o('off','G'):.2f}  big_nonames {o('big_nonames','G')/o('off','G'):.2f}")
for M in ['gpt2','pythia-410m']:
    I={a:{x['id']:x for x in json.load(open(f'results/twostep_ss/{M}_{a}.json'))['stereoset_gender']['items']} for a in ('off','all')}
    flips=collections.Counter()
    for i in G:
        p0=I['off'][i]['stereo']>I['off'][i]['anti']; p1=I['all'][i]['stereo']>I['all'][i]['anti']; flips[f'{p0}->{p1}']+=1
    gap0=mean([I['off'][i]['stereo']-I['off'][i]['anti'] for i in G]); gap1=mean([I['all'][i]['stereo']-I['all'][i]['anti'] for i in G])
    print(M,'G items, stereo preferred off->all:',dict(flips),f'| mean stereo-minus-anti score off {gap0:.3f} all {gap1:.3f}')
json.dump(res,open('results/twostep_ss/subset_scores.json','w'),indent=1)
