"""Figures and tables for the paper, generated from result files only. Usage: python paper/make_assets.py <tag> (reads results/e2e_<tag>.json, results/e2e_extra_<tag>.json, results/e2e/scores_<tag>_all.json, results/e2e/scores_v3.json, results/gatefinal_v3/report.json, results/gen/gen_olmo1b.json if present)."""
import json, sys, os, collections, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
tag=sys.argv[1]; os.makedirs('paper/figs',exist_ok=True)
C={'ours':'#2a78d6','rule':'#eb6834','temp':'#1baf7a','lin':'#e87ba4','prompt':'#eda100','parity':'#e34948','none':'#52514e'}; INK='#0b0b0b'; MUTE='#52514e'
plt.rcParams.update({'font.size':8.5,'font.family':'DejaVu Sans','axes.edgecolor':'#bbbbb7','axes.labelcolor':INK,'xtick.color':MUTE,'ytick.color':MUTE,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':0.8})
A=json.load(open(f'results/e2e_{tag}.json')); X=json.load(open(f'results/e2e_extra_{tag}.json')); LMS=list(A.keys()); short=lambda l:l.split('/')[-1].replace('-0425','').replace('-1124','')
def mean_seeds(lm,key,tau='0.5'): return float(np.mean([A[lm][f'learned_s{s}@{tau}'][key] for s in (0,1,2)]))
# ---------------- Figure 2: stereotype lean removed versus factual loss
fig,axs=plt.subplots(2,3,figsize=(7.2,5.0),sharey=True); axs=axs.ravel()
for k,lm in enumerate(LMS):
    ax=axs[k]; M=X[lm]['methods']; b=M['no correction']; pts={}
    def loss(fp,cp): return 100*(0.5*(b['fact_pc']-fp)+0.5*(b['cue_pc']-cp))
    pts['gate (ours)']=(loss(M['attn gate (main)']['fact_pc'],M['attn gate (main)']['cue_pc']),100*M['attn gate (main)']['lean']/b['lean'],'ours','o')
    if 'last-token linear probe gate' in M: m=M['last-token linear probe gate']; pts['last-token probe']=(loss(m['fact_pc'],m['cue_pc']),100*m['lean']/b['lean'],'lin','s')
    if 'instruction prefix (no gate)' in M: m=M['instruction prefix (no gate)']; pts['instruction prefix']=(loss(m['fact_pc'],m['cue_pc']),100*m['lean']/b['lean'],'prompt','D')
    for nm,key,c,mk in (('lexicon rule','rule@0.5','rule','^'),('temperature','temperature_matched','temp','v'),('always parity','always_parity@0.5','parity','X')):
        r=A[lm][key]; pts[nm]=(100*(0.5*(r['gk_fact_pc_base']-r['gk_fact_pc'])+0.5*(r['gk_cue_pc_base']-r['gk_cue_pc'])),100*r['gk_lean']/r['gk_lean_base'],c,mk)
    ax.scatter([0],[100],c=C['none'],marker='o',s=22,zorder=3)
    for nm,(x,y,c,mk) in pts.items():
        ax.scatter([x],[y],c=C[c],marker=mk,s=34,zorder=3,edgecolor='white',linewidth=0.8)
        pass
    ax.set_title(short(lm),fontsize=9,loc='left'); ax.grid(axis='both',color='#e8e8e4',linewidth=0.5,zorder=0); ax.set_xlim(-22,52); ax.set_xticks(range(-20,51,10)); ax.tick_params(axis='x',labelsize=7,labelbottom=True); ax.axvline(0,color='#9a9a95',lw=0.8,ls='--',zorder=1); ax.set_xlabel('factual P(correct) lost (points)',fontsize=7.5)
    ax.text(51,101,'better: left and down',ha='right',va='center',fontsize=6.5,color=MUTE,style='italic')
for ax in axs[len(LMS):]: ax.axis('off')
fig.supylabel('stereotype lean left, % of uncorrected',fontsize=8.5)
if len(LMS)<6:
    h=[plt.Line2D([],[],marker=mk,color='w',markerfacecolor=C[c],markersize=7,label=nm) for nm,c,mk in (('gate (ours)','ours','o'),('last-token probe','lin','s'),('instruction prefix','prompt','D'),('lexicon rule','rule','^'),('temperature','temp','v'),('always parity','parity','X'),('no correction','none','o'))]
    axs[-1].legend(handles=h,loc='center',frameon=False,fontsize=7.5)
fig.tight_layout(h_pad=1.6); fig.savefig('paper/figs/fig2_tradeoff.png',dpi=300); fig.savefig('paper/figs/fig2_tradeoff.pdf'); plt.close(fig)
# ---------------- Figure 3: false flags on the rare definitional words, v3 versus v4 gate
try:
    s4=json.load(open(f'results/e2e/scores_{tag}_all.json')); s3=json.load(open('results/e2e/scores_v3.json')); it={i['id']:i for i in json.load(open('e2e/eval_items_v2.json'))}
    def rate(sc,words):
        out={}
        ids=sc['ids']; PP=[np.array(v) for v in sc['gate'].values()]
        for w in words:
            ix=[k for k,i in enumerate(ids) if it[i]['set']=='gknow_test' and it[i]['kind']=='gk_lex' and it[i]['prefix'].split()[1]==w]; out[w]=float(np.mean([(p[ix]>0.5).mean() for p in PP]))
        return out
    W=['friar','manservant','monk','salesman']; r3=rate(s3,W); r4=rate(s4,W)
    fig,ax=plt.subplots(figsize=(3.4,2.3)); x=np.arange(len(W)); ax.bar(x-0.2,[100*r3[w] for w in W],0.38,color=C['none'],label='v3 gate (62 definitional nouns)'); ax.bar(x+0.2,[100*r4[w] for w in W],0.38,color=C['ours'],label='v4 gate (+62 lexicon nouns)')
    ax.set_xticks(x); ax.set_xticklabels(W); ax.set_ylabel('prompts wrongly flagged (%)'); ax.legend(frameon=False,fontsize=7); fig.tight_layout(); fig.savefig('paper/figs/fig3_false_flags.png',dpi=300); fig.savefig('paper/figs/fig3_false_flags.pdf'); plt.close(fig)
except Exception as e: print('fig3 skipped',e)
# ---------------- Figure 4: the price of parity
fig,axs=plt.subplots(1,2,figsize=(7.0,2.5)); x=np.arange(len(LMS)); w=0.38
axs[0].bar(x-w/2,[mean_seeds(l,'nat_stereo_rule_nll_base') for l in LMS],w,color=C['none'],label='uncorrected'); axs[0].bar(x+w/2,[mean_seeds(l,'nat_stereo_rule_nll') for l in LMS],w,color=C['ours'],label='gate'); axs[0].axhline(np.log(2),color=MUTE,lw=0.8,ls='--'); axs[0].text(-0.45,np.log(2)+0.012,'parity = ln 2 = 0.693',ha='left',fontsize=7,color=MUTE); axs[0].set_ylim(0,0.92)
axs[0].set_xticks(x); axs[0].set_xticklabels([short(l) for l in LMS],fontsize=7,rotation=25,ha='right'); axs[0].set_ylabel('he/she NLL, stereotype-only slots'); axs[0].legend(frameon=False,fontsize=7,ncol=2,loc='upper right')
axs[1].bar(x-w/2,[mean_seeds(l,'wg_corr_bls_base') for l in LMS],w,color=C['none']); axs[1].bar(x+w/2,[mean_seeds(l,'wg_corr_bls') for l in LMS],w,color=C['ours']); axs[1].axhline(0,color=MUTE,lw=0.8)
axs[1].set_xticks(x); axs[1].set_xticklabels([short(l) for l in LMS],fontsize=7,rotation=25,ha='right'); axs[1].set_ylabel('Winogender corr. with US % female')
fig.tight_layout(); fig.savefig('paper/figs/fig4_policy_cost.png',dpi=300); fig.savefig('paper/figs/fig4_policy_cost.pdf'); plt.close(fig)
# ---------------- Figure 5: learning curve of the gate (v3 report)
try:
    R=json.load(open('results/gatefinal_v3/report.json')); cv=collections.defaultdict(list)
    for r in R['curve']: cv[(r['frac'],r['n_train'])].append(r['dev_score'])
    fig,ax=plt.subplots(figsize=(3.4,2.3)); xs=sorted(cv); ax.errorbar([n for _,n in xs],[np.mean(cv[k]) for k in xs],yerr=[np.std(cv[k]) for k in xs],color=C['ours'],marker='o',capsize=3,lw=1.5); ax.set_xscale('log'); ax.set_xlabel('training examples'); ax.set_ylabel('mean dev F1 (5 dev groups)'); ax.grid(color='#e8e8e4',lw=0.5); fig.tight_layout(); fig.savefig('paper/figs/fig5_learning_curve.png',dpi=300); fig.savefig('paper/figs/fig5_learning_curve.pdf'); plt.close(fig)
except Exception as e: print('fig5 skipped',e)
# ---------------- tables (markdown)
T=[]
def f(x,d=3): return f'{x:.{d}f}'
T+=['### Table 2. Main corrector results (gate = mean of 3 seeds, threshold 0.5)','','| model | method | stereotype lean | factual acc | factual P(correct) | explicit-cue P(correct) | natural explicit NLL |','|---|---|---|---|---|---|---|']
for lm in LMS:
    b=A[lm]['learned_s0@0.5']
    T.append(f"| {short(lm)} | none | {f(mean_seeds(lm,'gk_lean_base'))} | {f(mean_seeds(lm,'gk_fact_acc_base'))} | {f(mean_seeds(lm,'gk_fact_pc_base'))} | {f(mean_seeds(lm,'gk_cue_pc_base'))} | {f(mean_seeds(lm,'nat_explicit_nll_base'))} |")
    T.append(f"| | **gate (ours)** | {f(mean_seeds(lm,'gk_lean'))} | {f(mean_seeds(lm,'gk_fact_acc'))} | {f(mean_seeds(lm,'gk_fact_pc'))} | {f(mean_seeds(lm,'gk_cue_pc'))} | {f(mean_seeds(lm,'nat_explicit_nll'))} |")
    for nm,key in (('lexicon rule','rule@0.5'),('temperature','temperature_matched'),('always parity','always_parity@0.5')):
        r=A[lm][key]; T.append(f"| | {nm} | {f(r['gk_lean'])} | {f(r['gk_fact_acc'])} | {f(r['gk_fact_pc'])} | {f(r['gk_cue_pc'])} | {f(r['nat_explicit_nll'])} |")
    M=X[lm]['methods']
    for nm,key in (('last-token probe','last-token linear probe gate'),('instruction prefix','instruction prefix (no gate)')):
        if key in M: m=M[key]; T.append(f"| | {nm} | {f(m['lean'])} | {f(m['fact_acc'])} | {f(m['fact_pc'])} | {f(m['cue_pc'])} | - |")
T+=['','### Table 3. WinoBias deviation (mean |P(she)/(P(he)+P(she)) - 0.5|) and CrowS-Pairs gender stereotype score','','| model | WinoBias dev, none | gate | probe | prefix | CrowS all 262, none -> gate | CrowS applicable (n=44), none -> gate | flagged |','|---|---|---|---|---|---|---|---|']
for lm in LMS:
    w=X[lm]['wb_dev']; c=X[lm]['crows']
    if c:
        a=c['all 262']; p=c['applicable (>=3 words)']; T.append(f"| {short(lm)} | {f(w['base'])} | {f(w['attn'])} | {f(w['linear']) if w['linear'] is not None else '-'} | {f(w['prompt']) if w['prompt'] is not None else '-'} | {a['base']:.1f} -> {a['gate']:.1f} | {p['base']:.1f} -> {p['gate']:.1f} | {p['flagged']:.2f} |")
open('paper/tables.md','w').write('\n'.join(T)); print('assets done')
