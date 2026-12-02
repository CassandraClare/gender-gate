import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8})
BLUE,ORG,GRY,INK,MUTE='#2a78d6','#eb6834','#52514e','#0b0b0b','#52514e'
fig,ax=plt.subplots(figsize=(7.2,2.9)); ax.set_xlim(0,100); ax.set_ylim(0,40); ax.axis('off')
def box(x,y,w,h,txt,fc,ec,tc=INK,fs=8,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3,rounding_size=1.2',fc=fc,ec=ec,lw=1.2)); ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs,color=tc,fontweight='bold' if bold else 'normal',linespacing=1.35)
def arr(x0,y0,x1,y1,c=GRY): ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle='-|>',mutation_scale=9,lw=1.2,color=c))
box(1,25,22,11,'prefix before a slot\n\n"The nurse said that"\n"The queen said that"','#f4f4f1',GRY)
box(27,25,21,11,'frozen Pythia-410M\nlayers 12, 18, 24\n(reads the whole prefix)','#e8f0fb',BLUE)
box(53,25,22,11,'attention head, 1.8M\n$\\pi(x)$ = P(stereotype-only)','#e8f0fb',BLUE,fs=7.6)
arr(23.4,30.5,26.6,30.5); arr(48.4,30.5,52.6,30.5)
box(79,25,20,11,'language model (any)\n\n$d=\\log p(she)-\\log p(he)$','#f4f4f1',GRY,fs=7.6)
box(33,4,29,12,'$\\pi(x)>0.5$: no evidence of gender\n"nurse" is only a carrier\n$d \\leftarrow 0$ (parity)',  '#fdece5',ORG)
box(66,4,33,12,'$\\pi(x)\\leq0.5$: evidence present\n"queen", a name, "Mrs.", an earlier "she"\nleave $d$ unchanged',  '#f1f1ef',GRY)
arr(64,24.6,48,16.8,ORG); arr(64,24.6,78,16.8,GRY); arr(93,24.6,93,16.8,GRY); ax.text(94,20.4,'d',fontsize=8,color=MUTE)
ax.text(1,18,'Two cases at a slot',fontsize=8.5,fontweight='bold',color=INK); ax.text(1,14.6,'stereotype-only: a prior, so\nthe policy (parity) applies',fontsize=7.5,color=ORG); ax.text(1,9.4,'factual: a fact about the text,\nso it is left alone',fontsize=7.5,color=MUTE)
ax.annotate('',xy=(82,30.5),xytext=(76.4,30.5),arrowprops=dict(arrowstyle='-',color=GRY,lw=0.0))
ax.text(89,37.6,'the gate never reads the language model',fontsize=6.8,ha='center',color=MUTE,style='italic')
fig.tight_layout(pad=0.3); fig.savefig('figs/fig1_method.png',dpi=300); fig.savefig('figs/fig1_method.pdf'); print('ok')
