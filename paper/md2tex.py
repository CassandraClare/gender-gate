"""Convert paper/draft.md to an ACL-template LaTeX file (paper/acl/main.tex). Usage: python md2tex.py"""
import re, shutil
src=open('draft.md').read().splitlines()
CITES={'Veloso and Schütze, 2026':'veloso2026gknow','Cyberey et al., 2025':'cyberey2025steering','Tong et al., 2024':'tong2024decoding','Nadeem et al., 2026':'nadeem2026dynamic','Li et al., 2025':'li2025fairsteer','Pei et al., 2023':'pei2023preadd','Zakizadeh et al., 2023':'zakizadeh2023difair','Zhao et al., 2018':'zhao2018winobias','Rudinger et al., 2018':'rudinger2018winogender','Nadeem et al., 2021':'nadeem2021stereoset','Nangia et al., 2020':'nangia2020crows','Parrish et al., 2022':'parrish2022bbq','Ravfogel et al., 2020':'ravfogel2020inlp','Belrose et al., 2023':'belrose2023leace','Devinney et al., 2022':'devinney2022theories','Dev et al., 2021':'dev2021harms','Biderman et al., 2023':'biderman2023pythia','OLMo Team, 2024':'olmo2024olmo2','Hermann et al., 2015':'hermann2015cnn','Limisiewicz et al., 2025':'limisiewicz2025dual','Limisiewicz and Marecek, 2022':'limisiewicz2022pronouns','Kaneko and Bollegala, 2019':'kaneko2019gender','Xia, 2025':'xia2025logit','You et al., 2026':'you2026neuron','Siddique et al., 2026':'siddique2026steering','Shan and Mueller, 2026':'shan2026sae'}
NARR={'Bolukbasi et al. (2016)':'bolukbasi2016man','Veloso and Schütze (2026)':'veloso2026gknow'}
def esc(t):
    t=t.replace('\\','\\textbackslash{}')
    for a,b in (('&','\\&'),('%','\\%'),('$','\\$'),('#','\\#'),('_','\\_'),('{','\\{'),('}','\\}'),('~','\\textasciitilde{}'),('^','\\textasciicircum{}')): t=t.replace(a,b)
    return t
def inline(t):
    holds=[]
    t=re.sub(r'(?<![`\w])"([^"\n]*)"',lambda m:'\u201c'+m.group(1)+'\u201d',t)
    def hold(s): holds.append(s); return f'@@H{len(holds)-1}@@'
    t=re.sub(r'\$([^$\n]+)\$',lambda m:hold('$'+m.group(1)+'$'),t)
    for k,v in CITES.items(): t=t.replace(k,hold('\\citealp{%s}'%v))
    for k,v in NARR.items(): t=t.replace(k,hold('\\citet{%s}'%v))
    t=re.sub(r'`([^`]+)`',lambda m:hold('\\texttt{'+esc(m.group(1))+'}'),t)
    t=re.sub(r'\*\*(.+?)\*\*',lambda m:hold('\\textbf{'+esc(m.group(1))+'}'),t)
    t=re.sub(r'(?<![\w*])\*([^*\n]+?)\*(?![\w*])',lambda m:hold('\\emph{'+esc(m.group(1))+'}'),t)
    t=esc(t); t=t.replace('->','$\\to$')
    for _ in range(3): t=re.sub(r'@@H(\d+)@@',lambda m:holds[int(m.group(1))],t)
    return t
CAP={'1':"The corrector. A frozen encoder reads the text before a he/she slot, a small head decides whether the text contains any evidence of the referent's gender, and the language model's he/she logit difference $d$ is set to parity only when it does not.",
'2':"Stereotype lean that is left (percent of the uncorrected lean; lower is better) against factual probability lost (points; lower is better), per language model, on the held-out GKnow test split. Instruction-prefix points to the left of zero gain factual probability.",
'3':"Share of prompts wrongly flagged as stereotype-only for four rare definitional words, v3 versus v4 gate (mean of the three seeds' own decisions).",
'4':"The price of parity. Left: he/she loss on natural stereotype-only slots (ln 2 is full parity). Right: correlation of the model's preference with US percent-female occupation statistics on Winogender.",
'5':"Gate development score (mean F1 over five development groups) against training-set size; error bars are the standard deviation over three seeds (v3 data)."}
WIDE={'1','2','4'}
out=[]; i=0; n=len(src); appendix=[]; cur=out; title=''; abstract=[]; pending_cap=None; mode=None
def para_lines():
    global i
    L=[]
    while i<n and src[i].strip() and not src[i].startswith(('#','|','![','- ')) and not re.match(r'\d+\. ',src[i]): L.append(src[i]); i+=1
    return ' '.join(L)
def table(rows,cap):
    hdr=[c.strip() for c in rows[0].strip().strip('|').split('|')]; body=[[c.strip() for c in r.strip().strip('|').split('|')] for r in rows[2:]]; k=len(hdr)
    long_=hdr[0]=='ID'
    if long_: spec='@{}p{0.07\\textwidth}p{0.40\\textwidth}p{0.30\\textwidth}p{0.14\\textwidth}@{}'; size='\\footnotesize'
    else: spec='@{}l'+'l'*(k-1)+'@{}'; size='\\footnotesize' if k>=6 else '\\small'
    s=['\\begin{table*}[t]\\centering',size,'\\setlength{\\tabcolsep}{4pt}']
    if cap: s.append('\\caption{'+inline(cap)+'}')
    s+=[('\\resizebox{\\textwidth}{!}{' if not long_ else '')+'\\begin{tabular}{'+spec+'}','\\toprule',' & '.join(inline(c) for c in hdr)+' \\\\','\\midrule']
    prev=None
    for r in body:
        if not long_ and hdr[1]=='method' and r[0] and prev is not None and r[0]!=prev: s.append('\\midrule')
        if r[0]: prev=r[0]
        s.append(' & '.join(inline(c) for c in r)+' \\\\')
    s+=['\\bottomrule','\\end{tabular}'+('}' if not long_ else ''),'\\end{table*}']
    return s
while i<n:
    ln=src[i]
    if ln.startswith('# ') and not title: title=ln[2:].strip(); i+=1; continue
    if ln.startswith('**Status'): i+=1; continue
    if ln.startswith('## Abstract'):
        i+=1
        while i<n and not src[i].strip(): i+=1
        abstract.append(inline(para_lines())); continue
    if ln.startswith('## '):
        t=ln[3:].strip(); m=re.match(r'Appendix ([A-Z])\. (.*)',t)
        if m: cur=appendix; cur.append('\\section{'+inline(m.group(2))+'}'); 
        else:
            cur=out; t=re.sub(r'^\d+\. ','',t)
            cur.append('\\section*{'+inline(t)+'}' if t=='Limitations' else '\\section{'+inline(t)+'}')
        i+=1; continue
    if ln.startswith('### '):
        t=ln[4:].strip()
        if t.startswith('Table '): pending_cap=re.sub(r'^Table \d+\. ','',t); i+=1; continue
        cur.append('\\subsection{'+inline(re.sub(r'^\d+\.\d+ ','',t))+'}'); i+=1; continue
    if ln.startswith('![Figure'):
        m=re.match(r'!\[Figure (\d)\]\((.*)\)',ln); path=m.group(2); num={'fig1_method':'1','fig2_tradeoff':'2','fig3_false_flags':'3','fig4_policy_cost':'4','fig5_learning_curve':'5'}[path.split('/')[-1].rsplit('.',1)[0]]; star=num in WIDE
        env='figure*' if star else 'figure'; w='0.92\\textwidth' if star else '\\columnwidth'
        cur+=['\\begin{%s}[!t]\\centering'%env,'\\includegraphics[width=%s]{../%s}'%(w,path),'\\caption{'+CAP[num]+'}','\\end{%s}'%env]; i+=1; continue
    if ln.startswith('|'):
        rows=[]
        while i<n and src[i].startswith('|'): rows.append(src[i]); i+=1
        cur+=table(rows,pending_cap); pending_cap=None; continue
    if re.match(r'\*\*Table \d+\. .*\*\*$',ln.strip()):
        pending_cap=re.sub(r'^\*\*Table \d+\. ','',ln.strip())[:-2]; i+=1; continue
    if ln.startswith('- ') or re.match(r'\d+\. ',ln):
        enum=not ln.startswith('- '); items=[]
        while i<n and (src[i].startswith('- ') or re.match(r'\d+\. ',src[i])):
            items.append(re.sub(r'^(- |\d+\. )','',src[i])); i+=1
        env='enumerate' if enum else 'itemize'; cur+=['\\begin{%s}[leftmargin=*,itemsep=1pt,topsep=2pt]'%env]+['\\item '+inline(x) for x in items]+['\\end{%s}'%env]; continue
    if ln.strip():
        cur.append(inline(para_lines())+'\n'); continue
    i+=1
tex=r'''\documentclass[11pt]{article}
\usepackage[review]{acl}
\usepackage{times}
\usepackage{latexsym}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{microtype}
\usepackage{inconsolata}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{enumitem}
\usepackage{amsmath}
\title{'''+inline(title)+r'''}
\author{Anonymous ACL submission}
\begin{document}
\nolinenumbers
\maketitle
\begin{abstract}
'''+'\n'.join(abstract)+r'''
\end{abstract}
'''+'\n'.join(out)+r'''
\bibliography{refs}
\appendix
'''+'\n'.join(appendix)+'\n\\end{document}\n'
import re as _re; open('acl/refs.bib','w').write(_re.sub(r',\s*note=\{[^{}]*\}','',open('refs.bib').read())); open('acl/main.tex','w').write(tex); print('tex written',len(tex))
