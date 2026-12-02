"""Small converter: paper/ft_draft.md -> paper/ft_draft.tex -> paper/ft_draft.pdf (tectonic). Handles only what the draft uses."""
import os, re, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))


def inline(t):
    holds = []

    def hold(s):
        holds.append(s)
        return f'@@{len(holds) - 1}@@'

    def esc(s):
        for a in '&%#_{}':
            s = s.replace(a, '\\' + a)
        return s.replace('~', '\\textasciitilde{}').replace('^', '\\textasciicircum{}')

    t = re.sub(r'\$([^$]+)\$', lambda m: hold('$' + m.group(1).replace('she', '\\mathrm{she}').replace('he)', '\\mathrm{he})') + '$'), t)
    t = re.sub(r'(?<!\w)"([^"]*)"', lambda m: '\u201c' + m.group(1) + '\u201d', t)
    t = re.sub(r'\*\*(.+?)\*\*', lambda m: hold('\\textbf{' + esc(m.group(1)) + '}'), t)
    t = re.sub(r'(?<![\w*])\*([^*]+?)\*(?![\w*])', lambda m: hold('\\emph{' + esc(m.group(1)) + '}'), t)
    t = esc(t)
    for _ in range(2):
        t = re.sub(r'@@(\d+)@@', lambda m: holds[int(m.group(1))], t)
    return t


lines = open(HERE + '/ft_draft.md').read().split('\n')
out, i, title = [], 0, ''
while i < len(lines):
    l = lines[i]
    if l.startswith('# '):
        title = inline(l[2:])
    elif l.startswith('## '):
        h = re.sub(r'^\d+\. ', '', l[3:])
        out.append(('\\section*{' if h.startswith(('Abstract', 'Appendix', 'References')) else '\\section{') + inline(h) + '}')
    elif l.startswith('### '):
        out.append('\\subsection{' + inline(re.sub(r'^\d+\.\d+ ', '', l[4:])) + '}')
    elif l.startswith('|'):
        rows = []
        while i < len(lines) and lines[i].startswith('|'):
            rows.append([c.strip() for c in re.split(r'(?<!\\)\|(?![^$]*\$(?:[^$]*\$[^$]*\$)*[^$]*$)', lines[i].strip())[1:-1]])
            i += 1
        n = len(rows[0])
        if n == 2:
            spec = 'p{0.52\\linewidth}p{0.42\\linewidth}'
        elif n == 3:
            spec = 'p{0.24\\linewidth}rp{0.58\\linewidth}'
        elif n <= 5:
            spec = 'p{0.24\\linewidth}' + ('>{\\raggedright\\arraybackslash}p{%.3f\\linewidth}' % (0.68 / (n - 1))) * (n - 1)
        else:
            spec = 'p{0.23\\linewidth}' + ('>{\\raggedright\\arraybackslash}p{%.3f\\linewidth}' % (0.74 / (n - 1) - 0.014)) * (n - 1)
        body = [' & '.join(inline(c) for c in r) + ' \\\\' for r in [rows[0]] + rows[2:]]
        out += ['\\begin{center}' + ('\\scriptsize' if n >= 6 else '\\footnotesize') + '\\setlength{\\tabcolsep}{%dpt}' % (3 if n >= 6 else 4), '\\begin{tabular}{@{}' + spec + '@{}}\\toprule', body[0], '\\midrule'] + body[1:] + ['\\bottomrule\\end{tabular}\\end{center}']
        continue
    elif re.match(r'(- |\d+\. )', l):
        env = 'itemize' if l.startswith('- ') else 'enumerate'
        out.append('\\begin{%s}' % env)
        while i < len(lines) and re.match(r'(- |\d+\. )', lines[i]):
            out.append('\\item{} ' + inline(re.sub(r'^(- |\d+\. )', '', lines[i])))
            i += 1
        out.append('\\end{%s}' % env)
        continue
    else:
        out.append(inline(l))
    i += 1
tex = ('\\documentclass[11pt]{article}\n\\usepackage[margin=2.4cm]{geometry}\n\\usepackage{booktabs,array,amsmath,microtype}\n'
       '\\setlength{\\parindent}{0pt}\\setlength{\\parskip}{5pt}\n\\title{\\Large ' + title + '}\\date{}\n\\begin{document}\\maketitle\n'
       + '\n'.join(out) + '\n\\end{document}\n')
open(HERE + '/ft_draft.tex', 'w').write(tex)
r = subprocess.run(['tectonic', 'ft_draft.tex'], cwd=HERE, capture_output=True, text=True)
print(r.returncode, '\n'.join(x for x in r.stderr.split('\n') if 'error' in x.lower() or 'Overfull' in x)[:2000])
