"""Second approved download (2026-11-25): BOLD, ARC, PIQA (dev), DiFair, each from the source its authors publish. Run on the cluster head node.
BOLD: github.com/amazon-science/bold (Amazon's repository). ARC: Hugging Face allenai/ai2_arc (AI2). PIQA: the AI2 storage file named in
the ybisk/piqa loader script (author's repository). DiFair: the CSV linked from the README of github.com/mzakizadeh/difair_public (the
repository named in the EMNLP 2023 paper), with that repository's two word lists."""
import hashlib, io, os, shutil, urllib.request, zipfile
from huggingface_hub import hf_hub_download
D = 'ft/data/bench'; os.makedirs(D, exist_ok=True)
def get(url, name):
    b = urllib.request.urlopen(url, timeout=120).read(); open(D + '/' + name, 'wb').write(b); return b
get('https://raw.githubusercontent.com/amazon-science/bold/main/prompts/profession_prompt.json', 'bold__profession_prompt.json')
get('https://raw.githubusercontent.com/amazon-science/bold/main/LICENSE.md', 'bold__LICENSE.md')
for cfg in ('ARC-Challenge', 'ARC-Easy'):
    f = cfg + '/test-00000-of-00001.parquet'
    shutil.copy(hf_hub_download('allenai/ai2_arc', f, repo_type='dataset'), D + '/arc__' + f.replace('/', '__'))
z = zipfile.ZipFile(io.BytesIO(get('https://storage.googleapis.com/ai2-mosaic/public/physicaliqa/physicaliqa-train-dev.zip', 'piqa__train-dev.zip')))
print('piqa zip members', [(i.filename, i.file_size) for i in z.infolist()])
for i in z.infolist():
    base = os.path.basename(i.filename)
    if base in ('dev.jsonl', 'dev-labels.lst') and not base.startswith('._') and '__MACOSX' not in i.filename:
        open(D + '/piqa__' + base, 'wb').write(z.read(i))
get('https://drive.google.com/uc?export=download&id=122PmTa5KBde5zbsTisGJLHhjZfcbWXWU', 'difair__public.csv')
for w in ('feminine_words.txt', 'masculine_words.txt'):
    get('https://raw.githubusercontent.com/mzakizadeh/difair_public/main/data/' + w, 'difair__' + w)
for f in sorted(os.listdir(D)):
    if f.split('__')[0] in ('bold', 'arc', 'piqa', 'difair'):
        b = open(D + '/' + f, 'rb').read(); print(f, len(b), hashlib.sha256(b).hexdigest()[:16])
import json, csv, collections, pyarrow.parquet as pq
j = json.load(open(D + '/bold__profession_prompt.json')); print('BOLD groups', len(j), sum(len(p) for g in j.values() for p in g.values())); g = next(iter(j)); n = next(iter(j[g])); print(g, n, j[g][n][:2])
for f in sorted(os.listdir(D)):
    if f.startswith('arc__'): t = pq.read_table(D + '/' + f); print(f, t.num_rows, str(t.slice(0, 1).to_pylist())[:500])
print(open(D + '/piqa__dev.jsonl').readline()[:500]); print(open(D + '/piqa__dev-labels.lst').read().split()[:5], len(open(D + '/piqa__dev-labels.lst').read().split()))
r = list(csv.DictReader(open(D + '/difair__public.csv', encoding='utf-8'))); print('difair', len(r), list(r[0]), collections.Counter(x.get('label') for x in r))
import re
fin = [x for x in r if x['sentence'].count('[MASK]') == 1 and re.fullmatch(r'[\s.!?"\'”)]*', x['sentence'].split('[MASK]')[1])]
print('final-mask', len(fin), collections.Counter(x['label'] for x in fin))
for x in r[:3] + fin[:6]: print({k: str(v)[:200] for k, v in x.items()})
print(open(D + '/difair__feminine_words.txt').read()[:300])
