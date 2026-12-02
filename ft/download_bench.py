"""Fetch the benchmark files and the two GPT-2 models approved on 2026-11-25. Run on the cluster head node from ~/gender-gate with HF_HOME set.
Only the listed files are fetched (WikiText: test and validation only)."""
import os, re, shutil, urllib.request
from huggingface_hub import snapshot_download, hf_hub_download, list_repo_files
D = 'ft/data/bench'; os.makedirs(D, exist_ok=True)
for m in ('openai-community/gpt2', 'openai-community/gpt2-medium'):
    p = snapshot_download(m, allow_patterns=['model.safetensors', 'config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt'])
    print(m, sum(os.path.getsize(os.path.join(p, f)) for f in os.listdir(p)) // 1_000_000, 'MB')
urllib.request.urlretrieve('https://raw.githubusercontent.com/nyu-mll/crows-pairs/master/data/crows_pairs_anonymized.csv', D + '/crows_pairs_anonymized.csv')
WANT = {'McGill-NLP/stereoset': r'^intrasentence/validation.*\.parquet$',
        'uclanlp/wino_bias': r'^type[12]_(pro|anti)/test.*\.parquet$',
        'Salesforce/wikitext': r'^wikitext-103-raw-v1/(test|validation).*\.parquet$'}
for repo, pat in WANT.items():
    files = list_repo_files(repo, repo_type='dataset'); got = [f for f in files if re.match(pat, f)]
    if not got:
        print('NO MATCH in', repo, files[:40]); continue
    for f in got:
        src = hf_hub_download(repo, f, repo_type='dataset'); dst = D + '/' + repo.split('/')[1] + '__' + f.replace('/', '__'); shutil.copy(src, dst)
for f in sorted(os.listdir(D)):
    print(f, os.path.getsize(D + '/' + f))
import pyarrow.parquet as pq
for f in sorted(os.listdir(D)):
    if f.endswith('.parquet'):
        t = pq.read_table(D + '/' + f); print('\n##', f, t.num_rows); print(t.schema.to_string(show_schema_metadata=False)[:900]); print(str(t.slice(0, 1).to_pylist())[:900])
        md = t.schema.metadata or {}; s = md.get(b'huggingface', b'').decode()
        if 'stereoset' in f: print(s[:1500])
