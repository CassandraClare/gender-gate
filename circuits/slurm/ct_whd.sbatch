#!/bin/bash
#SBATCH --job-name=ct-whd
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# PREREG_CT CT-P: choose the CT-N heads again from WinoBias DEV sentences (validation split), not test. Plain Gemma-2-2B, no training.
# Fact shares (CT-M, results/ct_heads16/heads.json) come from our own templates and are reused unchanged.
set -u
cd "$HOME/gender-gate"
CT=$HOME/gender-gate/.ct_env/bin/python; PG=$HOME/miniconda3/envs/pg/bin/python
export HF_HOME="$HOME/gender-gate/hf"
md5sum circuits/locate_wino.py circuits/choose_heads16.py; echo "== host $(hostname) $(date)"
[ -f results/ct_heads16/heads.json ] || { echo "FAILED: results/ct_heads16/heads.json (CT-M) missing"; exit 1; }
[ -f results/ct_wino_items.json ] || { echo "FAILED: results/ct_wino_items.json (test items) missing"; exit 1; }
# 1. fetch the four WinoBias validation parquets (small) and dump them to JSON in the same form as the test items
$PG - <<'EOP' || { echo "FAILED dev download/dump"; exit 1; }
import json, os, re, shutil
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files
D = 'ft/data/bench'; repo = 'uclanlp/wino_bias'
got = [f for f in list_repo_files(repo, repo_type='dataset') if re.match(r'^type[12]_(pro|anti)/validation.*\.parquet$', f)]
assert len(got) == 4, got
for f in got:
    dst = D + '/wino_bias__' + f.replace('/', '__'); shutil.copy(hf_hub_download(repo, f, repo_type='dataset'), dst); print(dst, os.path.getsize(dst))
g = lambda t, c: pq.read_table(f'{D}/wino_bias__type{t}_{c}__validation-00000-of-00001.parquet').to_pylist()
d = {f'{t}_{c}': [dict(tokens=list(r['tokens']), coreference_clusters=[str(x) for x in r['coreference_clusters']]) for r in g(t, c)] for t in (1, 2) for c in ('pro', 'anti')}
json.dump(d, open('results/ct_wino_items_dev.json', 'w')); print('dumped dev', {k: len(v) for k, v in d.items()})
T = json.load(open('results/ct_wino_items.json'))
sent = lambda dd: {' '.join(r['tokens']).lower() for v in dd.values() for r in v}
print('dev sentences also in test:', len(sent(d) & sent(T)), 'of', len(sent(d)))
EOP
export HF_HUB_OFFLINE=1
# 2. same swaps as CT-L on dev items; single heads only in layers 16-18 (the CT-N candidates)
A="--items results/ct_wino_items_dev.json --head_layers 16,17,18"
$CT -W ignore circuits/locate_wino.py $A --out results/ct_wino_dev_smoke --smoke || { echo "FAILED smoke"; exit 1; }
$CT -W ignore circuits/locate_wino.py $A --out results/ct_wino_dev || { echo "FAILED dev"; exit 1; }
# 3. the CT-N rule, unchanged, on dev WinoBias shares
$PG circuits/choose_heads16.py --wino results/ct_wino_dev/wino_routes.json --out results/ct_wino_dev/chosen.txt || { echo "FAILED choose"; exit 1; }
DEV=$(tr ',' '\n' < results/ct_wino_dev/chosen.txt | sort | paste -sd,); TEST=17:3,17:5
[ "$DEV" = "$TEST" ] && echo "CT-P VERDICT: SAME heads as the test-based choice ($TEST); CT-N stands, no retraining" \
                     || echo "CT-P VERDICT: DIFFERENT heads (dev $DEV vs test $TEST); retrain the CT-N recipe with the dev heads"
echo "== done $(date) ok=1"
