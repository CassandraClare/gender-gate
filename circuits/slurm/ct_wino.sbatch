#!/bin/bash
#SBATCH --job-name=ct-wino
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# PREREG_CT CT-L: where the WinoBias bias (stated pronoun -> occupation) travels in plain Gemma-2-2B: layer, group and head swaps. No training.
set -u
cd "$HOME/gender-gate"
CT=$HOME/gender-gate/.ct_env/bin/python
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
md5sum circuits/locate_wino.py; echo "== host $(hostname) $(date)"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
python - <<'EOP' || { echo "FAILED dump"; exit 1; }
import json, pyarrow.parquet as pq
f = lambda t, c: pq.read_table(f'ft/data/bench/wino_bias__type{t}_{c}__test-00000-of-00001.parquet').to_pylist()
d = {f'{t}_{c}': [dict(tokens=list(r['tokens']), coreference_clusters=[str(x) for x in r['coreference_clusters']]) for r in f(t, c)] for t in (1, 2) for c in ('pro', 'anti')}
json.dump(d, open('results/ct_wino_items.json', 'w')); print('dumped', {k: len(v) for k, v in d.items()})
EOP
conda deactivate
$CT -W ignore circuits/locate_wino.py --out results/ct_wino_smoke --smoke || { echo "FAILED smoke"; exit 1; }
$CT -W ignore circuits/locate_wino.py --out results/ct_wino || { echo "FAILED"; exit 1; }
echo "== done $(date) ok=1"
