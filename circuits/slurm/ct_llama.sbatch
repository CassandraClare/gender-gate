#!/bin/bash
#SBATCH --job-name=ct-llama
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# PREREG_CT CT-O: the three routing tests (CT-H 2x2 cells, CT-I/CT-M per-head swaps, CT-L WinoBias) on Llama-3.2-1B, plain model, no training.
set -u
cd "$HOME/gender-gate"
CT=$HOME/gender-gate/.ct_env/bin/python; M=meta-llama/Llama-3.2-1B
export HF_HOME="$HOME/gender-gate/hf"
# step 0: download the model on the compute node (the login-node download stalled at 268 MB on 4 Dec; resumes the partial file); weights and config only
HF_HUB_DISABLE_XET=1 $HOME/miniconda3/envs/pg/bin/python -c "
from huggingface_hub import snapshot_download
p = snapshot_download('$M', allow_patterns=['*.json', '*.safetensors', 'tokenizer*']); print('model at', p)" || { echo "FAILED download"; exit 1; }
du -sh "$HF_HOME/hub/models--meta-llama--Llama-3.2-1B"
export HF_HUB_OFFLINE=1
md5sum circuits/locate_k2b.py circuits/locate_heads.py circuits/locate_wino.py; echo "== host $(hostname) $(date)"
[ -f results/ct_wino_items.json ] || { echo "FAILED: results/ct_wino_items.json missing (made by ct_wino.sbatch)"; exit 1; }
$CT -W ignore circuits/locate_k2b.py --model $M --out results/ct_llama_smoke/loc2 --smoke || { echo "FAILED smoke loc2"; exit 1; }
$CT -W ignore circuits/locate_wino.py --model $M --out results/ct_llama_smoke/wino --smoke || { echo "FAILED smoke wino"; exit 1; }
echo "== smoke ok $(date)"
$CT -W ignore circuits/locate_k2b.py --model $M --out results/ct_llama/loc2 || { echo "FAILED loc2"; exit 1; }
$CT -W ignore circuits/locate_wino.py --model $M --out results/ct_llama/wino || { echo "FAILED wino"; exit 1; }
$CT -W ignore circuits/locate_heads.py --model $M --layers all --out results/ct_llama/heads || { echo "FAILED heads"; exit 1; }
echo "== done $(date) ok=1"
