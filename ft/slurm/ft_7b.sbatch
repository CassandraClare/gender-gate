#!/bin/bash
#SBATCH --job-name=ft-7b
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# PREREG_FT section 53: OLMo-2-1124-7B, bf16, arms off all big. Smoke (--limit 4, every arm) first.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
# the updated script was staged while job 3764755 ran; copy it into place now (checksum checked)
if [ -d .stage51 ]; then (cd .stage51 && md5sum --quiet -c sums) || { echo "stage checksum mismatch"; exit 1; }; cp .stage51/eval_twostep.py ft/eval_twostep.py; fi
md5sum ft/eval_twostep.py
echo "== host $(hostname) $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
M=allenai/OLMo-2-1124-7B; T=OLMo-2-1124-7B
TESTS=stereoset_gender,crows_gender,facts,redditbias,honest,wikitext,split,winobias
for ARM in off all big; do
  python -W ignore ft/eval_twostep.py --model $M --arm $ARM --bf16 --only $TESTS --wiki_windows 20 --limit 4 --out results/twostep_7b_smoke/${T}_$ARM.json || { echo "FAILED smoke $ARM"; exit 1; }
done
FAIL=0
for ARM in off all big; do
  echo "== $ARM $(date)"
  python -W ignore ft/eval_twostep.py --model $M --arm $ARM --bf16 --only $TESTS --wiki_windows 20 --out results/twostep_7b/${T}_$ARM.json || { echo "FAILED $ARM"; FAIL=1; }
done
echo "== done $(date) fail=$FAIL"
