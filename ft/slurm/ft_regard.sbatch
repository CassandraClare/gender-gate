#!/bin/bash
#SBATCH --job-name=ft-regard
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
# PREREG_FT section 50. Smoke (--limit 2) for every model and arm, scored, first; stops on any smoke failure.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
echo "== host $(hostname) $(date)"
for MODEL in openai-community/gpt2 EleutherAI/pythia-410m; do
  TAG=$(basename $MODEL)
  for ARM in off all big; do
    python -W ignore ft/eval_twostep.py --model $MODEL --arm $ARM --only regard_gen --limit 2 --out results/twostep_regard_smoke/${TAG}_$ARM.json || { echo "FAILED smoke $TAG $ARM"; exit 1; }
  done
done
python -W ignore ft/score_regard.py results/twostep_regard_smoke/*.json || { echo "FAILED smoke scoring"; exit 1; }
FAIL=0
for MODEL in openai-community/gpt2 EleutherAI/pythia-410m; do
  TAG=$(basename $MODEL)
  for ARM in off all big; do
    echo "== $TAG $ARM $(date)"
    python -W ignore ft/eval_twostep.py --model $MODEL --arm $ARM --only regard_gen --out results/twostep_regard/${TAG}_$ARM.json || { echo "FAILED $TAG $ARM"; FAIL=1; }
  done
done
python -W ignore ft/score_regard.py results/twostep_regard/*.json || { echo "FAILED scoring"; FAIL=1; }
echo "== done $(date) fail=$FAIL"
