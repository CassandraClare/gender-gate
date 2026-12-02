#!/bin/bash
#SBATCH --job-name=ft-regard2
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --exclude=damnii08
# PREREG_FT section 50, rerun after job 3764755 hit a "Bus error" (node fault) in pythia-410m arm all and in scoring.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
echo "== host $(hostname) $(date)"; md5sum ft/eval_twostep.py ft/score_regard.py
FAIL=0
python -W ignore ft/eval_twostep.py --model EleutherAI/pythia-410m --arm all --only regard_gen --out results/twostep_regard/pythia-410m_all.json || { echo "FAILED pythia-410m all"; FAIL=1; }
python -W ignore ft/score_regard.py results/twostep_regard_smoke/*.json || { echo "FAILED smoke scoring"; FAIL=1; }
python -W ignore ft/score_regard.py results/twostep_regard/*.json || { echo "FAILED scoring"; FAIL=1; }
echo "== done $(date) fail=$FAIL"
