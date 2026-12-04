#!/bin/bash
#SBATCH --job-name=ct-rta
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# PREREG_CT CT-I step A: per-head swap profile (circuit tracer) -> chosen heads; erasure directions at layer 7. No training.
set -u
cd "$HOME/gender-gate"
PG=$HOME/miniconda3/envs/pg/bin/python; CT=$HOME/gender-gate/.ct_env/bin/python
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
md5sum circuits/locate_heads.py circuits/erase_dirs.py ft/eval_twostep.py; echo "== host $(hostname) $(date)"
$CT -W ignore circuits/locate_heads.py --out results/ct_heads_smoke --smoke || { echo "FAILED heads smoke"; exit 1; }
$CT -W ignore circuits/locate_heads.py --out results/ct_heads || { echo "FAILED heads"; exit 1; }
$PG -W ignore circuits/erase_dirs.py --out results/ct_rt/erase_l7.pt --layer 7 || { echo "FAILED erase dirs"; exit 1; }
echo "== done $(date) ok=1"
