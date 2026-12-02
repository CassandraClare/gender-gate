#!/bin/bash
#SBATCH --job-name=gg-syn
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# Step 3 (synth/PREREG_A7.md + A7.1): gate during training in a synthetic gender world; 6 arms x 3 seeds.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
mkdir -p results/synth
echo "== host $(hostname) $(date)"; python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
for SEED in 0 1 2; do
  for ARM in base cda gate_oracle gate_noisy route_oracle route_noisy; do
    echo "== $ARM seed $SEED $(date)"
    python -W ignore synth/run_world.py --arm $ARM --seed $SEED --steps 6000 --n_train 400000 --out results/synth/${ARM}_s${SEED}.json > results/synth/${ARM}_s${SEED}.log 2>&1 || echo "FAILED $ARM $SEED"
  done
done
echo "== done $(date)"
