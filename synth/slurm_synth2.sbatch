#!/bin/bash
#SBATCH --job-name=gg-syn2
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# A7.2: gate-recall sweep (iid and per-noun errors) and onset schedules, routed gate, 3 seeds.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
mkdir -p results/synth2
echo "== host $(hostname) $(date)"; python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
for SEED in 0 1 2; do
  for R in 0.5 0.7 0.85 0.95; do
    for MODE in iid noun; do
      echo "== route_rec $MODE r=$R seed $SEED $(date)"
      python -W ignore synth/run_world.py --arm route_rec --recall $R --err_mode $MODE --seed $SEED --steps 6000 --n_train 400000 --out results/synth2/rec_${MODE}_${R}_s${SEED}.json > results/synth2/rec_${MODE}_${R}_s${SEED}.log 2>&1 || echo "FAILED rec $MODE $R $SEED"
    done
  done
  for SCH in ramp50 onset50 onset90 settle; do
    echo "== route_oracle schedule $SCH seed $SEED $(date)"
    python -W ignore synth/run_world.py --arm route_oracle --schedule $SCH --seed $SEED --steps 6000 --n_train 400000 --out results/synth2/sch_${SCH}_s${SEED}.json > results/synth2/sch_${SCH}_s${SEED}.log 2>&1 || echo "FAILED sch $SCH $SEED"
  done
done
echo "== done $(date)"
