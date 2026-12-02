#!/bin/bash
#SBATCH --job-name=gg-s4
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# Stage 4 (PREREG.md A4): three-state gate, confirmatory set.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf"; mkdir -p runs results
echo "== host $(hostname) $(date)"; python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
for M in EleutherAI/pythia-410m EleutherAI/pythia-1.4b allenai/OLMo-2-0425-1B; do
  T=$(echo $M | tr '/' '_')
  echo "== $M extract $(date)"
  python src/extract_states.py --model $M --out runs/states_$T.npz --bs 128 || { echo "EXTRACT FAILED $M"; continue; }
  echo "== $M train $(date)"
  python -W ignore src/train_gate3.py --states runs/states_$T.npz --out results/gate4_$T.json || echo "TRAIN FAILED $M"
  rm -f runs/states_$T.npz
done
echo "== done $(date)"
