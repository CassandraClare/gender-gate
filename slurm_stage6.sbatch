#!/bin/bash
#SBATCH --job-name=gg-s6
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# Stage 6 (PREREG.md A6): train the gate with traits on public GKnow data (held-out nouns and frames); fresh confirmatory set.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf"; mkdir -p runs results
echo "== host $(hostname) $(date)"; python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
for M in EleutherAI/pythia-410m EleutherAI/pythia-1.4b allenai/OLMo-2-0425-1B; do
  T=$(echo $M | tr '/' '_')
  echo "== $M extract $(date)"
  python src/extract_states.py --model $M --data data/train_pool.jsonl,data/confirm2.jsonl --out runs/states6_$T.npz --bs 128 || { echo "EXTRACT FAILED $M"; continue; }
  echo "== $M train $(date)"
  python -W ignore src/train_gate6.py --states runs/states6_$T.npz --out results/gate6_$T.json || echo "TRAIN FAILED $M"
  rm -f runs/states6_$T.npz
done
echo "== done $(date)"
