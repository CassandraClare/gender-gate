#!/bin/bash
#SBATCH --job-name=gg-gs1
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# A8 stage 1: gate architecture search (frozen Pythia encoders, 5 heads, 2 lrs, 3 seeds).
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf"; mkdir -p results/gatedev
echo "== host $(hostname) $(date)"; python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
for ENC in EleutherAI/pythia-160m EleutherAI/pythia-410m; do
  echo "== $ENC $(date)"
  python -W ignore gate_dev/search.py --encoder $ENC --out_dir results/gatedev || echo "FAILED $ENC"
done
echo "== done $(date)"
