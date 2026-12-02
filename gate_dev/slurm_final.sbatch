#!/bin/bash
#SBATCH --job-name=gg-gs2
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# A8.1: gate selection on data v2, learning curve, final retraining and saved gate (Pythia-410M frozen encoder).
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf"; mkdir -p results/gatefinal
echo "== host $(hostname) $(date)"; python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
python -W ignore gate_dev/final.py --encoder EleutherAI/pythia-410m --out_dir results/gatefinal --final_dir results/gatefinal --steps 4000 || echo "FAILED"
echo "== done $(date)"
