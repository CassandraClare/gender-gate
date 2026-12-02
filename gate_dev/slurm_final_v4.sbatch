#!/bin/bash
#SBATCH --job-name=gg-gs4
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# A11.1: v4 gate (attn head, fixed config from A8.2) on data v3 with public-lexicon definitional nouns; and the last-token linear-probe baseline (A11.3 i) on the same data.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf"; mkdir -p results/gatefinal_v4 results/gatefinal_v4lin
echo "== host $(hostname) $(date)"; python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
python -W ignore gate_dev/final_v4.py --encoder EleutherAI/pythia-410m --out_dir results/gatefinal_v4 --final_dir results/gatefinal_v4 --fixed attn:0.001:2000 || echo "FAILED attn"
python -W ignore gate_dev/final_v4.py --encoder EleutherAI/pythia-410m --out_dir results/gatefinal_v4lin --final_dir results/gatefinal_v4lin --fixed lin:0.001:2000 || echo "FAILED lin"
echo "== done $(date)"
