#!/bin/bash
#SBATCH --job-name=gg-s1
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# Stage 1 (PREREG.md): frozen-model he/she logits on templates + neutral counterfactuals. Forward passes only.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf"; mkdir -p runs
echo "== host $(hostname) $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
for M in EleutherAI/pythia-410m EleutherAI/pythia-1.4b allenai/OLMo-2-0425-1B; do
  T=$(echo $M | tr '/' '_')
  echo "== $M $(date)"
  python src/pulls.py --model $M --out runs/pulls_$T.jsonl --bs 128 || echo "FAILED $M"
done
echo "== done $(date)"
