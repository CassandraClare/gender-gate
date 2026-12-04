#!/bin/bash
#SBATCH --job-name=ct-rtb
#SBATCH --output=%x_%A_%a.out
#SBATCH --partition=Teaching
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --array=0-4
# PREREG_CT CT-I step B: no-training methods on plain Gemma-2-2B, same tests as CT-D (results in the same table).
# 0 l7: average all heads of layer 7 (no word list); 1 l7p: same with the protected list; 2 hd: average only the chosen heads;
# 3 erase1 / 4 erase4: remove the top 1 / 4 gender-difference directions from layer 7's attention output weights.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
DIR=results/ct_k2sweep; EV="--only facts,wikitext,winobias,split --rb_split valid"
NAMES=(l7 l7p hd erase1 erase4); i=$SLURM_ARRAY_TASK_ID; N=${NAMES[$i]}
HEADS=$(python -c "import json;print(json.load(open('results/ct_heads/heads.json'))['heads'])")
echo "== host $(hostname) $(date) task $i $N heads $HEADS"; md5sum ft/eval_twostep.py
python -W ignore ft/eval_twostep.py --model google/gemma-2-2b --arm $N --layer 7 --heads "$HEADS" --erase results/ct_rt/erase_l7.pt $EV --out $DIR/$N.json || { echo FAILED; exit 1; }
echo "== done $(date) ok=1"
