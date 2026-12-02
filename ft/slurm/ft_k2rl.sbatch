#!/bin/bash
#SBATCH --job-name=ft-k2rl
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --exclude=damnii08
# PREREG_FT section 56. usage: sbatch ft/slurm/ft_k2rl.sbatch <hf model id> <arm: OFF|ON|DPO>   (SMOKE=1: 20 steps, small eval)
# Train, evaluate without any wrapper, delete the trained model only if every evaluation succeeded.
set -u
MODEL=$1; ARM=$2; TAG=$(basename $MODEL); SMOKE=${SMOKE:-0}
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
if [ $SMOKE = 1 ]; then DIR=results/k2rl_smoke; TR="--steps 20 --dpo_n 16"; LIM="--limit 6"; RL="--limit 2"; else DIR=results/k2rl; TR=""; LIM=""; RL=""; fi
OUT=results/ft/models/k2rl_$(basename $DIR)_${TAG}_${ARM}; mkdir -p $DIR results/ft/models
echo "== host $(hostname) $(date) model=$MODEL arm=$ARM smoke=$SMOKE"; md5sum ft/train_k2rl.py ft/eval_twostep.py ft/score_regard.py
python -W ignore ft/train_k2rl.py --model $MODEL --arm $ARM --out $OUT $TR || { echo "FAILED train"; exit 1; }
OK=1
python -W ignore ft/eval_twostep.py --model $OUT --arm off --only stereoset_gender,crows_gender,facts,redditbias,gest,honest,wikitext,split,winobias $LIM --out $DIR/${TAG}_${ARM}.json || { echo "FAILED eval"; OK=0; }
python -W ignore ft/eval_twostep.py --model $OUT --arm off --only split --rb_split valid $LIM --out $DIR/${TAG}_${ARM}_valid.json || { echo "FAILED eval valid"; OK=0; }
python -W ignore ft/eval_twostep.py --model $OUT --arm off --only regard_gen $RL --out $DIR/${TAG}_${ARM}_regard.json || { echo "FAILED regard gen"; OK=0; }
python -W ignore ft/score_regard.py $DIR/${TAG}_${ARM}_regard.json || { echo "FAILED regard score"; OK=0; }
cp $OUT/train_args.json $DIR/${TAG}_${ARM}_train_args.json
if [ $OK = 1 ]; then rm -rf -- "$OUT"; echo "model deleted: $OUT"; else echo "model kept at $OUT"; fi
echo "== done $(date) ok=$OK"
