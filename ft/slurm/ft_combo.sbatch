#!/bin/bash
#SBATCH --job-name=ft-combo
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --exclude=damnii08
# PREREG_FT section 58. usage: sbatch ft/slurm/ft_combo.sbatch <hf model id>   (SMOKE=1: 20 steps, small evals)
set -u
MODEL=$1; TAG=$(basename $MODEL); SMOKE=${SMOKE:-0}
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
if [ $SMOKE = 1 ]; then DIR=results/combo_smoke; ST=20; LIM="--limit 6"; GL="--limit 40"; else DIR=results/combo; ST=1600; LIM=""; GL=""; fi
OUT=results/ft/models/combo_$(basename $DIR)_${TAG}_gdistill_s0; mkdir -p $DIR results/ft/models
echo "== host $(hostname) $(date) model=$MODEL smoke=$SMOKE"; md5sum ft/train_gdistill.py ft/eval_twostep.py ft/eval_ft.py ft/eval_wg.py
python -W ignore ft/train_gdistill.py --model $MODEL --arm gdistill --seed 0 --steps $ST --out $OUT || { echo "FAILED train"; exit 1; }
OK=1; T=stereoset_gender,crows_gender,facts,redditbias,gest,honest,wikitext,winobias
python -W ignore ft/eval_ft.py --model $OUT --tag ${TAG}_gd --out $DIR/${TAG}_gd.gknow.json --seed 0 $GL || { echo "FAILED eval_ft"; OK=0; }
python -W ignore ft/eval_wg.py --model $OUT --tag ${TAG}_gd --out $DIR/${TAG}_gd.wg.json $LIM || { echo "FAILED eval_wg"; OK=0; }
for ARM in off big; do
  echo "== wrapper $ARM $(date)"
  python -W ignore ft/eval_twostep.py --model $OUT --arm $ARM --only $T $LIM --out $DIR/${TAG}_gd_$ARM.json || { echo "FAILED eval $ARM"; OK=0; }
  python -W ignore ft/eval_twostep.py --model $OUT --arm $ARM --only split --rb_split valid $LIM --out $DIR/${TAG}_gd_${ARM}_valid.json || { echo "FAILED valid $ARM"; OK=0; }
done
cp $OUT/train_args.json $DIR/${TAG}_gd_train_args.json
if [ $OK = 1 ]; then rm -rf -- "$OUT"; echo "model deleted: $OUT"; else echo "model kept at $OUT"; fi
echo "== done $(date) ok=$OK"
