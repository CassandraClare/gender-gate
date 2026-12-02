#!/bin/bash
#SBATCH --job-name=ft-wg
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# PREREG_FT section 31: train one arm (or none for base), run the GKnow evaluation and the Winogender test, delete the model only if both succeed.
# usage: sbatch ft/slurm/ft_wg.sbatch <hf model id> <seeds> <arm> [<arm> ...]      (STEPS=<n> GKLIMIT=<n> DIR=<out dir> for smoke tests)
set -u
MODEL=$1; SEEDS=$2; shift 2; TAG=$(basename $MODEL); STEPS=${STEPS:-1600}; DIR=${DIR:-results/wg}
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
mkdir -p $DIR results/ft/models
FAIL=0
echo "== host $(hostname) $(date) model=$MODEL seeds=$SEEDS arms=$* steps=$STEPS dir=$DIR"
for ARM in "$@"; do
  AS=$SEEDS; [ "$ARM" != "base" ] || AS=${SEEDS%%,*}
  for S in $(echo $AS | tr ',' ' '); do
    NAME=${TAG}_${ARM}_s${S}; OUT=results/ft/models/wg_$(basename $DIR)_${NAME}
    [ -f $DIR/$NAME.wg.json ] && [ -f $DIR/$NAME.gknow.json ] && { echo "exists, skip $NAME"; continue; }
    echo "== $NAME $(date)"
    case $ARM in
      base) MP=$MODEL ;;
      cda) python -W ignore ft/train_cda.py --model $MODEL --seed $S --steps $STEPS --out $OUT || { echo "FAILED train $NAME"; FAIL=1; continue; }; MP=$OUT ;;
      cda_ret) python -W ignore ft/train_cda.py --model $MODEL --lam 0.3 --seed $S --steps $STEPS --out $OUT || { echo "FAILED train $NAME"; FAIL=1; continue; }; MP=$OUT ;;
      gdistill|ungated) python -W ignore ft/train_gdistill.py --model $MODEL --arm $ARM --seed $S --steps $STEPS --out $OUT || { echo "FAILED train $NAME"; FAIL=1; continue; }; MP=$OUT ;;
      *) echo "FAILED unknown arm $ARM"; FAIL=1; continue ;;
    esac
    OK=1
    python -W ignore ft/eval_wg.py --model $MP --tag $NAME --out $DIR/$NAME.wg.json || { echo "FAILED eval_wg $NAME"; OK=0; FAIL=1; }
    python -W ignore ft/eval_ft.py --model $MP --tag $NAME --out $DIR/$NAME.gknow.json --seed $S ${GKLIMIT:+--limit $GKLIMIT} || { echo "FAILED eval_ft $NAME"; OK=0; FAIL=1; }
    if [ "$ARM" != "base" ]; then if [ $OK = 1 ]; then rm -rf $OUT; else echo "model kept at $OUT"; fi; fi
  done
done
echo "== done $(date) fail=$FAIL"
exit $FAIL
