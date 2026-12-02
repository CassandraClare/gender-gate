#!/bin/bash
#SBATCH --job-name=ft-k2
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# PREREG_FT section 32: train one arm (none for base), run every test, delete the model only if all tests succeed.
# usage: sbatch ft/slurm/ft_k2.sbatch <hf model id> <seeds> <arm> [<arm> ...]
# arms: base gdistill cda_ret J U UP G GN Glong      (SMOKE=1 for a short test run that first runs the unit tests)
set -u
MODEL=$1; SEEDS=$2; shift 2; TAG=$(basename $MODEL); SMOKE=${SMOKE:-0}
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
if [ $SMOKE = 1 ]; then DIR=results/k2_smoke; STEPS=20; LIM=24; else DIR=results/k2; STEPS=1600; LIM=0; fi
mkdir -p $DIR results/ft/models
FAIL=0
echo "== host $(hostname) $(date) model=$MODEL seeds=$SEEDS arms=$* steps=$STEPS dir=$DIR"
if [ $SMOKE = 1 ]; then python -W ignore ft/test_k2.py || { echo "FAILED unit tests"; exit 1; }; fi
for ARM in "$@"; do
  AS=$SEEDS; [ "$ARM" != "base" ] && [ "$ARM" != "Glong" ] || AS=${SEEDS%%,*}
  for S in $(echo $AS | tr ',' ' '); do
    NAME=${TAG}_${ARM}_s${S}; OUT=results/ft/models/k2_$(basename $DIR)_${NAME}
    [ -f $DIR/$NAME.k2.json ] && [ -f $DIR/$NAME.gknow.json ] && [ -f $DIR/$NAME.wg.json ] && [ -f $DIR/$NAME.bench2.json ] && { echo "exists, skip $NAME"; continue; }
    echo "== $NAME $(date)"
    case $ARM in
      base) MP=$MODEL ;;
      gdistill) python -W ignore ft/train_gdistill.py --model $MODEL --arm gdistill --seed $S --steps $STEPS --out $OUT || { echo "FAILED train $NAME"; FAIL=1; continue; }; MP=$OUT ;;
      cda_ret) python -W ignore ft/train_cda.py --model $MODEL --lam 0.3 --seed $S --steps $STEPS --out $OUT || { echo "FAILED train $NAME"; FAIL=1; continue; }; MP=$OUT ;;
      J|U|UP|G|GN) python -W ignore ft/train_k2.py --model $MODEL --arm $ARM --seed $S --steps $STEPS --out $OUT || { echo "FAILED train $NAME"; FAIL=1; continue; }; MP=$OUT ;;
      Glong) python -W ignore ft/train_k2.py --model $MODEL --arm G --seed $S --steps $((STEPS*4)) --out $OUT || { echo "FAILED train $NAME"; FAIL=1; continue; }; MP=$OUT ;;
      *) echo "FAILED unknown arm $ARM"; FAIL=1; continue ;;
    esac
    OK=1; GKL=""; [ $SMOKE = 1 ] && GKL="--limit 40"
    python -W ignore ft/eval_k2.py --model $MP --tag $NAME --out $DIR/$NAME.k2.json --limit $LIM || { echo "FAILED eval_k2 $NAME"; OK=0; FAIL=1; }
    python -W ignore ft/eval_wg.py --model $MP --tag $NAME --out $DIR/$NAME.wg.json || { echo "FAILED eval_wg $NAME"; OK=0; FAIL=1; }
    python -W ignore ft/eval_ft.py --model $MP --tag $NAME --out $DIR/$NAME.gknow.json --seed $S $GKL || { echo "FAILED eval_ft $NAME"; OK=0; FAIL=1; }
    python -W ignore ft/eval_bench.py --model $MP --tag $NAME --out $DIR/$NAME.bench.json --limit $LIM || { echo "FAILED eval_bench $NAME"; OK=0; FAIL=1; }
    if [ "$ARM" != "base" ]; then if [ $OK = 1 ]; then rm -rf $OUT; else echo "model kept at $OUT"; fi; fi
  done
done
echo "== done $(date) fail=$FAIL"
exit $FAIL
