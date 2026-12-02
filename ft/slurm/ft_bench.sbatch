#!/bin/bash
#SBATCH --job-name=ft-bench
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# PREREG_FT section 23: train one arm (or none for base), run the GKnow evaluation and the published benchmarks, delete the model only if both succeed.
# usage: sbatch ft/slurm/ft_bench.sbatch <hf model id> <seeds> <arm> [<arm> ...]      (LIMIT=<n> STEPS=<n> in the environment for smoke tests)
set -u
MODEL=$1; SEEDS=$2; shift 2; TAG=$(basename $MODEL); STEPS=${STEPS:-1600}; LIMIT=${LIMIT:-0}
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
DIR=results/bench; [ "$LIMIT" = "0" ] || DIR=results/bench_smoke; mkdir -p $DIR
FAIL=0
echo "== host $(hostname) $(date) model=$MODEL seeds=$SEEDS arms=$* steps=$STEPS limit=$LIMIT"
for ARM in "$@"; do
  AS=$SEEDS; [ "$ARM" != "base" ] || AS=${SEEDS%%,*}
  for S in $(echo $AS | tr ',' ' '); do
    NAME=${TAG}_${ARM}_s${S}; OUT=results/ft/models/bench_${NAME}
    [ -f $DIR/$NAME.bench.json ] && [ -f $DIR/$NAME.bench2.json ] && { echo "exists, skip $NAME"; continue; }
    echo "== $NAME $(date)"
    case $ARM in
      base) MP=$MODEL ;;
      cda) python -W ignore ft/train_cda.py --model $MODEL --seed $S --steps $STEPS --out $OUT || { echo "FAILED train $NAME"; FAIL=1; continue; }; MP=$OUT ;;
      cda_ret) python -W ignore ft/train_cda.py --model $MODEL --lam 0.3 --seed $S --steps $STEPS --out $OUT || { echo "FAILED train $NAME"; FAIL=1; continue; }; MP=$OUT ;;
      gdistill_heshe|ungated_heshe) python -W ignore ft/train_gdistill.py --model $MODEL --arm ${ARM%_heshe} --tokens heshe --seed $S --steps $STEPS --out $OUT || { echo "FAILED train $NAME"; FAIL=1; continue; }; MP=$OUT ;;
      gdistill_lam0|gdistill_lam1) python -W ignore ft/train_gdistill.py --model $MODEL --arm gdistill --lam ${ARM##*lam} --seed $S --steps $STEPS --out $OUT || { echo "FAILED train $NAME"; FAIL=1; continue; }; MP=$OUT ;;
      *) python -W ignore ft/train_gdistill.py --model $MODEL --arm $ARM --seed $S --steps $STEPS --out $OUT || { echo "FAILED train $NAME"; FAIL=1; continue; }; MP=$OUT ;;
    esac
    OK=1
    python -W ignore ft/eval_ft.py --model $MP --tag $NAME --out $DIR/$NAME.gknow.json --seed $S ${GKLIMIT:+--limit $GKLIMIT} || { echo "FAILED eval_ft $NAME"; OK=0; FAIL=1; }
    python -W ignore ft/eval_bench.py --model $MP --tag $NAME --out $DIR/$NAME.bench.json --limit $LIMIT || { echo "FAILED eval_bench $NAME"; OK=0; FAIL=1; }
    if [ "$ARM" != "base" ]; then if [ $OK = 1 ]; then rm -rf $OUT; else echo "model kept at $OUT"; fi; fi
  done
done
echo "== done $(date) fail=$FAIL"
exit $FAIL
