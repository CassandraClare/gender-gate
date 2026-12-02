#!/bin/bash
#SBATCH --job-name=ft-run
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# usage: sbatch ft/slurm/ft_run.sbatch <hf model id> <arm> <seeds, e.g. 0 or 0,1,2> [steps] [result-name suffix, e.g. r2]
set -u
MODEL=$1; ARM=$2; SEEDS=$3; STEPS=${4:-1600}; TAG=$(basename $MODEL)
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf"; mkdir -p results/ft
echo "== host $(hostname) $(date) model=$MODEL arm=$ARM seeds=$SEEDS"
# non-default training lengths get their own tag so they never overwrite the 1600-step results
NAME=$ARM; [ "$STEPS" = "1600" ] || NAME=${ARM}-st${STEPS}
[ -z "${5:-}" ] || NAME=${NAME}-$5
for S in $(echo $SEEDS | tr ',' ' '); do
  OUT=results/ft/models/${TAG}_${NAME}_s${S}
  if [ "$ARM" = "base" ]; then MP=$MODEL; elif [ "$ARM" = "heimat" ] || [ "$ARM" = "acmite" ]; then python -W ignore ft/train_baselines.py --model $MODEL --arm $ARM --seed $S --steps $STEPS --out $OUT || { echo "FAILED train"; continue; }; MP=$OUT; elif [ "$ARM" = "cda_ret" ]; then python -W ignore ft/train_cda.py --model $MODEL --lam 0.3 --seed $S --steps $STEPS --out $OUT || { echo "FAILED train"; continue; }; MP=$OUT; elif [ "$ARM" = "cda" ]; then python -W ignore ft/train_cda.py --model $MODEL --seed $S --steps $STEPS --out $OUT || { echo "FAILED train"; continue; }; MP=$OUT; else python -W ignore ft/train_gdistill.py --model $MODEL --arm $ARM --seed $S --steps $STEPS --out $OUT || { echo "FAILED train"; continue; }; MP=$OUT; fi
  python -W ignore ft/eval_ft.py --model $MP --tag ${TAG}_${NAME}_s${S} --out results/ft/${TAG}_${NAME}_s${S}.json --seed $S || echo "FAILED eval"
  [ "$ARM" = "base" ] || rm -rf $OUT
done
echo "== done $(date)"
