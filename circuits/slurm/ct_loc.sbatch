#!/bin/bash
#SBATCH --job-name=ct-loc
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# PREREG_CT CT-E: locate the stereotype-specific layers with the circuit tracer, then train kind 2 only there (whole layers; MLPs only).
# Same training and tests as CT-D, so the results sit in the same table (results/ct_k2sweep).
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
PG=$HOME/miniconda3/envs/pg/bin/python; CT=$HOME/gender-gate/.ct_env/bin/python
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
DIR=results/ct_k2sweep; MD=results/ft/models; mkdir -p $DIR $MD results/ct_loc
md5sum circuits/locate_k2.py ft/train_k2rl.py ft/eval_twostep.py
echo "== host $(hostname) $(date)"
$CT -W ignore circuits/locate_k2.py --out results/ct_loc_smoke --smoke || { echo "FAILED locate smoke"; exit 1; }
$CT -W ignore circuits/locate_k2.py --out results/ct_loc || { echo "FAILED locate"; exit 1; }
LAY=$($PG -c "import json;print(json.load(open('results/ct_loc/layers.json'))['layers'])"); echo "== chosen layers $LAY"
EV="--only facts,wikitext,winobias,split --rb_split valid"
for N in loc locmlp; do
  X=""; [ $N = locmlp ] && X="--mlp_only"; OUT=$MD/k2s_$N
  echo "== train $N $(date)"
  $PG -W ignore ft/train_k2rl.py --model google/gemma-2-2b --arm OFF --seed 0 --dev_n 300 --tf32 --steps 1600 --lr 2e-5 --layers $LAY $X --out $OUT || { echo "FAILED train $N"; exit 1; }
  cp $OUT/train_args.json $DIR/${N}_train_args.json
  $PG -W ignore ft/eval_twostep.py --model $OUT --arm off $EV --out $DIR/$N.json || { echo "FAILED eval $N (model kept at $OUT)"; exit 1; }
  rm -rf -- "$OUT"; echo "model deleted: $OUT"
done
echo "== done $(date) ok=1"
