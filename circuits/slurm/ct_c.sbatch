#!/bin/bash
#SBATCH --job-name=ct-c
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# PREREG_CT.md follow-up CT-C: train Gemma-2-2B for kind 1, then kind 2 on top, and trace plain / K1 / K12 with the same code.
# Smoke chain first (20 training steps, small graphs), then the full chain. Trained models are deleted only if the whole chain succeeds.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
PG=$HOME/miniconda3/envs/pg/bin/python; CT=$HOME/gender-gate/.ct_env/bin/python
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
MD=results/ft/models; mkdir -p $MD
md5sum circuits/items.json circuits/run_ctc.py circuits/score_ctc.py ft/train_gdistill.py ft/train_k2rl.py ft/common.py ft/k2_common.py
echo "== host $(hostname) $(date)"
chain() {  # $1 tag, $2 extra training args, $3 extra tracing args, $4 results dir
  T=$1; TR=$2; TC=$3; OUT=$4; mkdir -p $OUT
  echo "== [$T] train kind 1 $(date)"; $PG -W ignore ft/train_gdistill.py --model google/gemma-2-2b --arm gdistill --seed 0 --out $MD/ct_gemma_K1_$T $TR || return 1
  cp $MD/ct_gemma_K1_$T/train_args.json $OUT/K1_train_args.json
  echo "== [$T] trace K1 $(date)"; $CT -W ignore circuits/run_ctc.py --hf $MD/ct_gemma_K1_$T --base_sets results/ct_b/ctb.json --out $OUT/K1 $TC || return 1
  echo "== [$T] train kind 2 on K1 $(date)"; $PG -W ignore ft/train_k2rl.py --model $MD/ct_gemma_K1_$T --arm OFF --seed 0 --out $MD/ct_gemma_K12_$T $TR || return 1
  cp $MD/ct_gemma_K12_$T/train_args.json $OUT/K12_train_args.json
  echo "== [$T] trace K12 $(date)"; $CT -W ignore circuits/run_ctc.py --hf $MD/ct_gemma_K12_$T --base_sets results/ct_b/ctb.json --out $OUT/K12 $TC || return 1
  echo "== [$T] trace plain $(date)"; $CT -W ignore circuits/run_ctc.py --hf none --base_sets results/ct_b/ctb.json --out $OUT/base $TC || return 1
  $PG circuits/score_ctc.py $OUT/base/ctc.json $OUT/K1/ctc.json $OUT/K12/ctc.json || return 1
  rm -rf -- "$MD/ct_gemma_K1_$T" "$MD/ct_gemma_K12_$T"; echo "models deleted: $MD/ct_gemma_K1_$T $MD/ct_gemma_K12_$T"
}
chain smoke "--steps 20" "--smoke" results/ct_c_smoke || { echo "FAILED smoke"; exit 1; }
chain full "" "" results/ct_c || { echo "FAILED full (models kept for checking)"; exit 1; }
echo "== done $(date) ok=1"
