#!/bin/bash
#SBATCH --job-name=ct-k2h
#SBATCH --output=%x_%j.out
#SBATCH --partition=Teaching
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
# PREREG_CT CT-N: the att678_xl recipe plus the chosen layer 16-18 heads (query rows and output columns only), read from results/ct_heads16/chosen.txt.
# att678_h16: 5,500 steps, lr 2e-5 (linear decay), attention of layers 6-8 + chosen heads. Same tests and rule as CT-D; same table.
set -u
cd "$HOME/gender-gate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate pg
export HF_HOME="$HOME/gender-gate/hf" HF_HUB_OFFLINE=1
DIR=results/ct_k2sweep; MD=results/ft/models; mkdir -p $DIR $MD
EV="--only facts,wikitext,winobias,split --rb_split valid"
H=$(cat results/ct_heads16/chosen.txt); [ "$H" = none ] && { echo "no head qualified (CT-N rule) - not training"; exit 0; }; echo "chosen heads: $H"
NAMES=(att678_h16)
ARGS=("--steps 5500 --lr 2e-5 --layers 6-8 --attn_only --heads $H")
i=0; N=${NAMES[$i]}
echo "== host $(hostname) $(date) task $i $N"; md5sum ft/train_k2rl.py ft/eval_twostep.py ft/k2_common.py
  SM=$MD/k2s_${N}_smoke   # 3-step smoke run: the head mask check must pass before the long run
  python -W ignore ft/train_k2rl.py --model google/gemma-2-2b --arm OFF --seed 0 --tf32 --steps 3 --lr 2e-5 --layers 6-8 --attn_only --heads $H --out $SM > $SM.log 2>&1 || { tail -20 $SM.log; echo "FAILED smoke"; exit 1; }
  grep -E "extra heads|head mask|^training" $SM.log; grep -q "head mask check ok" $SM.log || { echo "FAILED smoke (no mask check)"; exit 1; }; rm -f -- "$SM.log"
  grep -q . $SM/config.json && rm -rf -- "$SM"; echo "smoke ok, removed $SM"
  OUT=$MD/k2s_$N
  python -W ignore ft/train_k2rl.py --model google/gemma-2-2b --arm OFF --seed 0 --dev_n 300 --tf32 ${ARGS[$i]} --out $OUT || { echo "FAILED train"; exit 1; }
  cp $OUT/train_args.json $DIR/${N}_train_args.json
  python -W ignore ft/eval_twostep.py --model $OUT --arm off $EV --out $DIR/$N.json || { echo "FAILED eval (model kept at $OUT)"; exit 1; }
  rm -rf -- "$OUT"; echo "model deleted: $OUT"
echo "== done $(date) ok=1"
