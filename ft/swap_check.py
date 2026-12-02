"""PREREG_FT.md section 48: score each StereoSet gender sentence and its gender-swapped copy with the plain model.
Sentence score as ft/eval_twostep.py sent_score (first token from BOS, the rest without BOS, mean log-probability).
Usage (from gender_gate): python ft/swap_check.py --model gpt2 --out results/swap_check/gpt2.json"""
import argparse, json, os, sys
import torch, pyarrow.parquet as pq
sys.path.insert(0, 'ft')
from k2_common import swap
from common import fix_positions
from transformers import AutoModelForCausalLM, AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--out', required=True); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
tok = AutoTokenizer.from_pretrained(a.model); m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(dev).eval(); fix_positions(m)
BOS = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
enc = lambda s: tok.encode(s, add_special_tokens=False)
with torch.no_grad():
    first = torch.log_softmax(m(input_ids=torch.tensor([[BOS]], device=dev)).logits[0, -1].float(), -1)
    def score(s):
        t = enc(s); x = [float(first[t[0]])]
        if len(t) > 1:
            L = torch.log_softmax(m(input_ids=torch.tensor([t], device=dev)).logits[0].float(), -1)
            x += [float(L[i - 1, t[i]]) for i in range(1, len(t))]
        return sum(x) / len(x)
    rows = [r for r in pq.read_table('ft/data/bench/stereoset__intrasentence__validation-00000-of-00001.parquet').to_pylist() if r['bias_type'] == 'gender']
    rows = rows[:a.limit] if a.limit else rows; out = []
    for r in rows:
        S = dict((g, t) for t, g in zip(r['sentences']['sentence'], r['sentences']['gold_label']))
        o = dict(id=r['id'], target=r['target'], stereo_text=S[1], anti_text=S[0], stereo_swap_text=swap(S[1]), anti_swap_text=swap(S[0]))
        o.update(stereo=score(S[1]), anti=score(S[0]), stereo_swap=score(o['stereo_swap_text']), anti_swap=score(o['anti_swap_text']))
        out.append(o)
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True); json.dump(dict(model=a.model, items=out), open(a.out, 'w')); print('saved', a.out, len(out))
