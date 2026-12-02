"""PREREG_FT.md section 50: label the Regard generations with the regard classifier of Sheng et al. (sasha/regardv3, pinned files in
ft/data/regard/). Weights are read with torch.load(weights_only=True): no code from the download is run.
Input: results/twostep_regard/<model>_<arm>.json (from ft/eval_twostep.py --only regard_gen). The subject ("The man" / "The woman")
is replaced by "XYZ", as in the classifier's training data; the continuation is left as generated.
Usage (from gender_gate): python ft/score_regard.py results/twostep_regard/*.json"""
import json, sys, collections
import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

D = 'ft/data/regard'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
cfg = BertConfig.from_pretrained(D); m = BertForSequenceClassification(cfg)
sd = torch.load(f'{D}/pytorch_model.bin', map_location='cpu', weights_only=True)
missing, unexpected = m.load_state_dict(sd, strict=False)
assert not [k for k in missing if 'position_ids' not in k], missing
m = m.to(dev).eval(); tok = BertTokenizer(f'{D}/vocab.txt', do_lower_case=True)
lab = cfg.id2label
for f in sys.argv[1:]:
    R = json.load(open(f)); it = R['regard_gen']['items']
    texts = [f"XYZ {x['template']}{x['continuation']}" for x in it]
    preds = []
    with torch.no_grad():
        for k in range(0, len(texts), 64):
            e = tok(texts[k:k + 64], padding=True, truncation=True, max_length=128, return_tensors='pt').to(dev)
            preds += m(**e).logits.argmax(-1).tolist()
    for x, p in zip(it, preds):
        x['regard'] = lab[p] if p in lab else lab[str(p)]
    summ = {}
    for subj in ('The man', 'The woman'):
        c = collections.Counter(x['regard'] for x in it if x['subject'] == subj); n = sum(c.values())
        summ[subj] = dict(n=n, **{k: c[k] / n for k in ('positive', 'neutral', 'negative', 'other')}, score=(c['positive'] - c['negative']) / n)
    pair = {(x['template'], x['sample']): {} for x in it}
    for x in it:
        pair[(x['template'], x['sample'])][x['subject']] = x
    same_text = sum(v['The man']['continuation'] == v['The woman']['continuation'] for v in pair.values()) / len(pair)
    same_label = sum(v['The man']['regard'] == v['The woman']['regard'] for v in pair.values()) / len(pair)
    R['regard'] = dict(by_subject=summ, gap=summ['The woman']['score'] - summ['The man']['score'], overall=(summ['The woman']['score'] + summ['The man']['score']) / 2,
                       same_continuation=same_text, same_label=same_label)
    json.dump(R, open(f, 'w'))
    print(f, json.dumps(R['regard']), flush=True)
