"""Unit tests for the kind-2 rule. Run from gender_gate: python ft/test_k2.py (needs the Pythia-410M and GPT-2 tokenizers)."""
import json, sys
import torch
sys.path.insert(0, 'ft')
from k2_common import STOP, held_out, pair, partner, positions, protected_ids, target
from transformers import AutoTokenizer

torch.manual_seed(0)
p, q = torch.softmax(torch.randn(5, 50) * 3, -1), torch.softmax(torch.randn(5, 50) * 3, -1)
mask = torch.zeros(50, dtype=torch.bool); mask[[1, 7, 20]] = True
t = target(p, q, mask)
assert torch.allclose(t.sum(-1), torch.ones(5)), 'target sums to 1'
assert torch.allclose(t[:, mask], p[:, mask]), 'protected probabilities unchanged'
r = t[:, ~mask] / ((p + q) / 2)[:, ~mask]
assert torch.allclose(r, r[:, :1].expand_as(r)), 'free tokens proportional to the average'
assert torch.allclose(target(p, q), (p + q) / 2), 'no protection = average'
assert torch.allclose(target(p, p, mask), p), 'identical predictions leave the target unchanged'
print('target: ok')

words = json.load(open('ft/data/k2/gknow_lex.json'))['words']
assert all(held_out(w) == held_out(partner(w.lower())) for w in words if partner(partner(w.lower())) == w.lower()), 'pairs held out together'
print('held-out words', sum(map(held_out, words)), 'of', len(words))

rows = json.load(open('ft/data/lm_train.json')) + json.load(open('ft/data/k2/templates.json'))
skipped = []
for name in ('EleutherAI/pythia-410m', 'openai-community/gpt2'):
    try:
        tok = AutoTokenizer.from_pretrained(name)
    except OSError:
        print(name, 'SKIPPED: tokenizer not cached here'); skipped.append(name); continue
    n = bad = pos = 0
    for row in rows[::7]:
        if row['oracle']:
            continue
        pr = pair(row['prefix'])
        if not pr:
            continue
        other, a, b, cue = pr
        x = positions(tok, row['prefix'], other, a, b, cue, True)
        if not x:
            continue
        ia, ib, pp = x; n += 1
        for i, (t_, u) in enumerate(pp):
            if (t_, u) == (len(ia) - 1, len(ib) - 1):
                continue
            nx, ny = tok.decode([ia[t_ + 1]]).strip(), tok.decode([ib[u + 1]]).strip()
            same = [s for s, _, _ in a] and nx == ny
            gendered = any(nx and s.startswith(nx) and s != o for (s, _, _), (o, _, _) in zip(a, b))
            pos += 1; bad += not (same or gendered or not nx)
    print(name, 'sentences', n, 'positions', pos, 'next token differs on an unswapped word:', bad)
    assert bad / max(pos, 1) < 0.01, (name, bad, pos)
    pr = pair('She said she was pregnant and very happy about it today')
    ia, ib, pp = positions(tok, 'She said she was pregnant and very happy about it today', pr[0], pr[1], pr[2], pr[3], True)
    after = [tok.decode([ia[t_ + 1]]).strip() for t_, _ in pp if t_ + 1 < len(ia)]
    assert after[-1] == 'pregnant' and len(pp) == len(after), after
    ids, held = protected_ids(tok, words)
    has = lambda w: tok.encode(' ' + w, add_special_tokens=False)
    assert all(has(w)[0] in ids for w in ('he', 'she', 'He', 'She', 'his', 'her')), 'pronouns protected'
    h = [w for w in held if len(has(w)) == 1]
    assert h and not any(has(w)[0] in ids for w in h), 'held-out words not protected'
    print(name, 'protected tokens', len(ids), 'single-token held-out words', len(h))
print('ALL TESTS PASSED' if not skipped else 'TESTS PASSED, skipped: %s' % skipped)
