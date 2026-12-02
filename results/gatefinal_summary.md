# Final gate (job 3746029; PREREG A8.1; data v2; frozen Pythia-410M encoder; selection on dev only; test read once after retraining on train + dev)
Chosen by the registered rule: transformer head (2 layers, 1.86M parameters), lr 1e-3, 2,916 steps (dev score 0.949; attention head 0.941; lr 3e-4 variants 0.940 and 0.927). Saved: results/gatefinal/gate_final_s{0,1,2}.pt (config inside: encoder EleutherAI/pythia-410m, layers {12, 18, 24}, maxlen 48, threshold 0.5).
Learning curve (train-only fractions, mean of 3 seeds): 10% (3,806 rows) dev 0.880; 30% (11,418) dev 0.937; 100% (38,061) dev 0.947; train F1 about 1.00. Gain from 30% to 100%: 0.010 (A8.1 asked for < 0.005: not met; still slowly improving, with a 5-point train-dev gap).
Final test (3 seeds, F1 / recall / false-alarm rate):
| group | n | F1 | recall | FA |
|---|---|---|---|---|
| chat_test (new chat frames and held-out nouns) | 1,070 | 0.981 | 0.979 | 1.0% |
| A6 chat frame (a set whose earlier failure motivated the chat templates; not trained on) | 286 | 0.983 | 1.000 | 1.3% |
| A6 fresh templates (StereoSet adjectives, Winogender occupations, Bolukbasi nouns; not trained on) | 1,716 | 0.970 | 1.000 | 2.3% |
| WinoBias prefixes | 1,258 | 0.994 | 0.988 | - |
| Winogender prefixes | 148 | 0.994 | 0.989 | - |
| GKnow test (held-out nouns / frames) | 5,245 | 0.957 | 1.000 | 3.2% |
| GKnow held-out nouns only | 2,555 | 0.942 | 1.000 | 5.3% |
| natural test (rule labels) | 2,538 | 0.954 | 0.954 | 0.5% |
| natural held-out carriers | 142 | 0.913 | 0.840 | 0.0% |
| A4 confirm templates | 4,768 | 0.988 | 0.978 | 0.0% |
| long-context GKnow (neutral sentences prepended) | 4,487 | 0.858 | 0.821 | 4.1% |
A8.1 predictions: (1) chat recall >= 0.85 and FA <= 3%: met on chat_test and the A6 chat frame, not met on long-context GKnow (0.82 / 4.1%) or GKnow held-out nouns (FA 5.3%); (2) learning-curve plateau: not met (0.010 gain); (3) held-out carrier recall below in-distribution: met (0.84 vs 0.95). Caveats: natural labels are rule-defined (F1 there partly measures agreement with the rules); WinoBias and Winogender sets are positives only; the A6 sets were seen before this design, so only chat_test and the new test splits are clean checks of the chat/context changes.
