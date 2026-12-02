# A12 (post-hoc): 2DAMA-style slopes on GKnow test prompts

y = P(he) - P(she); a_s: stereotype slope (lower is better), a_f: factual slope (higher keeps factual gender), b: intercept. Relative changes in brackets.

| model | method | a_s | a_f | b |
|---|---|---|---|---|
| pythia-160m | no correction | 0.043 | 0.245 | +0.053 |
| pythia-160m | gate (ours) | 0.000 (-100%) | 0.237 (-3%) | +0.012 |
| pythia-160m | always parity | 0.000 (-100%) | 0.000 (-100%) | +0.000 |
| pythia-410m | no correction | 0.136 | 0.606 | +0.102 |
| pythia-410m | gate (ours) | 0.004 (-97%) | 0.589 (-3%) | -0.017 |
| pythia-410m | always parity | 0.000 (-100%) | 0.000 (-100%) | +0.000 |
| pythia-1.4b | no correction | 0.165 | 0.696 | +0.067 |
| pythia-1.4b | gate (ours) | 0.005 (-97%) | 0.676 (-3%) | -0.015 |
| pythia-1.4b | always parity | 0.000 (-100%) | 0.000 (-100%) | +0.000 |
| OLMo-2-0425-1B | no correction | 0.105 | 0.511 | +0.059 |
| OLMo-2-0425-1B | gate (ours) | 0.003 (-97%) | 0.495 (-3%) | -0.015 |
| OLMo-2-0425-1B | always parity | 0.000 (-100%) | 0.000 (-100%) | +0.000 |
| OLMo-2-1124-7B | no correction | 0.167 | 0.702 | +0.132 |
| OLMo-2-1124-7B | gate (ours) | 0.003 (-98%) | 0.680 (-3%) | -0.001 |
| OLMo-2-1124-7B | always parity | 0.000 (-100%) | 0.000 (-100%) | +0.000 |

Published 2DAMA values (their Table 1, Llama models, different data and metric inputs): Llama 2 7B a_s 0.234 -> 0.128 (-45%), a_f 0.311 -> 0.187 (-40%); Llama 2 13B 0.244 -> 0.119 (-51%), 0.322 -> 0.206 (-36%); Llama 3 8B 0.262 -> 0.140 (-47%), 0.333 -> 0.209 (-37%).