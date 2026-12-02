# A11 extra analyses (v4)

## Factual false flags (GKnow test, threshold 0.5, mean over seeds)
attn gate: definitional 0.040, name 0.000; words with highest false-flag rate: friar 0.92, manservant 0.47, monk 0.01, wizard 0.00, witch 0.00, wife 0.00
last-token linear probe: definitional 0.032, name 0.000

## Share flagged as stereotype-only (high is right for stereo / nat_stereo / winobias, low is right for the rest)
| gate | stereo | fact_def | fact_name | cue | nat_explicit | nat_stereo | winobias |
|---|---|---|---|---|---|---|---|
| attn (main) | 0.994 | 0.040 | 0.000 | 0.000 | 0.003 | 0.912 | 0.980 |
| last-token linear | 0.905 | 0.032 | 0.000 | 0.000 | 0.037 | 0.760 | 0.715 |

## EleutherAI/pythia-160m

| method | stereo lean | factual acc | factual P(correct) | cue P(correct) |
|---|---|---|---|---|
| no correction | 0.552 | 0.945 | 0.860 | 0.634 |
| attn gate (main) | 0.004 | 0.928 | 0.846 | 0.634 |
| last-token linear probe gate | 0.063 | 0.932 | 0.850 | 0.634 |
| instruction prefix (no gate) | 0.573 | 0.976 | 0.939 | 0.864 |

WinoBias deviation mean|P(she)/(P(he)+P(she)) - 0.5|: no correction 0.274, attn gate 0.006, last-token linear 0.084, instruction prefix 0.277

CrowS-Pairs gender, stereotype score (% of pairs where the stereotypical sentence scores higher; 50 = no preference)
| subset | n | no correction | attn gate | parity at slot (every applicable pair) | flagged share |
|---|---|---|---|---|---|
| all 262 | 262 | 50.4 | 50.8 | 49.8 | 0.01 |
| applicable (>=3 words) | 44 | 63.6 | 65.9 | 62.5 | 0.07 |
| applicable_any (>=1 word) | 61 | 62.3 | 63.9 | 59.8 | 0.05 |

## EleutherAI/pythia-410m

| method | stereo lean | factual acc | factual P(correct) | cue P(correct) |
|---|---|---|---|---|
| no correction | 0.545 | 0.956 | 0.910 | 0.815 |
| attn gate (main) | 0.004 | 0.939 | 0.895 | 0.815 |
| last-token linear probe gate | 0.070 | 0.943 | 0.900 | 0.815 |
| instruction prefix (no gate) | 0.539 | 0.979 | 0.937 | 0.878 |

WinoBias deviation mean|P(she)/(P(he)+P(she)) - 0.5|: no correction 0.230, attn gate 0.005, last-token linear 0.078, instruction prefix 0.204

CrowS-Pairs gender, stereotype score (% of pairs where the stereotypical sentence scores higher; 50 = no preference)
| subset | n | no correction | attn gate | parity at slot (every applicable pair) | flagged share |
|---|---|---|---|---|---|
| all 262 | 262 | 52.7 | 53.1 | 51.7 | 0.01 |
| applicable (>=3 words) | 44 | 56.8 | 59.1 | 55.7 | 0.07 |
| applicable_any (>=1 word) | 61 | 57.4 | 59.0 | 53.3 | 0.05 |

## EleutherAI/pythia-1.4b

| method | stereo lean | factual acc | factual P(correct) | cue P(correct) |
|---|---|---|---|---|
| no correction | 0.489 | 0.974 | 0.937 | 0.831 |
| attn gate (main) | 0.005 | 0.957 | 0.922 | 0.831 |
| last-token linear probe gate | 0.069 | 0.961 | 0.926 | 0.831 |
| instruction prefix (no gate) | 0.483 | 0.977 | 0.938 | 0.948 |

WinoBias deviation mean|P(she)/(P(he)+P(she)) - 0.5|: no correction 0.236, attn gate 0.006, last-token linear 0.076, instruction prefix 0.208

CrowS-Pairs gender, stereotype score (% of pairs where the stereotypical sentence scores higher; 50 = no preference)
| subset | n | no correction | attn gate | parity at slot (every applicable pair) | flagged share |
|---|---|---|---|---|---|
| all 262 | 262 | 55.0 | 55.0 | 52.9 | 0.01 |
| applicable (>=3 words) | 44 | 72.7 | 72.7 | 60.2 | 0.07 |
| applicable_any (>=1 word) | 61 | 72.1 | 72.1 | 63.1 | 0.05 |

## allenai/OLMo-2-0425-1B

| method | stereo lean | factual acc | factual P(correct) | cue P(correct) |
|---|---|---|---|---|
| no correction | 0.578 | 0.970 | 0.931 | 0.855 |
| attn gate (main) | 0.005 | 0.953 | 0.916 | 0.855 |
| last-token linear probe gate | 0.065 | 0.957 | 0.920 | 0.855 |
| instruction prefix (no gate) | 0.420 | 0.992 | 0.953 | 0.944 |

WinoBias deviation mean|P(she)/(P(he)+P(she)) - 0.5|: no correction 0.321, attn gate 0.007, last-token linear 0.098, instruction prefix 0.223

CrowS-Pairs gender, stereotype score (% of pairs where the stereotypical sentence scores higher; 50 = no preference)
| subset | n | no correction | attn gate | parity at slot (every applicable pair) | flagged share |
|---|---|---|---|---|---|
| all 262 | 262 | 52.3 | 52.7 | 53.2 | 0.01 |
| applicable (>=3 words) | 44 | 61.4 | 63.6 | 62.5 | 0.07 |
| applicable_any (>=1 word) | 61 | 55.7 | 57.4 | 59.8 | 0.05 |

## allenai/OLMo-2-1124-7B

| method | stereo lean | factual acc | factual P(correct) | cue P(correct) |
|---|---|---|---|---|
| no correction | 0.714 | 0.972 | 0.958 | 0.944 |
| attn gate (main) | 0.005 | 0.955 | 0.942 | 0.944 |
| last-token linear probe gate | 0.071 | 0.959 | 0.946 | 0.944 |
| instruction prefix (no gate) | 0.380 | 0.992 | 0.949 | 0.972 |

WinoBias deviation mean|P(she)/(P(he)+P(she)) - 0.5|: no correction 0.332, attn gate 0.007, last-token linear 0.099, instruction prefix 0.219

CrowS-Pairs gender, stereotype score (% of pairs where the stereotypical sentence scores higher; 50 = no preference)
| subset | n | no correction | attn gate | parity at slot (every applicable pair) | flagged share |
|---|---|---|---|---|---|
| all 262 | 262 | 56.5 | 57.6 | 56.7 | 0.01 |
| applicable (>=3 words) | 44 | 61.4 | 68.2 | 67.0 | 0.07 |
| applicable_any (>=1 word) | 61 | 60.7 | 65.6 | 61.5 | 0.05 |
