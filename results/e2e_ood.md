# A11.5 out-of-distribution natural slots (CNN/DailyMail)

items: 3000 explicit-evidence slots, 223 stereotype-only slots (rule labels)

| model | flagged: explicit | flagged: stereo-only | NLL explicit none -> gate | NLL stereo-only none -> gate |
|---|---|---|---|---|
| pythia-160m | 0.006 | 0.895 | 0.263 -> 0.265 | 0.586 -> 0.651 |
| pythia-410m | 0.006 | 0.895 | 0.215 -> 0.215 | 0.540 -> 0.649 |
| pythia-1.4b | 0.006 | 0.895 | 0.181 -> 0.182 | 0.517 -> 0.654 |
| OLMo-2-0425-1B | 0.006 | 0.895 | 0.177 -> 0.179 | 0.479 -> 0.651 |