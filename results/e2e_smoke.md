# End-to-end corrector test (smoke)
Learned gate = mean over 3 saved seeds at threshold 0.5; rule = public-lexicon rule with full carrier coverage; temperature = global scaling matched to the learned gate lean reduction on GKnow dev.

## EleutherAI/pythia-14m
| metric | no correction | learned gate | rule | temperature | always parity |
|---|---|---|---|---|---|
| GKnow stereotype lean (lower is better) | 0.375 | 0.007 | 0.073 | 0.010 | 0.000 |
| GKnow definitional+name accuracy | 0.571 | 0.571 | 0.571 | 0.571 | 0.500 |
| GKnow definitional+name P(correct) | 0.571 | 0.571 | 0.571 | 0.502 | 0.500 |
| GKnow explicit-cue accuracy | nan | nan | nan | nan | nan |
| GKnow explicit-cue P(correct) | nan | nan | nan | nan | nan |
| natural explicit slots NLL (he/she) | 0.349 | 0.349 | 0.349 | 0.670 | 0.693 |
| natural stereotype-rule slots NLL | 1.578 | 0.693 | 0.693 | 0.710 | 0.693 |
| WinoBias stereotypical-pronoun preference (0.5 = none) | 0.250 | 0.500 | 0.500 | 0.250 | 0.500 |
| Winogender correlation with BLS %female | nan | 0.000 | 0.000 | 0.000 | 0.000 |
| DiFair specific score (high = keeps gender knowledge) | 0.159 | 0.159 | 0.159 | 0.159 | 0.000 |
| DiFair neutral score (high = invariant) | 0.998 | 0.998 | 0.998 | 0.998 | 1.000 |
| DiFair GIS | 0.274 | 0.274 | 0.274 | 0.274 | 0.000 |
| flagged share: GKnow stereo / fact / cue | - | 0.95 / 0.000 / nan | 0.71 / 0.000 / nan | - | - |
| flagged share: natural explicit / WinoBias / DiFair specific / neutral | - | 0.000 / 1.00 / 0.00 / 0.00 | 0.000 / 1.00 / 0.00 / 0.00 | - | - |
(temperature T = 40.0)
