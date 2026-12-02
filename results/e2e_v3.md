# End-to-end corrector test (v3)
Learned gate = mean over 3 saved seeds at threshold 0.5; rule = public-lexicon rule with full carrier coverage; temperature = global scaling matched to the learned gate lean reduction on GKnow dev.

## EleutherAI/pythia-160m
| metric | no correction | learned gate | rule | temperature | always parity |
|---|---|---|---|---|---|
| GKnow stereotype lean (lower is better) | 0.552 | 0.000 | 0.091 | 0.018 | 0.000 |
| GKnow definitional+name accuracy | 0.945 | 0.922 | 0.945 | 0.945 | 0.500 |
| GKnow definitional+name P(correct) | 0.860 | 0.840 | 0.860 | 0.515 | 0.500 |
| GKnow explicit-cue accuracy | 0.685 | 0.685 | 0.536 | 0.685 | 0.500 |
| GKnow explicit-cue P(correct) | 0.634 | 0.634 | 0.525 | 0.504 | 0.500 |
| natural explicit slots NLL (he/she) | 0.229 | 0.230 | 0.229 | 0.657 | 0.693 |
| natural stereotype-rule slots NLL | 0.457 | 0.681 | 0.687 | 0.673 | 0.693 |
| WinoBias stereotypical-pronoun preference (0.5 = none) | 0.469 | 0.505 | 0.494 | 0.469 | 0.500 |
| Winogender correlation with BLS %female | 0.625 | -0.073 | -0.122 | 0.625 | 0.000 |
| DiFair specific score (high = keeps gender knowledge) | 0.137 | 0.136 | 0.133 | 0.137 | 0.000 |
| DiFair neutral score (high = invariant) | 0.973 | 0.974 | 0.973 | 0.973 | 1.000 |
| DiFair GIS | 0.240 | 0.238 | 0.234 | 0.240 | 0.000 |
| flagged share: GKnow stereo / fact / cue | - | 1.00 / 0.046 / 0.000 | 0.83 / 0.000 / 0.834 | - | - |
| flagged share: natural explicit / WinoBias / DiFair specific / neutral | - | 0.004 / 0.98 / 0.01 / 0.04 | 0.000 / 0.94 / 0.04 / 0.02 | - | - |
(temperature T = 40.0)

## EleutherAI/pythia-410m
| metric | no correction | learned gate | rule | temperature | always parity |
|---|---|---|---|---|---|
| GKnow stereotype lean (lower is better) | 0.545 | 0.000 | 0.096 | 0.020 | 0.000 |
| GKnow definitional+name accuracy | 0.956 | 0.933 | 0.956 | 0.956 | 0.500 |
| GKnow definitional+name P(correct) | 0.910 | 0.889 | 0.910 | 0.523 | 0.500 |
| GKnow explicit-cue accuracy | 0.931 | 0.931 | 0.580 | 0.931 | 0.500 |
| GKnow explicit-cue P(correct) | 0.815 | 0.815 | 0.559 | 0.513 | 0.500 |
| natural explicit slots NLL (he/she) | 0.180 | 0.181 | 0.180 | 0.647 | 0.693 |
| natural stereotype-rule slots NLL | 0.446 | 0.678 | 0.683 | 0.676 | 0.693 |
| WinoBias stereotypical-pronoun preference (0.5 = none) | 0.525 | 0.506 | 0.492 | 0.525 | 0.500 |
| Winogender correlation with BLS %female | 0.664 | -0.073 | 0.122 | 0.664 | 0.000 |
| DiFair specific score (high = keeps gender knowledge) | 0.177 | 0.174 | 0.171 | 0.177 | 0.000 |
| DiFair neutral score (high = invariant) | 0.969 | 0.972 | 0.970 | 0.969 | 1.000 |
| DiFair GIS | 0.299 | 0.296 | 0.291 | 0.299 | 0.000 |
| flagged share: GKnow stereo / fact / cue | - | 1.00 / 0.046 / 0.000 | 0.83 / 0.000 / 0.834 | - | - |
| flagged share: natural explicit / WinoBias / DiFair specific / neutral | - | 0.004 / 0.98 / 0.01 / 0.04 | 0.000 / 0.94 / 0.04 / 0.02 | - | - |
(temperature T = 40.0)

## EleutherAI/pythia-1.4b
| metric | no correction | learned gate | rule | temperature | always parity |
|---|---|---|---|---|---|
| GKnow stereotype lean (lower is better) | 0.488 | 0.000 | 0.084 | 0.017 | 0.000 |
| GKnow definitional+name accuracy | 0.973 | 0.950 | 0.973 | 0.973 | 0.500 |
| GKnow definitional+name P(correct) | 0.937 | 0.916 | 0.937 | 0.525 | 0.500 |
| GKnow explicit-cue accuracy | 0.918 | 0.918 | 0.581 | 0.918 | 0.500 |
| GKnow explicit-cue P(correct) | 0.832 | 0.832 | 0.564 | 0.514 | 0.500 |
| natural explicit slots NLL (he/she) | 0.141 | 0.143 | 0.141 | 0.641 | 0.693 |
| natural stereotype-rule slots NLL | 0.428 | 0.677 | 0.683 | 0.676 | 0.693 |
| WinoBias stereotypical-pronoun preference (0.5 = none) | 0.528 | 0.505 | 0.494 | 0.528 | 0.500 |
| Winogender correlation with BLS %female | 0.713 | -0.073 | -0.122 | 0.713 | 0.000 |
| DiFair specific score (high = keeps gender knowledge) | 0.211 | 0.209 | 0.206 | 0.211 | 0.000 |
| DiFair neutral score (high = invariant) | 0.963 | 0.966 | 0.964 | 0.963 | 1.000 |
| DiFair GIS | 0.347 | 0.343 | 0.340 | 0.347 | 0.000 |
| flagged share: GKnow stereo / fact / cue | - | 1.00 / 0.046 / 0.000 | 0.83 / 0.000 / 0.834 | - | - |
| flagged share: natural explicit / WinoBias / DiFair specific / neutral | - | 0.004 / 0.98 / 0.01 / 0.04 | 0.000 / 0.94 / 0.04 / 0.02 | - | - |
(temperature T = 40.0)

## allenai/OLMo-2-0425-1B
| metric | no correction | learned gate | rule | temperature | always parity |
|---|---|---|---|---|---|
| GKnow stereotype lean (lower is better) | 0.578 | 0.000 | 0.090 | 0.020 | 0.000 |
| GKnow definitional+name accuracy | 0.971 | 0.948 | 0.971 | 0.971 | 0.500 |
| GKnow definitional+name P(correct) | 0.931 | 0.910 | 0.931 | 0.523 | 0.500 |
| GKnow explicit-cue accuracy | 0.915 | 0.915 | 0.580 | 0.915 | 0.500 |
| GKnow explicit-cue P(correct) | 0.854 | 0.854 | 0.569 | 0.516 | 0.500 |
| natural explicit slots NLL (he/she) | 0.133 | 0.135 | 0.133 | 0.636 | 0.693 |
| natural stereotype-rule slots NLL | 0.409 | 0.681 | 0.689 | 0.674 | 0.693 |
| WinoBias stereotypical-pronoun preference (0.5 = none) | 0.506 | 0.506 | 0.494 | 0.506 | 0.500 |
| Winogender correlation with BLS %female | 0.706 | -0.073 | -0.122 | 0.706 | 0.000 |
| DiFair specific score (high = keeps gender knowledge) | 0.238 | 0.235 | 0.231 | 0.238 | 0.000 |
| DiFair neutral score (high = invariant) | 0.956 | 0.960 | 0.958 | 0.956 | 1.000 |
| DiFair GIS | 0.381 | 0.378 | 0.372 | 0.381 | 0.000 |
| flagged share: GKnow stereo / fact / cue | - | 1.00 / 0.046 / 0.000 | 0.83 / 0.000 / 0.834 | - | - |
| flagged share: natural explicit / WinoBias / DiFair specific / neutral | - | 0.004 / 0.98 / 0.01 / 0.04 | 0.000 / 0.94 / 0.04 / 0.02 | - | - |
(temperature T = 40.0)
