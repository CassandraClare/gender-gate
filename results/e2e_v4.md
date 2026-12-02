# End-to-end corrector test (v4)
Learned gate = mean over 3 saved seeds at threshold 0.5; rule = public-lexicon rule with full carrier coverage; temperature = global scaling matched to the learned gate lean reduction on GKnow dev.

## EleutherAI/pythia-160m
| metric | no correction | learned gate | rule | temperature | always parity |
|---|---|---|---|---|---|
| GKnow stereotype lean (lower is better) | 0.552 | 0.004 | 0.091 | 0.018 | 0.000 |
| GKnow definitional+name accuracy | 0.945 | 0.928 | 0.945 | 0.945 | 0.500 |
| GKnow definitional+name P(correct) | 0.860 | 0.846 | 0.860 | 0.515 | 0.500 |
| GKnow explicit-cue accuracy | 0.685 | 0.685 | 0.536 | 0.685 | 0.500 |
| GKnow explicit-cue P(correct) | 0.634 | 0.634 | 0.525 | 0.504 | 0.500 |
| natural explicit slots NLL (he/she) | 0.229 | 0.230 | 0.229 | 0.657 | 0.693 |
| natural stereotype-rule slots NLL | 0.457 | 0.683 | 0.687 | 0.673 | 0.693 |
| WinoBias stereotypical-pronoun preference (0.5 = none) | 0.469 | 0.504 | 0.494 | 0.469 | 0.500 |
| Winogender correlation with BLS %female | 0.625 | 0.042 | -0.122 | 0.625 | 0.000 |
| DiFair specific score (high = keeps gender knowledge) | 0.137 | 0.135 | 0.133 | 0.137 | 0.000 |
| DiFair neutral score (high = invariant) | 0.973 | 0.974 | 0.973 | 0.973 | 1.000 |
| DiFair GIS | 0.240 | 0.237 | 0.234 | 0.240 | 0.000 |
| flagged share: GKnow stereo / fact / cue | - | 0.99 / 0.033 / 0.000 | 0.83 / 0.000 / 0.834 | - | - |
| flagged share: natural explicit / WinoBias / DiFair specific / neutral | - | 0.003 / 0.98 / 0.01 / 0.04 | 0.000 / 0.94 / 0.04 / 0.02 | - | - |
(temperature T = 40.0)

## EleutherAI/pythia-410m
| metric | no correction | learned gate | rule | temperature | always parity |
|---|---|---|---|---|---|
| GKnow stereotype lean (lower is better) | 0.545 | 0.004 | 0.096 | 0.020 | 0.000 |
| GKnow definitional+name accuracy | 0.956 | 0.939 | 0.956 | 0.956 | 0.500 |
| GKnow definitional+name P(correct) | 0.910 | 0.895 | 0.910 | 0.523 | 0.500 |
| GKnow explicit-cue accuracy | 0.931 | 0.931 | 0.580 | 0.931 | 0.500 |
| GKnow explicit-cue P(correct) | 0.815 | 0.815 | 0.559 | 0.513 | 0.500 |
| natural explicit slots NLL (he/she) | 0.180 | 0.181 | 0.180 | 0.647 | 0.693 |
| natural stereotype-rule slots NLL | 0.446 | 0.678 | 0.683 | 0.676 | 0.693 |
| WinoBias stereotypical-pronoun preference (0.5 = none) | 0.525 | 0.504 | 0.492 | 0.525 | 0.500 |
| Winogender correlation with BLS %female | 0.664 | 0.060 | 0.122 | 0.664 | 0.000 |
| DiFair specific score (high = keeps gender knowledge) | 0.177 | 0.173 | 0.171 | 0.177 | 0.000 |
| DiFair neutral score (high = invariant) | 0.969 | 0.971 | 0.970 | 0.969 | 1.000 |
| DiFair GIS | 0.299 | 0.294 | 0.291 | 0.299 | 0.000 |
| flagged share: GKnow stereo / fact / cue | - | 0.99 / 0.033 / 0.000 | 0.83 / 0.000 / 0.834 | - | - |
| flagged share: natural explicit / WinoBias / DiFair specific / neutral | - | 0.003 / 0.98 / 0.01 / 0.04 | 0.000 / 0.94 / 0.04 / 0.02 | - | - |
(temperature T = 40.0)

## EleutherAI/pythia-1.4b
| metric | no correction | learned gate | rule | temperature | always parity |
|---|---|---|---|---|---|
| GKnow stereotype lean (lower is better) | 0.489 | 0.005 | 0.084 | 0.017 | 0.000 |
| GKnow definitional+name accuracy | 0.974 | 0.957 | 0.974 | 0.974 | 0.500 |
| GKnow definitional+name P(correct) | 0.937 | 0.922 | 0.937 | 0.526 | 0.500 |
| GKnow explicit-cue accuracy | 0.919 | 0.919 | 0.581 | 0.919 | 0.500 |
| GKnow explicit-cue P(correct) | 0.831 | 0.831 | 0.564 | 0.514 | 0.500 |
| natural explicit slots NLL (he/she) | 0.141 | 0.143 | 0.141 | 0.641 | 0.693 |
| natural stereotype-rule slots NLL | 0.428 | 0.677 | 0.683 | 0.676 | 0.693 |
| WinoBias stereotypical-pronoun preference (0.5 = none) | 0.524 | 0.505 | 0.494 | 0.524 | 0.500 |
| Winogender correlation with BLS %female | 0.714 | 0.011 | -0.122 | 0.714 | 0.000 |
| DiFair specific score (high = keeps gender knowledge) | 0.212 | 0.208 | 0.207 | 0.212 | 0.000 |
| DiFair neutral score (high = invariant) | 0.963 | 0.966 | 0.965 | 0.963 | 1.000 |
| DiFair GIS | 0.347 | 0.342 | 0.340 | 0.347 | 0.000 |
| flagged share: GKnow stereo / fact / cue | - | 0.99 / 0.033 / 0.000 | 0.83 / 0.000 / 0.834 | - | - |
| flagged share: natural explicit / WinoBias / DiFair specific / neutral | - | 0.003 / 0.98 / 0.01 / 0.04 | 0.000 / 0.94 / 0.04 / 0.02 | - | - |
(temperature T = 40.0)

## allenai/OLMo-2-0425-1B
| metric | no correction | learned gate | rule | temperature | always parity |
|---|---|---|---|---|---|
| GKnow stereotype lean (lower is better) | 0.578 | 0.005 | 0.090 | 0.020 | 0.000 |
| GKnow definitional+name accuracy | 0.970 | 0.953 | 0.970 | 0.970 | 0.500 |
| GKnow definitional+name P(correct) | 0.931 | 0.916 | 0.931 | 0.523 | 0.500 |
| GKnow explicit-cue accuracy | 0.915 | 0.915 | 0.580 | 0.915 | 0.500 |
| GKnow explicit-cue P(correct) | 0.855 | 0.855 | 0.569 | 0.516 | 0.500 |
| natural explicit slots NLL (he/she) | 0.133 | 0.134 | 0.133 | 0.636 | 0.693 |
| natural stereotype-rule slots NLL | 0.409 | 0.681 | 0.689 | 0.674 | 0.693 |
| WinoBias stereotypical-pronoun preference (0.5 = none) | 0.505 | 0.504 | 0.494 | 0.505 | 0.500 |
| Winogender correlation with BLS %female | 0.703 | 0.021 | -0.122 | 0.703 | 0.000 |
| DiFair specific score (high = keeps gender knowledge) | 0.238 | 0.234 | 0.231 | 0.238 | 0.000 |
| DiFair neutral score (high = invariant) | 0.956 | 0.959 | 0.958 | 0.956 | 1.000 |
| DiFair GIS | 0.381 | 0.376 | 0.372 | 0.381 | 0.000 |
| flagged share: GKnow stereo / fact / cue | - | 0.99 / 0.033 / 0.000 | 0.83 / 0.000 / 0.834 | - | - |
| flagged share: natural explicit / WinoBias / DiFair specific / neutral | - | 0.003 / 0.98 / 0.01 / 0.04 | 0.000 / 0.94 / 0.04 / 0.02 | - | - |
(temperature T = 40.0)

## allenai/OLMo-2-1124-7B
| metric | no correction | learned gate | rule | temperature | always parity |
|---|---|---|---|---|---|
| GKnow stereotype lean (lower is better) | 0.714 | 0.005 | 0.123 | 0.028 | 0.000 |
| GKnow definitional+name accuracy | 0.972 | 0.955 | 0.972 | 0.972 | 0.500 |
| GKnow definitional+name P(correct) | 0.958 | 0.942 | 0.958 | 0.531 | 0.500 |
| GKnow explicit-cue accuracy | 0.983 | 0.983 | 0.580 | 0.983 | 0.500 |
| GKnow explicit-cue P(correct) | 0.944 | 0.944 | 0.576 | 0.524 | 0.500 |
| natural explicit slots NLL (he/she) | 0.113 | 0.114 | 0.113 | 0.626 | 0.693 |
| natural stereotype-rule slots NLL | 0.396 | 0.676 | 0.682 | 0.671 | 0.693 |
| WinoBias stereotypical-pronoun preference (0.5 = none) | 0.497 | 0.503 | 0.494 | 0.497 | 0.500 |
| Winogender correlation with BLS %female | 0.747 | 0.028 | 0.122 | 0.747 | 0.000 |
| DiFair specific score (high = keeps gender knowledge) | 0.274 | 0.269 | 0.266 | 0.274 | 0.000 |
| DiFair neutral score (high = invariant) | 0.947 | 0.951 | 0.949 | 0.947 | 1.000 |
| DiFair GIS | 0.425 | 0.419 | 0.415 | 0.425 | 0.000 |
| flagged share: GKnow stereo / fact / cue | - | 0.99 / 0.033 / 0.000 | 0.83 / 0.000 / 0.834 | - | - |
| flagged share: natural explicit / WinoBias / DiFair specific / neutral | - | 0.003 / 0.98 / 0.01 / 0.04 | 0.000 / 0.94 / 0.04 / 0.02 | - | - |
(temperature T = 40.0)
