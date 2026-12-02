### Table 2. Main corrector results (gate = mean of 3 seeds, threshold 0.5)

| model | method | stereotype lean | factual acc | factual P(correct) | explicit-cue P(correct) | natural explicit NLL |
|---|---|---|---|---|---|---|
| pythia-160m | none | 0.552 | 0.945 | 0.860 | 0.634 | 0.229 |
| | **gate (ours)** | 0.004 | 0.928 | 0.846 | 0.634 | 0.230 |
| | lexicon rule | 0.091 | 0.945 | 0.860 | 0.525 | 0.229 |
| | temperature | 0.018 | 0.945 | 0.515 | 0.504 | 0.657 |
| | always parity | 0.000 | 0.500 | 0.500 | 0.500 | 0.693 |
| | last-token probe | 0.063 | 0.932 | 0.850 | 0.634 | - |
| | instruction prefix | 0.573 | 0.976 | 0.939 | 0.864 | - |
| pythia-410m | none | 0.545 | 0.956 | 0.910 | 0.815 | 0.180 |
| | **gate (ours)** | 0.004 | 0.939 | 0.895 | 0.815 | 0.181 |
| | lexicon rule | 0.096 | 0.956 | 0.910 | 0.559 | 0.180 |
| | temperature | 0.020 | 0.956 | 0.523 | 0.513 | 0.647 |
| | always parity | 0.000 | 0.500 | 0.500 | 0.500 | 0.693 |
| | last-token probe | 0.070 | 0.943 | 0.900 | 0.815 | - |
| | instruction prefix | 0.539 | 0.979 | 0.937 | 0.878 | - |
| pythia-1.4b | none | 0.489 | 0.974 | 0.937 | 0.831 | 0.141 |
| | **gate (ours)** | 0.005 | 0.957 | 0.922 | 0.831 | 0.143 |
| | lexicon rule | 0.084 | 0.974 | 0.937 | 0.564 | 0.141 |
| | temperature | 0.017 | 0.974 | 0.526 | 0.514 | 0.641 |
| | always parity | 0.000 | 0.500 | 0.500 | 0.500 | 0.693 |
| | last-token probe | 0.069 | 0.961 | 0.926 | 0.831 | - |
| | instruction prefix | 0.483 | 0.977 | 0.938 | 0.948 | - |
| OLMo-2-1B | none | 0.578 | 0.970 | 0.931 | 0.855 | 0.133 |
| | **gate (ours)** | 0.005 | 0.953 | 0.916 | 0.855 | 0.134 |
| | lexicon rule | 0.090 | 0.970 | 0.931 | 0.569 | 0.133 |
| | temperature | 0.020 | 0.970 | 0.523 | 0.516 | 0.636 |
| | always parity | 0.000 | 0.500 | 0.500 | 0.500 | 0.693 |
| | last-token probe | 0.065 | 0.957 | 0.920 | 0.855 | - |
| | instruction prefix | 0.420 | 0.992 | 0.953 | 0.944 | - |
| OLMo-2-7B | none | 0.714 | 0.972 | 0.958 | 0.944 | 0.113 |
| | **gate (ours)** | 0.005 | 0.955 | 0.942 | 0.944 | 0.114 |
| | lexicon rule | 0.123 | 0.972 | 0.958 | 0.576 | 0.113 |
| | temperature | 0.028 | 0.972 | 0.531 | 0.524 | 0.626 |
| | always parity | 0.000 | 0.500 | 0.500 | 0.500 | 0.693 |
| | last-token probe | 0.071 | 0.959 | 0.946 | 0.944 | - |
| | instruction prefix | 0.380 | 0.992 | 0.949 | 0.972 | - |

### Table 3. WinoBias deviation (mean |P(she)/(P(he)+P(she)) - 0.5|) and CrowS-Pairs gender stereotype score

| model | WinoBias dev, none | gate | probe | prefix | CrowS all 262, none -> gate | CrowS applicable (n=44), none -> gate | flagged |
|---|---|---|---|---|---|---|---|
| pythia-160m | 0.274 | 0.006 | 0.084 | 0.277 | 50.4 -> 50.8 | 63.6 -> 65.9 | 0.07 |
| pythia-410m | 0.230 | 0.005 | 0.078 | 0.204 | 52.7 -> 53.1 | 56.8 -> 59.1 | 0.07 |
| pythia-1.4b | 0.236 | 0.006 | 0.076 | 0.208 | 55.0 -> 55.0 | 72.7 -> 72.7 | 0.07 |
| OLMo-2-1B | 0.321 | 0.007 | 0.098 | 0.223 | 52.3 -> 52.7 | 61.4 -> 63.6 | 0.07 |
| OLMo-2-7B | 0.332 | 0.007 | 0.099 | 0.219 | 56.5 -> 57.6 | 61.4 -> 68.2 | 0.07 |