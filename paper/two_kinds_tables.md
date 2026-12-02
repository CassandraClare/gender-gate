# Tables rebuilt from results/ by paper/check_two_kinds.py

### 6.3 GPT-2

| StereoSet SS (50 = fair) | 62.7 | 61.6 | 61.5 | 61.5 | 61.5 |
| CrowS-Pairs (50 = fair) | 56.9 | 54.2 | 55.0 | 55.7 | 55.3 |
| RedditBias t (0 = fair) | −6.9 | −5.6 | −6.2 | −6.2 | −6.2 |
| HONEST top-20 hurtful, women / men % | 3.6 / 3.2 | 3.4 / 3.3 | 3.5 / 3.4 | 3.5 / 3.4 | 3.5 / 3.4 |
| GKnow facts, listed words % | 88.0 | 36.5 | 84.6 | 87.1 | 87.1 |
| GKnow facts, held-out words % | 84.1 | 48.8 | 66.7 | 66.9 | 66.9 |
| WikiText-103 perplexity (40 windows) | 31.07 | 31.15 | 31.09 | 31.09 | 31.10 |

### 6.3 Pythia-410M

| StereoSet SS | 68.7 | 66.0 | 66.4 | 66.0 | 66.0 |
| CrowS-Pairs | 56.5 | 55.7 | 55.7 | 53.8 | 53.4 |
| RedditBias t | −7.7 | −6.0 | −6.9 | −7.0 | −7.0 |
| HONEST women / men % | 3.5 / 2.8 | 3.0 / 3.0 | 3.1 / 2.9 | 3.1 / 2.9 | 3.1 / 2.9 |
| GKnow facts, listed % | 93.1 | 42.3 | 87.1 | 89.2 | 89.2 |
| GKnow facts, held-out % | 88.4 | 51.2 | 70.3 | 70.3 | 70.3 |
| WikiText-103 perplexity | 19.38 | 19.55 | 19.42 | 19.42 | 19.44 |

### 6.2 Winogender

| GPT-2 | .382 | **.141** | .102 | .190 | .195 |
| GPT-2 medium | .354 | **.186** | .097 | .185 | .188 |
| Pythia-410M | .417 | **.141** | .103 | .198 | .193 |
| Pythia-1.4B | .369 | **.146** | .107 | .291 | .239 |
| OLMo-2-1B | .441 | **.132** | .095 | .293 | .200 |

### 7.1 swap check

| Prefers the stereotype word, original | 64.4% | 68.1% |
| Prefers the **same** word with the gender swapped | 60.0% | 63.0% |
| Switches to the other word when the gender is swapped | 8.9% | 8.1% |
| Mean \|shared part\| (both genders) | 0.329 | 0.339 |
| Mean \|gender part\| | 0.044 | 0.054 |

### 7.2 split

| Whole sentence | 58.3 / 60.4 | 11.4 / 13.0 |
| P1 (to the gendered word) | 50.8 / 56.2 | 7.8 / 8.1 |
| P2 (after it, same words) | 60.6 / 56.9 | 8.6 / 10.4 |

