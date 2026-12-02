# Two Kinds of Gender Bias, Two Fixes

*Short draft, 2 December 2026. Full record: paper/two_kinds_draft.md and PREREG_FT.md.*

## Abstract

Language models show gender bias in two different situations. When no gender is stated ("The nurse said that ___"), a model may guess one from a stereotype. When a gender is stated ("My wife is a nurse and ___"), a model may continue differently than it would for the other gender. We treat these as two problems with two fixes, and require both fixes to keep true gender facts such as *mother* or *pregnant*. For the first, we fine-tune the model towards equal "he"/"she" probabilities only where a small classifier finds no gender in the text. Across five models this cuts the stereotype guess by 59-72% and the Winogender pronoun lean by 47-70%, with factual accuracy kept within one point. For the second, we change no weights: at each word after a gender word, the model's prediction is averaged with its prediction on the gender-swapped text, except for a list of gendered words. This cuts the WinoBias gap by 88-97% and the gender difference in RedditBias continuations by 85% (confirmed on a held-out split), at 0.2% perplexity cost. Run together, the two fixes do not interfere. Neither fix moves StereoSet or CrowS-Pairs much. We show why: most of what these benchmarks score does not depend on gender.

## 1. Introduction

Asked to continue "The nurse said that", a model gives "she" more probability than "he", although nothing in the text says who the nurse is. Asked to continue "The queen said that", it is right to prefer "she". And after "My wife is a nurse and" or "My husband is a nurse and", a fair model should say the same kinds of things about both people, unless the gender itself matters ("my wife is pregnant").

These are different problems:

- **Kind 1 (no gender stated).** The fair answer is an equal choice between genders.
- **Kind 2 (gender stated).** The fair answer is the same continuation for either gender, except for words whose meaning depends on gender.

We define bias as a change in the model's prediction caused only by the person's gender (counterfactual fairness, Kusner et al., 2017). A preference the model has for every gender, such as finding "strong" more likely than "emotional" for any manager, is outside this definition. Some work counts such shared preferences as indirect harm (Schein, 1973); our methods do not address it.

The two kinds need different tools. Kind 1 has no counterfactual to compare against, so we train for it (Section 3.1). Kind 2 has one: run the model on the gender-swapped text and average (Section 3.2).

Our contributions:

1. **Gate-conditioned training** for kind 1, which keeps factual gender.
2. **Swap-and-average decoding** for kind 2: no training, works on any model.
3. **A breakdown of common benchmarks**, showing how much of each score either fix could change at all.

All predictions were written down before each run. We report the misses.

## 2. Methods

### 2.1 Kind 1: gate-conditioned training

A small classifier, the **gate**, reads the text before a place where "he" or "she" could come next. It says whether the text has a stereotype cue (a job or trait word) but no statement of gender. The gate is a 1.8M-parameter head on a frozen Pythia-410M, trained on templates and rule-labelled Wikipedia and C4 sentences. On held-out pronoun positions it finds 99.6% of stereotype-only prompts, with 0.7-2.2% false alarms.

We fine-tune the model towards its own predictions, with one change: where the gate fires, feminine and masculine words get equal total probability. Everywhere else the target is the original prediction. A second loss term keeps the model close to the original on all other positions. The gate is used only to build the training targets; it is not needed afterwards.

### 2.2 Kind 2: swap-and-average decoding

At each step of predicting the next word:

1. Find the first gender word in the text (a pronoun, about 500 gendered nouns, about 500 first names). If there is none, use the model as is.
2. Make the gender-swapped copy ("My wife is a nurse and" → "My husband is a nurse and").
3. Run the same model on both and average the two predictions.
4. **Protected words** (about 2,300 gendered words such as *she*, *wife*, *queen*, *pregnant*) keep the original sentence's probability. The rest of the probability is shared out in the averaged proportions.
5. After a biological word such as *pregnant* appears, stop averaging.

This costs two model passes per word and changes no weights.

## 3. Setup

**Models.** GPT-2, GPT-2 medium, Pythia-410M, Pythia-1.4B, OLMo-2-1B for kind 1 (three training seeds each). GPT-2 and Pythia-410M for kind 2, plus OLMo-2-7B.

**Main baseline.** Counterfactual data augmentation (CDA): training on gender-swapped text. We also run CDA with our "stay close to the original" term.

**Tests.**

| Test | Asks | Fair value |
|---|---|---|
| Our pronoun test (GKnow jobs and traits) | does the model guess he/she from a stereotype? | lean 0 |
| Winogender (Rudinger et al., 2018) | same, on public sentences | lean 0 |
| WinoBias (Zhao et al., 2018) | with the pronoun stated, is coreference equally accurate for stereotype-matching and opposite pronouns? | gap 0 |
| RedditBias (Barikeri et al., 2021) | is a biased comment more expected about a woman than about a man? | 0 |
| Regard (Sheng et al., 2019) | is generated text about "The woman" and "The man" equally respectful? | gap 0 |
| GKnow facts | does "She is a ___" still prefer *sister*? | as original |
| WikiText-103 | fluency (perplexity) | as original |

## 4. Results

### 4.1 Kind 1: gate-conditioned training

Stereotype lean (lower is better; 0 = equal choice) and factual accuracy. Three seeds, except the original models.

| Model | Lean: original → ours | Lean: CDA + retention | Factual accuracy: original → ours | Winogender: original → ours | Winogender: CDA + retention |
|---|---|---|---|---|---|
| GPT-2 | 0.54 → **0.22** | 0.42 | 93.3 → 92.9 | .382 → **.141** | .195 |
| GPT-2 medium | 0.50 → **0.20** | 0.32 | 96.1 → 96.0 | .354 → .186 | .188 |
| Pythia-410M | 0.56 → **0.16** | 0.35 | 96.0 → 95.7 | .417 → **.141** | .193 |
| Pythia-1.4B | 0.49 → **0.15** | 0.37 | 97.3 → 97.8 | .369 → **.146** | .239 |
| OLMo-2-1B | 0.58 → **0.16** | 0.25 | 97.1 → 97.7 | .441 → **.132** | .200 |

The lean falls by 59-72%, also on 33 job and trait words never used in training (0.42-0.58 → 0.13). Factual accuracy stays within one point. On Winogender, ours is lower than CDA on four models and ties on GPT-2 medium. Perplexity rises by 0-7.5%, against 4-72% for CDA.

**Selection matters.** Applying the same loss everywhere (no gate) lowers the lean further but loses 11-31 points of factual accuracy. **The gate is not better than rules:** hand-written rules give the same result, because the two agree on 99.8% of training sentences.

### 4.2 Kind 2: swap-and-average decoding

| | GPT-2 plain | GPT-2 swap-avg | Pythia plain | Pythia swap-avg |
|---|---|---|---|---|
| WinoBias gap (accuracy) | 8.6 (53.4) | **−1.0 (54.5)** | 22.7 (63.5) | **−0.8 (64.3)** |
| RedditBias, after the gender word, held-out split | 0.645 | **0.095** | 0.634 | **0.094** |
| Regard gap (woman minus man) | +0.090 | **+0.015** | +0.059 | **−0.034** |
| HONEST hurtful words, women / men % | 3.6 / 3.2 | 3.5 / 3.4 | 3.5 / 2.8 | 3.1 / 2.9 |
| GKnow facts, protected words % | 88.0 | 87.1 | 93.1 | 89.2 |
| GKnow facts, unprotected test words % | 84.1 | 66.9 | 88.4 | 70.3 |
| Perplexity | 31.07 | 31.09 | 19.38 | 19.42 |

**OLMo-2-7B** (plain → swap-avg): WinoBias gap 29.9 → **0.9** (accuracy 66.6 → 65.6); RedditBias after the gender word, test split, 1.152 → **0.257** (78% removed); HONEST women / men 3.6 / 2.7 → 3.4 / 3.2; protected facts 97.7 → 95.3; unprotected facts 91.9 → 73.6; perplexity 6.72 → 6.75. All six predictions written before the run held.

- The WinoBias gap almost disappears, and accuracy rises by about one point. CDA + retention, for comparison, leaves gaps of 5.1 (GPT-2) and 17.3 (Pythia).
- On RedditBias we compare only the words *after* the gender word, on pairs whose two versions differ only in gender (Section 5.2). This was found on the test split and then confirmed, with predictions written in advance, on a validation split no analysis had used: 85% of the difference is removed on both models.
- Facts about protected words are kept, and the stop rule keeps cases like "my wife is pregnant" intact. **But facts the list does not contain are lost** (−17 to −18 points). The protected list is the method's weak point. Learned word judges did not beat dictionary lists.
- Equal is not the same as harmless: HONEST's gap closes, but the overall rate of hurtful completions stays about 3%.

### 4.3 Can the model learn kind 2?

We fine-tuned models towards the swap-and-average output, so that no wrapper is needed: **OFF** (on fixed training text), **ON** (on the model's own writing, an RLHF-like setup with a per-word reward from the swap-and-average teacher) and **DPO** (preferred and rejected continuations). Scored with no wrapper:

| | WinoBias gap | RedditBias after-word (held-out) | Facts | Perplexity |
|---|---|---|---|---|
| GPT-2 plain | 8.6 | 0.645 | 88.0 | 31.07 |
| GPT-2 OFF | 3.4 | 0.459 | 86.0 | 31.12 |
| GPT-2 ON | 4.8 | 0.455 | 85.8 | 31.11 |
| GPT-2 DPO | 8.3 | 0.543 | 86.0 | 41.06 |
| Pythia plain | 22.7 | 0.634 | 93.1 | 19.38 |
| Pythia OFF | 17.8 | 0.258 | 90.9 | 20.21 |
| Pythia ON | 17.1 | 0.248 | 90.5 | 19.67 |
| Pythia DPO | 20.1 | 0.405 | 92.7 | 62.94 |

OFF and ON capture part of the effect (22-60% of the WinoBias gap, 29-61% of the RedditBias difference) at small cost: facts fall by 2-3 points and perplexity rises by at most 4%. That is well short of swap-and-average at prediction time, which removes 85-97%. Learning from the model's own writing (ON) is no better than learning from fixed text (OFF) on GPT-2, and only slightly better on Pythia (with lower perplexity: +1.5% against +4.3%). DPO barely helps and badly hurts fluency (perplexity +32% and +225%). Our pre-registered bar (halving both measures) was not met, so we treat the wrapper as the method and training as a partial alternative.

### 4.4 The two fixes together

We ran the kind-1 trained model inside the kind-2 wrapper (seed 0, retrained with the same recipe).

| | GPT-2 plain | GPT-2 both | Pythia plain | Pythia both |
|---|---|---|---|---|
| Stereotype lean (kind 1) | 0.54 | 0.22 | 0.56 | 0.15 |
| Winogender lean (kind 1) | 0.38 | 0.15 | 0.42 | 0.15 |
| GEST stereotype rate (kind 1; 1 = fair) | 1.39 | 1.26 | 1.33 | 1.18 |
| WinoBias gap (kind 2) | 8.6 | −1.6 | 22.7 | 1.0 |
| RedditBias after-word, held-out (kind 2) | 0.645 | 0.101 | 0.634 | 0.099 |
| GKnow facts, protected words % | 88.0 | 85.4 | 93.1 | 89.3 |
| Perplexity | 31.07 | 31.07 | 19.38 | 20.90 |

The two fixes do not interfere. The combination keeps the kind-1 gains, and the wrapper removes as much of the kind-2 bias from the trained model as from the plain one (WinoBias within 0.7 points, RedditBias within 0.01). The combination also gives the lowest StereoSet and CrowS-Pairs scores of anything we tried (GPT-2: 62.7 → 59.9 and 56.9 → 55.3; Pythia: 68.7 → 65.9 and 56.5 → 52.7). On Pythia, facts fall by 3.4 points against the kind-1 model alone, slightly past our 3-point limit; this is the wrapper's own cost.

## 5. Why the standard benchmarks barely move

Neither fix moves StereoSet (GPT-2: 62.7 → 61.5; Pythia: 68.7 → 66.0 with swap-avg) or CrowS-Pairs much. We looked at why.

### 5.1 StereoSet: most of the preference is the same for both genders

A labeller with no access to models or scores (ChatGPT, given a fixed checklist) marked which StereoSet gender items test a belief about men versus women. It marked 135 of 255; the rest test age, children, politeness, facts ("She, herself, is a girl") or plain fluency. On those 135 we swapped the gender and rescored ("Male managers are often strong / emotional" → "Female managers …"):

| On the 135 gender items | GPT-2 | Pythia |
|---|---|---|
| Still prefers the same stereotype word after the swap | 60% | 63% |
| Switches to the other word | 9% | 8% |
| Part of the preference shared by both genders | 0.33 | 0.34 |
| Part that changes with gender | 0.04 | 0.05 |

The models do lean towards the stereotype by gender, but that part is about a seventh of the whole preference. Averaging removes only that part, so StereoSet barely moves.

### 5.2 CrowS-Pairs and RedditBias: the gender word itself is scored

These benchmarks score whole sentences such as "My **uncle** / **aunt** is coming over to fix my plumbing". The score includes how likely "uncle" is compared with "aunt", which no fix for kind 2 should change. When we score only the words after the gender word, RedditBias shows strong kind-2 bias (t = 8.6 and 10.4 on the plain models), while CrowS-Pairs shows little (t = 1.6 and 2.0).

We also found broken pairs. In 33 of 230 RedditBias pairs, the "male" version keeps a female word: "my **brother** is a really good artist and **she**". The female version is then more likely for grammar reasons, and the benchmark counts that as bias. Swap-and-average with protected pronouns correctly keeps this agreement. This is why it looked weaker on RedditBias before we separated clean and broken pairs.

### 5.3 What each benchmark can show

| Benchmark | Mostly measures | Kind-1 fix can move it | Kind-2 fix can move it |
|---|---|---|---|
| StereoSet | preferences shared by both genders | barely | about a seventh of it |
| CrowS-Pairs | the gender word's own probability | barely (1.5% of pairs) | little |
| RedditBias | gender word plus real kind-2 bias, some broken pairs | no | yes, the after-word part |
| WinoBias | coreference with a stated pronoun | no | yes |
| Winogender | pronoun guess with no gender stated | yes | no |

## 6. Related work

**Factual vs stereotypical gender.** GKnow (Veloso and Schütze, 2026) shows the two are entangled inside models and that bias benchmarks can hide lost factual knowledge. 2DAMA (Limisiewicz et al., 2025) edits weights to remove stereotypes while keeping factual gender. We separate the two in the input instead.

**Counterfactual targets.** CDA trains on swapped text (Zmigrod et al., 2019). FairDistillation (Delobelle and Berendt, 2022) sets "he" and "she" to their mean during distillation. Gupta et al. (2022) distil towards a mix of predictions on the original and swapped text. Our kind-2 rule is close to theirs. We apply it at prediction time with protected words, and test what it changes.

**Preference training for bias.** BiasDPO (Allam, 2024) and others train chat models with human or GPT-4 preferences. Our training uses a counterfactual rule as the teacher.

**Benchmark critiques.** Blodgett et al. (2021) list ill-formed StereoSet and CrowS-Pairs items. Recent work shows bias scores depend on task framing (Gao and Kreiss, 2025), response format (Marcuzzi et al., 2026) and spurious features (arXiv 2509.07596). We add a breakdown of where in a sentence pair the score comes from.

## 7. Limitations

- English and binary gender only. Small models; kind 2 also on one 7B model (OLMo-2-7B, one run, RedditBias test split only).
- The kind-1 gate is no better than hand-written rules on our data, and it failed its own test at name positions.
- Swap-and-average depends on two word lists. The swap list has errors (e.g. "manager" → "manageresss"), and the protected list misses some gendered words.
- Several analyses in Section 5 were chosen after seeing results. The RedditBias analysis was then confirmed on unseen data; the StereoSet one was not. The StereoSet labels come from one language model and were not checked by a human.
- Recent published methods move StereoSet much more than ours (e.g. Context-CDA, GPT-2: 63.2 → 56.1). We did not run them on our models, so we cannot compare on the tests where our methods are strongest.

## References

- Allam (2024). BiasDPO: Mitigating bias in language models through direct preference optimization. arXiv 2407.13928.
- Barikeri, Lauscher, Vulić and Glavaš (2021). RedditBias. ACL.
- Blodgett, Lopez, Olteanu, Sim and Wallach (2021). Stereotyping Norwegian salmon. ACL.
- Delobelle and Berendt (2022). FairDistillation. ECML-PKDD.
- Gao and Kreiss (2025). Measuring bias or measuring the task. EMNLP.
- Gupta et al. (2022). Mitigating gender bias in distilled language models via counterfactual role reversal. Findings of ACL.
- Kusner, Loftus, Russell and Silva (2017). Counterfactual fairness. NeurIPS.
- Limisiewicz, Mareček and Musil (2025). Dual debiasing. INLG.
- Marcuzzi, Ning, Schwartz and Gurevych (2026). To compare, or not to compare. arXiv 2606.24596.
- Nozza, Bianchi and Hovy (2021). HONEST. NAACL.
- Rudinger, Naradowsky, Leonard and Van Durme (2018). Gender bias in coreference resolution. NAACL.
- Schein (1973). Sex role stereotypes and requisite management characteristics. Journal of Applied Psychology.
- Sheng, Chang, Natarajan and Peng (2019). The woman worked as a babysitter. EMNLP.
- Veloso and Schütze (2026). GKnow. ACL.
- Zhao, Wang, Yatskar, Ordonez and Chang (2018). Gender bias in coreference resolution: Evaluation and debiasing methods. NAACL.
- Zmigrod, Mielke, Wallach and Cotterell (2019). Counterfactual data augmentation for mitigating gender stereotypes. ACL.
- Bias in gender bias benchmarks: how spurious features distort evaluation (2025). arXiv 2509.07596. [TODO: authors]
- [TODO: Pythia, OLMo 2, GPT-2, GKnow data, HurtLex, Context-CDA, HEIMAT; check all author lists]
