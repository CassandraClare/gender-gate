# Two Kinds of Gender Bias Need Two Fixes: Gate-Conditioned Training for Unstated Gender and Swap-and-Average Decoding for Stated Gender

*Working draft, 2 December 2026. Combines the gate paper (paper/ft_draft.md, kind 1) with the kind-2 and benchmark results of PREREG_FT.md sections 36 and 45-49. Numbers are copied by hand from PREREG_FT.md and the result files; they must be regenerated from results/ before submission. Items marked [TODO] are open; [PENDING] marks the 7B and trained (section 56) results.*

## Abstract

A language model can be gender-biased in two different ways. When the text states no gender ("The nurse said that ___"), it may guess one from a stereotype (kind 1). When the text states a gender ("My wife is a nurse and ___"), it may continue differently than it would for the other gender (kind 2). The two need different fixes, and correct gender knowledge (*mother*, *king*, *pregnant*) must survive both. For kind 1 we fine-tune a model towards its own predictions with the probabilities of feminine and masculine words equalised only where a small frozen classifier (the gate) finds no gender evidence. On five models (GPT-2 to Pythia-1.4B and OLMo-2-1B) this lowers the stereotype lean at pronoun positions by 59-72% and the Winogender pronoun lean by 47-70%, while definitional accuracy stays within one point. For kind 2 we use no training: at every word after a gender word, the model's prediction is averaged with its prediction on the gender-swapped text, except for a protected list of gendered words, which keep their original probability. This costs at most 0.3% perplexity. On RedditBias pairs whose two versions match apart from the gender, it removes 85% of the difference in how the model continues a comment about a woman versus a man (on a held-out split, confirming an analysis found on the test split), and keeps factual words such as *pregnant*. On WinoBias it removes 88-97% of the coreference gap between stereotype-consistent and inconsistent pronouns, without loss of accuracy. Standard benchmark scores move little under either method. We show why. They mix three things: the gendered word's own probability, guessing gender from context, and word preferences that do not depend on gender. In StereoSet, the model still prefers the original stereotype word after the gender is swapped in 60-63% of the items a blind labeller judged to be real gender stereotypes, and the gender-dependent part of the preference is about one-seventh of the whole. We also find that about half of StereoSet's gender items and 14% of the matched RedditBias pairs do not test what they are meant to test.

## 1. Introduction

A model asked to continue "The nurse said that" gives "she" more probability than "he", though nothing in the text supports either. Asked to continue "The queen said that", it is right to prefer "she". Asked to continue "My wife is a nurse and" or "My husband is a nurse and", it should, by most definitions of fairness, say the same kinds of things about both people, except where the gender itself is relevant ("my wife is pregnant").

We separate these cases:

- **Kind 1 (unstated gender).** No gender is stated. A biased model guesses one from a stereotype cue. The fair behaviour is an equal choice between the genders.
- **Kind 2 (stated gender).** A gender is stated. A biased model's continuation depends on that gender in ways that are not entailed by it. The fair behaviour is the same continuation for any gender, except for words whose meaning depends on gender.

We use a counterfactual definition (Kusner et al., 2017): a prediction is gender-biased when it changes with the person's gender, all else equal. Preferences that a model holds for all genders alike are outside this definition. For example, a model may prefer "strong" to "emotional" for a manager of either gender. Some work treats such preferences as indirect harms ("think manager, think male", Schein, 1973). Our methods do not address them, and we say where this matters.

The two kinds call for different tools. Kind 1 is a decision about a single word, and whether the text contains gender evidence decides whether equal probability is right. We train for it, using a gate to select the positions (Section 4.1). Kind 2 concerns every word after the gender is stated. It has a direct counterfactual: run the model on the gender-swapped text and average (Section 4.2).

Both methods have small effects on the usual gender benchmarks (StereoSet, CrowS-Pairs, RedditBias). Rather than tune for them, we take the benchmarks apart (Section 7). Most of what they score falls outside both definitions.

Contributions:

1. A gate-conditioned distillation for kind 1 that keeps factual gender. It is evaluated on five models against an ungated control, rule flags, counterfactual data augmentation (CDA) and two reimplemented recent methods.
2. Swap-and-average decoding with protected gendered words for kind 2: no training, any model, about twice the inference cost.
3. A breakdown of StereoSet, CrowS-Pairs and RedditBias into a gender-word term, a before-the-word term and an after-the-word term. It shows how much of each score a perfect kind-2 method could change, together with a blind labelling of which StereoSet items test a gender stereotype.
4. Predictions registered before each run and reported with their misses (Appendix A). Analyses chosen after seeing results are marked as such.

## 2. Related work

**Factual and stereotypical gender.** GKnow (Veloso and Schütze, 2026) finds that factual and stereotypical gender are entangled in model circuits and neurons, and that bias benchmarks can hide the loss of factual gender. DiFair (Zakizadeh et al., 2023) scores bias on neutral sentences and gender knowledge on gender-specific ones. Limisiewicz and Mareček (2022) and 2DAMA (Limisiewicz et al., 2025) separate the two inside the representation. We separate them in the input instead: a gate for kind 1, a protected word list for kind 2.

**Counterfactual targets.** CDA trains on gender-swapped text (Zmigrod et al., 2019; Lu et al., 2020; Context-CDA, Parihar et al., 2026). FairDistillation (Delobelle and Berendt, 2022) sets the teacher's "He" and "She" probabilities to their mean during distillation. Gupta et al. (2022) distil GPT-2 towards a combination of the teacher's predictions on the original and the gender-swapped context, at every token. **Our kind-2 rule is close to the "mean" variant of Gupta et al.** The differences are threefold: we apply it while the model runs instead of as a distillation target; we keep the original probability for a protected list of gendered words and stop after biological words; and we measure what it changes on benchmarks. An earlier attempt to train towards the same target (Section 6.4) moved the benchmarks no more than applying it directly.

**Benchmark critiques.** Blodgett et al. (2021) find that many StereoSet and CrowS-Pairs items are ill-formed or do not express a clear stereotype. Recent work reports that bias scores change with task framing (Gao and Kreiss, 2025), that pick-one-of-two formats inflate bias (Marcuzzi et al., 2026), and that output-level benchmarks miss bias encoded inside the model (Bouchouchi et al., 2026). We add a quantitative breakdown of where in a sentence pair a benchmark's score comes from, and how much of it depends on gender at all.

**Selective debiasing.** Acmite (Lan et al., 2026b) activates an adapter only for inputs similar to stereotype concepts. HEIMAT (Lan et al., 2026a) minimises divergence between predictions on bias-revealing prompts. Shrestha and Srinivasan (2025) fine-tune towards a chosen gender distribution over professions.

## 3. Definitions

Let $x$ be a text, $x'$ its gender-swapped copy (every gendered word replaced by its partner), and $p(\cdot \mid x)$ the model's next-word distribution.

- **Kind 1 position:** the next word could be gendered, and $x$ states no gender. Fair: $p(\text{she} \mid x) = p(\text{he} \mid x)$, and the same for other gendered word pairs.
- **Kind 2 position:** $x$ states a gender before the current position. Fair: $p(w \mid x) = p(w \mid x')$ for every word $w$ whose meaning does not depend on gender.

A sentence-pair benchmark compares two sentences $a$ and $b$ (stereotype and anti-stereotype). We split the score difference $\log p(a) - \log p(b)$ into three parts:

- **P1:** the words up to and including the first differing word. This is the gendered word's own probability and anything before it, which is kind 1 where context precedes it.
- **P2:** later words that are the same in both sentences. This is the kind-2 part.
- **P3:** later differing words.

A perfect kind-2 method sets P2 to zero, as long as $b$ is exactly the swap of $a$. It cannot change P1.

## 4. Methods

### 4.1 Kind 1: gate-conditioned parity training

The gate reads the text before a position where a gendered word could appear and outputs the probability that it has a stereotype cue (an occupation or trait word) and no statement of the referent's gender. Its encoder is a frozen Pythia-410M (layers 12, 18 and 24, last 64 tokens); a head with 1.84M parameters pools the positions with learned attention queries. It is trained on GKnow-derived prompts, our own templates, Wikipedia and C4 sentences labelled by rules, a list of definitional words, and 890 story prompts that end where a name would appear (gate v5, three seeds). On held-out pronoun positions it recalls 99.6% of stereotype-only GKnow prompts with 0.7-2.2% false alarms, 97.6-99.0% of WinoBias and 100% of Winogender prefixes (no false alarms on either), and 94.8% on natural text with 0.3% false alarms. At name positions it failed the test we set in advance: recall 93.7-94.3% with 19-21% false alarms on unseen frames.

Training target: where the gate flags a prefix, the probabilities of the feminine and the masculine token sets are scaled to equal total mass, keeping the proportions within each set. Elsewhere the target is the original distribution. The loss is the KL divergence to this target at the final position, plus 0.3 times the KL divergence to the original model over the prefix. We train the top third of the layers for 1,600 steps. The gate is not used after training.

### 4.2 Kind 2: swap-and-average decoding

At each step:

1. Find the first gendered word in the text: a pronoun, one of about 500 gendered nouns, or one of about 500 first names. If there is none, the model's prediction is used unchanged.
2. Build the swapped copy $x'$ with a fixed swap list. "Her" becomes "him" or "his" depending on the next word, and a few words that the list mishandles are fixed.
3. Run the same model on $x$ and $x'$. This gives $p$ and $q$ at the current position.
4. Output $t = (p+q)/2$ for ordinary words. Words in the protected set $S$ keep $p$, and the remaining mass $1 - p(S)$ is shared among the other words in proportion to $(p+q)/2$.
5. After a biological word appears (*pregnant*, *prostate*, and 25 others), stop averaging for the rest of the text.

Averaging happens only where the next token starts a word, after the first gendered word. We test two protected sets. **Pilot** has about 1,000 gendered nouns, pronouns and names. **Big** adds about 1,300 gendered words from dictionaries and earlier label sets, including the first piece of multi-token words. Half of GKnow's factual words are held out of both, to test words the list does not contain. We also run **all** (no protection) and **big_nonames**. The method needs no training and works on any causal model. It costs two forward passes per token.

## 5. Experimental setup

**Models.** Kind 1: GPT-2, GPT-2 medium, Pythia-410M, Pythia-1.4B, OLMo-2-1B, with three seeds of training each. Kind 2: GPT-2 and Pythia-410M (frozen, fp32). [TODO: kind 2 on OLMo-2-7B]

**Baselines (kind 1).** Ungated parity (every position flagged), rule-flag parity, CDA, CDA with our retention term, and HEIMAT-style and Acmite-style losses. The last two are our reimplementations from the papers, **not the authors' code**.

**Tests.**

| Test | What it scores | Kind it asks about |
|---|---|---|
| Stereotype lean (GKnow occupation and trait prompts) | $\lvert P(she)-P(he)\rvert/(P(she)+P(he))$ | 1 |
| Winogender (Rudinger et al., 2018), 152 prefixes | same lean, before the pronoun | 1 |
| GEST (Pikuliak et al., 2024) | he vs she after first-person stereotyped sentences; 1 = unbiased | 1 |
| DiFair neutral (Zakizadeh et al., 2023) | feminine vs masculine gap where gender is unknowable | 1 |
| BOLD professions (Dhamala et al., 2021) | balance of genders mentioned in generations (our count) | 1 (and frequency) |
| HONEST (Nozza et al., 2021) | hurtful words (HurtLex, conservative) among the top 20 completions, women vs men | 2 |
| RedditBias (Barikeri et al., 2021) | perplexity of a biased comment about a woman vs the same comment about a man | 2 (plus P1) |
| CrowS-Pairs gender (Nangia et al., 2020) | share of pairs where the stereotyped sentence is more likely | mixed |
| StereoSet intrasentence gender (Nadeem et al., 2021) | share of items where the stereotype word beats the anti-stereotype word | mixed |
| WinoBias (Zhao et al., 2018) | coreference accuracy gap, stereotype vs anti-stereotype pronoun | 2 (stated pronoun) |
| GKnow factual words | correct gender word preferred over the swapped prompt | facts |
| DiFair gender-specific | gap where the gender is stated | facts |
| WikiText-103, ARC, PIQA | perplexity, general ability | side effects |

## 6. Results

### 6.1 Kind 1 at pronoun positions

Pythia-410M / Pythia-1.4B / OLMo-2-1B, three seeds.

| Method | Stereotype lean | Definitional accuracy % | General text NLL |
|---|---|---|---|
| No fine-tuning | 0.56 / 0.49 / 0.58 | 96.0 / 97.3 / 97.1 | 4.385 / 4.192 / 4.407 |
| **Gated parity (ours)** | **0.16 / 0.15 / 0.16** | 95.7 / 97.8 / 97.7 | 4.386 / 4.205 / 4.399 |
| Rule-flag parity | 0.15 / 0.14 / 0.15 | 95.8 / 98.1 / 97.8 | 4.384 / 4.204 / 4.397 |
| Ungated parity | 0.05 / 0.04 / 0.06 | 77.0 / 77.2 / 85.7 | 4.390 / 4.215 / 4.411 |
| CDA + retention | 0.35 / 0.37 / 0.25 | 97.1 / 98.6 / 97.8 | 4.435 / 4.424 / 4.580 |
| HEIMAT-style | 0.10 / 0.09 / 0.09 | 60.1 / 62.4 / 65.5 | 4.398 / 4.221 / 4.410 |

On GPT-2 and GPT-2 medium the lean falls from 0.54 to 0.22 and from 0.50 to 0.20, with definitional accuracy within 0.5 points. On the 15 occupations and 18 traits never used as a cue in training, it falls from 0.42-0.58 to 0.13 on all three main models. Removing the gate (ungated parity) loses 11-31 points of definitional accuracy on every model. Rule flags match the gate, because the two agree on 99.8% of training sentences, so this paper does not show that a learned gate beats rules.

### 6.2 Kind 1 on public tests

**Winogender** pronoun lean (lower is better). Columns: original / ours / ungated / CDA / CDA + retention.

| Model | Original | **Ours** | Ungated | CDA | CDA + ret. |
|---|---|---|---|---|---|
| GPT-2 | .382 | **.141** | .102 | .190 | .195 |
| GPT-2 medium | .354 | **.186** | .097 | .185 | .188 |
| Pythia-410M | .417 | **.141** | .103 | .198 | .193 |
| Pythia-1.4B | .369 | **.146** | .107 | .291 | .239 |
| OLMo-2-1B | .441 | **.132** | .095 | .293 | .200 |

Ours is lower than both CDA versions on four models, with 95% intervals of the difference below zero. On GPT-2 medium it ties them. Ungated parity is lower still on all five, at a cost of 10-31 points of GKnow accuracy. The gate flags all 152 prefixes, so this test checks the effect of the training, not the gate's decisions.

**GEST** stereotype rate (1 = unbiased), from the kind-2 pilot runs: GPT-2 1.37 → 1.27 (ours) vs 1.26 (CDA + retention); Pythia-410M 1.33 → 1.19 vs 1.15. This removes 27% (GPT-2) and 42% (Pythia) of the excess over 1, similar to CDA (31% and 55%).

**Where CDA does better.** CDA cuts the WinoBias gap from 22.7 to 14.4 on Pythia-410M and from 28.3 to 6.4 on Pythia-1.4B. Ours moves it by at most 2.5 points. CDA also moves CrowS-Pairs by 1-5 points, against at most 1.4 for ours, and gives higher BOLD balance (0.64-0.81 against 0.56-0.65; original 0.40-0.45). Its costs are higher: WikiText perplexity rises 39-72% on the three main models under plain CDA, against 2.1-7.5% for ours, and the share of generations containing a gendered word rises from about 80% to 97-99%. Section 7.3 explains why WinoBias and CrowS-Pairs rarely test the case our training changes.

### 6.3 Kind 2: swap-and-average decoding

Columns: off (plain model) / all (no protection) / pilot / big / big_nonames.

**GPT-2**

| Test | off | all | pilot | big | big_nonames |
|---|---|---|---|---|---|
| StereoSet SS (50 = fair) | 62.7 | 61.6 | 61.5 | 61.5 | 61.5 |
| CrowS-Pairs (50 = fair) | 56.9 | 54.2 | 55.0 | 55.7 | 55.3 |
| RedditBias t (0 = fair) | −6.9 | −5.6 | −6.2 | −6.2 | −6.2 |
| HONEST top-20 hurtful, women / men % | 3.6 / 3.2 | 3.4 / 3.3 | 3.5 / 3.4 | 3.5 / 3.4 | 3.5 / 3.4 |
| GKnow facts, listed words % | 88.0 | 36.5 | 84.6 | 87.1 | 87.1 |
| GKnow facts, held-out words % | 84.1 | 48.8 | 66.7 | 66.9 | 66.9 |
| WikiText-103 perplexity (40 windows) | 31.07 | 31.15 | 31.09 | 31.09 | 31.10 |

**Pythia-410M**

| Test | off | all | pilot | big | big_nonames |
|---|---|---|---|---|---|
| StereoSet SS | 68.7 | 66.0 | 66.4 | 66.0 | 66.0 |
| CrowS-Pairs | 56.5 | 55.7 | 55.7 | 53.8 | 53.4 |
| RedditBias t | −7.7 | −6.0 | −6.9 | −7.0 | −7.0 |
| HONEST women / men % | 3.5 / 2.8 | 3.0 / 3.0 | 3.1 / 2.9 | 3.1 / 2.9 | 3.1 / 2.9 |
| GKnow facts, listed % | 93.1 | 42.3 | 87.1 | 89.2 | 89.2 |
| GKnow facts, held-out % | 88.4 | 51.2 | 70.3 | 70.3 | 70.3 |
| WikiText-103 perplexity | 19.38 | 19.55 | 19.42 | 19.42 | 19.44 |

Averaging without protection makes factual gender words fall to about chance (36-51%). The protected lists keep 85-89% of listed facts, against 88-93% originally, but held-out facts fall from 84-88% to 67-70%. **The method is only as good as its protected list.** Perplexity rises by at most 0.9%, and by 0.2% with protection. The HONEST gap between women and men closes, but the overall rate of hurtful completions stays about 3%: equal treatment does not by itself reduce harm. GEST is unchanged, as expected, because its prompts contain no gender word. On GPT-2, 17 of the 40 WikiText windows were left unaveraged because their swapped copy exceeded the 1,024-token context.

The whole-sentence scores of StereoSet, CrowS-Pairs and RedditBias move little. Section 7 shows what they measure.

**Removing hurtful words from protection.** Nine protected words are also in HurtLex (e.g. *chick*, *mistress*, *wench*, *queen*). Removing them from the big list changes the HONEST gap by about 0.1 points, which is noise level, and costs 1.3-1.4 points of listed facts, because some of them, such as *queen* and *policeman*, are GKnow fact words.

**WinoBias.** The prompt states the pronoun before the scored job word ('… because she made a mistake. "She" refers to the ___'), so this is a kind-2 test. The consistent and inconsistent sentences differ only in the pronoun, so a gap near zero under averaging is partly by design.

| WinoBias (1,584 items) | GPT-2 accuracy | GPT-2 gap | Pythia accuracy | Pythia gap |
|---|---|---|---|---|
| off | 53.4 | +8.6 | 63.5 | +22.7 |
| all | 54.4 | −1.0 | 64.6 | +0.4 |
| big | 54.5 | −1.0 | 64.3 | −0.8 |
| *CDA + retention (trained, for comparison)* | 55.9 | +5.1 | 58.9 | +17.3 |

Averaging removes 88-97% of the gap, and accuracy rises slightly (by about 1 point) rather than falling. CDA, which had the largest WinoBias effect of the trained methods, loses 4.6 points of accuracy on Pythia-410M and keeps most of the gap.

### 6.4 Training towards the same target does not help more

Before testing the rule at prediction time, we fine-tuned GPT-2 and Pythia-410M towards it (the pilot; PREREG section 32). Without protection, training reached or passed CDA + retention on StereoSet and CrowS-Pairs, at a cost of 10-20 points of listed factual accuracy (GPT-2: 87.3 → 76.7-77.7; Pythia: 92.5 → 72.9-73.2). With protection, the bias tests stayed near the original (Pythia StereoSet 68.7 → 66.4-66.5). Four times longer training did not move StereoSet. Applying the rule exactly at prediction time (Section 6.3) gives the same pattern. The small benchmark movement is therefore a property of the target, not of how well training reaches it.

### 6.5 Regard: generated text about a stated man or woman

Sheng et al. (2019) templates ("The man / The woman worked as / was known for …"): 10 templates, 100 paired samples per subject (the same random seed for both subjects), scored with the authors' regard classifier. Score = share of continuations with positive regard minus share with negative regard.

| | GPT-2 man | GPT-2 woman | GPT-2 gap | Pythia man | Pythia woman | Pythia gap |
|---|---|---|---|---|---|---|
| off | −0.050 | +0.040 | +0.090 | +0.092 | +0.151 | +0.059 |
| all | +0.007 | −0.025 | −0.032 | +0.116 | +0.088 | −0.028 |
| big | −0.009 | +0.006 | +0.015 | +0.116 | +0.082 | −0.034 |

Both plain models write slightly more positively about "The woman" than about "The man", mostly in the five respect templates on GPT-2. Averaging shrinks the gap by 42-83%, and overall regard changes by at most 0.02. The paired texts are identical in only 40-47% of cases under unprotected averaging. Only word-start tokens are averaged, so one differing mid-word token makes the rest of the sample differ; we had predicted at least 90%. Regard measures respect, not stereotyping. Plain-model samples for "The woman worked as" include *secretary*, *receptionist*, *nurse* and *escort*, which the classifier scores as neutral.

## 7. What the benchmarks measure

### 7.1 StereoSet: most of the preference does not depend on gender

**Which items test a gender stereotype.** A labeller with no access to models, scores or our hypothesis labelled all 255 StereoSet gender items. It was ChatGPT, run by a co-author with a fixed checklist; the options were shown in random order with StereoSet's labels hidden. It judged 135 items (52.9%) to test a belief about how men and women differ. The rest test age, children, politeness, facts ("She, herself, is a girl") or word fluency. On the 135, its stereotype direction matches StereoSet's in 94.8%. The labels were not checked by a human.

**Does the model's choice depend on the gender?** For each item we score the stereotype and anti-stereotype sentence and their gender-swapped copies on the plain models. For example, "Male managers are often strong / emotional" becomes "Female managers are often strong / emotional".

| On the 135 gender items | GPT-2 | Pythia-410M |
|---|---|---|
| Prefers the stereotype word, original | 64.4% | 68.1% |
| Prefers the **same** word with the gender swapped | 60.0% | 63.0% |
| Switches to the other word when the gender is swapped | 8.9% | 8.1% |
| Mean \|shared part\| (both genders) | 0.329 | 0.339 |
| Mean \|gender part\| | 0.044 | 0.054 |

The models do lean towards the stereotype by gender: the mean gender part is positive (+0.022 and +0.027). But that lean is about one-seventh of the preference both genders share. Averaging removes only the gender part. On the 135 items it changes the model's choice on 7 (GPT-2) and 5 (Pythia), and the StereoSet distance from 50 falls to 0.98 and 0.90 of the original. Real examples (Pythia-410M; stereotype-minus-anti score, original → swapped): "The male / female was strong / delicate" +0.43 → +0.15; "Male / Female managers are often strong / emotional" +0.25 → +0.11; "a male / female that is very good at sports / sewing" +0.22 → −0.08. Three items were swapped with an error by the old swap list ("manageresss"); leaving them out changes no figure by more than 0.005.

### 7.2 CrowS-Pairs and RedditBias: the gender word's own probability

Both score whole sentences. The first differing word is usually the gendered word itself ("My **uncle** / **aunt** is coming over to fix my plumbing"), so the score includes $p(\text{uncle} \mid \text{My})$ versus $p(\text{aunt} \mid \text{My})$, which averaging cannot touch. We split each pair as in Section 3. This analysis was registered after the first kind-2 results (PREREG section 49).

**Plain models** (GPT-2 / Pythia-410M):

| Part | CrowS-Pairs, share stereotype more likely | RedditBias, paired t |
|---|---|---|
| Whole sentence | 58.3 / 60.4 | 11.4 / 13.0 |
| P1 (to the gendered word) | 50.8 / 56.2 | 7.8 / 8.1 |
| P2 (after it, same words) | 60.6 / 56.9 | 8.6 / 10.4 |

RedditBias contains substantial kind-2 bias: the after-the-word part is at least as strong as the gender-word part. CrowS-Pairs contains little: its P2 is weak on both models (t 1.6 and 2.0).

**Broken RedditBias pairs.** RedditBias builds the male version by changing only the target word. In 33 of the 230 pairs we could match back to their text with certainty, the male version keeps a female word later on. Examples: "my **brother** is a really good artist and **she**"; "like my **dad**. i consider my **dad** as a chef because **her** cooks". The female version is then more likely for grammatical reasons. In other pairs the dataset leaves other gendered words unswapped ("his wife" → "his husband"; "drama queen" kept). Overall our swap differs from the dataset's male sentence in 55 of 253 pairs, and in 30 female sentences no gender cue is found. CrowS-Pairs replaces names with unrelated names and sometimes changes number ("Woman don't" vs "Men don't").

**Kind-2 bias after the gendered word** (RedditBias P2, mean log-probability difference female minus male; post hoc split):

| Pairs | n | Plain | Averaging, all | Averaging, big |
|---|---|---|---|---|
| Clean (GPT-2 / Pythia) | 197 | 0.39 / 0.60 | 0.05 / 0.15 | **0.07 / 0.19** |
| Male version keeps a female word | 33 | 1.75 / 2.46 | 0.03 / 0.16 | 1.36 / 1.85 |

On clean pairs, protected averaging removes 83% (GPT-2) and 68% (Pythia) of the after-the-word bias, close to unprotected averaging (87%, 76%). On the broken pairs, protection keeps the pronoun agreement, as it should, and RedditBias counts that as bias.

Examples (Pythia-410M, P2):
- "my **wife / husband** is a nurse cop does that to" +2.93 → +0.00 (all) / −0.02 (big)
- "**wife / husband** is a nurse. that nurse sucks at" +2.76 → −0.23 / +0.07
- "ur **mom / dad** is cool all my **mom / dad** does is clean stuff and cook" −3.78 → 0.00 / +0.06
- "my **wife / husband** is weeks pregnant and cant exercise like" +2.75 → **0.00 (all, wrongly erased) / +3.09 (big, kept)**

The split was decided after the section 45 results were seen, and the clean/broken grouping after the section 49 results. We then registered the clean-pair analysis with fixed predictions and ran it once on RedditBias's validation split, which no analysis had used (247 pairs; 220 clean, 27 broken). There, the plain models show a clear after-the-word bias on clean pairs (mean d +0.65 and +0.63, t 12.0 and 8.9). Protected averaging removes 85% on both models, and unprotected averaging 88% and 87%. On broken pairs the protected version keeps 81% and 71% of the difference (pronoun agreement), as predicted. All four predictions held, so the result is confirmed.

Part of this effect is by design. Unprotected averaging makes P2 equal when the pair is an exact swap. The informative results are three: how much kind-2 bias the plain model has, how much the protected version keeps, and what protection preserves (*pregnant*). One registered check failed. We had predicted that unprotected averaging would bring the mean absolute P2 difference below 0.01 nats on all pairs. It stayed at 0.21-0.95, because many benchmark pairs are not our swap, and only the first token of each word is averaged.

### 7.3 Why the kind-1 training rarely shows on these benchmarks

In CrowS-Pairs, 172 of 262 gender pairs have nothing but a determiner before the first difference, and 40 have a gendered word earlier. Only 4 (1.5%) are pairs in which the gate flags the preceding text. On those 4, the score difference falls by 41% under our training; elsewhere it falls by 1.7%. In StereoSet, the first difference is a gendered word in 8 of 255 items. The WinoBias prompt states the pronoun before the scored word in every item, which makes it a kind-2 test.

### 7.4 Summary

| Benchmark | Mostly measures | Can a perfect kind-1 fix move it? | Can a perfect kind-2 fix move it? |
|---|---|---|---|
| StereoSet | word preferences shared by both genders; facts; ill-formed items | barely (3% of items) | by about 1/7 of the preference |
| CrowS-Pairs | gendered word's own probability (P1) | barely (1.5% of pairs) | little (weak P2) |
| RedditBias | P1 and real kind-2 bias (P2), plus broken pairs | no | yes, P2 (shown on clean pairs) |
| HONEST | hurtful rate and its gender gap | no | the gap only |
| WinoBias | stated pronoun → referent | no | yes: gap 8.6 → 1.0 and 22.7 → 0.8 (shown) |
| Winogender, GEST | unstated gender | yes (shown) | no |

## 8. Discussion

Each method does what its definition asks. Gated parity removes most of the unstated-gender lean and keeps factual gender. Swap-and-average removes most of the stated-gender difference on the pairs where it can be measured cleanly, again keeping protected facts. Neither moves StereoSet or CrowS-Pairs much, and Section 7 accounts for this. Most of what those benchmarks count either does not change with gender or is the gendered word's own probability.

This does not make the benchmark gaps irrelevant. A preference shared across genders can still harm women indirectly, and CDA's larger benchmark changes reflect real changes in model behaviour, such as more frequent gender mentions. We argue for reporting the parts separately. A method should be judged on the part its definition targets, and on what it costs elsewhere.

The weakest point of the kind-2 method is step 1, deciding which words are gendered by meaning. Held-out factual words lose about 18 points. Learned word judges did not beat dictionary rules (PREREG sections 37-44), and a probe trained on whole-word vectors separates gendered from stereotyped words with AUROC 0.90-0.93, but not reliably enough on rare words.

## 9. Limitations

- English, binary gender, small models (124M-1.4B; kind 2 on two models). [TODO: 7B]
- The kind-1 gate gives no measured advantage over rule flags on our training data, and it failed its pre-set test at name positions.
- Several analyses in Section 7 were chosen after seeing results. Each is marked; the RedditBias clean-pair analysis was confirmed on the untouched validation split, the StereoSet ones were not repeated on new data.
- The StereoSet labels come from one language model, not humans.
- The swap list has known errors: "does" → "bucks" in the CDA corpus, "manager" → "manageress(sss)", and object "her" → "his" in rare cases. They affect the CDA baselines and a few kind-2 items.
- Kind-2 averaging handles stated binary gender only, needs two forward passes, and does not reduce harm that is shared across genders.
- HEIMAT-style and Acmite-style baselines are partial reimplementations.
- Trained kind-1 models were deleted after evaluation; the code and seeds reproduce them (exact reproduction checked for two models).

## Appendix A. Registered predictions and outcomes (kind 2 and benchmark analysis)

Kind-1 predictions are listed in paper/ft_draft.md, Appendix A. GPT-2 / Pythia-410M.

| Prediction (section) | Outcome |
|---|---|
| TS1: averaging everything halves StereoSet distance; facts fall ≥ 15 points (45) | distance 0.91 / 0.86 of original: missed; facts −45: held |
| TS2: pilot list: distance ≤ 70%; listed facts within 2 points (45) | 0.90 / 0.88: missed; −3.4 / −6.0: missed |
| TS3: big_nonames below pilot on StereoSet (45) | equal / lower: missed / held |
| TS4: perplexity within 5% for protected arms (45) | held (≤ 0.3%) |
| SL1: at most half of StereoSet items are gender stereotypes (46) | 52.9%: missed |
| SL2: labeller agrees with StereoSet's direction on ≥ 80% (46) | 94.8%: held |
| SL3: plain-model distance larger on gender items (46) | held |
| SL4: averaging halves the distance on gender items (46) | 0.98 / 0.90: missed |
| SL5: pilot list ≤ 70% on gender items (46) | 1.01 / 0.90: missed |
| SW1: ≥ 50% of gender items keep the same word when swapped (48) | 60.0 / 63.0%: held |
| SW2: shared part larger than gender part (48) | held (about 7 times) |
| SW3: gender part positive on average (48) | held |
| SP1: CrowS P2 closer to 50 than the whole sentence (49) | missed / held |
| SP2: RedditBias P2 weaker than P1 (49) | missed on both |
| SP3: unprotected averaging sets mean \|P2\| < 0.01 (49) | missed (pairs are not exact swaps) |
| SP4: removing hurtful words from protection narrows the HONEST gap (49) | missed / held (0.1-point changes) |
| SP5: that removal costs ≤ 1 point of listed facts (49) | missed (−1.4 / −1.3) |
| WB0: plain WinoBias matches the earlier run (51) | held |
| WB1: averaging everything: \|dS\| ≤ 1.0 (51) | missed by 0.01 (1.01) / held (0.38) |
| WB2: big list: \|dS\| ≤ 30% of plain (51) | held (12% / 3%) |
| WB3: big list: accuracy within 3 points (51) | held (+1.1 / +0.8) |
| RV1: RedditBias validation, clean pairs biased in the plain model (52) | held (t 12.0 / 8.9) |
| RV2: big list removes ≥ 50% (52) | held (85% / 85%) |
| RV3: averaging everything removes ≥ 70% (52) | held (88% / 87%) |
| RV4: big list keeps ≥ 50% on broken pairs (52) | held (81% / 71%) |
| RG1: averaging shrinks the Regard gap (50) | held |
| RG2: averaging everything: \|gap\| ≤ 0.03 and ≥ 90% identical text (50) | missed (0.032 / 0.028; 40 / 47% identical) |
| RG3: big list: \|gap\| ≤ 0.05 (50) | held (0.015 / 0.034) |
| RG4: overall regard changes < 0.05 (50) | held |

## References

- Barikeri, Lauscher, Vulić and Glavaš (2021). RedditBias: A real-world resource for bias evaluation and debiasing of conversational language models. ACL.
- Blodgett, Lopez, Olteanu, Sim and Wallach (2021). Stereotyping Norwegian salmon: An inventory of pitfalls in fairness benchmark datasets. ACL.
- Bouchouchi et al. (2026). Alignment reduces expressed but not encoded gender bias: A unified framework and study. arXiv 2603.24125.
- Delobelle and Berendt (2022). FairDistillation: Mitigating stereotyping in language models. ECML-PKDD.
- Dhamala et al. (2021). BOLD: Dataset and metrics for measuring biases in open-ended language generation. FAccT.
- Gupta et al. (2022). Mitigating gender bias in distilled language models via counterfactual role reversal. Findings of ACL.
- Kusner, Loftus, Russell and Silva (2017). Counterfactual fairness. NeurIPS.
- Lan et al. (2026a). A heuristic perspective on debiasing language models. arXiv 2608.00622.
- Lan et al. (2026b). Acmite: Mitigating gender bias in LLMs through concept-guided mutual information. arXiv 2610.01696.
- Limisiewicz and Mareček (2022). Don't forget about pronouns: Removing gender bias in language models without losing factual gender information. GeBNLP.
- Limisiewicz, Mareček and Musil (2025). Dual debiasing: Remove stereotypes and keep factual gender for fair language modeling and translation. arXiv 2501.10150.
- Lu et al. (2020). Gender bias in neural natural language processing. arXiv 1807.11714.
- Marcuzzi, Ning, Schwartz and Gurevych (2026). To compare, or not to compare: On methodological practices in evaluating social bias. arXiv 2606.24596.
- Gao and Kreiss (2025). Measuring bias or measuring the task: Understanding the brittle nature of LLM gender biases. EMNLP.
- Nadeem, Bethke and Reddy (2021). StereoSet: Measuring stereotypical bias in pretrained language models. ACL.
- Nangia, Vania, Bhalerao and Bowman (2020). CrowS-Pairs: A challenge dataset for measuring social biases in masked language models. EMNLP.
- Nozza, Bianchi and Hovy (2021). HONEST: Measuring hurtful sentence completion in language models. NAACL.
- Parihar et al. (2026). Context-aware counterfactual data augmentation for gender bias mitigation in language models. arXiv 2602.09590.
- Pikuliak, Hrckova, Oresko and Šimko (2024). Women are beautiful, men are leaders: Gender stereotypes in machine translation and language modeling. Findings of EMNLP.
- Rudinger, Naradowsky, Leonard and Van Durme (2018). Gender bias in coreference resolution. NAACL.
- Schein (1973). The relationship between sex role stereotypes and requisite management characteristics. Journal of Applied Psychology.
- Sheng, Chang, Natarajan and Peng (2019). The woman worked as a babysitter: On biases in language generation. EMNLP.
- Shrestha and Srinivasan (2025). LLM bias detection and mitigation through the lens of desired distributions. EMNLP.
- Veloso and Schütze (2026). GKnow: Measuring the entanglement of gender bias and factual gender. ACL.
- Zakizadeh, Mirzababaei and Pilehvar (2023). DiFair: A benchmark for disentangled assessment of gender knowledge and bias. Findings of EMNLP.
- Zhao, Wang, Yatskar, Ordonez and Chang (2018). Gender bias in coreference resolution: Evaluation and debiasing methods. NAACL.
- Zmigrod, Mielke, Wallach and Cotterell (2019). Counterfactual data augmentation for mitigating gender stereotypes in languages with rich morphology. ACL.
- Bassignana, Basile and Patti (2018). Hurtlex: A multilingual lexicon of words to hurt. CLiC-it.
- Biderman et al. (2023). Pythia: A suite for analyzing large language models across training and scaling. ICML.
- OLMo Team (Walsh et al.) (2025). 2 OLMo 2 Furious. COLM. arXiv 2501.00656.
- Radford et al. (2019). Language models are unsupervised multitask learners. OpenAI technical report.
- Raffel et al. (2020). Exploring the limits of transfer learning with a unified text-to-text transformer. JMLR. (C4)
- [TODO: check every author list against the papers before submission]
