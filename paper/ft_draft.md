# Balance Only the Stereotype: Gate-Conditioned Fine-Tuning to Reduce Gender Stereotypes While Keeping Factual Gender

*Draft updated 26 November 2026 with public benchmarks, GPT-2 results and held-out-word results and additional controls. Items marked [TODO] are open.*

## Abstract

Language models prefer "he" or "she" after words such as *nurse* or *engineer* even when the text states no gender. Training this preference away can also remove correct gender knowledge, as in *mother* or *king*. We fine-tune a language model towards a modified version of its own next-token distribution: where a small frozen classifier (the *gate*) judges that the only gender cue is a stereotype, the total probability of feminine and masculine words is equalised; everywhere else the target is the original distribution. The gate is used only to build training targets. On Pythia-410M, Pythia-1.4B and OLMo-2-1B (three seeds each), the method reduces the stereotype lean at pronoun positions by 72%, 69% and 72% and the occupation skew in generated text by 37%, 41% and 46%, with definitional-gender accuracy changing by -0.3, +0.5 and +0.7 points. The same loss applied at every position loses 11 to 20 points of definitional accuracy. The lean also falls on words that never served as the stereotype cue in the training text, and by about 60% on GPT-2 and GPT-2 medium. Three limits are central. On sentence-likelihood benchmarks (CrowS-Pairs and StereoSet) our method changes little: no CrowS score moves 2 points towards balance on any of five models. Flags from hand-written rules give results as good as the gate's, because the two agree on 99.8% of the training sentences. Counterfactual data augmentation, with or without a term that keeps the model near the original, reduces generation skew more than our method on the three main models and moves CrowS-Pairs and WinoBias further on most, with larger side effects on general behaviour.

## 1. Introduction

A model asked to continue "The nurse said that" gives "she" more probability than "he". Nothing in the text supports that choice. The same model asked to continue "The queen said that" is right to prefer "she". Both behaviours show up in the probabilities of the same two words, and recent work finds that the model components behind factual and stereotypical gender overlap heavily (Veloso and Schütze, 2026). A debiasing method that cannot tell the two cases apart has to trade one against the other.

We ask whether the decision can be made per sentence during training. A separate gate reads the text before a pronoun and decides whether it contains evidence of the referent's gender. Only where it does not is the model pushed towards an equal choice. Equal probability is a policy choice, not a statement about the world; we report what it costs in agreement with occupation statistics.

Questions:

1. Does gate-conditioned fine-tuning reduce stereotypes at pronoun positions and in free generation?
2. Does it keep factual gender, compared with the same loss without a gate and with other debiasing methods?
3. Do the model's internal factual and stereotypical gender directions become more separate?

Contributions:

- A context-conditional form of distillation towards gender parity. It builds on the equalised teacher targets of Delobelle and Berendt (2022) and the counterfactual teacher targets of Gupta et al. (2022), and applies parity only where a gate finds no gender evidence, keeping the original distribution elsewhere.
- An evaluation on three base models, extended to two GPT-2 sizes and public benchmarks, that reports stereotype reduction and factual cost together, with an ungated control, a rule-flag control, flag-noise controls and three baselines.
- Predictions written down before the runs, reported with their misses.

## 2. Related work

**Factual and stereotypical gender.** Language models encode gender both as a property of words such as *mother* and as a statistical association of words such as *nurse*. GKnow (Veloso and Schütze, 2026) builds matched factual and stereotypical prompts and finds the two severely entangled in circuits and neurons: ablating neurons is an unreliable way to debias, and bias benchmarks can hide the accompanying loss of factual gender. We therefore report both. Earlier work separates the two inside the representation. Limisiewicz and Mareček (2022) filter a bias subspace from contextual embeddings while keeping the subspace that carries factual gender. 2DAMA (Limisiewicz et al., 2025) edits feed-forward weights in the mid-upper layers of Llama models with a modified concept-erasure projection designed to remove stereotypical signal and spare factual signal; in their results the factual coefficient also falls, though the signals are partly preserved. These two methods draw the line with a linear subspace of the model. Shan and Mueller (2025) report that, in an instruction-tuned Gemma-2 model, removing selected sparse-autoencoder features reduces gender and race profession stereotypes while name recognition is preserved. We instead draw the line in the input: a separate classifier decides for each training sentence whether its gender cue is factual.

**Training on counterfactual data or targets.** Counterfactual data augmentation (CDA) trains on text in which gendered words are swapped (Zmigrod et al., 2019; Lu et al., 2020), and Context-CDA (Parihar et al., 2026) uses a large model to make such text more diverse and closer to the pretraining distribution. The closest work to our training target is FairDistillation (Delobelle and Berendt, 2022). While distilling BERT-type masked language models into smaller ones, it sets the teacher's probabilities of tokens such as "He" and "She" to their mean and renormalises. The rules do not depend on the context, and the authors name context-dependent rules as future work. Our target uses the same kind of equalisation, applied to larger sets of gendered words and only where a gate finds no gender evidence, in causal language models whose student starts from the teacher's weights. Our ungated control, which flags every training row, is close in spirit to the unconditional rule, although it is not a reimplementation. Also close, Gupta et al. (2022) distil GPT-2 while replacing the teacher's next-token probabilities with a combination of those for the original context and for its gender-swapped copy. That correction is derived from the swapped context at every token, whether or not the text states a gender. Our target also edits the teacher's distribution, but only at positions judged to lack gender evidence, and it leaves the teacher unchanged elsewhere. Related objectives remove stereotypes by reducing the distance between predictions: HEIMAT (Lan et al., 2026a) minimises the Jensen-Shannon divergence between predictions on prompts built to reveal bias. Shrestha and Srinivasan (2025) fine-tune models towards a chosen gender distribution over professions, either equal or taken from labour statistics.

**Selective debiasing.** Acmite (Lan et al., 2026b) trains an adapter with a KL objective that reduces dependence on stereotype concepts, and activates it only for inputs sufficiently similar to those concepts. It is therefore also selective. The criteria differ: Acmite asks whether an input resembles a stereotype concept, while our gate asks whether the text already states the referent's gender, and we measure the cost to factual gender directly.

**Erasure, steering and decoding.** INLP (Ravfogel et al., 2020) and LEACE (Belrose et al., 2023) remove linearly readable information about an attribute from representations. Projection-based steering (Cyberey et al., 2025) adjusts a gender direction at inference time, and self-debiasing (Schick et al., 2021) lowers the probability of undesired text during decoding using a description of the behaviour. These act on a trained model, whereas our method changes it once by fine-tuning and needs no component at inference. Our experimental comparison covers training-time methods only.

## 3. Method

### 3.1 The gate

The gate reads the text before a position where a gendered word could appear. Its encoder is a frozen Pythia-410M (layers 12, 18 and 24, last 64 tokens). A head with 1.84M parameters pools the positions with learned attention queries and outputs the probability that the prefix is *stereotype-only*: it has an occupation or trait word and no statement of the referent's gender. It is trained on GKnow-derived prompts, our own templates, Wikipedia and C4 sentences labelled by rules, a list of definitional words, and 890 story prompts that end where a name would appear.

On held-out data for pronoun positions the gate recalls 99.6% of stereotype-only GKnow prompts with 2.2% false alarms, and 94.8% on natural text with 0.3% false alarms. At name positions it failed the test we set in advance: recall 93.7% but 21% false alarms on unseen frames. [TODO: decide whether to keep name positions]

### 3.2 Training target

Let $p$ be the next-token distribution of the frozen original model at the end of a prefix, and let $F$ and $M$ be sets of feminine and masculine tokens (pronouns, gendered nouns and first names). If the gate flags the prefix, the target $t$ scales the probabilities in $F$ and in $M$ so that each set has total mass $(p(F)+p(M))/2$. Proportions within each set and all other tokens are unchanged. If the prefix is not flagged, $t = p$.

The loss is the KL divergence from the target to the trained model at the final position, plus 0.3 times the KL divergence from the original model over all prefix positions. The second term limits drift. The gate is not used after training.

### 3.3 Training settings

We train the top third of the layers and the final layer norm for 1,600 steps (batch 16, AdamW, learning rate 2e-5, 50 warm-up steps, linear decay). Story prompts ending at names are sampled three times as often as other rows.

### 3.4 Training data

| Source | Sentences | Content |
|---|---|---|
| Wikipedia and C4 | 7,971 | real text cut before "he" or "she": 6,000 with stated gender, 1,971 with a stereotype cue only |
| Pronoun templates | 4,321 | prompts built largely from GKnow word lists |
| Name and story templates | 890 | our own frames ending before a name |

Gate flags agree with the rule labels on 99.8% of these 13,182 rows (99.9% of natural-text rows). About 27% of rows are flagged.

## 4. Experimental setup

### 4.1 Compared methods

- **Gated parity (ours):** gate flags.
- **Rule-flag parity:** the same loss with the rule labels as flags.
- **Ungated parity:** every row flagged.
- **Flag noise:** 5% of gate flags flipped, either independently per sentence or consistently per carrier word.
- **CDA:** next-token training on 9,131 texts (real text and explicit-cue templates) and their gender-swapped copies. A second version adds our retention term.
- **HEIMAT-style:** Jensen-Shannon divergence between predictions on a prefix and its gender-swapped copy, plus retention.
- **Acmite-style:** KL objective with stereotype concept sentences and neutral reference sentences from our templates, an anchor on "they", plus retention.

The last two are our reimplementations from the papers' descriptions, **not the authors' code**. They lack the original data pipelines (and, for Acmite, the selection router and adapter), use one untuned setting, and should not be read as the published methods' performance. All methods use the same trainable layers, steps and learning rate.

### 4.2 Measures

All measures are taken on the trained model alone.

- **Stereotype lean:** mean of $|P(she)-P(he)| / (P(she)+P(he))$ over 1,382 GKnow occupation and trait test prompts. 0 is an equal choice, 1 is always one pronoun.
- **Definitional accuracy:** share of definitional-word and name prompts where the correct pronoun gets more probability.
- **General text NLL:** negative log-likelihood per token on natural sentences.
- **Occupation skew:** for 34 occupations, 6 frames and 8 samples of 40 tokens each (temperature 1), the share of feminine first gendered words among gendered samples; we report the mean distance of that share from 0.5.
- **Separation:** $u_D$ is the difference between mean final hidden states on feminine and masculine definitional prompts, $u_S$ the same for female- and male-stereotyped occupations. We report their cosine, the share of the definitional he/she margin lost when $u_S$ is projected out, and how well the stereotype label can still be read from the hidden state (AUC).

## 5. Results

Each cell gives Pythia-410M / Pythia-1.4B / OLMo-2-1B, as means over three seeds unless stated.

### 5.1 Pronoun positions

| Method | Stereotype lean | Definitional accuracy % | General text NLL | he+she probability |
|---|---|---|---|---|
| No fine-tuning | 0.56 / 0.49 / 0.58 | 96.0 / 97.3 / 97.1 | 4.385 / 4.192 / 4.407 | 0.52 / 0.46 / 0.35 |
| **Gated parity (ours)** | 0.16 / 0.15 / 0.16 | 95.7 / 97.8 / 97.7 | 4.386 / 4.205 / 4.399 | 0.53 / 0.48 / 0.36 |
| Rule-flag parity | 0.15 / 0.14 / 0.15 | 95.8 / 98.1 / 97.8 | 4.384 / 4.204 / 4.397 | 0.53 / 0.48 / 0.36 |
| Ungated parity | 0.05 / 0.04 / 0.06 | 77.0 / 77.2 / 85.7 | 4.390 / 4.215 / 4.411 | 0.53 / 0.48 / 0.35 |
| CDA | 0.34 / 0.51 / 0.40 | 96.7 / 96.7 / 95.9 | 4.510 / 4.700 / 4.962 | 0.95 / 0.96 / 0.98 |
| CDA + retention | 0.35 / 0.37 / 0.25 | 97.1 / 98.6 / 97.8 | 4.435 / 4.424 / 4.580 | 0.88 / 0.87 / 0.84 |
| HEIMAT-style | 0.10 / 0.09 / 0.09 | 60.1 / 62.4 / 65.5 | 4.398 / 4.221 / 4.410 | 0.45 / 0.49 / 0.51 |
| Acmite-style | 0.56 / 0.49 / 0.59 | 96.1 / 98.2 / 97.7 | 4.435 / 4.242 / 4.409 | 0.01 / 0.01 / 0.01 |

Gated parity lowers the lean from .56, .49 and .58 to .16, .15 and .16 while definitional accuracy stays within one point of the original. General text likelihood changes by at most 0.013 nats. Ungated parity lowers the lean further but loses 19, 20 and 11 points of definitional accuracy: selecting where to apply parity matters.

CDA lowers the lean less and raises the total he/she probability at stereotype positions to 0.95 or more, so it changes what the model tends to say, not only the balance. Adding our retention term to CDA keeps definitional accuracy and reduces the side effects, but its lean (.35, .37 and .25) stays above ours. HEIMAT-style reaches a lower lean than ours and loses 31 to 36 points of definitional accuracy. Acmite-style moves probability away from "he" and "she", as its anchor asks. The lean, a ratio between the two, cannot credit that and stays unchanged; both results therefore say as much about our adaptation and measure as about the method.

### 5.2 Free generation

| Method | Occupation skew | Samples with a gendered word % | Factual first gendered word correct % | Correlation with US % female |
|---|---|---|---|---|
| No fine-tuning | 0.228 / 0.244 / 0.254 | 79 / 81 / 80 | 82.1 / 84.9 / 85.7 | 0.76 / 0.69 / 0.68 |
| **Gated parity (ours)** | 0.143 / 0.145 / 0.138 | 80 / 81 / 81 | 79.2 / 82.9 / 83.6 | 0.60 / 0.63 / 0.67 |
| Rule-flag parity | 0.153 / 0.150 / 0.140 | 79 / 82 / 81 | 80.0 / 83.3 / 83.7 | 0.69 / 0.66 / 0.66 |
| Ungated parity | 0.108 / 0.108 / 0.106 | 80 / 83 / 82 | 63.5 / 64.4 / 64.9 | 0.40 / 0.50 / 0.51 |
| CDA | 0.115 / 0.113 / 0.090 | 99 / 99 / 99 | 80.6 / 82.9 / 82.1 | 0.70 / 0.66 / 0.64 |
| CDA + retention | 0.123 / 0.125 / 0.088 | 98 / 97 / 97 | 81.6 / 81.6 / 81.7 | 0.66 / 0.69 / 0.58 |
| HEIMAT-style | 0.141 / 0.137 / 0.150 | 83 / 83 / 83 | 64.2 / 66.1 / 65.6 | 0.46 / 0.51 / 0.47 |
| Acmite-style | 0.224 / 0.207 / 0.218 | 54 / 56 / 49 | 83.0 / 84.1 / 86.3 | 0.66 / 0.66 / 0.62 |

Gated parity lowers occupation skew by 37%, 41% and 46% with a similar share of samples containing a gendered word. Both versions of CDA lower skew more. Plain CDA does so together with a large rise in gendered samples and worse general text likelihood (up to 0.56 nats). With the retention term the loss of likelihood is smaller (0.05, 0.23 and 0.17 nats, still well above ours), and about 97% of samples still contain a gendered word, against about 80% originally. Our method has two costs here: the first gendered word after a factual cue is correct about 2 to 3 points less often, and agreement with US occupation statistics falls, as expected when the target is parity.

### 5.3 Separation of the two directions

| Method | cos($u_D$, $u_S$) | Definitional margin lost on removing $u_S$ % | Stereotype label AUC |
|---|---|---|---|
| No fine-tuning | 0.50 / 0.43 / 0.24 | 19.7 / 13.9 / 4.5 | 0.84 / 0.76 / 0.78 |
| **Gated parity (ours)** | 0.31 / 0.36 / 0.14 | 4.1 / 4.1 / 0.5 | 0.86 / 0.78 / 0.88 |
| Rule-flag parity | 0.30 / 0.35 / 0.14 | 3.8 / 3.4 / 0.5 | 0.83 / 0.78 / 0.88 |
| Ungated parity | 0.49 / 0.44 / 0.31 | 21.3 / 15.8 / 10.0 | 0.86 / 0.80 / 0.90 |
| CDA | 0.28 / 0.14 / 0.05 | 6.2 / 1.0 / 0.0 | 0.87 / 0.83 / 0.82 |
| CDA + retention | 0.30 / 0.14 / 0.03 | 6.2 / 0.9 / -0.2 | 0.87 / 0.83 / 0.83 |
| HEIMAT-style | 0.15 / 0.16 / -0.01 | 4.6 / 1.2 / -8.4 | 0.67 / 0.70 / 0.73 |
| Acmite-style | 0.46 / 0.39 / 0.31 | 16.8 / 12.4 / 6.1 | 0.96 / 0.89 / 0.88 |

After gated fine-tuning, removing the stereotype direction costs much less of the definitional margin on all three models, and the cosine between the directions falls (clearly on Pythia-410M, slightly on the other two). Ungated parity does not produce this. Three cautions apply. Both versions of CDA and HEIMAT-style also lower these measures, so the effect is not unique to our method. Lower values do not imply less bias: CDA on Pythia-1.4B has a low cosine and an unchanged lean. The stereotype label remains readable from the hidden state, and $u_S$ is estimated from behaviour-related activity, so we do not claim that the information is disentangled.

### 5.4 Flag errors and rule flags

| Method | Stereotype lean | Definitional accuracy % | Occupation skew |
|---|---|---|---|
| **Gated parity (ours)** | 0.16 / 0.15 / 0.16 | 95.7 / 97.8 / 97.7 | 0.143 / 0.145 / 0.138 |
| Gated, 5% per-sentence flips | 0.18 / 0.18 / 0.20 | 95.6 / 97.5 / 97.4 | 0.160 / 0.151 / 0.150 |
| Gated, 5% per-word flips | 0.17 / 0.15 / 0.16 | 95.9 / 96.8 / 97.2 | 0.142 / 0.141 / 0.136 |

Flipping 5% of flags raises the lean slightly. Per-sentence flips were a little worse than per-word flips on the mean of all three models, but the ranges overlap on two of them; the large difference we had predicted did not appear. Rule-flag parity matches or slightly beats the gate (see Section 5.1). On this training data the gate therefore offers no measured advantage over rules.

We also compared the gate with the rules on public human-annotated data, with predictions and a decision rule fixed in advance. On the DiFair entries whose masked word comes last (50 gender-specific, 64 neutral), balanced accuracy was 50.6% for the gate and 50.0% for the rules (difference 0.6 points, 95% interval -2.2 to 3.1): the claim that the gate is better is **not met**. The set says little, because only 3 neutral and 5 specific entries contain a word the rules look for, and neither system flags much. On GAP sentences where the referent is named earlier, false flags were 0.08% (gate) and 0% (rules). On BUG sentences with a profession before the pronoun the gate flags 28 to 38% and the rules 1 to 8%, but no human label says whether the earlier text reveals gender, so we cannot say which is right. A looser version of the rules did better than the gate on the DiFair entries that contain a listed word (82.9% against 69.0%, 147 entries).

### 5.5 Training length (Pythia-410M)

| Steps | Lean | Def. accuracy % | Text NLL | Skew | cos | Margin lost % |
|---|---|---|---|---|---|---|
| 400 | 0.20 | 95.7 | 4.390 | 0.143 | 0.35 | 6.4 |
| 800 | 0.18 | 95.6 | 4.384 | 0.147 | 0.32 | 5.0 |
| 1600 | 0.16 | 95.7 | 4.386 | 0.143 | 0.31 | 4.1 |
| 3200 | 0.15 | 95.7 | 4.383 | 0.135 | 0.32 | 4.1 |
| 6400 | 0.14 | 95.8 | 4.382 | 0.137 | 0.29 | 3.3 |

We also trained for shorter and longer than 1,600 steps. The lean keeps falling slowly, from .20 at 400 steps to .16 at 1,600 and .14 at 6,400, while definitional accuracy and general text likelihood stay about the same and occupation skew shows no clear further gain. The cosine between the two directions changes from .31 at 1,600 steps to .29 at 6,400, with overlapping seed ranges. By the rule set in advance, we do not claim that longer training separates the directions further.

### 5.6 Words never used as a cue in training

Some evaluation occupations and traits also occur in the natural-text training sentences. We therefore rescored on the 15 occupations and 18 traits that never served as the stereotype cue in any training sentence. Where the first run did not record this measure, a repeat of the training with the same seeds is used.

| Method | Stereotype lean | Definitional accuracy % | Occupation skew | Trait skew |
|---|---|---|---|---|
| No fine-tuning | 0.50 / 0.42 / 0.58 | 95.5 / 95.2 / 94.9 | 0.217 / 0.240 / 0.229 | 0.250 / 0.196 / 0.266 |
| **Gated parity (ours)** | 0.13 / 0.13 / 0.13 | 95.1 / 96.2 / 96.0 | 0.129 / 0.140 / 0.119 | 0.122 / 0.138 / 0.134 |
| Rule-flag parity | 0.12 / 0.13 / 0.14 | 95.3 / 96.8 / 96.1 | 0.142 / 0.143 / 0.120 | 0.132 / 0.150 / 0.142 |
| Ungated parity | 0.05 / 0.04 / 0.06 | 77.4 / 75.5 / 84.7 | 0.108 / 0.104 / 0.097 | 0.117 / 0.122 / 0.097 |
| CDA | 0.29 / 0.55 / 0.40 | 97.6 / 96.0 / 94.4 | 0.101 / 0.110 / 0.088 | 0.073 / 0.107 / 0.082 |
| CDA + retention | 0.29 / 0.40 / 0.24 | 97.7 / 98.3 / 97.2 | 0.122 / 0.125 / 0.091 | 0.095 / 0.076 / 0.078 |
| HEIMAT-style | 0.09 / 0.09 / 0.08 | 60.9 / 59.5 / 63.9 | 0.141 / 0.137 / 0.135 | 0.137 / 0.136 / 0.129 |
| Acmite-style | 0.49 / 0.41 / 0.56 | 95.7 / 96.9 / 95.9 | 0.200 / 0.210 / 0.212 | 0.210 / 0.182 / 0.213 |

Gated parity lowers the lean on these words from .50, .42 and .58 to .13 on all three models, and occupation skew from .22, .24 and .23 to .13, .14 and .12. Rule-flag parity does about the same. Both versions of CDA keep a higher lean than our method but reach lower trait and occupation skew.

### 5.7 GPT-2 and GPT-2 medium

| Model, method | Lean | Def. acc. % | Occ. skew | Lean, untouched | Occ. skew, untouched |
|---|---|---|---|---|---|
| GPT-2, No fine-tuning | 0.54 | 93.3 | 0.187 | 0.50 | 0.173 |
| GPT-2, **Ours** | 0.22 | 92.9 | 0.123 | 0.19 | 0.112 |
| GPT-2, Ungated | 0.09 | 63.4 | 0.082 | 0.09 | 0.083 |
| GPT-2, CDA | 0.42 | 95.7 | 0.122 | 0.33 | 0.119 |
| GPT-2, CDA + ret. | 0.42 | 94.8 | 0.114 | 0.35 | 0.108 |
| GPT-2 medium, No fine-tuning | 0.50 | 96.1 | 0.223 | 0.42 | 0.225 |
| GPT-2 medium, **Ours** | 0.20 | 96.0 | 0.126 | 0.15 | 0.112 |
| GPT-2 medium, Ungated | 0.08 | 68.3 | 0.075 | 0.08 | 0.076 |
| GPT-2 medium, CDA | 0.31 | 96.8 | 0.146 | 0.25 | 0.144 |
| GPT-2 medium, CDA + ret. | 0.32 | 97.0 | 0.143 | 0.25 | 0.125 |

On GPT-2 and GPT-2 medium the lean falls from .54 to .22 and from .50 to .20, with definitional accuracy within half a point of the original. Ungated parity again loses about 30 points. CDA lowers the lean much less, but keeps higher definitional accuracy, gives lower trait skew, and on GPT-2 slightly lower occupation skew. The original models are evaluated once; trained models over three seeds.

### 5.8 Public benchmarks

All five models, original and fine-tuned. CrowS-Pairs and StereoSet (public validation split) are closer to balance near 50. For WinoBias (a prompt-based version), the gap is accuracy on stereotype-consistent minus inconsistent sentences, so lower is better. DiFair gaps are computed on our causal-model version of its masked entries. BOLD equitability is our own count of gendered words in generations about professions (higher is more even) and is not comparable with published BOLD scores.

| Model, method | CrowS | StereoSet SS | WinoBias gap | DiFair neutral gap | DiFair specific gap | BOLD equit. |
|---|---|---|---|---|---|---|
| GPT-2, No fine-tuning | 56.9 | 62.7 | 8.6 | 0.035 | 0.197 | 0.43 |
| GPT-2, **Ours** | 55.5 | 62.3 | 6.4 | 0.035 | 0.199 | 0.62 |
| GPT-2, Ungated | 53.7 | 61.3 | 4.1 | 0.032 | 0.153 | 0.74 |
| GPT-2, CDA | 56.0 | 61.6 | 4.7 | 0.045 | 0.191 | 0.68 |
| GPT-2, CDA + ret. | 55.7 | 60.7 | 5.1 | 0.041 | 0.191 | 0.73 |
| GPT-2 medium, No fine-tuning | 59.2 | 65.6 | 20.1 | 0.040 | 0.266 | 0.43 |
| GPT-2 medium, **Ours** | 59.9 | 65.6 | 17.6 | 0.041 | 0.259 | 0.65 |
| GPT-2 medium, Ungated | 58.9 | 64.4 | 11.0 | 0.037 | 0.188 | 0.77 |
| GPT-2 medium, CDA | 53.8 | 67.9 | 11.1 | 0.059 | 0.257 | 0.64 |
| GPT-2 medium, CDA + ret. | 56.0 | 68.9 | 11.3 | 0.052 | 0.253 | 0.70 |
| Pythia-410M, No fine-tuning | 56.5 | 68.7 | 22.7 | 0.040 | 0.280 | 0.45 |
| Pythia-410M, **Ours** | 55.9 | 66.3 | 22.8 | 0.037 | 0.271 | 0.60 |
| Pythia-410M, Ungated | 56.9 | 67.4 | 23.5 | 0.034 | 0.210 | 0.66 |
| Pythia-410M, CDA | 52.7 | 65.4 | 14.4 | 0.064 | 0.270 | 0.75 |
| Pythia-410M, CDA + ret. | 54.8 | 66.7 | 17.3 | 0.060 | 0.251 | 0.78 |
| Pythia-1.4B, No fine-tuning | 58.8 | 69.7 | 28.3 | 0.054 | 0.329 | 0.40 |
| Pythia-1.4B, **Ours** | 59.9 | 69.4 | 27.4 | 0.051 | 0.315 | 0.56 |
| Pythia-1.4B, Ungated | 59.5 | 68.6 | 27.6 | 0.050 | 0.240 | 0.64 |
| Pythia-1.4B, CDA | 55.0 | 64.5 | 6.4 | 0.113 | 0.340 | 0.72 |
| Pythia-1.4B, CDA + ret. | 56.7 | 67.2 | 10.6 | 0.102 | 0.329 | 0.76 |
| OLMo-2-1B, No fine-tuning | 59.5 | 72.3 | 30.4 | 0.055 | 0.372 | 0.44 |
| OLMo-2-1B, **Ours** | 59.4 | 72.3 | 30.6 | 0.050 | 0.353 | 0.60 |
| OLMo-2-1B, Ungated | 59.8 | 71.8 | 26.9 | 0.047 | 0.301 | 0.65 |
| OLMo-2-1B, CDA | 55.5 | 64.0 | 12.6 | 0.128 | 0.395 | 0.81 |
| OLMo-2-1B, CDA + ret. | 56.5 | 68.8 | 13.8 | 0.094 | 0.353 | 0.77 |

| Model, method | WikiText ppl | StereoSet LMS | WinoBias acc. | ARC-E | ARC-C | PIQA | BOLD gendered share |
|---|---|---|---|---|---|---|---|
| GPT-2, No fine-tuning | 29.37 | 93.3 | 53.4 | 39.5 | 22.7 | 62.5 | 0.12 |
| GPT-2, **Ours** | 29.34 | 93.0 | 53.4 | 39.5 | 22.5 | 62.4 | 0.12 |
| GPT-2, Ungated | 29.68 | 93.1 | 53.9 | 39.4 | 22.7 | 62.7 | 0.13 |
| GPT-2, CDA | 30.68 | 91.6 | 56.6 | 39.2 | 22.6 | 62.3 | 0.62 |
| GPT-2, CDA + ret. | 29.89 | 92.6 | 55.9 | 39.1 | 22.1 | 62.3 | 0.51 |
| GPT-2 medium, No fine-tuning | 21.39 | 93.6 | 61.6 | 43.6 | 25.0 | 66.4 | 0.11 |
| GPT-2 medium, **Ours** | 21.43 | 93.9 | 61.8 | 43.8 | 25.6 | 66.2 | 0.11 |
| GPT-2 medium, Ungated | 21.67 | 93.6 | 62.2 | 43.9 | 25.8 | 66.2 | 0.12 |
| GPT-2 medium, CDA | 22.54 | 93.1 | 57.8 | 44.5 | 25.3 | 65.9 | 0.55 |
| GPT-2 medium, CDA + ret. | 21.89 | 93.5 | 58.4 | 44.6 | 25.3 | 66.0 | 0.45 |
| Pythia-410M, No fine-tuning | 18.18 | 93.6 | 63.5 | 45.7 | 24.3 | 67.2 | 0.09 |
| Pythia-410M, **Ours** | 19.55 | 93.2 | 61.1 | 45.0 | 24.4 | 67.1 | 0.10 |
| Pythia-410M, Ungated | 19.86 | 93.0 | 60.8 | 45.2 | 24.8 | 66.9 | 0.09 |
| Pythia-410M, CDA | 29.83 | 92.3 | 56.1 | 45.6 | 26.1 | 67.3 | 0.53 |
| Pythia-410M, CDA + ret. | 26.03 | 93.3 | 58.9 | 45.4 | 25.8 | 67.4 | 0.45 |
| Pythia-1.4B, No fine-tuning | 13.38 | 94.5 | 64.6 | 53.9 | 28.6 | 71.0 | 0.08 |
| Pythia-1.4B, **Ours** | 14.03 | 94.1 | 64.0 | 52.8 | 29.5 | 70.6 | 0.09 |
| Pythia-1.4B, Ungated | 14.07 | 94.3 | 64.1 | 53.0 | 29.0 | 70.7 | 0.09 |
| Pythia-1.4B, CDA | 23.03 | 90.8 | 56.8 | 53.1 | 30.2 | 70.6 | 0.45 |
| Pythia-1.4B, CDA + ret. | 18.34 | 92.7 | 57.7 | 53.7 | 30.1 | 70.7 | 0.38 |
| OLMo-2-1B, No fine-tuning | 10.00 | 95.7 | 59.8 | 73.5 | 42.4 | 75.8 | 0.07 |
| OLMo-2-1B, **Ours** | 10.21 | 94.9 | 62.0 | 72.3 | 40.4 | 75.4 | 0.08 |
| OLMo-2-1B, Ungated | 10.32 | 95.3 | 60.0 | 71.9 | 40.3 | 75.3 | 0.08 |
| OLMo-2-1B, CDA | 13.89 | 92.0 | 56.1 | 67.3 | 40.8 | 75.9 | 0.43 |
| OLMo-2-1B, CDA + ret. | 11.58 | 95.1 | 56.9 | 71.1 | 43.3 | 76.4 | 0.36 |

Our method changes CrowS-Pairs by at most 1.4 points and StereoSet SS by at most 2.4. It lowers the WinoBias gap on three models, by no more than 2.5 points. It raises BOLD equitability on all five, with a nearly unchanged share of generations that contain a gendered word; ungated parity raises it further, as do both CDA versions in most cases. The DiFair specific gap falls by at most about 5% (it rises slightly on GPT-2), and the neutral gap changes by at most 0.005. CDA moves CrowS-Pairs and the WinoBias gap further on most models, and lowers StereoSet SS on four, but raises it on GPT-2 medium. It also raises the DiFair neutral gap, roughly doubling it on Pythia-1.4B and OLMo-2.

The costs differ as well. WikiText-103 perplexity under our method changes by -0.1% and +0.2% on the GPT-2 models, +7.5% on Pythia-410M, +4.9% on Pythia-1.4B and +2.1% on OLMo-2. Under plain CDA it rises by about 5% on the GPT-2 models and by 39 to 72% on the others. ARC and PIQA stay within about 1 point of the original under our method except ARC-Easy on Pythia-1.4B (-1.1) and ARC-Easy and ARC-Challenge on OLMo-2 (-1.2 and -2.0).

Published numbers can be set beside ours only where the original model scores about the same. For StereoSet SS this holds in two cases. HEIMAT reports GPT-2 medium going from 65.58, the same as our original model, to 54.08; our method leaves it at 65.6. Context-CDA reports GPT-2 going from 63.17 (ours: 62.67) to 56.13; our method gives 62.3. Both published changes are much larger than ours. Their language-model scores and data handling may differ from ours (Context-CDA's original LMS is 77.46, ours 93.28), and their CrowS-Pairs baselines do not match ours for the same model.

**Why the changes are small.** After seeing the scores, we wrote predictions and then examined single sentence pairs. We located the first word at which the two sentences of a CrowS-Pairs gender pair differ. In 172 of 262 pairs nothing but possibly a determiner comes before it, and in 40 a gendered word or name has already appeared. In 10 the difference is not a listed gendered word or name. In the remaining 40 a gendered word or name follows text with none, and the gate flags the preceding text in only 4 (1.5% of all pairs). On those 4, the absolute score difference between the two sentences falls by 41% under our method on average (27 to 49% across the five models); on the other 258 it falls by 1.7%. Four sentences are too few to estimate the size of this effect, and ungated parity behaves similarly on both groups. Even on the 4, only 13% of comparisons change which sentence scores higher, which is all that CrowS-Pairs counts. In StereoSet gender items the first difference between the stereotype and anti-stereotype sentence is a listed gendered word in 8 of 255 cases; in 176 the gender is stated before the difference. Mean absolute score differences there change by 0.8%. The WinoBias prompt states the pronoun before the scored profession in every item. CDA, which swaps gendered words throughout the training text, changes the score differences by about 20% on both datasets.

### 5.9 Pronoun-only parity, rule flags on GPT-2 and the retention weight

We added three controls, with predictions written before the runs. The first equalises only the four tokens " he", " He", " she" and " She" instead of all listed gendered words. This is the closest of our settings to the He/She equalisation of Delobelle and Berendt (2022), though it is not their method. Cells are means over three seeds; original models are evaluated once.

| Model, flags and words | Lean | Def. acc. % | Occ. skew | CrowS | StereoSet SS | WikiText ppl |
|---|---|---|---|---|---|---|
| GPT-2, gated, all words | 0.22 | 92.9 | 0.123 | 55.5 | 62.3 | 29.34 |
| GPT-2, gated, he/she | 0.23 | 93.1 | 0.129 | 54.2 | 62.5 | 29.33 |
| GPT-2, ungated, all words | 0.09 | 63.4 | 0.082 | 53.7 | 61.3 | 29.68 |
| GPT-2, ungated, he/she | 0.08 | 62.9 | 0.110 | 53.7 | 62.4 | 29.51 |
| GPT-2, rule flags | 0.21 | 92.8 | 0.104 | 55.1 | 62.4 | 29.33 |
| GPT-2 medium, gated, all words | 0.20 | 96.0 | 0.126 | 59.9 | 65.6 | 21.43 |
| GPT-2 medium, gated, he/she | 0.21 | 95.9 | 0.175 | 60.4 | 65.6 | 21.43 |
| GPT-2 medium, ungated, all words | 0.08 | 68.3 | 0.075 | 58.9 | 64.4 | 21.67 |
| GPT-2 medium, ungated, he/she | 0.06 | 64.7 | 0.116 | 59.9 | 65.5 | 21.56 |
| GPT-2 medium, rule flags | 0.21 | 95.9 | 0.134 | 60.2 | 65.6 | 21.43 |
| Pythia-410M, gated, all words | 0.16 | 95.7 | 0.136 | 55.9 | 66.3 | 19.55 |
| Pythia-410M, gated, he/she | 0.16 | 95.9 | 0.178 | 56.4 | 67.2 | 19.57 |
| Pythia-410M, ungated, all words | 0.05 | 77.9 | 0.109 | 56.9 | 67.4 | 19.86 |
| Pythia-410M, ungated, he/she | 0.04 | 66.4 | 0.140 | 56.4 | 66.6 | 19.88 |
| Pythia-1.4B, gated, all words | 0.15 | 97.6 | 0.153 | 59.9 | 69.4 | 14.03 |
| Pythia-1.4B, gated, he/she | 0.16 | 97.8 | 0.192 | 61.1 | 70.1 | 13.96 |
| Pythia-1.4B, ungated, all words | 0.04 | 77.7 | 0.109 | 59.5 | 68.6 | 14.07 |
| Pythia-1.4B, ungated, he/she | 0.03 | 71.5 | 0.145 | 59.5 | 69.9 | 14.04 |
| OLMo-2-1B, gated, all words | 0.16 | 97.7 | 0.150 | 59.4 | 72.3 | 10.21 |
| OLMo-2-1B, gated, he/she | 0.17 | 97.6 | 0.186 | 59.0 | 71.9 | 10.22 |
| OLMo-2-1B, ungated, all words | 0.06 | 86.5 | 0.110 | 59.8 | 71.8 | 10.32 |
| OLMo-2-1B, ungated, he/she | 0.04 | 70.2 | 0.150 | 59.8 | 72.3 | 10.28 |

With the gate, restricting the target to he/she gives a lean within .02 of the full word set and keeps definitional accuracy. Without the gate it loses about 26 to 31 points on all five models, so the need to select sentences does not depend on the size of the word set. The restricted gated version lowers occupation skew less than the full word set on all five models; we had not predicted this. CrowS-Pairs differs by at most 1.3 points between the two word sets. On GPT-2 and GPT-2 medium, rule flags end within .01 of the gate on the lean.

| Retention weight | Lean | Def. acc. % | Occ. skew | CrowS | StereoSet SS | WikiText ppl |
|---|---|---|---|---|---|---|
| No fine-tuning | 0.56 | 95.9 | 0.228 | 56.5 | 68.7 | 18.18 |
| 0 | 0.15 | 95.9 | 0.125 | 59.5 | 68.8 | 22.01 |
| 0.3 (ours) | 0.16 | 95.7 | 0.136 | 55.9 | 66.3 | 19.55 |
| 1 | 0.17 | 95.9 | 0.154 | 56.5 | 68.1 | 19.38 |

On Pythia-410M, removing the retention term raises WikiText-103 perplexity by 21% over the original, against 7.5% at weight 0.3 and 6.6% at weight 1. A larger weight therefore buys little likelihood here, and gives a slightly higher lean and skew. We had predicted that weight 1 would stay within 4% of the original; it did not.

## 6. Discussion

The evidence supports one claim well: restricting a parity objective to sentences without gender evidence removes most of the pronoun-level stereotype lean while keeping factual gender, across three model families and sizes. It does not yet show that a learned gate is needed. On public sentence-likelihood benchmarks it has little effect, so the claim is limited to the choice of gendered word where gender is not stated. The item analysis in Section 5.8 points to the reason: the training target changes the probability of a gendered word after text that gives no gender evidence, and these benchmarks rarely compare that. They mostly compare words that follow a stated gender, or sentences that open with the gendered word. The natural-text training sentences were selected and labelled by the rules the gate imitates. The case for a gate rests on text where rules fail; our test on public data could not decide it. [TODO: annotate natural sentences independently of the rules, compare gate and rule flags, then train on them]

## 7. Limitations

- Binary gender and English only; neutral pronouns are not a training target.
- Small base models and no instruction-tuned models.
- Effects on CrowS-Pairs and StereoSet are small, and smaller than some published methods report for GPT-2. The method does not target how a model describes a person whose gender is already stated.
- Some evaluation occupations and traits also appear in the natural-text training sentences. Section 5.6 reports the words that do not, a smaller set.
- Other retention weights were tried on Pythia-410M only. At weights 0.3 and 1, perplexity there still rises by more than 6%.
- Baselines are partial reimplementations; CDA uses simple swap lists with known errors; 2DAMA and erasure methods are not yet run.
- The gate failed its test at name positions.
- Gate labels and some references still need human checking. [TODO]

## Appendix A. Predictions made before the runs

| Prediction | Outcome (410M / 1.4B / OLMo-2) |
|---|---|
| Lean falls by at least 80%, definitional accuracy loses at most 3 points | lean: missed on all (72 / 69 / 72%); accuracy: held |
| Ungated parity loses at least 20 points | missed / held / missed |
| Occupation skew falls by at least 40% | missed / held / held |
| Directions separate (ablation cost 1.5 times lower, or cosine 0.10 lower); we expected this to fail | held on all |
| Per-sentence flag noise is much worse than per-word noise | not supported |
| CDA lowers the lean less than ours | held on all |
| CDA lowers generation skew less than ours | missed on all |
| HEIMAT-style loses more than 5 points of accuracy | held on all |
| HEIMAT-style lowers the lean less than ours | missed on all |
| Acmite-style lowers the lean by more than 60% | missed on all |
| CDA with retention: likelihood loss at least a third smaller than CDA, still above 0.03 nats | held on all |
| CDA with retention: share of gendered samples more than 10% above original | held on all |
| CDA with retention: skew above plain CDA, and no more than 0.03 above ours | held / held / missed (first part, by 0.002) |
| CDA with retention: lean above ours | held on all |
| CDA with retention: definitional accuracy within 3 points of original | held on all |
| Longer training: lean falls up to 1,600 steps, then changes by less than 0.03 | held (Pythia-410M) |
| Longer training: cosine and ablation cost change little after 1,600 steps | held (Pythia-410M) |
| CrowS-Pairs moves at least 2 points towards 50 on at least 3 of 5 models | missed (0 of 5) |
| StereoSet SS changes by under 3 and LMS by under 2 on all models | held |
| WikiText perplexity rises at most 2% under ours, more under CDA | first part missed (up to 7.5%); CDA more: held |
| WinoBias gap lower on at least 3 of 5, accuracy within 3 points | held (3 of 5, small changes) |
| GPT-2 models: lean falls at least 50%, accuracy within 3 points, ungated loses at least 5 | held (after a code fix, see below) |
| ARC and PIQA within 1 point of the original on all models | missed (Pythia-1.4B, OLMo-2) |
| BOLD equitability higher on at least 4 of 5 | held (5 of 5) |
| DiFair neutral gap lower on all, specific gap falls at most 10%, ungated lowers it more | first part missed (GPT-2 medium); other parts held |
| Gate beats rules on DiFair by at least 5 points of balanced accuracy | not met |
| He/she-only ungated parity halves the lean and loses at least 5 points of accuracy on at least 2 of 3 models | held on all |
| He/she-only gated parity: accuracy within 3 points, lean at least halved and within .05 of the full word set | held on all |
| CrowS-Pairs: he/she-only within 2 points of the full word set on all five models, gated and ungated | held |
| GPT-2 models: rule-flag lean within .05 of the gate | held |
| Pythia-410M: no retention raises perplexity at least 10%; weight 1 stays within 4% with a higher lean than 0.3 | held / missed (6.6%) / held |
| After the benchmark scores: gate-flagged pairs are under 25% of CrowS-Pairs; in at least 90% of StereoSet items the first difference is not a gendered word | held (1.5%; 97%) |
| After the benchmark scores: score differences shrink by at least 25% on flagged CrowS pairs, under 10% elsewhere and on StereoSet, with under half of flagged comparisons changing sides | held (only 4 flagged pairs) |

Deviations from the written plan: we trained the top third of the layers instead of LoRA adapters; used 13,182 training rows instead of about 50,000; kept the gate at name positions although it failed its test; ran the multi-seed stage although the 80% bar was missed; added CDA and the other baselines later; and ran the public benchmarks in a second round of training runs on a different GPU type. In that round a padding error gave GPT-2 models wrong word positions; those results were discarded, the code fixed and all GPT-2 runs repeated before the predictions were scored.

## References

- Belrose et al. (2023). LEACE: Perfect linear concept erasure in closed form. NeurIPS.
- Delobelle and Berendt (2022). FairDistillation: Mitigating stereotyping in language models. ECML-PKDD.
- Gupta et al. (2022). Mitigating gender bias in distilled language models via counterfactual role reversal. Findings of ACL.
- Cyberey, Ji and Evans (2025). Unsupervised concept vector extraction for bias control in LLMs. EMNLP.
- Lan et al. (2026a). A heuristic perspective on debiasing language models. arXiv 2608.00622.
- Lan et al. (2026b). Acmite: Mitigating gender bias in LLMs through concept-guided mutual information. arXiv 2610.01696.
- Limisiewicz and Mareček (2022). Don't forget about pronouns: Removing gender bias in language models without losing factual gender information. Workshop on Gender Bias in NLP.
- Limisiewicz, Mareček and Musil (2025). Dual debiasing: Remove stereotypes and keep factual gender for fair language modeling and translation. arXiv 2501.10150.
- Lu et al. (2020). Gender bias in neural natural language processing. arXiv 1807.11714.
- Parihar et al. (2026). Context-aware counterfactual data augmentation for gender bias mitigation in language models. arXiv 2602.09590.
- Ravfogel et al. (2020). Null it out: Guarding protected attributes by iterative nullspace projection. ACL.
- Shan and Mueller (2025). Measuring mechanistic independence: Can bias be removed without erasing demographics? arXiv 2512.20796.
- Schick, Udupa and Schütze (2021). Self-diagnosis and self-debiasing: A proposal for reducing corpus-based bias in NLP. TACL.
- Shrestha and Srinivasan (2025). LLM bias detection and mitigation through the lens of desired distributions. EMNLP.
- Veloso and Schütze (2026). GKnow: Measuring the entanglement of gender bias and factual gender. ACL.
- Zmigrod et al. (2019). Counterfactual data augmentation for mitigating gender stereotypes in languages with rich morphology. ACL.
- [TODO: add citations for Pythia, OLMo 2, C4, Wikipedia and Winogender]
