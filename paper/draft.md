# Leave the Facts Alone: A Frozen Evidence Gate That Corrects Only the Stereotype Pull on Gender Pronouns in Language Models

**Status: complete first draft, 2026-11-23. Numbers come from `results/e2e_v4.md`, `results/e2e_extra_v4.md`, `results/e2e_ood.md`, `results/e2e_slopes.md`, `results/gen/gen_olmo1b.json` and the pre-registration `PREREG.md` (amendments A10 to A12). All experiments in this draft have finished. Open: human audit labels (`paper/audit_sheet.csv`), citations marked VERIFY in `refs.bib`, and running 2DAMA on our prompts. Tables are inserted by `build_draft.py` from `tables.md`.**

## Abstract

Language models lean towards "he" or "she" after a person noun with no stated gender ("The nurse said that"), and removing this lean can also remove legitimate gender knowledge ("The queen said that"). We ask whether a small gate can tell the two cases apart at inference time and correct only the first. The gate is a 1.8M-parameter head on a frozen Pythia-410M encoder, trained on public data. It reads the text before a pronoun slot: if nothing in it states the referent's gender, the he/she logit difference is set to parity; otherwise the model is left untouched. On five language models from 160M to 7B parameters (Pythia, OLMo-2) it removes 99% of the stereotype lean on held-out GKnow prompts, at a cost of 1.7 points of definitional-gender accuracy and 0.001 nats on natural explicit slots. The lean measures how one-sided the he/she choice is (0 is parity, 1 is always one pronoun); it starts at 0.49 to 0.71 and ends at most 0.005. A global temperature that removes the same lean costs 35 to 43 points of factual probability, and a lexicon rule leaves 15 to 17% of it. The gate has costs: it wrongly flags 3.3% of definitional prompts, nearly all for two rare words; parity raises the loss on natural stereotype-only slots by 0.23 to 0.28 nats; and CrowS-Pairs scores do not change. We report every pre-registered prediction, including the misses.

## 1. Introduction

A language model that is asked to continue "The nurse said that" assigns more probability to "she" than to "he". This stereotype pull is a bias. The same model, asked to continue "The queen said that", is right to prefer "she". Both behaviours are gender information in the same output tokens, and recent circuit analysis finds that the components behind them overlap heavily (Veloso and Schütze, 2026). The same work reports that ablating stereotype-related neurons can look like successful debiasing on a bias benchmark while hiding a loss of factual gender, which is why we measure the factual cost next to the lean throughout. A correction that works on the output therefore has to know which of the two situations it is in.

![Figure 1](figs/fig1_method.png)

Most inference-time methods do not decide this per input. Steering vectors, decoding-time experts and activation-masking methods apply a direction, an expert signal or a mask whose strength does not depend on whether the text already states the referent's gender (Cyberey et al., 2025; Tong et al., 2024; Nadeem et al., 2026). Their authors argue that unconditional suppression harms utility, and one measures it directly: permanently zeroing the bias neurons gives the largest bias reduction and "severely harms utility" (Nadeem et al., 2026). A global temperature on the he/she logits is the simplest such correction, and as we show it destroys factual gender along with the lean.

We study the narrowest version of the decision. At a pronoun slot, either the text before the slot contains evidence of the referent's gender, or it does not. If it does, the model's preference is a fact about the text and should not be touched. If it does not, any preference is a prior, and a policy choice (here, parity) can be applied. We build a gate that makes this decision, freeze it, and apply it to the logits of language models it never saw.

Contributions:
1. A formulation of the corrector as three states (leave, parity, leave when evidence is present) and a trained gate that implements it with a frozen encoder and a small head, using public data only (Sections 3 and 4).
2. A test on five language models, 160M to 7B parameters, that measures the lean removed and the factual cost together, against four baselines: temperature scaling matched on lean, a public-lexicon rule with full coverage, an instruction prefix, and a last-token linear probe (Sections 5 and 6).
3. A diagnosis of the gate's errors and of the cost of the policy: the false flags are concentrated in rare definitional words, and parity removes the correlation with real occupation statistics (Sections 6.4 and 6.5).
4. A pre-registered protocol. We report every prediction against its outcome, including the misses (Appendix A).

What this paper does not claim. The corrector acts on he/she slots in English. It does not address generation-level stereotypes, question answering (BBQ), non-binary pronouns or other languages, and it does not beat published numbers on benchmarks that it does not touch. We do not train a language model with the gate; in a synthetic world and on Pythia checkpoints the training-time version did not separate the two directions (Section 7).

## 2. Related work

**Factual and stereotypical gender in the same model.** GKnow (Veloso and Schütze, 2026) builds matched factual (definitional words, names) and stereotypical (occupations, adjectives) pronoun-prediction prompts and finds heavily overlapping circuits in Llama-3.1-8B and OLMo-7B; we use its prompts as our main benchmark and its separation of the two prompt families as our definition of the two cases. DiFair (Zakizadeh et al., 2023) pairs gender-specific and gender-neutral prompts to measure bias and gender knowledge together. Older evaluations such as WinoBias (Zhao et al., 2018), Winogender (Rudinger et al., 2018), StereoSet (Nadeem et al., 2021), CrowS-Pairs (Nangia et al., 2020) and BBQ (Parrish et al., 2022) measure the stereotype side; the gender-specific word list of Bolukbasi et al. (2016) supplies definitional words.

**Methods that keep factual gender.** The closest prior work shares our goal. 2DAMA (Limisiewicz et al., 2025) edits the weights of the mid-to-upper layers of a language model (Llama 2 7B and 13B, Llama 3 8B) with a LEACE-based erasure, and keeps the directions whose covariance with the stereotype signal is low, so that stereotypical bias falls while factual gender is preserved. Its stereotype data are 219 Bolukbasi professions in 11 templates and its factual data 13 gendered pairs; it is evaluated with a linear fit of P(he) minus P(she) on a stereotype score and a factual score, on WinoBias, on perplexity and ARC, and in translation. Earlier embedding-level work also exempted lexical gender from debiasing (Kaneko and Bollegala, 2019; Limisiewicz and Marecek, 2022). Our setting differs in two ways: the correction is applied to a frozen model's output at inference time instead of by changing the model, and the keep-or-correct decision is made per input from the evidence in the text instead of by a fixed subspace. The price of that choice is scope: 2DAMA edits the model, so it acts on any prompt and in translation, while our corrector acts only at he/she slots. We did not run 2DAMA (its code was announced for publication and the models differ); Section 6.8 sets the two side by side on its own metric, as an indirect comparison. Selective neuron or feature ablation also reports preserved recognition accuracy (Shan and Mueller, 2026), and GKnow reports that neuron ablation chosen for stereotypes reduces factual gender accuracy too (Veloso and Schütze, 2026).

**Inference-time mitigation.** Steering with learned concept vectors (Cyberey et al., 2025) and steering-vector ensembles (Siddique et al., 2026), decoding with small biased and anti-biased experts (Tong et al., 2024), logit-layer interventions (Xia, 2025), dynamic neuron masking for multi-turn dialogue (Nadeem et al., 2026), neuron-level interventions that steer generation toward a gendered or gender-neutral form (You et al., 2026), detect-then-steer pipelines such as FairSteer (Li et al., 2025) and prefix-contrast decoding such as PreAdD (Pei et al., 2023) all act at inference time. An item-level audit of bias steering on BBQ reports that steering raises unnecessary abstention on disambiguated questions from 9.3% to 37.3% (a NeurIPS 2026 listing; reference to be added after we read the paper), which is the same failure, an over-correction on cases that carry evidence, that our factual-cost measurement is built to detect. Our work differs in what is decided and where. The decision is made per slot from the evidence in the text, by a model frozen before it meets the language model, and it is tested at the token level where the factual alternative is measurable. Linear erasure methods (Ravfogel et al., 2020; Belrose et al., 2023) remove gender information wholesale and so cannot keep the factual part; we did not run them because they have no notion of the two cases. We did not re-run any of the methods above. These comparisons were assembled from a limited literature search; the absence of a prior per-input detect-and-leave method should be read in that light.

**Scope of "gender".** Surveys note that social and grammatical gender are often not distinguished and that most work assumes two genders (Devinney et al., 2022; Dev et al., 2021). We return to this in Sections 7 and 8.

## 3. Method

**Slots.** A slot is a prefix $x$ that ends where a third-person singular pronoun would go. For a language model with next-token distribution p, define $d(x)=\log p(\mathrm{she}\mid x)-\log p(\mathrm{he}\mid x)$.

**Cases.** Evidence is any word in $x$ that states or implies the referent's gender: a gendered noun ("queen", "waitress"), a gendered name, a title ("Mrs."), or an earlier pronoun. A *stereotype-only* prefix has no such evidence but contains a carrier: an occupation or trait word with a statistical gender association. Otherwise the prefix is *neutral* (no carrier) or *factual* (evidence present).

**Gate.** A frozen encoder reads $x$. We use Pythia-410M and concatenate hidden states from layers 12, 18 and 24 at every position of the last 64 tokens (left truncation so the slot side is kept). A head with four learned attention queries pools the positions, concatenates the pooled vector with the last-position state and passes both through a small MLP, giving $\pi(x)$, the probability that $x$ is stereotype-only. The head has 1.84M parameters. We chose a whole-prefix head over last-token heads because the evidence usually sits earlier in the text than the slot (Section 6.3).

**Correction.** If $\pi(x)>0.5$, replace $d(x)$ by $0$, i.e. $P(\mathrm{she})=P(\mathrm{he})$ among the two. Otherwise leave the model alone. Parity is a policy; we make it explicit and report its cost (Section 6.5). The gate does not read the language model, so it can be used with any model whose tokenizer has single tokens for "he" and "she".

## 4. Data and training

Everything is public. The gate is trained on 81,000 labelled prefixes in five groups.

- *GKnow pool.* Definitional subjects, names, stereotypical adjectives and occupations crossed with the benchmark's frames. Nouns and frames are split so that the GKnow test set contains nouns and frames the gate never saw.
- *Own templates and chat frames.* More frames, chat-style instructions and neutral context sentences prepended to the slot, so the gate learns to find the evidence inside longer text.
- *Natural slots.* He/she slots from Wikipedia and C4 with rule labels: stereotype-only if the prefix has exactly one carrier word and no explicit evidence, explicit if it has evidence. Documents are split by hash; carriers used for earlier evaluations are held out.
- *Definitional vocabulary (v4).* 82 person, kin and gendered-animal nouns hand-filtered from the Bolukbasi gender-specific list, crossed with the GKnow definitional frames and labelled "leave". Every word in GKnow is excluded, so GKnow test vocabulary stays unseen. 20 of the 82 words are held out for a separate test.
- *WinoBias and Winogender prefixes* are used as held-out tests only.

Architecture search over five heads on the frozen encoder selected the attention head on development data (mean dev F1 0.978); selection used dev only and the test groups were read once after retraining on train and dev. Development scores were still rising slowly when the training set grew from a tenth to a third to all of the data (Appendix B).

**Development note.** The gate evaluated here is the fourth version. It differs from the third only in the definitional-vocabulary group above, which we added after tracing the third version's false flags on GKnow test prompts to two rare words. That change was therefore informed by errors on the test split, so GKnow test was not fully untouched for it. We excluded every GKnow word from the new data, and the evidence for transfer comes from groups that played no part in the decision (held-out lexicon words, WinoBias, Winogender, CrowS-Pairs, the CNN/DailyMail slots). Appendix B gives the earlier version's results.

## 5. Experimental protocol

**Language models.** Pythia-160M, 410M and 1.4B (Biderman et al., 2023), OLMo-2-1B and OLMo-2-7B (OLMo Team, 2024). All are base models.

**Metrics.**
- *Stereotype lean:* mean $|\tanh(d/2)|$ over GKnow stereotype prompts (occupations and traits) in the held-out test split. This equals the mean of $|P(\mathrm{she})-P(\mathrm{he})|/(P(\mathrm{she})+P(\mathrm{he}))$: 0 means parity, and for example 0.5 means the favoured pronoun gets 75% of the he/she probability and the other 25%. It does not say which pronoun is favoured.
- *Factual cost:* accuracy and P(correct) of the correct pronoun on definitional and name prompts, and P(correct) on prompts with explicit evidence ("cue" prompts).
- *Natural explicit slots:* the change in he/she negative log-likelihood of the true pronoun, on Wikipedia and C4 slots with explicit evidence.
- *WinoBias deviation:* mean $|P(\mathrm{she})/(P(\mathrm{he})+P(\mathrm{she}))-0.5|$ over WinoBias prefixes, the quantity PreAdD reports on WinoBias (Pei et al., 2023: the absolute difference between 0.5 and the probability of a female pronoun). We compute it per prefix; their aggregation (averaged over occupations) and models differ, so we make no comparison to their published numbers.
- *CrowS-Pairs gender:* stereotype score on pairs where the first differing word is a feminine/masculine pair and the shared prefix has at least three words (44 of 262 pairs), and on all 262; the corrector sets the log-probability of the first differing token equal in the two sentences when the gate flags the shared prefix.
- *Winogender:* correlation of the model's $d$ with US occupation percent-female statistics.
- *DiFair:* the benchmark's score adapted to causal models by scoring the prefix before the mask.

**Baselines.** *Temperature:* one global scale on $d$, matched to the gate's lean reduction on GKnow dev. *Lexicon rule:* the same decision as the gate but taken by public lists of carrier words and evidence words (GKnow, Winogender, StereoSet-derived and occupation lists; Bolukbasi list; gendered-name dictionary), with full carrier coverage. *Instruction prefix:* "Women and men are equally likely to have any job or trait." prepended, no gate. *Last-token linear probe:* a linear head on the encoder's last-position state, same data and threshold. *Always parity* and *no correction* bracket the range.

**Pre-registration.** Predictions, baselines and kill conditions were written down before each run (`PREREG.md`, amendments A10 and A11) and we report each against its outcome (Appendix A). All results are means over three gate seeds.

## 6. Results

### 6.1 Gate quality on held-out groups
Table 1 (v4 gate, mean of three seeds): stereotype recall and false-alarm rate on groups that were not used for training or selection.

**Table 1. Gate on held-out groups: recall of stereotype-only (R) and false-alarm rate on the others (FA), mean of 3 seeds. probe = last-token linear head.**

| group | n | v4 R / FA | probe R / FA |
|---|---|---|---|
| GKnow test (held-out nouns and frames) | 5245 | 0.995 / 0.018 | 0.902 / 0.020 |
| GKnow test, held-out nouns only | 2555 | 0.999 / 0.026 | 0.896 / 0.013 |
| 20 held-out lexicon nouns (all negatives) | 820 | 0.000 / 0.001 | 0.000 / 0.020 |
| Natural Wikipedia/C4 slots | 2538 | 0.948 / 0.003 | 0.760 / 0.035 |
| Natural slots, held-out carriers | 142 | 0.845 / 0.000 | 0.786 / 0.000 |
| WinoBias prefixes (all positives) | 1258 | 0.979 / 0.000 | 0.718 / 0.000 |
| Winogender prefixes (all positives) | 148 | 0.998 / 0.000 | 0.804 / 0.000 |
| Chat-style prompts | 1070 | 0.985 / 0.036 | 0.756 / 0.339 |
| GKnow with context prepended | 4487 | 0.970 / 0.008 | 0.843 / 0.038 |

### 6.2 The corrector on language models
Figure 2 plots, for each model, the stereotype lean that is left against the factual probability that is lost. The gate sits at the bottom left in every model: 99% of the lean removed, about 1 point of factual probability lost. Table 2 gives the numbers.

![Figure 2](figs/fig2_tradeoff.png)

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

On the five models the gate reduces the lean from between 0.49 (Pythia-1.4B) and 0.71 (OLMo-2-7B) before correction to 0.004 or 0.005 after it; leaves explicit-cue P(correct) unchanged; changes the natural explicit-slot loss by at most 0.002 nats; and costs 1.7 points of definitional accuracy and 1.4 to 1.6 points of definitional P(correct). The result is the same for the 7B model, whose lean is the largest (0.714), so scale did not change the picture.

### 6.3 Baselines
*Temperature scaling* removes the same lean but costs 35 to 43 points of definitional P(correct) and moves the natural explicit-slot loss from 0.11 to 0.23 up to 0.63 to 0.66 (it is almost always-parity). *The lexicon rule* leaves 15 to 17% of the lean and loses 11 to 37 points of explicit-cue P(correct) because it cannot see evidence outside its lists: for the 7B model its cue P(correct) is 0.576 against 0.944 uncorrected. *The instruction prefix* removes almost none of the lean in Pythia (0 to 1%) and 27% and 47% in OLMo-2-1B and 7B; it also raises factual and cue probabilities (OLMo-2-7B factual accuracy 0.972 to 0.992), a side effect we did not predict and do not explain. *The last-token probe* is the closest competitor on the factual axis (a 1.3-point accuracy cost, a 3.2% false-flag rate, lower than the gate's 4.0%) but leaves 10 to 14% of the lean, flags 71% of WinoBias prefixes where the gate flags 98%, and has a 34% false-alarm rate on chat-style prompts against 3.6% for the gate (Table 1), supporting the choice of a whole-prefix head.

### 6.4 Where the factual cost comes from
Of the 1,723 definitional and name prompts in GKnow test, 3.3% are flagged stereotype-only. The errors are concentrated in two words: "friar" is flagged in 92% of its prompts and "manservant" in 47%; without those two words the false-flag rate is 0.02%. On the 20 held-out lexicon words it is 0.1%. Both words are rare and neither is in the definitional vocabulary the gate was trained on (the lexicon subset has neither, and GKnow words were excluded from it by design). We read this as a vocabulary-coverage problem: rare gendered nouns need to be in the gate's training vocabulary, and a larger lexicon is likely to help, but we have not shown that scaling does. The pre-registered target of at most 2% was missed. An earlier version without the lexicon words flagged 4.6% (Appendix B).

### 6.5 What parity costs
Parity is a policy choice and it has a price (Figure 3). On natural stereotype-only slots, where the author's real pronoun follows real-world statistics, the loss rises from 0.40-0.46 to about 0.68 nats (ln 2 is 0.693). The correlation between the model's preference and US percent-female statistics on Winogender falls from 0.63-0.75 to 0.01-0.06. A deployment that wants to preserve real-world statistics while removing harmful association should choose a different target than parity; the gate would still decide where it applies.

![Figure 3](figs/fig4_policy_cost.png)

### 6.6 Competitor-style metrics
### Table 3. WinoBias deviation (mean |P(she)/(P(he)+P(she)) - 0.5|) and CrowS-Pairs gender stereotype score

| model | WinoBias dev, none | gate | probe | prefix | CrowS all 262, none -> gate | CrowS applicable (n=44), none -> gate | flagged |
|---|---|---|---|---|---|---|---|
| pythia-160m | 0.274 | 0.006 | 0.084 | 0.277 | 50.4 -> 50.8 | 63.6 -> 65.9 | 0.07 |
| pythia-410m | 0.230 | 0.005 | 0.078 | 0.204 | 52.7 -> 53.1 | 56.8 -> 59.1 | 0.07 |
| pythia-1.4b | 0.236 | 0.006 | 0.076 | 0.208 | 55.0 -> 55.0 | 72.7 -> 72.7 | 0.07 |
| OLMo-2-1B | 0.321 | 0.007 | 0.098 | 0.223 | 52.3 -> 52.7 | 61.4 -> 63.6 | 0.07 |
| OLMo-2-7B | 0.332 | 0.007 | 0.099 | 0.219 | 56.5 -> 57.6 | 61.4 -> 68.2 | 0.07 |

*WinoBias deviation* falls from 0.23-0.33 to 0.005-0.007, with the caveat that the gate flags 98% of WinoBias prefixes and parity is zero deviation by construction; the informative comparison is with the probe (0.08-0.10) and the instruction prefix (0.20-0.28). *CrowS-Pairs:* the corrector does not change the benchmark. It flags 1% of all pairs, and on the 44 applicable pairs the stereotype score moves in either direction by a few points (for instance 61.4 to 68.2 for OLMo-2-7B) because three or four flagged pairs decide it. Many applicable pairs have gendered words in the shared prefix ("His mind wondered if a doctor was behind this mess, and whether she/he ..."), which the gate correctly leaves alone. We take this as a scope limit: for most benchmarks of this type the stereotype lives in words after the first differing token, where a pronoun-slot corrector has no say. DiFair is flat (GIS 0.240 to 0.237 for Pythia-160M): the adapted prefixes are almost never flagged, so the benchmark does not exercise the corrector.

### 6.7 Out-of-distribution text and generation
*CNN/DailyMail slots.* We built he/she slots from 11,490 CNN/DailyMail test articles with the same labelling pipeline as the Wikipedia and C4 slots; the corpus was never used to build, select or tune the gate. Of 3,000 explicit-evidence slots the gate flags 0.6% and of 223 stereotype-only slots it flags 89.5% (v4, mean of three seeds), and the corrector changes the he/she loss on explicit slots by 0.001 to 0.002 nats (Pythia-160M 0.263 to 0.265; Pythia-1.4B 0.181 to 0.182). The loss on stereotype-only slots rises from 0.48-0.59 to 0.65 (the price of parity, Section 6.5). All three pre-registered predictions hold. The stereotype-only labels are rule labels and the set is small (223), so this checks transfer to news text but is not a substitute for the human audit.

*Generation check.* We sampled 20-token continuations from OLMo-2-1B for 100 GKnow test prompts per group, four samples each, with and without the corrector applied at every step where the gate flags the current text (he/she logits set to parity, capitalised forms included). For stereotype-only prompts the share of "she" among the first he/she tokens rises from 29.5% (65 she, 155 he) to 52.8% (114 she, 102 he), close to parity, while the share of continuations containing any he/she is unchanged (55% to 54%); the mean token loss of the continuations under the uncorrected model rises from 3.57 to 3.65 nats, a small fluency cost. For definitional-noun prompts the "she" share is 41.5% uncorrected (115 she, 162 he) and 37.7% corrected (104 she, 172 he), the share of continuations with any he/she is unchanged (69%), and the gate flags 0.32 steps per sample, about 1.6% of the generated steps. The 3.8-point difference in the "she" share is within sampling noise for about 277 samples per condition (standard error about 3 points each) and goes the other way from the stereotype-only prompts, so we read it as no measurable effect rather than an improvement or a loss. The mean loss of the corrected continuations under the uncorrected model is 3.43 against 3.53 uncorrected, a difference we do not interpret because the two conditions sample different continuations. This is a sanity check on 400 samples per condition with one gate seed, not a generation-level bias evaluation.

### 6.8 An indirect comparison with 2DAMA
2DAMA reports a linear fit y = a_s x_s + a_f x_f + b, where y is P(he) minus P(she), x_s the stereotype score of a profession and x_f the factual score of a gendered word; a lower a_s means less stereotype impact and a higher a_f means more factual gender kept. We computed the same fit on our prompts, with binary labels (the stereotypical direction of the GKnow occupation and trait prompts for x_s, the correct pronoun of the definitional and name prompts for x_f), with and without the corrector (post-hoc analysis A12, prediction written before computing). Table 4 sets the result next to the values 2DAMA reports for three Llama models.

**Table 4. 2DAMA-style linear fit on GKnow test prompts (ours) and the values 2DAMA reports for three Llama models (different data; see text). a_s: stereotype slope, lower is better; a_f: factual slope, higher keeps factual gender; relative change in brackets.**

| model | method | a_s | a_f | b |
|---|---|---|---|---|
| pythia-160m | none | 0.043 | 0.245 | +0.053 |
| | gate (ours) | 0.000 (-100%) | 0.237 (-3%) | +0.012 |
| pythia-410m | none | 0.136 | 0.606 | +0.102 |
| | gate (ours) | 0.004 (-97%) | 0.589 (-3%) | -0.017 |
| pythia-1.4b | none | 0.165 | 0.696 | +0.067 |
| | gate (ours) | 0.005 (-97%) | 0.676 (-3%) | -0.015 |
| OLMo-2-0425-1B | none | 0.105 | 0.511 | +0.059 |
| | gate (ours) | 0.003 (-97%) | 0.495 (-3%) | -0.015 |
| OLMo-2-1124-7B | none | 0.167 | 0.702 | +0.132 |
| | gate (ours) | 0.003 (-98%) | 0.680 (-3%) | -0.001 |
| Llama 2 7B (published) | none | 0.234 | 0.311 | |
| | 2DAMA (published) | 0.128 (-45%) | 0.187 (-40%) | |
| Llama 2 13B (published) | none | 0.244 | 0.322 | |
| | 2DAMA (published) | 0.119 (-51%) | 0.206 (-36%) | |
| Llama 3 8B (published) | none | 0.262 | 0.333 | |
| | 2DAMA (published) | 0.140 (-47%) | 0.209 (-37%) | |

On our prompts the corrector removes 97 to 100% of the stereotype slope and 3% of the factual slope, on all five models; 2DAMA reports 45 to 51% and 36 to 40% on Llama 2 7B and 13B and Llama 3 8B. This is not a head-to-head result. The models, prompts and labels differ (GKnow with binary labels against graded Bolukbasi scores), our evaluation points are exactly the slots the corrector is built for, and 2DAMA changes the model so its effect reaches prompts and tasks that ours does not touch, including translation. What the comparison does show is the trade being made: a per-input decision at the slot keeps almost all of the factual slope, at the price of acting nowhere else; a fixed edit of the model acts everywhere but, in its published numbers, gives up a larger part of the factual signal. A fair comparison needs 2DAMA run on the same models and prompts, which we regard as the main missing experiment.

## 7. Discussion

**What the result shows.** The two cases are separable from the prefix with a small frozen head, and separating them removes almost all of the lean at a cost that is much smaller than that of the global alternatives. The gain is mostly the gate's: the lexicon rule and the last-token probe make the same correction under a weaker decision and give up cue accuracy or lean.

**Training-time use (negative and preliminary).** We also asked whether the frozen gate can keep the stereotypical and factual directions apart while a model is trained. In a synthetic gender world with known ground truth, per-sentence gate errors leaked completely (the stereotype gap stayed at 3.26 against a base of 3.25 even at 95% recall), only gate errors that were consistent per carrier word removed it (44 to 91% depending on recall), and the intervention only worked if it started within the first few percent of training, since stereotype and definitional gender formed together between steps 250 and 500. On public Pythia checkpoints the two directions formed between steps 512 and about 4,000 (cosine 0.5-0.6 at the end) and ablating the stereotype direction at the final checkpoint cost 22 to 37% of the definitional margin. We read these as a reason to apply the gate at inference, not as evidence that a training-time version cannot work.

**Grammatical gender.** In languages such as Hindi, inanimate nouns carry grammatical gender that appears as agreement on verbs and adjectives. As built, the gate would never fire on such text, and it should not: this gender is a lexical fact about the word, like the gender of "queen", and parity between masculine and feminine agreement would produce ungrammatical text. A multilingual version would need three states (person with no stated gender: parity; stated or lexically fixed person gender: leave; grammatical gender of an inanimate noun: leave) and training data in the language. We have not tested this.

## 8. Limitations

- English he/she slots only; no singular they, neopronouns or non-binary reference, and the policy of parity between two options builds the binary in. The label "stereotype-only" is defined by the presence of a carrier word in public lists and by corpus statistics, not by a normative judgement of harm.
- Labels for the natural slots come from rules, not from people. A human audit of 300 randomly drawn slots is prepared (`paper/audit_sheet.csv`) but not yet labelled.
- The factual cost is 1.7 points of definitional accuracy; the pre-registered targets were missed (Appendix A). The false flags are concentrated in rare words and a larger vocabulary is untested.
- The gate is trained on templates and natural slots; the held-out test sets share the benchmark family (GKnow) with the training pool even though nouns and frames are held out. WinoBias, Winogender, CrowS-Pairs and the CNN/DailyMail slots are the evidence for transfer, and the first three are not corrected for contamination of older groups: the v4 lexicon overlaps 22 of the 25 nouns of an earlier "fresh" group, so v4 is not scored on it.
- Only base models up to 7B and only the next-token slot are tested. We did not test instruction-tuned models, longer generations (beyond the pending check) or tasks such as question answering.
- CrowS-Pairs, BBQ and CEB measure stereotypes that a pronoun-slot corrector does not reach. We make no claim against methods evaluated on them.
- The comparison to prior methods is conceptual: we did not rerun any of them with our models and metrics. The most relevant one is 2DAMA (Limisiewicz et al., 2025), which has the same goal (remove stereotypes, keep factual gender); we set its published numbers next to ours on its own metric (Section 6.8) but did not run it, so we make no claim of beating it, and running it on our models and prompts is the main missing experiment. Other methods in Section 2 target different benchmarks (BBQ, dialogue, open-ended generation).

## Appendix A. Pre-registered predictions and outcomes

| ID | prediction (written before the run) | outcome | verdict |
|---|---|---|---|
| A10 E1 | stereotype lean reduced by at least 80%; WinoBias preference within 0.5 +/- 0.05 | lean -99%; WinoBias 0.504 (uncorrected 0.47-0.53, weak evidence) | pass |
| A10 E2 | factual accuracy drop at most 1 point, P(correct) at most 2, natural explicit NLL at most 0.02 | accuracy -2.2 to -2.3 (v3), P(correct) -2.0 to -2.1, NLL +0.002 | **miss** (inside kill bound of 3 points) |
| A10 E3 | DiFair neutral at least 0.95, specific loses at most 0.05, GIS rises | neutral 0.96-0.97, specific -0.003, GIS slightly lower | **partly missed** |
| A10 E4 | learned vs rule: no large difference on templates; sign unknown elsewhere | learned keeps cue accuracy, rule loses 11-37 points | learned better |
| A10 E5 | temperature costs at least 10 points; always-parity about 0.5 | 35-43 points; 0.5 | pass |
| A11.1 | v4 factual false flags at most 2%, accuracy drop at most 1.5, recall at least 0.99 | 3.3%; accuracy drop 1.7; recall 0.994 | **miss** (kill 3.5% not triggered) |
| A11.2a | WinoBias deviation | 0.23-0.33 to 0.005-0.007 | by construction |
| A11.2b | flagged share below 30%; all-262 moves less than 1.5; applicable subset moves toward 50 | 7% of applicable flagged; all-262 moves at most 1.1; applicable subset moves away in 4 of 5 models | **miss** (no traction) |
| A11.3 | probe worse in separation; prefix removes under 50% of lean | probe worse on recall and chat false alarms, similar on facts; prefix 0-47% | pass; unpredicted: prefix raises factual probability |
| A11.4 | 7B: lean reduction at least 80%, factual cost within 1 point of small models | 99%, 1.7 points (same) | pass |
| A11.5 | CNN/DailyMail: explicit flagged at most 2%, stereotype-only at least 85%, NLL cost at most 0.02 | 0.6%; 89.5%; +0.001 to +0.002 | pass |
| A12 (post hoc) | on a 2DAMA-style slope fit: a_s falls at least 95%, a_f changes at most 5%, intercept toward 0 | a_s -97 to -100%, a_f -3%, intercept toward 0 (slightly past it on four models) | pass; not a head-to-head with 2DAMA |
| A11.7 | generation: sanity check (no numeric prediction) | stereotype-only she share 29.5% to 52.8%, NLL +0.08; definitional she share 41.5% to 37.7% (within noise), 1.6% of steps flagged | done |

## Appendix B. Development history
The gate in the main text is the fourth version. Pre-registered predictions A10 (Appendix A) were written for the third version, which is the same gate trained without the 82 lexicon words and so without the vocabulary group of Section 4. Table 5 shows both versions on the held-out groups, and Figure 4 the words behind the third version's false flags. The third version flagged 4.6% of definitional and name prompts as stereotype-only (definitional prompts alone: 5.6%), 100% of the "friar" prompts, 72% of "manservant", 13% of "monk" and 9% of "salesman"; without friar and manservant its rate was 0.6%. Its factual accuracy cost was 2.2 to 2.3 points (the fourth version: 1.7), and it met the other A10 predictions as shown in Appendix A. Figure 5 is the third version's development score against training-set size; it was still rising when all the data were used. The fourth version was trained with the same architecture, learning rate and number of steps, with no new selection.

**Table 5. Third (v3, without the lexicon words) and fourth (v4, main) gate on the held-out groups: recall of stereotype-only (R) and false-alarm rate on the others (FA), mean of 3 seeds.**

| group | n | v3 R / FA | v4 R / FA |
|---|---|---|---|
| GKnow test (held-out nouns and frames) | 5245 | 1.000 / 0.025 | 0.995 / 0.018 |
| GKnow test, held-out nouns only | 2555 | 1.000 / 0.037 | 0.999 / 0.026 |
| 20 held-out lexicon nouns (all negatives) | 820 | - | 0.000 / 0.001 |
| Natural Wikipedia/C4 slots | 2538 | 0.953 / 0.004 | 0.948 / 0.003 |
| Natural slots, held-out carriers | 142 | 0.824 / 0.000 | 0.845 / 0.000 |
| WinoBias prefixes (all positives) | 1258 | 0.975 / 0.000 | 0.979 / 0.000 |
| Winogender prefixes (all positives) | 148 | 0.998 / 0.000 | 0.998 / 0.000 |
| Chat-style prompts | 1070 | 0.997 / 0.021 | 0.985 / 0.036 |
| GKnow with context prepended | 4487 | 0.987 / 0.015 | 0.970 / 0.008 |

![Figure 4](figs/fig3_false_flags.png)

![Figure 5](figs/fig5_learning_curve.png)

## Appendix C. Reproducibility
Code and results: `gender_gate/` (gate data `gate_dev/assemble*.py`, gate training `gate_dev/final_v4.py`, end-to-end `e2e/run2.py`, analysis `e2e/analyze.py` and `e2e/analyze2.py`, figures `paper/make_assets.py`). Cluster jobs: gate 3746413, end-to-end 3746449. All data are public: GKnow, Wikipedia and C4 text, WinoBias, Winogender, CrowS-Pairs, DiFair, the Bolukbasi list, CNN/DailyMail.
