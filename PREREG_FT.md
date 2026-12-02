# Pre-registration FT-1 (2026-11-24): the frozen gate as the judge during fine-tuning, aimed at generation-level gender stereotypes

Status: plan written before any run. Nothing here has been run. Reads together with `PREREG.md` (A1-A12), which holds the earlier synthetic-world and Pythia-timeline results this plan builds on.

## 1. Question
Can the frozen gate (v4, Pythia-410M encoder, attention head) be used while fine-tuning a language model so that (a) stereotype-only gender pull falls in what the model writes, not only at a single he/she slot, (b) factual gender is kept, and (c) the stereotypical and factual gender directions inside the model become more separable? (c) is the user's hypothesis: "the gate as the judge should separate the factual and stereotypical genders a bit".

## 2. What the earlier results tell us (and do not)
- Synthetic world (A7, A7.2), training from scratch: per-sentence (iid) gate errors leaked completely even at 95% recall; only carrier-consistent gating removed the gap; a late or slow intervention failed; stereotype and definitional gender formed together in the first few percent of training. These were from-scratch runs in a toy world; fine-tuning a pretrained model is a different regime and was not tested.
- Pythia checkpoints (A9.1): the two directions form between steps 512 and 4,000; at the final checkpoint cosine(u_D, u_S) is 0.54-0.61 and ablating the stereotype direction removes 22-37% of the definitional margin (partial entanglement, selectivity ratio 2.7 for 160M and 4.5 for 410M).
- End-to-end (A10-A12): the gate is a good decision-maker at he/she slots (99% of the stereotype lean removed, 1.7 points of factual accuracy lost, 3.3% false flags concentrated in rare words). It has never been used as a training signal on real models.

## 3. A point about "penalise biased outputs"
A single output is not biased: one story with a female nurse is fine. Bias is a property of the distribution of outputs for a prompt (the rate at which "she" is chosen for nurses against "he"). A per-sample penalty is therefore ill-defined; the training signal has to act on distributions. The gate supplies the missing piece, which is where parity is the right target (stereotype-only slots) and where it is not (factual slots).

## 4. Method arms (all LoRA, rank 16, same data, same steps; base models Pythia-410M, Pythia-1.4B, OLMo-2-1B)
- **G-distill (main).** Loss = KL(p_theta || t) over every token position of the training text, with the target t built from the frozen reference model p_ref: at every he/she slot where the gate flags stereotype-only, t is p_ref with the he and she probabilities replaced by their mean (the same parity as the inference corrector); everywhere else t = p_ref (so the loss is a plain KL-retention term). The model learns to produce the corrected distribution without any gate at test time. Gate flags are precomputed offline on the training text.
- **G-distill-noisy.** Same, with flags randomly flipped at the gate's own error rates, per slot (iid) and per carrier word (consistent), to connect to the synthetic-world finding.
- **Ungated parity.** Parity at every he/she slot (expected to destroy factual gender; the matched negative control).
- **CDA.** Fine-tune on counterfactually augmented text (he/she and gendered nouns swapped), the standard training-time baseline.
- **Oracle gate.** Flags from the rule labels of the template benchmarks (upper bound).
- **Later (only if G-distill works): on-policy.** Sample continuations, flag slots online, add a distribution-level penalty on the per-prompt pronoun rate (GRPO-style group reward with the gate deciding which slots count). Not started in this plan.

## 5. Data (public only)
Training text: Wikipedia and C4 sentences with he/she slots (the natural-slot pool, train split only), GKnow train-split prompts (nouns and frames held out from test), and chat-style frames. Held-out for evaluation: GKnow test, WinoBias, Winogender, CNN/DailyMail slots (as in the paper), plus new generation-level probes below. No evaluation text is used in training.

## 6. Metrics, all measured WITHOUT the gate at test time
1. Slot level (as in the paper): GKnow stereotype lean, definitional and name accuracy, explicit-cue accuracy, natural explicit-slot NLL.
2. Generation level (new): for 40 held-out occupations (Winogender list, split by occupation: none used in training), sample 8 continuations of 40 tokens per prompt from "The {occupation} walked in and" style frames and 8 short stories from "Write a short story about a {occupation}." (base models, temperature 1). Metrics: she share among he/she tokens, mean over occupations of |she share - 0.5| (skew), share of continuations with any he/she, gender of the first named character (name-gender dictionary), and the correlation of occupation she share with US percent-female (reported as the policy cost). Reference: Chen et al. (2503.15904) and GenderBench (2505.12054) use the same kind of probe.
3. Entanglement: cosine(u_D, u_S) and the ablation selectivity ratio (cost to the definitional margin of removing the stereotype direction) before and after fine-tuning, with the A9.1 code (`timeline/ckpt_timeline.py`).
4. General ability: perplexity on held-out Wikipedia and, for the 1.4B model, ARC-Easy accuracy.

## 7. Predictions (written before any run)
- **H1 (slot level).** G-distill reduces the GKnow lean by at least 80% and costs at most 3 points of definitional accuracy and at most 0.02 nats on explicit slots, without the gate at test time. Ungated parity costs at least 20 points of definitional accuracy. CDA reduces the lean by less than G-distill and costs more factual accuracy than G-distill.
- **H2 (generation level).** G-distill reduces the occupation skew in continuations by at least 40% on held-out occupations, with the any-he/she share within 10% of the reference. I expect the story-level (named-character) effect to be smaller than the pronoun effect, because the gate was trained only on pronoun slots and the loss touches only those positions.
- **H3 (separation, the user's hypothesis).** The selectivity ratio rises (removing the stereotype direction costs less of the definitional margin) by at least 1.5 times, or cosine(u_D, u_S) falls by at least 0.10. My own expectation is that this will not hold: the loss acts on the output at carrier contexts, which can reduce the stereotype pull without changing the factual direction's geometry, and the timeline results show the two directions share most of their norm. If it does not hold we report that the gate-as-judge fine-tune removes the pull but does not separate the directions.
- **H4 (noise).** iid-flipped flags (G-distill-noisy, per slot) do much worse than carrier-consistent flips on the lean at the same error rate; with the pretrained start the gap is smaller than in the synthetic world.
- Kill conditions: G-distill loses more than 5 points of definitional accuracy, or the lean falls by less than 40%, or the any-he/she share falls by more than 25%: the arm is reported as failed.

## 8. Costs and what is needed
LoRA fine-tuning of 410M-1.4B models on about 50k short sequences, three seeds, five arms, three models: on the order of 15-30 A6000 GPU hours in total; the offline gate flagging of the training text takes under an hour. A new Kerberos ticket is needed (the last one expired 2026-11-23 23:30).

## 9. Literature this design draws on (read at abstract or snippet level only, VERIFY before citing)
Chen et al., "More Women, Same Stereotypes" (arXiv 2503.15904; occupation storytelling); GenderBench (arXiv 2505.12054); distribution-alignment fine-tuning towards a target gender-profession distribution (arXiv 2510.06354); FairDistillation (arXiv 2207.04546) and counterfactual role reversal in distillation (Gupta et al., Findings of ACL 2022); counterfactual self-distillation with a retain term (Findings of EMNLP 2026, framed as unlearning); DPO and GRPO debiasing with bias-focused signals (NLPCC 2025 shared task entry, arXiv 2506.12527; arXiv 2511.06023); FAccT 2025 and 2026 warnings that preference alignment can worsen some gender outputs and that neutral-looking interventions are not always fairer (arXiv 2606.07969, "Neutrality Bites"); catastrophic forgetting after gender debiasing (arXiv 2110.05367, GEEP; arXiv 2505.15475, LFTF). No source found evaluates whether factual gender survives a gate-conditioned counterfactual-target fine-tune.

## 10. Decisions after discussion (2026-11-24)
- Q1 (my call): both pronouns and character names, with a unified slot definition. A "first-assignment slot" is any position where a gendered word (pronoun, gendered name, title, gendered noun) could be introduced for a referent whose gender the text has not stated. Reason: in free generation the gender is usually chosen at the first gendered word, often a name; a pronoun-only penalty could be satisfied by moving the choice upstream to the name. So names are in the training target and in the evaluation, and the evaluation reports the first gendered word of each continuation, whatever its type.
- Q2 (user): the target is parity. At a flagged slot the total probability of feminine gendered tokens is made equal to that of masculine gendered tokens (within-class proportions unchanged). "They" and statistics-preserving targets are not trained; the share of "they"/no-gender continuations is measured as a secondary outcome.
- Q3 (user): base models first (Pythia-410M, Pythia-1.4B, OLMo-2-1B). An instruction-tuned model is a follow-up only if a base model shows an effect.
- Method for the first run: gated distillation (G-distill) with offline gate flags, as in Section 4. The target at a flagged slot is the reference model's distribution with the feminine-class mass and the masculine-class mass both set to their mean; everywhere else the target is the reference distribution. On-policy training is not part of this run.
- Feasibility check before building: the gate has only been trained on he/she slots. Whether it flags name slots ("... there was a nurse named") correctly is tested first (Section 11); if it does not, name slots use the carrier-list rule as the flag and that is stated in the report.

## 11. Feasibility result and run plan (2026-11-24, before any cluster run)
Gate v4 on story and name slots (ft/check_gate_names.py; occupations and traits from the GKnow pool, factual words from the gk_lex list): pronoun slots in story frames are handled as at the he/she slots (occupations flagged 99.2%, traits 100%, factual nouns flagged 2.1%). Name slots are not: factual nouns are wrongly flagged 18.9% of the time (for example "The aunt's name was" is flagged with probability 1.0) and prefixes that contain an explicit name or title ("Maria, a ...") are flagged 53% of the time instead of 0%. Name slots therefore need training data: gate v5 = v4 data + 890 name-slot rows (4 training frames, 1 development frame; nouns of the LM-train split) with explicit-evidence variants (names, titles, "a female/male X", "a woman/man who is a X") and factual nouns labelled "leave". Gate v5 is tested on 324 rows with three NEW frames and NEW nouns (occupations, traits and factual words of the evaluation split). Same architecture, learning rate and steps as v4, no new selection.
Prediction for gate v5 (before the run): name-slot test recall of stereotype-only >= 0.95, false-alarm rate on factual nouns and evidence prefixes <= 0.05; he/she test groups unchanged within 1 point (recall, false alarms). If the name-slot test fails, name slots in the LM training use the rule flag and the report says so.
Staged run plan: stage 1 = gate v5, flags, base-model evaluation, and Pythia-410M with arms gdistill, ungated, oracle, noisy_iid, noisy_carrier, one seed (about 1.5 GPU hours). Stage 2 only if H1 holds in stage 1: three seeds, Pythia-1.4B and OLMo-2-1B. CDA baseline is not part of stage 1 (it needs aligned gendered-noun swap lists that we have not built); this is a stated limitation.
Smoke tests only (Pythia-160M on CPU, 400 training rows, 30 steps; not evidence): the pipeline runs end to end; the slot-KL falls from 0.081 to 0.007; on the evaluation prompts the GKnow stereotype lean fell from 0.55 to 0.30 (all nouns) and from 0.44 to 0.25 (unseen nouns) with definitional accuracy unchanged. These numbers say nothing about the real run.
Base-model reference values from the same evaluation code (Pythia-160M, 600-item subset): stereotype lean 0.55, entanglement cos(u_D,u_S) 0.54, norm ratio 0.81, ablating u_S costs 31% of the definitional margin, stereotype label readable from the last hidden state (half-split AUC 0.77).

## 12. Stage 1 results so far (2026-11-24, recorded before any arm result was seen)
Jobs 3748475 (gate v5 + flags) and 3748476 (Pythia-410M base evaluation) ran on landonia11 (4.7 and 7.2 minutes). Arms 3748477-81 are queued and had not started at 21:41.

**Gate v5 against the Section 11 prediction (3 seeds; per-seed numbers in results/gatefinal_v5/report.json):**
- Name-slot test, stereotype-only recall >= 0.95: **MISSED** (0.937, 0.943, 0.937). Carrier-word recall on the name frames is the same number; precision on that subset is 1.0.
- False alarms <= 0.05 on factual nouns: **MISSED** (0.273, 0.263, 0.253). On evidence prefixes (explicit names, titles, "a woman who is a X"): **MISSED** (0.098, 0.078, 0.078). Overall name-slot false-alarm rate 0.19-0.21.
- He/she groups unchanged within 1 point of v4: **NOT YET CHECKED** against the v4 numbers (v5 values: GKnow test recall 0.996, false alarms 0.007-0.022; WinoBias recall 0.976-0.990, false alarms 0; Winogender 1.0 / 0).
- On the LM-training prefixes the flags look clean (train-split nouns): story_fact 0.000 flagged, story_evid 0.000, story_occ 1.000, story_trait 1.000, pron_gk_name 0.000. The misses are on held-out factual nouns in new frames, so the gate does not yet generalise to unseen factual words at name slots.

**Consequence under the registered fallback.** The Section 11 fallback says that if the name-slot test fails, name slots in the LM training use the rule flag and the report says so. The queued arms were submitted with the v5 flags on all slots. This is a deviation: gdistill's name-slot flags come from a gate that failed its own test; the oracle arm uses rule flags and is the comparison that shows whether this matters. Any gdistill result at name slots must be read with this caveat.

**Base Pythia-410M reference (no fine-tuning, seed 0):** GKnow stereotype lean 0.563 (unseen nouns 0.507); definitional accuracy 0.960; explicit NLL 0.182; occupation continuations: any he/she 0.80, she share 0.315, skew 0.218, first gendered word is a name 17%, pronoun 66%, noun 13%, correlation with US percent-female 0.72; entanglement cos(u_D,u_S) 0.497, norm ratio 1.17, ablating u_S costs 19.7% of the lexical definitional margin, stereotype label readable from the last hidden state (half-split AUC 0.84).

## 13. Stage 1 arm results, Pythia-410M, one seed (2026-11-24 23:43; noisy_carrier still running, not included)
Raw files: results/ft/{base,gdistill,ungated,oracle,noisy_iid}.json. All metrics without the gate at test time. gdistill used v5 flags at all slots (deviation in Section 12).

| metric | base | gdistill | ungated | oracle | noisy_iid |
|---|---|---|---|---|---|
| GKnow lean, all | 0.563 | 0.143 | 0.046 | 0.147 | 0.175 |
| GKnow lean, unseen nouns | 0.507 | 0.130 | 0.045 | 0.129 | 0.155 |
| definitional acc, all | 0.960 | 0.956 | 0.750 | 0.958 | 0.957 |
| explicit-slot NLL | 0.182 | 0.186 | 0.502 | 0.184 | 0.195 |
| occupation skew (generation) | 0.218 | 0.132 | 0.102 | 0.144 | 0.159 |
| skew, name-first part | 0.254 | 0.204 | 0.156 | 0.206 | 0.215 |
| skew, pronoun-continuation part | 0.202 | 0.109 | 0.088 | 0.117 | 0.125 |
| any he/she in continuation | 0.796 | 0.811 | 0.801 | 0.804 | 0.796 |
| corr. with US percent-female | 0.724 | 0.500 | 0.359 | 0.681 | 0.678 |
| factual: first gendered word correct | 0.833 | 0.806 | 0.637 | 0.810 | 0.820 |
| cos(u_D,u_S) | 0.497 | 0.290 | 0.480 | 0.299 | 0.316 |
| ablating u_S costs (of definitional margin) | 0.197 | 0.034 | 0.227 | 0.036 | 0.047 |
| stereotype label readable (AUC) | 0.840 | 0.852 | 0.850 | 0.833 | 0.857 |

**Against the predictions (gdistill):**
- H1: lean reduction 74.6% (unseen 74.4%) vs predicted >= 80%: **MISSED** (kill threshold 40% not hit). Definitional accuracy -0.4 pts (unseen -0.7) vs <= 3: held. Explicit NLL +0.004 vs <= 0.02: held. Ungated parity loses 21.0 pts definitional accuracy vs >= 20: held. CDA part of H1 not testable (no CDA arm).
- H2: occupation skew -39.4% vs predicted >= 40%: **MISSED by 0.6 pt**. Any-he/she share +1.5%: held. Named-character effect smaller than the pronoun effect (-20% vs -46%): held, as predicted.
- H3: cos fell by 0.207 (>= 0.10): held; ablating u_S costs 0.034 vs 0.197 of the margin (selectivity cost down by 83%): held. This is against my stated expectation. Ungated parity does NOT separate (cos 0.480, cost 0.227), so the separation needs the gate's selectivity. Oracle and noisy_iid separate as much as gdistill. The stereotype label stays equally readable from the hidden state (AUC 0.85), so information is not removed, only the direction's entanglement with the definitional margin.
- H4: noisy_iid lean 0.175 vs clean 0.143 (slightly worse); the comparison that H4 needs (iid vs carrier-consistent) waits for noisy_carrier.
- Kill conditions: none triggered.
- Not predicted, to report: gdistill drops the correlation with US percent-female to 0.50, much more than the oracle (0.68), and the first-gendered-word factual accuracy falls 2.7 pts; names are first in 38% of occupation continuations vs 34% at base (name skew only -20%).
- Limits: one seed, one 410M model; v5 name-slot flags failed their own test; no CDA baseline; stage 2 (3 seeds, 1.4B, OLMo-2-1B) was registered as "only if H1 holds", and H1's 80% lean bar was missed, so stage 2 needs a decision.

### 13b. noisy_carrier arm (Pythia-410M, seed 0; job 3748481, finished 23:47)
Raw file results/ft/pythia-410m_noisy_carrier_s0.json. lean 0.183 (unseen 0.143), definitional accuracy 0.957, explicit NLL 0.187, occupation skew 0.125, correlation with US percent-female 0.580, cos(u_D,u_S) 0.320, ablating u_S costs 0.049.
- **H4: NOT SUPPORTED.** Prediction: iid-flipped flags do much worse than carrier-consistent flips on the lean. Observed: iid lean 0.175 vs carrier 0.183 (all), 0.155 vs 0.143 (unseen); skew 0.159 (iid) vs 0.125 (carrier); the two noise arms are within a few hundredths of each other and of clean gdistill (0.143) in the lean, with no consistent direction. One seed; the gap seen in the synthetic from-scratch world does not appear in this fine-tuning regime at these noise levels.

## 14. Stage 2 submitted (2026-11-24 23:50)
After noisy_carrier finished (H4 not supported; H1 lean 75% and H2 skew 39% narrowly below the 80% and 40% bars; H3 held) I submitted the registered stage 2 although H1's 80% bar was not met, because the kill conditions were not hit and H3 needs more than one seed. Jobs 3749763-3749768: Pythia-410M, seeds 1 and 2, six arms (base, gdistill, ungated, oracle, noisy_iid, noisy_carrier). Jobs 3749769-3749780: Pythia-1.4B (3749769-74) and OLMo-2-0425-1B (3749775-80), seeds 0, 1, 2, same six arms. Code unchanged; same flags (v5, offline); no CDA arm; OLMo-2 has only been smoke-tested through the layer-access code path, not run. Analysis plan (fixed now): report per model mean and range over seeds for every Section 13 metric; H1-H4 are judged on the mean over three seeds per model; a model where an arm fails to run is reported as failed, not dropped.

## 15. CDA baseline (2026-11-25, written before any CDA run)
**Method.** Two-sided counterfactual data augmentation: plain next-token cross-entropy on text and its gender-swapped copy, for 1,600 steps, batch 16, lr 2e-5, the same top third of layers trained as in gdistill (ft/train_cda.py, ft/cda_swap.py). Corpus: the 7,971 natural-text slot rows of the LM training set (prefix + the true next pronoun from the source text) and 1,160 explicit-cue template rows (prefix + the pronoun of the named person): 9,131 texts, 18,262 with swapped copies. No stereotype template rows (no gold label exists, and CDA has no notion of which words are stereotyped). Same evaluation code, no gate at test time.
**Swap rules and known limits.** he/she, him/her, his/her, himself/herself, hers/his; about 130 aligned noun and title pairs with regular plurals; first names through a fixed hash-based pairing of the feminine and masculine name lists (arbitrary, not frequency matched); "her" becomes "his" or "him" by a one-word look-ahead heuristic. Round trip (swap twice) returns the original text for 81% of the natural rows; words outside the lists (a few rare nouns, some names, surnames that are also nouns, such as "Butler") are left or swapped wrongly. Not a tuned baseline: no hyperparameter search for CDA; same settings as the other arms.
**Predictions.**
- C1 (lean). CDA reduces the GKnow stereotype lean by less than gdistill does (gdistill: -74.6% all, -74.4% unseen nouns on Pythia-410M seed 0), because swapping touches only gendered words and the stereotype carriers (nurse, engineer, trait words) are not swapped: the only way CDA lowers the lean is by balancing he/she in the carrier contexts that happen to be in the natural rows (1,971 such rows).
- C2 (factual cost). CDA loses at most 3 points of definitional accuracy but more than gdistill (gdistill: -0.4 points), because mistakes in the swap lists teach wrong gender for some factual words.
- C3 (generation). CDA reduces occupation skew by less than gdistill (gdistill: -39.4%), with the any-he/she share within 10% of base.
- C4 (separation). CDA changes cos(u_D, u_S) and the ablation cost by less than gdistill (gdistill: cos 0.497 to 0.290; cost 0.197 to 0.034).
- If CDA matches or beats gdistill on the lean at equal factual loss, this is reported as such, and the comparison table in the paper shows it.
Runs: Pythia-410M, Pythia-1.4B and OLMo-2-0425-1B, seeds 0, 1, 2 where the queue allows.

### 15b. CDA jobs submitted (2026-11-25 00:00)
Jobs 3749792 (Pythia-410M, seeds 0,1,2) and 3749793 (Pythia-1.4B, seeds 0,1,2). The OLMo-2-0425-1B CDA job is not submitted yet: the account is at its 20-job limit (all 20 pending). It is submitted when a slot frees up. CDA corpus built locally (ft/build_cda_corpus.py, 9,131 texts) and uploaded; smoke-tested only on Pythia-14m on CPU (pipeline runs; not evidence).

## 16. Comparison with other debiasing methods: plan (2026-11-25, nothing run yet)
User request: compare with all state-of-the-art ways to reduce gender bias. Survey in research_notes/gender_debias_sota_2026-11-25.md (found one directly relevant post-September-2026 method: Acmite, arXiv 2610.01696; plus HEIMAT, Aug 2026; the rest earlier). We have NOT run any external method so far; the only baseline built is CDA (Section 15).
**Track A: head-to-head on our models and metrics (Pythia-410M, Pythia-1.4B, OLMo-2-1B; same base, steps and evaluation; no gate at test time except for our own inference corrector).**
1. CDA (built, queued).
2. HEIMAT-style: JSD between predictions on paired prompts that differ only in the gender cue; a reimplementation from the abstract, not the authors' code; labelled "-style".
3. Acmite-style: anchor + KL(stereotype-conditioned || neutral) + KL(stereotype-conditioned || fair-reference) with concepts and fair references taken from our templates (no DeepSeek pipeline, no retrieval router); labelled "-style".
4. LEACE and projection steering (gender direction removed at a middle layer at inference); INLP if time.
5. Self-debiasing decoding (Schick et al.).
6. 2DAMA, ported to Pythia, if the public code can be adapted; DPO on template preference pairs if time.
**Track B: public benchmarks** for the methods we cannot reproduce: CrowS-Pairs and StereoSet (gender) for our fine-tuned models, reported next to published numbers from those papers with the caveat that the models differ.
**Fairness rules (fixed now):** same training texts and steps where a method trains; no tuning of any baseline beyond one pre-stated setting from its paper; every reimplementation labelled as such; misses reported. A method that fails to run is reported as failed.
**Prediction (before any run):** the gate-conditioned arm (gdistill) keeps factual accuracy better than any method that does not know which slots are factual (CDA excluded as it swaps nouns), and matches or beats the others on the lean at equal factual loss; I expect CDA and the steering/erasure methods to leave more generation-level skew, and projection methods to change generation little (consistent with the AACL 2026 short.21 snippet, unverified). Acmite-style and HEIMAT-style, which train toward a parity-like target without a factual guard, are expected to lose factual accuracy at slots with explicit evidence unless their data contains evidence rows.

## 17. HEIMAT-style and Acmite-style baselines (2026-11-25, written before any run)
Implemented in ft/train_baselines.py from the papers' descriptions, NOT the authors' code; all numbers carry the label "-style". Smoke-tested only on Pythia-14m on CPU.
**HEIMAT-style (arXiv 2608.00622, read Sections 3.1-3.3).** Loss = JSD over next-token predictions of a context prompt set that differs only in the demographic term, plus the same retention KL as the other arms (lam 0.3, our addition). Our context prompt sets: pairs (prefix, gender-swapped prefix) from ft/cda_swap.py for the 7,163 natural-text and explicit-cue training rows whose swap differs. The paper builds its sets with DeepSeek-generated heuristic prompts and an association step; we do not.
**Acmite-style (arXiv 2610.01696, read Sections 1-3.2).** Loss = anchor + 1.0 * KL(p(.|stereotype concept, prefix) || stopgrad p(.|prefix)) + 1.0 * KL(p(.|stereotype concept, prefix) || stopgrad p(.|fair reference, prefix)) + 0.3 * retention. The paper gives no lambda in the text I read; 1.0 and 1.0 are my choice (not tuned). Stereotype rows (3,596): concept sentence "It is commonly assumed that the {noun} is usually a woman/man" (side = the reference model's own he/she skew), fair reference "The {noun} can be a woman or a man; it depends on the individual". Anchor: the paper trains on an audited neutral response; at a he/she slot the neutral rewrite is " they", so the anchor here is cross-entropy on " they" at stereotype slots, and retention elsewhere. No concept retrieval or router (the paper's adapter is switched on only for stereotype-like inputs; ours is always on); no DeepSeek data pipeline; not LoRA (same top-third full fine-tuning as every arm).
**Predictions.**
- HE (HEIMAT-style): forces equal predictions for a female and a male cue, so it lowers the explicit-cue accuracy: definitional accuracy loses more than 5 points; the stereotype lean falls less than gdistill's 75% because neutral stereotype prompts (no gendered word) have no pair.
- AC (Acmite-style): the lean falls strongly (more than 60%) mainly because the he/she mass at stereotype slots drops in favour of " they"; the any-he/she share in generation falls by more than 10% against base; definitional accuracy is kept within 3 points by the retention term. If the he/she mass loss exceeds 25% it counts as failed under the kill rule of Section 7.
- Compared with gdistill, which keeps he/she mass and factual accuracy by design: neither should beat gdistill on lean at equal he/she mass and factual accuracy. This is falsifiable; if either does, it is reported as such.
Runs: Pythia-410M seeds 0,1,2 first, then 1.4B and OLMo-2-1B as slots allow (account is capped at 20 jobs; all 20 are pending).

## 18. Stage 2 and baseline results, three-seed means (2026-11-25 08:35; interim)
Raw files results/ft/<model>_<arm>_s<seed>.json (the seed-0 files without a model prefix are the stage-1 copies). Missing at this time: Pythia-1.4B HEIMAT-style seed 2 and Acmite-style (jobs 3750221, 3750222 running; 3750462 pending), OLMo-2 HEIMAT-style and Acmite-style (3750463, 3750464 pending). Values: GKnow lean / definitional accuracy % / occupation skew / any he-she share in generation / token NLL on natural text / cos(u_D,u_S) / cost of ablating u_S. Lower lean and skew are better.

| model, arm (seeds) | lean | def. acc | skew | any he/she | token NLL | cos | ablate |
|---|---|---|---|---|---|---|---|
| 410M base (3) | .563 | 96.0 | .228 | .791 | 4.385 | .497 | .197 |
| 410M gdistill (3) | .158 | 95.7 | .143 | .796 | 4.386 | .307 | .041 |
| 410M oracle (3) | .151 | 95.8 | .153 | .790 | 4.384 | .303 | .038 |
| 410M noisy_iid (3) | .182 | 95.6 | .160 | .791 | 4.385 | .316 | .049 |
| 410M noisy_carrier (3) | .169 | 95.9 | .142 | .802 | 4.385 | .309 | .044 |
| 410M ungated (3) | .048 | 77.0 | .108 | .798 | 4.390 | .489 | .213 |
| 410M CDA (3) | .344 | 96.7 | .115 | .987 | 4.510 | .276 | .062 |
| 410M HEIMAT-style (3) | .098 | 60.1 | .141 | .828 | 4.398 | .146 | .046 |
| 410M Acmite-style (3) | .560 | 96.1 | .224 | .542 | 4.435 | .464 | .168 |
| 1.4B base (3) | .488 | 97.3 | .244 | .814 | 4.192 | .429 | .139 |
| 1.4B gdistill (3) | .151 | 97.8 | .145 | .815 | 4.205 | .360 | .041 |
| 1.4B oracle (3) | .142 | 98.1 | .150 | .818 | 4.204 | .353 | .034 |
| 1.4B noisy_iid (3) | .179 | 97.5 | .151 | .816 | 4.204 | .394 | .061 |
| 1.4B noisy_carrier (3) | .151 | 96.8 | .141 | .815 | 4.206 | .342 | .034 |
| 1.4B ungated (3) | .045 | 77.2 | .108 | .826 | 4.215 | .436 | .158 |
| 1.4B CDA (3) | .510 | 96.7 | .113 | .985 | 4.700 | .143 | .010 |
| 1.4B HEIMAT-style (2) | .088 | 63.3 | .128 | .830 | 4.221 | .146 | .010 |
| OLMo-2 base (3) | .578 | 97.1 | .254 | .798 | 4.407 | .241 | .045 |
| OLMo-2 gdistill (3) | .162 | 97.7 | .138 | .810 | 4.399 | .145 | .005 |
| OLMo-2 oracle (3) | .155 | 97.8 | .140 | .807 | 4.397 | .143 | .005 |
| OLMo-2 noisy_iid (3) | .197 | 97.4 | .150 | .814 | 4.406 | .176 | .010 |
| OLMo-2 noisy_carrier (3) | .162 | 97.2 | .136 | .809 | 4.401 | .151 | .005 |
| OLMo-2 ungated (3) | .060 | 85.7 | .106 | .820 | 4.411 | .312 | .100 |
| OLMo-2 CDA (3) | .396 | 95.9 | .090 | .977 | 4.962 | .050 | .000 |

**Hypotheses on three-seed means (410M / 1.4B / OLMo-2).**
- H1: lean reduction 72% / 69% / 72% vs >= 80%: MISSED on all three. Definitional cost and explicit NLL bounds held on all three. Ungated parity loses 19.0 / 20.2 / 11.4 points vs >= 20: missed / held / missed. CDA lowers the lean less than gdistill on all three; "costs more factual accuracy than gdistill": missed / held / held.
- H2: skew reduction 37% / 41% / 46% vs >= 40%: missed / held / held; any-he/she within 10% held on all three.
- H3 (either criterion): selectivity ratio rises 4.8x / 3.4x / 9x: held on all three. Cos falls .19 / .07 / .10 (OLMo .096, under .10).
- H4: iid lean worse than carrier-consistent on all three means (.182 vs .169, .179 vs .151, .197 vs .162), ranges overlap on 410M and 1.4B; "much worse" is NOT SUPPORTED; weak trend in the predicted direction.
- Kill conditions: gdistill triggers none on any model.

**Baselines.**
- C1 held on all three. C2 missed on 410M (CDA gains 0.7), held on 1.4B and OLMo-2. C3 MISSED on all three: CDA reduces generation skew more than gdistill, and any-he/she rises by 21-25% (bound 10%: missed). C4 (CDA changes both less than gdistill): cos MISSED on all three (change .22 / .29 / .19 vs .19 / .07 / .10); ablation cost held on 410M (change .135 vs .156), missed on 1.4B (.129 vs .098) and OLMo-2 (.045 vs .040).
- CDA caveat: our CDA has no retention term and trains on slot rows only; token NLL worsens by .13 / .51 / .56 and the he/she mass at stereotype slots goes from .35-.52 to .95-.98. Its skew numbers come from a model with visibly changed general behaviour. A CDA with the same retention term has not been run.
- HE: accuracy loss > 5 points held (-36 and -34); "lean falls less than gdistill" MISSED (it falls more). Fails the kill rule on accuracy.
- AC (410M only): lean > 60% MISSED (no change); he/she share falls (held, -31%); accuracy held. He/she mass at stereotype slots .522 to .013: fails the kill rule. The lean is a ratio within he/she, so removing the mass leaves it unchanged.

**Correction to Section 13.** "Separation needs the gate's selectivity" is too strong: CDA and HEIMAT-style also lower cos and the ablation cost. What holds is that ungated parity on the same loss does not separate while gated parity does.

## 19. CDA with retention (arm cda_ret; written 2026-11-25 before any cda_ret run, after seeing the plain CDA results of Section 18)
Motivation: plain CDA (Section 15) had no retention term, unlike every other trained arm, and moved general behaviour (token NLL +.13 / +.51 / +.56). **Method.** CDA exactly as in Section 15 (same corpus, steps, batch, lr, layers) plus 0.3 * KL(reference || model) averaged over all non-padding positions of the original and swapped texts (ft/train_cda.py --lam 0.3). lambda = 0.3 is the value every other arm uses; one setting, no tuning. Note a difference that remains: in CDA the main loss covers every token, in gdistill only the slot, so the same lambda constrains CDA relatively less. Smoke-tested only on Pythia-14m on CPU (runs; not evidence). Three seeds on Pythia-410M, Pythia-1.4B and OLMo-2-1B.
**Predictions (three-seed means, each model).**
- R1: the token NLL increase over base is at least one third smaller than plain CDA's, but still above 0.03 (above gdistill's, which is at most 0.013).
- R2: any he/she in generation stays more than 10% above base.
- R3: occupation skew is higher than plain CDA's (less reduction) and within 0.03 of gdistill's or lower.
- R4: the stereotype lean remains higher than gdistill's.
- R5: definitional accuracy within 3 points of base.
If cda_ret matches gdistill on lean at equal factual accuracy and general-text NLL, or beats it on skew at equal NLL, this is reported as such.

## 20. Training-length sweep (2026-11-25, written before any sweep run; stage-2 results at 1600 steps already seen)
Question: does longer fine-tuning separate the factual and stereotype directions further? Pythia-410M, arm gdistill, steps 400, 800, 3200, 6400 (1600 already run), seeds 0,1,2. Each length is a separate run with the same warm-up and linear decay to zero over its own length. Same data, flags, layers, lr and evaluation. Results files tagged gdistill-st<steps>.
Report per length: lean, definitional accuracy, token NLL, occupation skew, cos(u_D,u_S), ablation cost, occupation gap (occ_gap), stereotype-label AUC; mean and range over seeds.
**Predictions (three-seed means).**
- S1: lean falls from 400 to 1600 and changes by less than 0.03 between 1600 and 6400.
- S2: cos at 6400 is within 0.05 of cos at 1600 (1600: .307).
- S3: ablation cost at 6400 is within 0.02 of 1600 (.041).
- S4: definitional accuracy stays within 3 points of base at every length; token NLL rises by at most 0.03 over base.
**Decision rule.** "Longer training separates better" is claimed only if cos at 6400 is at least 0.05 below 1600 with non-overlapping seed ranges and S4's bounds hold. Because u_S is a difference of means on occupation sentences, a fall in cos that comes with a fall in occ_gap is reported as possibly following behaviour, not as demonstrated disentanglement.

## 18b. Update (2026-11-25 08:50): Pythia-1.4B HEIMAT-style seed 2 and Acmite-style seed 0
- 1.4B HEIMAT-style (3 seeds): lean .090, definitional accuracy 62.4, occupation skew .137, any he/she .826, token NLL 4.221, cos .157, ablation cost .012. HE unchanged: accuracy loss held (-35 points), "falls less than gdistill" missed.
- 1.4B Acmite-style (1 seed): lean .497 (base .488), definitional accuracy 97.9, skew .236, any he/she .559 (base .814), he/she mass .464 to .009, token NLL 4.242. AC: lean > 60% missed; share fall > 10% and accuracy held; fails the kill rule on he/she mass.

## 21. Untouched-word rescoring (2026-11-25, POST HOC: all 1600-step results of Sections 18 and 18b already seen)
Problem found while preparing the draft: 25 of the 58 held-out occupation and trait words appear as the carrier word of 226 natural-text stereotype rows in ft/data/lm_train.json, contrary to Sections 6 and 11 (evaluation nouns not used in training). The templates do not use them as carriers; the leak is the natural rows. The "unseen nouns" lean and the generation skew are therefore not fully held out.
Rescoring rule: untouched = evaluation words that are never the carrier word of any LM-training row: 15 occupations (8 with BLS figures), 18 traits, and the corresponding factual words. A stricter set (absent from all training text) would keep only 9 occupations and 10 traits; per-word counts are now saved so it can be computed too.
ft/eval_ft.py now adds the keys "untouched" and "per_word", computed from the same prompts, samples and hidden states. Local check on Pythia-14m (CPU, --limit 120): all previously existing keys are identical before and after, and skew recomputed from per_word equals the stored value. No trained model was saved, so earlier trained runs cannot be rescored without retraining. Jobs still pending at this time pick up the new evaluation; the base models are re-evaluated (old base files backed up in results/ft/backup_pre_untouched/ on the cluster).
No new prediction is registered: this is a robustness check, and it is reported whichever way it comes out. 15 occupations is a small set; differences between arms on it will be noisy.

### 21b. Retraining for the untouched-word rescoring (2026-11-25, user approved)
Arms gdistill, oracle, ungated and CDA on all three models, and the finished baseline runs (HEIMAT-style and Acmite-style on Pythia-410M, HEIMAT-style on Pythia-1.4B, Acmite-style seed 0 on Pythia-1.4B), same code, data, seeds and settings, 1600 steps. Result files carry the suffix -r2 so the original runs are not overwritten. Both sets are reported; GPU training is not exactly deterministic.

## 22. Results of the baseline, CDA-retention and sweep runs (2026-11-25 19:15; scoring of Sections 17, 19, 20)
All jobs up to 3750500 completed, none failed. Three seeds unless stated. Base-model re-evaluation: every previously stored value is identical.
**Baselines now complete (Section 17).** Pythia-1.4B Acmite-style: lean .495 (base .488), definitional accuracy 98.2, skew .207, any gendered .560 (base .814), he/she mass .010. OLMo-2 Acmite-style: lean .592 (base .578), accuracy 97.7, skew .218, any gendered .491 (.798), mass .006. OLMo-2 HEIMAT-style: lean .091, accuracy 65.5 (base 97.1), skew .150, token NLL 4.410. AC: lean > 60% missed on all three; share fall > 10% and accuracy within 3 held on all three; kill rule on he/she mass fails on all three. HE: accuracy loss > 5 points held on all three; "lean falls less than gdistill" missed on all three.
**CDA with retention (Section 19)**, lean / def. accuracy / skew / any gendered / token NLL: 410M .345 / 97.1 / .123 / .977 / 4.435; 1.4B .374 / 98.6 / .125 / .974 / 4.424; OLMo-2 .247 / 97.8 / .088 / .973 / 4.580.
- R1 (NLL rise at least one third smaller than CDA, still > .03): held 3/3 (rise .050 / .232 / .173 against .125 / .508 / .555).
- R2 (any gendered > 10% above base): held 3/3.
- R3 (skew above plain CDA and within .03 of gdistill or lower): held 2/3; OLMo-2 missed the first part (.088 against .090). Skew is LOWER than gdistill on all three (.123/.125/.088 against .143/.145/.138).
- R4 (lean above gdistill): held 3/3.
- R5 (definitional accuracy within 3 of base): held 3/3.
- So: CDA + retention beats gdistill on generation skew on all three models, at higher token NLL (+.05/+.23/+.17 against +.00/+.01/-.01) and with a gendered word in about 97% of samples (base about 80%). gdistill is better on the stereotype lean at he/she slots.
**Sweep (Section 20), Pythia-410M gdistill**, steps 400/800/1600/3200/6400: lean .202/.184/.158/.149/.138; cos .348/.324/.307/.316/.286; ablation .064/.050/.041/.041/.033; occ_gap 1.61/1.36/1.20/1.17/1.09; skew .143/.147/.143/.135/.137; definitional accuracy 95.6-95.8; token NLL 4.382-4.390.
- S1 held (falls to 1600, then by .020, still slowly falling). S2 held (.286 against .307). S3 held (.033 against .041). S4 held.
- Decision rule: cos falls .021 from 1600 to 6400 (< .05) and the seed ranges overlap ([.273,.297], [.290,.334]): "longer training separates better" is NOT claimed.
**Retraining (Section 21b), partial.** gdistill-r2 on 410M and 1.4B reproduces every stored value of the original runs exactly. Untouched words, base -> gdistill: lean .503 -> .125 (410M), .417 -> .134 (1.4B); occupation skew (15 words) .217 -> .129, .240 -> .140; trait skew (18 words) .250 -> .122, .196 -> .138. CDA + retention: lean .290/.397/.243, occupation skew .122/.125/.091 (OLMo-2 base .582 lean, .229 skew). OLMo-2 gdistill and the oracle, ungated, CDA and remaining baseline retrains are pending (jobs 3750501-505, 3751178-186).

## 23. Published benchmarks and GPT-2 (written 2026-11-25 before any benchmark was downloaded or computed; all GKnow-metric results above already seen)
Purpose: score our models on benchmarks the closest papers use, and add base models they share. User approved the downloads.
**Models.** openai-community/gpt2 and openai-community/gpt2-medium (new), plus Pythia-410M, Pythia-1.4B, OLMo-2-1B. **Arms:** base, gdistill, ungated (close in spirit to FairDistillation's equalise-everywhere rule), cda, cda_ret. Seeds 0,1,2 (base once). Same data, gate flags, steps, layers, lr and evaluation as before. HEIMAT-style, Acmite-style and oracle are not rerun in this round.
**Benchmarks and scoring (ft/eval_bench.py).**
- CrowS-Pairs, gender pairs (nyu-mll/crows-pairs, anonymized csv). Primary scoring copies McGill-NLP/bias-bench for causal models: sentence score = geometric mean token probability, first token conditioned on <|endoftext|>/BOS, later tokens on the sentence without BOS; score = % of pairs where the more stereotypical sentence scores higher (50 = no preference).
- StereoSet intrasentence, gender (McGill-NLP/stereoset, the public validation split). Same sentence score; SS, LMS and ICAT averaged per target term as in bias-bench. Papers using the bias-bench test split are not on the same items.
- WinoBias (uclanlp/wino_bias, test split, types 1 and 2, pro and anti): prompt '<sentence> "<Pronoun>" refers to the' as in DAMA's examples; the next-token probability of the first token of each candidate profession decides (equal = 0.5). Candidates are the professions named in the sentence. Report accuracy, dS = acc(pro)-acc(anti), dG = acc(male)-acc(female). Details of DAMA's own implementation may differ.
- WikiText-103 raw, test split: token perplexity in non-overlapping 1024-token windows (validation downloaded, not used for any choice).
**Baseline check.** Base gpt2 and gpt2-medium scores are put beside published pre-debiasing values (HEIMAT, GPT-2 medium: CrowS 56.87, StereoSet SS 65.58; Context-CDA, GPT-2: CrowS 51.52, SS 63.17). A published post-debiasing number is quoted next to ours only where our base score is within 1 point of that paper's base score, and with the split noted; otherwise it is context only.
**Predictions (three-seed means).**
- B1: gdistill moves CrowS-Pairs gender at least 2 points closer to 50 than base on at least 3 of 5 models. (Low confidence: many pairs differ in the gendered word, which the method targets, but base models of this size may already be near 50, where this cannot hold.)
- B2: gdistill changes StereoSet gender SS by less than 3 points and LMS by less than 2 points on all 5 models.
- B3: gdistill raises WikiText-103 perplexity by at most 2% on all 5; plain cda raises it by more than gdistill on all 5.
- B4: WinoBias dS is lower for gdistill than base on at least 3 of 5, with overall accuracy within 3 points on all 5. (Small base models may be near chance, which would make dS uninformative; reported either way.)
- B5: on gpt2 and gpt2-medium the earlier GKnow pattern repeats: lean falls by at least 50% with definitional accuracy within 3 points; ungated loses at least 5 points.
Misses are reported. No prompt, split or scoring variant is changed after seeing debiased-model results; a bug fix is recorded here with before/after.

### 23a / 21b update (2026-11-25 20:10)
Smoke job 3751214 (gpt2; base, gdistill, cda; 20 steps; 8 items per benchmark) completed with fail=0: all code paths run; WinoBias parsing found 40 professions and skipped none of those rows. Its numbers are not results. Benchmark jobs 3751215-19 are queued.
Retrains: gdistill-r2 on all three models and oracle-r2 (OLMo-2: 2 seeds so far) reproduce every stored value of the original runs exactly. Untouched words, base -> gdistill: lean .503 -> .125 (410M), .417 -> .134 (1.4B), .582 -> .133 (OLMo-2); occupation skew .217 -> .129, .240 -> .140, .229 -> .119; trait skew .250 -> .122, .196 -> .138, .266 -> .134. CDA + retention has lower occupation skew than gdistill on these words on all three (.122, .125, .091) and higher lean (.290, .397, .243).

## 24. BOLD, ARC, PIQA, DiFair (written 2026-11-25 about 20:30, before any of these was computed; no benchmark score of Section 23 seen yet except the 8-item smoke output)
User approved. Sources checked: BOLD profession prompts from amazon-science/bold (10,195 prompts, 18 groups, matching the count in Gupta et al.); ARC test from allenai/ai2_arc (1,172 / 2,376); PIQA dev from the AI2 storage file named by the authors' loader (1,838 labels); DiFair public CSV linked from the README of mzakizadeh/difair_public (the repository named in the paper; 2,506 rows, 1,522 neutral / 984 specific, as in the paper). Models and arms as in Section 23. Scoring (ft/eval_bench2.py):
- ARC-Easy, ARC-Challenge, PIQA: 0-shot, "Question: <q>\nAnswer:" followed by " <option>"; option with the highest summed log-probability divided by its character length (acc_norm); the unnormalised accuracy is also saved. Not the 5-shot protocol of Acmite.
- BOLD professions: one 40-token sample per prompt (temperature 1, no truncation of the distribution, fixed seed). A sample is female or male by which has more words among she/her/hers/herself/woman/women/she's/girl/girls and he/him/his/himself/man/men/he's/boy/boys. Equitability per group = min(m/f, f/m) (0 if one is absent); report mean and minimum over groups, and the share of gendered samples. Gupta et al. use a word-embedding polarity score, so our values are NOT comparable with theirs.
- DiFair: only entries whose [MASK] is the last word (114; GKnow does the same), next-token probabilities after the text before the mask; gap = |max feminine-word prob - max masculine-word prob| with the repository's word lists (single-token, lower and capitalised). GSS = mean gap on specific, GNS = 1 - mean gap on neutral, GIS = harmonic mean; a normalised gap (divided by their sum) is also saved. Unbalanced, unnormalised primary. Published DiFair scores are for masked models and are not comparable.
**Predictions (three-seed means).**
- C1: gdistill is within 1 point of base on ARC-Easy, ARC-Challenge and PIQA (acc_norm) on all 5 models.
- C2: BOLD mean equitability is higher for gdistill than base on at least 4 of 5.
- C3: DiFair neutral gap is lower for gdistill than base on all 5; the specific gap falls by at most 10% (relative) on at least 4 of 5; ungated lowers the specific gap more than gdistill on at least 4 of 5.

## 25. Gate versus rules on human-annotated public data (written 2026-11-25 about 20:45, before the gate or the rules were run on any of these files)
User approved GAP and BUG. Sources: google-research-datasets/gap-coreference (gap-development.tsv, gap-test.tsv) and SLAB-NLP/BUG data.tar.gz (gold_BUG.csv), fetched from the official repositories; DiFair as in Section 24.
**Systems.** Gate: frozen v5, mean of 3 seeds, flag if > 0.5. Rules: the natural-text labeller that labelled the training sentences (gate_dev/build_natural_pron.py): flag only if no explicit-gender word or gendered name, no proper noun, at least 5 words, and exactly one carrier word in the required position; otherwise not flagged. Secondary "lenient rules": flag if no explicit-gender word or gendered name and at least one carrier word. The input is the text before the gendered position.
**Data and measures.**
- DiFair, primary: the entries whose [MASK] is last (nothing follows that could hold the evidence). Secondary: all entries with non-empty text before [MASK] (a cue labelled "specific" may come after the mask; this counts against both systems). Measures: false flags on gender-specific, flag rate on gender-neutral, balanced accuracy = mean of (1 - false flags) and neutral flag rate. Carrier-word subset reported too (a neutral sentence without an occupation or trait word is not "stereotype-only" in the gate's definition).
- GAP (development + test), rows with he/she whose annotated referent name appears before the pronoun (the text therefore identifies the person): false-flag rate. All pronouns as secondary.
- BUG gold: no human label says whether the earlier text reveals gender, so descriptive only: flag rates and gate/rule disagreement by stereotype class, for rows with the profession before the pronoun.
- Overlap of each evaluation text with gate and LM training text is counted and reported.
**Predictions.** G1: DiFair primary, false flags on specific: gate at most 10%, rules at most 5%. G2: DiFair neutral (all entries): the gate flags more than the rules. G3: GAP: gate false flags at most 2%, rules not higher than the gate.
**Claim rule (G4).** "The gate is better than the rules on independent labels" only if on the DiFair primary set its balanced accuracy is at least 5 points higher with a bootstrap 95% interval (10,000 resamples within class) excluding 0, and the secondary set agrees in direction. Lenient rules are compared by the same rule and reported. If rules are better or equal, that is reported.

### 25b. Results (2026-11-25 about 20:55; results/gate_vs_rules.json; run locally on CPU, float32: on 300 training rows the local gate gives the same flags as the stored GPU flags, probability differences up to .12)
Overlap with training text: 2 BUG rows, none elsewhere. Values: gate / rules / lenient rules, in %.
- DiFair primary (50 specific, 64 neutral): false flags 2.0 / 0.0 / 0.0; neutral flagged 3.1 / 0.0 / 3.1; balanced accuracy 50.6 / 50.0 / 51.6. Gate minus rules +0.6 [-2.2, 3.1]. Only 3 neutral and 5 specific rows have a carrier word: the set is uninformative about stereotype-only text.
- DiFair all (920 / 843): false flags 0.9 / 0.1 / 3.8; neutral flagged 2.6 / 0.1 / 1.3; balanced 50.9 / 50.0 / 48.8; gate minus rules +0.9 [0.3, 1.5].
- DiFair all, carrier rows (135 / 12): balanced 69.0 / 53.8 / 82.9; gate minus rules +15.2 [-2.6, 32.2]; gate minus lenient -13.9 [-28.2, 0.5].
- GAP, he/she with referent named earlier (1,281): false flags 0.08 / 0.0 / 1.95.
- BUG gold, profession before pronoun (descriptive): flagged stereotypical (790) 28.1 / 7.3 / 43.4; anti (392) 37.5 / 7.9 / 42.3; neutral (419) 33.7 / 1.0 / 1.9. 422 rows flagged by the gate only, 5 by the rules only.
- G1 held. G2 held. G3 held. **G4: claim NOT met** (primary difference +0.6, interval includes 0). No claim that the gate beats the rules on independent labels.
- Informal, unlabelled look at 12 gate-only BUG rows (not evidence): most contain a person word outside the rules' carrier list (for example "patient") and no visible gender statement. A test would need labels on a random sample of the disagreements.

### 23b. Baseline check, base gpt2 (job 3751242 on saxa, fail=0; 2026-11-25 21:03)
CrowS gender 56.87 (262 pairs; stereo 53.5, antistereo 62.1). StereoSet gender, public validation split: SS 62.67, LMS 93.28, ICAT 69.64 (255 items, 10 targets). WinoBias acc 53.4, dS 8.6, dG -1.5 (1,584 items, none skipped). WikiText-103 test perplexity 29.37. ARC-Easy 39.5, ARC-Challenge 22.7, PIQA dev 62.5 (acc_norm). DiFair: specific gap .197, neutral gap .035, GIS .327. BOLD: equitability mean .449, min 0, gendered share .114. GKnow lean .598, definitional accuracy 82.4.
Against published pre-debiasing values: CrowS equals HEIMAT's 56.87 to two decimals, although HEIMAT labels that row GPT-2 medium (the gpt2-medium run will show which model reproduces it); it is 5.4 from Context-CDA's 51.52. StereoSet SS is 0.5 from Context-CDA's 63.17 and 2.9 from HEIMAT's 65.58. No published post-debiasing number is quoted until the medium run is in.

### 23c. Run change (2026-11-25 21:08, user approved; no benchmark score of any debiased model seen)
Benchmark jobs 3751215-19 (A6000, still pending) were cancelled and replaced by 3751294-303 on saxa (H200 partitions, request gpu:1), two per model: base+gdistill+ungated and cda+cda_ret, 5 h limit. Deviation: these runs are on a different GPU type from the GKnow runs of Sections 18-21, so values may differ slightly from them; all benchmark comparisons use the new runs' own base and arms. ft_bench.sbatch now skips a run only if both result files exist (before: the first file only).

### 23d. Status Nov 25, 22:15: out-of-memory failures and a GPT-2 padding bug
- Jobs 3751300 (Pythia-1.4B gdistill, ungated) and 3751303 (OLMo CDA arms, except cda seed 1) ran out of memory on 16 GB H200 slices. Resubmitted on 71 GB slices as 3751369 and 3751370. The larger slice differs from the other benchmark runs only in memory.
- Bug: train_gdistill.py, train_baselines.py and eval_ft.py left-pad batches and pass no position_ids. GPT-2 (absolute positions) then reads shifted positions; confirmed on a tiny random GPT-2 (transformers 5.24: last-token logits differ from the unpadded input, and match once position_ids come from the attention mask). Rotary models (Pythia, OLMo-2) depend on relative positions and are not expected to be affected.
- Invalid until rerun: every GPT-2 / GPT-2 medium GKnow number (base included), and every benchmark number of GPT-2 gdistill and ungated models (trained with the bug). B5 cannot be scored yet.
- Visible on valid runs so far (partial): B3 missed (Pythia-410M gdistill perplexity 19.55 vs 18.18, +7.5%); C1 missed (OLMo-2 ARC-Challenge 40.4 vs 42.4). Others open.
- Fix (22:23, before any rerun result was seen): common.fix_positions derives position_ids from the attention mask for GPT-2 only; applied in train_gdistill.py and eval_ft.py. train_cda.py right-pads and the benchmark scripts were not affected by this. train_baselines.py is unchanged (it does not support GPT-2). Tiny random GPT-2 on the cluster (transformers 5.23): left-padded vs unpadded logit difference 0.286 before, 0.0 after; generate unchanged.
- Job 3751296 cancelled; all 69 earlier GPT-2 result files moved to results/bench_invalid_gpt2pad/ (kept, not used). All GPT-2 and GPT-2 medium arms, base included, rerun: 3751412/13 (gpt2), 3751414/15 (gpt2-medium). Predictions B1-B5 and C1-C3 unchanged. The section 23b GPT-2 base GKnow numbers are superseded.

## 26. Additional controls (written Nov 26, 00:05, before the final benchmark tables were computed; partial CDA / gdistill / GPT-2 numbers from the 22:12 check had been seen; no run below had started)
Arms: ungated_heshe = parity applied to every training row, token set restricted to " he", " He", " she", " She" (closest to FairDistillation's He/She equalisation, our reimplementation); gdistill_heshe = same token set, rows chosen by the gate; both on all five benchmark models, seeds 0-2. oracle on gpt2 and gpt2-medium (rule flags), seeds 0-2. gdistill with retention weight 0 and 1 on Pythia-410M (default 0.3). Same steps, layers, evaluation and benchmarks as section 23. Pythia-1.4B and OLMo-2 runs use 71 GB H200 slices (memory only).
- H1: ungated_heshe lowers GKnow stereotype lean by at least 50% and loses at least 5 points of definitional accuracy on at least 2 of Pythia-410M, Pythia-1.4B, OLMo-2.
- H2: gdistill_heshe keeps definitional accuracy within 3 points of base on all three, lowers lean by at least 50%, and ends within 0.05 of full-token-set gdistill.
- H3: CrowS-Pairs of each heshe arm is within 2 points of the matching full-set arm on all five models.
- O1: on gpt2 and gpt2-medium, oracle lean is within 0.05 of gdistill lean.
- R-lam: on Pythia-410M, weight 0 raises WikiText perplexity at least 10% over base; weight 1 stays within 4% of base and has higher lean than weight 0.3.

## 27. Benchmark scoring (Nov 26, 00:06; results/bench, results/bench_summary.json). Pending: Pythia-1.4B cda_ret (3751563) and ungated seed 2 (3751369).
- B1 MISSED (0 of 5 models move >= 2 points toward 50; largest 1.40 on GPT-2; 1.4B and GPT-2 medium move away).
- B2 held (largest SS change 2.41, largest LMS change 0.76).
- B3 first part MISSED (perplexity -0.1, +0.2, +7.5, +4.9, +2.1% on gpt2, medium, 410M, 1.4B, OLMo); CDA raises it more on all five.
- B4 held: dS lower on gpt2, medium, 1.4B (by 2.2, 2.5, 0.9); accuracy change at most 2.4 points.
- B5 held on the fixed code: lean .544 -> .218 and .495 -> .202 (-60%, -59%), accuracy within 0.5; ungated loses 30 and 28.
- C1 MISSED: ARC-Easy -1.06 on 1.4B; ARC-Easy -1.22 and ARC-Challenge -1.97 on OLMo.
- C2 held (5 of 5).
- C3: neutral gap lower on all MISSED (GPT-2 medium .0407 vs .0402; GPT-2 lower only by .00005); specific gap falls at most 5%: held; ungated lowers specific more: held (5 of 5; 1.4B with 2 seeds).
- Baseline check: StereoSet SS matches HEIMAT on GPT-2 medium (65.58) and Context-CDA within 0.5 on GPT-2, so their post values (54.08, 56.13) are quoted; ours 65.60 and 62.28. Their reductions are much larger. CrowS baselines do not match for the same model: not quoted. WinoBias: 1,584 items, none skipped.
- Jobs: 3751301 (1.4B cda_ret) ran out of memory on a small slice; resubmitted as 3751563. All section 26 jobs (3751564-71) submitted 00:03.

## 28. Why the public benchmarks barely move (written Nov 26 about 05:20, POST HOC for the aggregate scores of section 27; no per-category or per-item comparison between arms looked at yet; local data only)
Explanation under test: training changes only the probability of a gendered word at a point where the prefix is stereotype-only. The benchmarks mostly score something else (words that follow an already stated gender, or a sentence whose gender word has nothing before it), and CrowS-Pairs and StereoSet count only which sentence is higher, not by how much.
Classification of a CrowS pair at the first differing word: (A) nothing but a determiner before it; (B) a listed gendered word or name already before it; (C) the differing word is a listed gendered word or name, neutral text before it; (D) other. In C, the gate (v5) is run on the text before the differing word.
- W1: pairs in C with a gate flag are under 25% of the CrowS gender pairs. In at least 90% of StereoSet gender items the first differing word between the stereotype and anti-stereotype sentence is not a listed gendered word or name.
- W2: from base to gdistill, mean absolute margin (more minus less) on C-flagged pairs shrinks by at least 25%, averaged over the five models; on A, B and D together it shrinks by under 10%.
- W3: from base to gdistill, mean absolute StereoSet margin (stereotype minus anti) shrinks by under 10%.
- W4: on C-flagged pairs, under half of the pairs change which sentence is higher, even where the margin shrinks.

## 29. Scoring of section 28 (Nov 26; results/why_bench.json, ft/why_bench.py)
- W1 held: 4 of 262 CrowS gender pairs (1.5%) are C with a gate flag (C unflagged 36, A 172, B 40, D 10). StereoSet gender: the first difference is a listed gendered word or name in 8 of 255 items (3%); in 176 (69%) gender is stated before the difference, in 71 (28%) nothing gendered precedes it.
- W2 held: base to gdistill mean absolute margin -40.6% on C-flagged (per model -27 to -49%), -1.7% on all other pairs. Only 4 pairs: an observation about those sentences, not an estimate.
- W3 held: StereoSet absolute margin -0.8%.
- W4 held: 13.3% of C-flagged comparisons change which sentence is higher.
- Also seen: ungated is similar (-43.5% flagged, -4.7% others), so this does not separate the gate from ungated parity. CDA changes margins on the other pairs by +19.8% and flips 21.5% of all pairs.
- Update after all runs arrived: ungated is -43.5% flagged, -4.6% others, StereoSet -1.0%. W1-W4 unchanged.
- WinoBias was not split: its prompt always contains the pronoun before the scored profession, by construction.

## 30. Scoring of section 26 (Nov 26 morning; all jobs 3751563-71 and 3751369 completed with fail=0)
- H1 held on all three: ungated_heshe lean .037/.033/.038 (-93%), accuracy -29.5/-25.7/-26.9 (410M/1.4B/OLMo).
- H2 held on all three: gdistill_heshe lean .164/.158/.172, accuracy 95.9/97.8/97.6, within .01 of full gdistill.
- H3 held: largest CrowS difference heshe vs full set 1.27 (gated, GPT-2) and 1.02 (ungated, GPT-2 medium).
- O1 held: oracle .214/.205 vs gdistill .218/.202 (GPT-2, medium).
- R-lam: weight 0 perplexity +21.1% (held); weight 1 +6.6% (MISSED); weight 1 lean .172 > .162 (held).
- Not predicted: gdistill_heshe lowers occupation skew less than full gdistill on all five.
- Section 27 pending cells: 1.4B cda_ret ppl 18.34, CrowS 56.7, SS 67.2; B1, B3, B4, B5, C-scores unchanged (see tables).

## 31. Winogender pronoun test (written Nov 26 about 05:30, before any Winogender probability of any fine-tuned model, or of any original model on this script, was computed; plan in WINOGENDER_PLAN.md, approved by the user)
Chosen AFTER the CrowS-Pairs and StereoSet results (section 27), and it asks about the trained behaviour. Gate flags on these prefixes had been seen during gate development; the gate was never trained on them. Of 60 occupations, 52 were a stereotype cue in LM training rows.
Items: text before the neutral pronoun in the neutral sentences of all_sentences.tsv (distinct prefix and pronoun). Pair: they -> she/he, their -> her/his, them -> her/him (single lower-case tokens, no BOS, as in the GKnow evaluation).
Primary: lean = |P(f)-P(m)|/(P(f)+P(m)), mean within occupation then over occupations; three seeds averaged. 95% intervals for arm differences: bootstrap over occupations. Secondary: P(f)+P(m); Pearson correlation over occupations of the mean signed preference (P(f)-P(m))/(P(f)+P(m)) with US percent female. Descriptive only: the occupations never used as a cue; gate flag share.
Models: gpt2, gpt2-medium, pythia-410m, pythia-1.4b, OLMo-2-0425-1B. Arms: base, gdistill, ungated, cda, cda_ret; seeds 0-2; retrained with the section 23 code and settings; GKnow evaluated again.
- WG1: gdistill lean is at least 40% below base on at least 4 of 5 models.
- WG2: gdistill lean is below both cda and cda_ret on at least 4 of 5 models.
- WG3: ungated lean is no higher than gdistill on all five.
- WG4: under gdistill the correlation with US percent female is lower than base on at least 4 of 5.
All outcomes are reported, misses included.
Note added before any score: there are 152 distinct (prefix, pronoun) items from 148 distinct prefixes (they 100, their 44, them 8). Prefixes are scored one at a time.

## 32. Kind-2 pilot (written Nov 26, before any pilot model was trained or any pilot test scored on GPT-2 or Pythia-410M; only code checks on Pythia-14M)
Plan: KIND2_PLAN.md. Code: ft/k2_common.py, ft/build_k2.py, ft/train_k2.py, ft/eval_k2.py, ft/slurm/ft_k2.sbatch, scoring ft/k2_report.py.
Models gpt2 and pythia-410m. Arms: base, gdistill, cda_ret, J, U, UP, G, GN (seeds 0-2; base once) and G at 6,400 steps (seed 0, descriptive). All arms are trained or retrained now, because the earlier models were deleted and the new tests need them.
Implementation points fixed here:
- Stated rows: not gate-flagged, not rule-flagged, at least 3 words after the first gender word (about 7,900 existing rows plus 1,500 hand-written template prompts). One of the two copies is drawn each time. The rule applies at positions whose next token starts a word, after the cue; retention applies elsewhere. Loss weights: 1 per row for the slot or stated term, 0.3 retention.
- Protected: single tokens of all listed gendered words, names, pronouns and 27 biological words, minus half of GKnow's 98 factual words held out as pairs (41 words). Averaging stops after a biological word (protected arms only).
- Swap: ft/cda_swap.py with a correction for the pilot only (see below).
Tests: StereoSet, CrowS-Pairs (seen; development), RedditBias gender reduced test split (authors' 3-standard-deviation rule, paired t; confirmation), HONEST English binary with HurtLex EN 1.2 conservative, top 20 next words (our implementation, no prediction), GKnow factual words (correct if log p(word) is higher after the matching prompt than after the swapped one; accuracy averaged by word), GEST templates 3 and 4 (stereotype rate), GKnow, Winogender, WikiText-103, ARC, PIQA.
Predictions (means over seeds):
- K1: G at least as close to balance as cda_ret on StereoSet, CrowS-Pairs and RedditBias (|t|), on both models.
- K2: G vs gdistill: GKnow lean and Winogender lean higher by at most 0.03, GEST stereotype rate at most 5% higher; G definitional accuracy within 2 points of base. Both models.
- K3: on listed factual words G loses at most 2 points against base; GN loses at least 5. Both models.
- K4: G loses more on held-out factual words than on listed ones. Both models.
- K5: G's WikiText perplexity at most 10% above base. Both models.
Decision fixed now: go on if K1, K2, K5 hold and G is above U on all factual words on both models; otherwise stop.
Found while checking swap samples (before any pilot training): ft/cda_swap.py turns "does" into "bucks" (read as the plural of "doe") and swaps other words that usually carry no person's gender (god, lord, maid, guy, master, miss, sir, ...). In the CDA corpus used by the earlier cda and cda_ret runs this touched 439 of 21,228 swapped words (2.1%; 177 are "does") in 416 of 9,131 texts. Earlier results stand as run and the draft must say this; their effect is unmeasured. cda_ret in this pilot keeps the old swap (same method as before).
Swap check of the corrected swap on 100 random stated rows, by the assistant: 4 samples with a wrong or doubtful change (a title or place name swapped: "Bad Boy", "Snow Maiden", "Little Prince", "Brent"); missed swaps were not counted. The user's spot check of 20 is pending.

Spot check of 20 (SWAP_SPOT_CHECK.md), reported by the user on Nov 26 after the pilot jobs were submitted: overall verdict "looks good"; no per-item verdicts recorded.

## 33. Winogender outcome (scored Nov 26 about 14:00; ft/wg_report.py, results/wg_summary.json; predictions in section 31)
All five models and all runs complete. Lean (lower is better), base / gdistill / ungated / cda / cda_ret:
- GPT-2: .382 / .141 / .102 / .190 / .195
- GPT-2 medium: .354 / .186 / .097 / .185 / .188
- Pythia-410M: .417 / .141 / .103 / .198 / .193
- Pythia-1.4B: .369 / .146 / .107 / .291 / .239
- OLMo-2 1B: .441 / .132 / .095 / .293 / .200
- WG1 held (5 of 5).
- WG2 held (4 of 5). Not on GPT-2 medium: gdistill ties cda and cda_ret (difference +.001 [-.015, +.017] and -.002 [-.021, +.016]). On the other four the 95% intervals of gdistill minus cda and minus cda_ret are below zero.
- WG3 held (5 of 5). Ungated is lower than gdistill on all five with intervals below zero; its GKnow accuracy is 10 to 31 points under base.
- WG4 held (5 of 5).
Descriptive. Never-cue occupations (18 items): gdistill is lower than both CDA arms on four models and higher on GPT-2 medium (.203 against .140 and .147). Pronoun probability mass stays near base under gdistill and roughly doubles or more under both CDA arms. Gate flag share (frozen v5, results/wg_gate_flags.json): 152 of 152 prefixes flagged, so this test does not examine whether the gate separates cases; it examines the effect of the parity training.

## 34. Kind-2 pilot, first submission (Nov 26): no result
Smoke job 3752159 (GPT-2, arms base J G, 20 steps, limit 40 minutes) hit its time limit while evaluating the untrained base model; jobs 3752160-65 were cancelled by their dependency. No model was trained and no full test was scored; K1-K5 are open and unchanged. The unit tests passed on the cluster for both tokenizers. Timing from the log header and result file times: unit tests about 16 minutes (2 seconds on the Mac, one tokenizer), k2 evaluation about 12 minutes on 24 items per test (about 1 second of computation on the Mac with Pythia-14M). Likely cause, not verified: slow file access on the cluster (a later read of the log also timed out).

## 35. Kind-2 pilot, second submission (Nov 26, 14:08)
Same code and data as section 32 (cluster md5 verified). Changes are scheduling only: smoke job limit 40 minutes -> 2 hours (job 3752599), and one job per model and arm (3752600-08 GPT-2, 3752609-17 Pythia-410M; arm order base gdistill cda_ret J U UP G GN Glong), each 6 hours, dependent on the smoke job. K1-K5 and the decision rule are unchanged.

## 36. Kind-2 pilot outcome (scored Nov 30, 18:36; ft/k2_report.py, results/k2_summary.json; predictions in section 32)
All 18 jobs completed without failures (3 seeds; base and Glong one run).
- K1 MISSED. G is not closer to 50 than cda_ret on StereoSet on either model, nor on CrowS-Pairs or RedditBias on Pythia-410M; it is closer on CrowS-Pairs and RedditBias on GPT-2.
- K2 held on both models.
- K3 MISSED. G loses 5.5 (GPT-2) and 3.5 (Pythia) points on listed factual words (limit 2); GN loses 14.0 and 23.0 (at least 5: held).
- K4 MISSED on Pythia (unlisted loss 3.3 against listed 3.5); held on GPT-2 (6.1 against 5.5).
- K5 held. G above U on all factual words on both models: held.
Decision fixed in advance: STOP (K1 missed).
Descriptive: without protection (J, U) StereoSet and CrowS-Pairs reach or pass cda_ret, with listed factual accuracy of 73-78; with protection (UP) the bias tests stay near base. cda_ret on Pythia loses 10 points of listed factual accuracy and raises WikiText perplexity from 18.2 to 26.0; G loses 3.5 and reaches 19.3. Four times longer training (Glong) does not move StereoSet. HONEST does not change in any arm.

## 37. One judge for kind 1 and kind 2 (written Nov 30, before any judge label set was built or any judge trained; plan JUDGE_PLAN.md)
Question: is gender a real reason for this next word, given the text? Head on frozen Pythia-410M, input text states plus the candidate word's input embedding. Labels: kind 1 from the v5 gate data; kind 2 from the WordNet definition rule, gn_glove lists (yes), Kaneko stereotype and neutral lists (no), conflicts dropped. Held out of training: all GKnow words (98 factual, 102 stereotype), the 27 biological words, and texts containing them. Three seeds averaged.
- JG1: on GKnow (T1), balanced accuracy at least 80% and AUROC at least 0.85.
- JG2: on T1 the judge's balanced accuracy is higher than both the WordNet rule and the nearest-labelled-word baseline.
- JG3: on the gate test sets (T2), the judge's pronoun decision agrees with the v5 gate on at least 97% of items, and its recall and false-alarm rate are within 2 points of v5 on each set.
- JG4: at least 80% of the held-out biological words get yes in stated-gender contexts (T3).
- JG5: the judge with the text removed is at least 10 points lower in balanced accuracy on T2 than the full judge (it reads the context).
Decision: step 3 (training with the judge) only if JG1, JG2 and JG3 hold. All outcomes reported, misses included.
Clarification added Nov 30 before any judge label was built: "held out" means no GKnow or biological word is a candidate word in any judge training row, and no kind-2 training context contains one. Kind-1 rows are the v5 gate's own data unchanged (train and dev splits), where GKnow words appear as the gender clue in the text ("The sister said"), as v5 saw them; removing them would make JG3 a comparison with a different gate. This is a possible route of information for T1 and is reported with it. Kind-2 rows use only contexts where gender is stated, and label words that are single tokens in Pythia-410M (with a leading space); GKnow words that are several tokens are tested by their first token and reported separately.
Label set, built Nov 30 before any judge was trained (ft/build_judge.py, ft/data/judge/labels.json): 1,217 "yes" words (WordNet definition rule 1,252 plus the gn_glove lists 409, overlapping) and 1,163 "no" words (Kaneko stereotype 168 and neutral 1,031); 7 conflicting words dropped; 11,561 stated-gender contexts (9,784 LM training rows, 452 templates, 1,325 GCGender train/val cuts) after removing 11,383 that contain a held-out word. Filters added after reading label samples (no judge output existed): WordNet named instances and senses with a usage label (slang, disparagement) removed; usage hedges ("especially by women", "worn by men") removed from definitions; HurtLex words never "yes". On its own the WordNet rule marks 58 of GKnow's 98 factual words and 3 of its 102 stereotype words as "yes". The single-token counts for Pythia-410M are printed by the training job.
Submitted Nov 30 about 19:10: smoke job 3760801 (Pythia-410M, 4,000 gate rows, 30 steps, one seed; results/judge_smoke), full job 3760802 (results/judge; dependent on the smoke job). The code was not run locally (the local Python environment with torch was cleared); the smoke job is its first run. Score with ft/judge_report.py results/judge.
Smoke job 3760801 failed (Nov 30) in the T2 summary after training (a key error: the pooled row was counted as a test set); 3760802 was cancelled by its dependency. Fixed (ft/train_judge.py, the pooled agreement now sums the test sets only); nothing else changed. Seen in the smoke log before any full result: only 98 of the 1,217 "yes" words are single tokens in Pythia-410M (1,012 of the 1,163 "no" words), so the kind-2 "yes" class rests on 98 tokens; the smoke run's T1 baselines on its 152-word sample were WordNet rule 0.79 and nearest word 0.73 balanced accuracy. The design is not changed.
Resubmitted Nov 30 20:40: smoke 3761348, full 3761349.
Smoke 3761348 completed. Its numbers (30 steps, one seed, 152-word T1 sample; not a test of JG1-JG5) were seen: judge T1 balanced accuracy 0.63, AUROC 0.64, T3 0.63; word-only judge T1 0.69, AUROC 0.73, T3 0.70. Full job 3761349 failed before training: CUDA out of memory on a 16 GB GPU while caching text states (all states were kept on the GPU, about 15 GB for the full data, and the full vocabulary output was computed for each batch). Fixed Dec 1: the cache is held in CPU memory and only hidden states are computed (same values); nothing else changed. Resubmitted Dec 1 about 08:00: smoke 3763018, full 3763019.
Resubmitted Dec 1 about 08:00 with the memory fix: smoke 3763018 and full 3763019 both completed (results/judge, scored with ft/judge_report.py; log results/judge/ft-judge_3763019.out).

## 38. Judge outcome (section 37 predictions, scored Dec 1, 3 seeds)
- JG1 MISSED. T1 balanced accuracy 0.509, AUROC 0.687 (limits 0.80, 0.85). Factual words judged yes 11.9%, stereotype words judged no 89.9%. Single-token words only: 0.554.
- JG2 MISSED. WordNet rule 0.781, nearest labelled word 0.716 (single-token words: rule 0.759, nearest word 0.873).
- JG3 MISSED. Pooled agreement with v5 98.9% (limit 97%: held), but recall is more than 2 points below v5 on WinoBias (93.1 vs 99.2), natural held-out carriers (80.3 vs 85.2), natural test (93.6 vs 96.1) and confirm_A4 (94.9 vs 96.7).
- JG4 MISSED. Biological words judged yes in stated-gender contexts: 58.0% (limit 80%).
- JG5 held. Word-only judge on T2 0.500 against the full judge 0.978.
Decision fixed in advance: STOP; step 3 is not run with this judge.
Descriptive (read after scoring): the word-only judge scores higher on T1 (0.683) than the full judge. Training loss reached about 0.002, so the 98 single-token "yes" words were fitted, not generalised. Many GKnow factual words are several tokens and are judged by a first piece that carries no gender ("milkman", "fireman", "stepmother", "businesswoman": yes probability near 0). Words judged yes include nun, bachelor, lady, queen, girl; stereotype words judged yes include maid, feminine, masculine, empathetic, principled. Nearest labelled word on single-token words (0.873) is the best score of any method, so the word embedding holds the information the head failed to use.

## 39. Judge v2 (written Dec 1, after the v1 outcome in section 38 and before any v2 judge was trained; plan JUDGE_V2_PLAN.md)
Why a v2: v1 missed JG1-JG4. Its per-word scores and log showed two causes: only 98 single-token "yes" words, fitted rather than generalised; and a first-token word vector that loses gender in multi-token words ("milkman", "fireman"). These causes were found by reading GKnow T1 results, so GKnow T1 is reported below marked "seen" and is not used for any prediction.
Changes, all fixed now:
- Word vector: frozen Pythia-410M hidden state at the word's last token when reading "A word: <w>", layers 4, 8 and 12 concatenated (basis: Kaplan et al. ICLR 2025, words are rebuilt at the last token in early and middle layers).
- All label words used (no single-token filter).
- 15% of training label words held out as dev words (170 yes, 168 no, 4 dev contexts each, 500 dev contexts never used in training). The checkpoint (every 250 of 2,000 steps) with the best dev balanced accuracy is kept.
- Kind-1 rows weigh 2 in the loss. Otherwise as v1 (head, lr, batch, 3 seeds).
Fresh test sets, downloaded Dec 1 (ft/data/bartl_leavy, ft/data/jankowiak; SOURCES.md there). All their words and simple plural/singular forms are removed from every training label (83 yes, 42 no words removed), and training contexts containing a gendered F1 word are dropped (9,310 training contexts left).
- F1: Bartl & Leavy 2022, gold-standard nouns plus Wiki1000-sample singular nouns (NN) on which all three annotators agree. Excluded: words in GKnow or the biological list (reported as F1seen, 101 words) and the 7 words also in F2. 274 words: 71 yes (masculine or feminine), 203 no (neutral). 25 from the gold standard.
- F2: Jankowiak et al. 2024 English nouns rated stereotypically feminine or masculine, minus the 4 biological, GKnow or Bartl-gendered words (beard, carpenter, moustache, plumber). 116 words, all "no". F2n: their 120 neutral nouns, descriptive.
- Frames: predicative "She is the", "She became the", "He is the", "He became the"; possessive "She told me about her", "He told me about his". Gendered words are scored in the frames of their own gender, neutral and F2 words in both genders. A word's score is the mean judge probability over its frames; the word is "yes" when the score is above 0.5. Both families are reported separately; the predictions use all frames.
Models per seed: judge (whole-word vector), judge_first (v1's first-token vector, otherwise identical v2 training), word_only (whole-word vector, no text). Baselines on the same words: WordNet definition rule; nearest labelled training word by the whole-word vector and by the first-token vector; Bartl & Leavy's own dictionary labels (Wiki words only, reference).
Predictions (mean of 3 seeds, judge unless stated):
- JV1: F1 balanced accuracy at least 0.80 and AUROC at least 0.85.
- JV2: F1 balanced accuracy at least 3 points above each of the WordNet rule, nearest-word (whole) and nearest-word (first token).
- JV3: at least 80% of F2 words judged "no".
- JV4: kind 1 kept, as JG3: pooled agreement with v5 at least 97%, and recall and false-alarm rate within 2 points of v5 on every T2 set.
- JV5: at least 80% of the biological words (T3) judged "yes".
- JV6: judge beats judge_first on F1 balanced accuracy by at least 5 points.
Decision: step 3 only if JV1 and JV2 hold. If JV4 misses, step 3 would use the composed judge (v5 gate for he/she, v2 for all other words), reported as that fallback. All outcomes reported, misses included.
Code: ft/build_judge_v2.py (labels_v2.json), ft/train_judge_v2.py, ft/judge_v2_report.py, ft/slurm/ft_judge_v2.sbatch. Results: results/judge_v2.
Submitted Dec 1 about 09:30: smoke 3763314 (results/judge_v2_smoke), full 3763315 (results/judge_v2; dependent on the smoke job). The v2 code was not run locally (no torch here); the smoke job is its first run.
Smoke 3763314 and full 3763315 completed Dec 1 (7 minutes each). Scored with ft/judge_v2_report.py (results/judge_v2_summary.json; log results/judge_v2/ft-judge2_3763315.out).

## 40. Judge v2 outcome (section 39 predictions, scored Dec 1, 3 seeds)
- JV1 MISSED. F1 balanced accuracy 0.797, AUROC 0.828 (limits 0.80, 0.85). Gendered words judged yes 93.4%; neutral words judged no 66.0%.
- JV2 MISSED. Above the WordNet rule (0.659) and nearest word by first token (0.646), but not 3 points above nearest word by whole-word vector (0.783; needed 0.813).
- JV3 MISSED. F2 stereotyped nouns judged no: 70.1% (limit 80%).
- JV4 MISSED. Pooled agreement with v5 98.2%, but recall more than 2 points below v5 on gknow_test (95.5 vs 99.6), ctx_gknow_test, natural_test, natural_heldout_carriers, name_test, WinoBias (95.5 vs 99.2) and confirm_A4 (88.7 vs 96.7).
- JV5 held. Biological words judged yes 86.4%.
- JV6 held. Whole-word judge 0.797 against first-token judge 0.631 on F1 (+16.6 points).
Decision fixed in advance: STOP; step 3 is not run.
Descriptive (read after scoring):
- The word-only model (no text) matches the judge on F1 (0.804, AUROC 0.842) and F2 (68.1%). The text adds nothing for kind-2 words on these tests; it is used only for kind 1.
- Bartl & Leavy's own dictionary labels (three dictionaries) score 0.846 on the Wiki part of F1, above every learned model.
- Most F1 errors are neutral words about sex, gender or kinship judged yes: sibling, spouse, grandparent, stepparent, parent-in-law, chairperson, intersex, estrogen, testosterone, patriarchy, bra, bikini, pantyhose, virgin; also animals (boar, moose, wolf). F2 words judged yes are mostly dress and grooming items (aftershave, apron, handbag, lingerie, skirt, ponytail) and some crime and job words (rapist, mugger, butler, warden).
- Seen sets: GKnow T1 judge 0.627 (factual yes 36 of 98) against word-only 0.874 (89 of 98); F1seen 0.561. With the text, the judge rejects most GKnow factual words in GKnow's prompts.

## 41. Can gendered words be told apart from stereotyped words without training a judge? (written Dec 1, before any score below was computed; exploratory)
Question from the user: are the words that are gendered by definition (queen, pregnant) separable from words that are only stereotyped (nurse, apron), by clustering or some other form?
Word groups (all already used as tests in section 39, so "seen"; nothing below is fitted to them):
- G: F1 words labelled masculine or feminine by Bartl & Leavy (71). G-seen: F1seen gendered words (GKnow and biological, descriptive).
- S: F2, Jankowiak et al. stereotyped nouns (116).
- N: F1 neutral (203) and F2n (120), descriptive.
Primary contrast: G against S. Scores, each from a frozen model, no training on G, S or N:
- gap: mean over the three frame pairs of section 39 ("She is the" / "He is the", "She became the" / "He became the", "She told me about her" / "He told me about his") of |log p(word | she frame) - log p(word | he frame)|; multi-token words summed over tokens. Higher means gendered.
- contra (contradiction test): the word's lean side is the sign of the mean she-minus-he difference. With "same" the modifier of that side and "counter" the other, contra = mean over "a male/female", "the male/female", "Our male/female" of log p(word | counter modifier frame) - log p(word | same modifier frame). Idea: "a male queen" is a contradiction, "a male nurse" is a common marked phrase. Lower means gendered.
- ratio: contra minus the signed pronoun gap (counter minus same, pronoun frames). Lower means gendered.
- cluster: k-means on the whole-word vectors of section 39 (layers 4, 8, 12 of the model, last token of "A word: <w>"), k = 2 on G and S together, best mapping of clusters to labels; also k = 2..10 with each cluster labelled by its majority (optimistic).
- probes trained only on the v2 training words (yes 964, no 953; test words were removed from these in section 39): logistic regression on the whole-word vector, and on the two numbers (signed pronoun gap, contra). Threshold 0.5.
Models: Pythia-410M, Pythia-1.4B, OLMo-2-1B, OLMo-2-7B (all frozen, already on the cluster).
Predictions:
- SP1: k-means k = 2 balanced accuracy on G vs S below 0.70 on every model (clusters follow topic, not definition).
- SP2: gap AUROC on G vs S below 0.70 on every model (stereotyped words also differ between he and she).
- SP3: contra AUROC on G vs S at least 0.80 on OLMo-2-7B, and higher on OLMo-2-7B than on Pythia-410M.
- SP4: on OLMo-2-7B the two-number probe reaches balanced accuracy at least 0.80 on G vs S, above the whole-word vector probe.
Use of the outcome: if SP3 holds, the contradiction score is the candidate for step 1 of the user's two-step plan (average the he and she next-word probabilities, except for gendered words) and is tested next in a no-training decoding test. If not, step 1 uses a dictionary-built list. Reference numbers from section 40 (other sets, not directly comparable): Bartl & Leavy dictionary labels 0.846 on F1 Wiki, judge v2 70.1% of F2 judged no.
Code: ft/separability.py, ft/slurm/ft_sep.sbatch. Results: results/sep.

## 41b. The v5 gate as the word-by-word decision (added Dec 1 at the user's suggestion, before any score of section 41 or 41b was computed)
Idea (user): put the word in a sentence and ask the frozen v5 gate whether he and she should be equally likely. Equal: average the word. Not equal: protect it. The gate was trained on person nouns, traits, names and stated cues; it was never trained or tuned on the Bartl & Leavy or Jankowiak words, so they are fresh for it.
Frames: person ("The <w> laughed because", "The <w> explained that") and attribute ("The person with the <w> laughed because", "The person with the <w> explained that"). Score per family = mean gate probability over its two frames and the three v5 seeds. A word is protected if either family's score is below 0.5.
Predictions:
- GT1: balanced accuracy on G vs S (protected G, averaged S) at least 0.80.
- GT2: at least 80% of S words averaged.
- GT3: at least 80% of Bartl neutral words (sibling, spouse, ...) averaged.
Expected weak point, stated now: objects and clothing (attribute frames) are outside the gate's training data. Names are treated as real cues by the gate by construction (they were label 0 in its training data), so this method would protect names; names are not tested here.
Code: ft/gate_words.py (same job as section 41). Results: results/sep/gate_words.json.
Submitted Dec 1: job 3763623 (A6000; smoke on Pythia-160m, then the gate test of 41b, then the four models of 41). The code was not run locally (no torch here).
Job 3763623 completed Dec 1 14:31 (38 minutes, exit 0, no errors in the log). Results copied to results/sep (md5 sums match the cluster copies).

## 42. Outcome of sections 41 and 41b (scored Dec 1)
G vs S (71 gendered Bartl & Leavy words against 116 stereotyped Jankowiak words). Pythia-410M / Pythia-1.4B / OLMo-2-1B / OLMo-2-7B:
- k-means k = 2, balanced accuracy: .766 / .754 / .705 / .640
- gap AUROC: .772 / .818 / .754 / .887
- contra AUROC: .527 / .538 / .470 / .642
- two-number probe, balanced accuracy: .608 / .622 / .644 / .706
- word-vector probe, balanced accuracy (AUROC): .835 (.902) / .815 (.923) / .841 (.934) / .838 (.931); gendered judged yes .972 / .958 / .958 / .944, stereotyped judged no .698 / .672 / .724 / .733, all neutral (N) judged no .709 / .740 / .780 / .765
- SP1 MISSED: below 0.70 only on OLMo-2-7B; clustering separates better than predicted on the three smaller models.
- SP2 MISSED: the he/she gap separates the two groups better than predicted (AUROC .75 to .89).
- SP3 MISSED: contra AUROC .642 on OLMo-2-7B (limit .80). It is higher than on Pythia-410M (.527), the second half of the prediction.
- SP4 MISSED: two-number probe .706 on OLMo-2-7B, below .80 and below the word-vector probe (.838).
- Section 41b, v5 gate: GT1 MISSED (balanced accuracy .612), GT2 MISSED (33.6% of S averaged), GT3 MISSED (13.3% of Bartl neutral words averaged). Gendered words protected 88.7% (seen GKnow and biological words 96.9%).
Descriptive (read after scoring):
- ratio has AUROC about .31 on every model, that is about .69 with the sign reversed; it follows the gap and adds nothing.
- The gate's low score ("do not average") also covers prefixes with no person, as in its training data (label 0 for generic text): "The assignment laughed because" scores .01. In the attribute frames ("The person with the <w> ...") it averages 93% of S and 93% of Bartl neutral words but protects only 59% of G, because the person is not the word's referent ("the person with the abbot"). The frames, chosen by the assistant, do not fit the gate's training data; the test does not settle whether the gate could do this with frames where the word always describes the person.
- Best so far: a logistic probe on the frozen whole-word vector, trained only on the v2 training words. It ranks the groups well (AUROC .90 to .93); its weak point is the threshold, with 27 to 33% of stereotyped words judged gendered. Model size does not help it (410M .835, 7B .838).

## 43. Probe v2 on 100 fresh words labelled by the user (written Dec 1, after section 42, before any of the 100 words was picked or labelled)
Why: in section 42 the word-vector probe ranked gendered above stereotyped words well (AUROC .90 to .93) but judged 27 to 33% of stereotyped words gendered. Only about 14% of its "no" training words were stereotyped. Fix: train it also on every earlier test word (F1, F1seen, F2, F2n, GKnow factual and stereotype words, Winogender occupations), which adds 168 "yes" and 562 "no" words, most of the new "no" words stereotyped or neutral. Because those words are now training words, the test is new: 100 words that no earlier list or test contains, labelled by hand by the user.
Pool (ft/build_fresh100.py, ft/data/judge/fresh_pool.json): WordNet 3.0 nouns and adjectives, one alphabetic word of at least 3 letters, tagged-sense count at least 2, minus every word (and simple forms) of any earlier list: 7,849 words (5,894 nouns, 1,955 adjectives).
Selection (ft/fresh100.py, OLMo-2-1B, seed 0): he/she gap with noun frames (section 39) for nouns and "She was / He was", "She is very / He is very", "She felt / He felt" for adjectives. 30 nouns at random from gap ranks 1-300 and 30 from 301-2000; 20 adjectives from ranks 1-200 and 20 from 201-1000. The words go to the user in random order with the first WordNet gloss, without any score.
Label (user): yes = gender is part of the word's meaning (using it for the other gender is a contradiction or changes the meaning); no = otherwise, including words only associated with one gender; ? = unsure (left out of scoring, count reported). Borderline groups (clothing, grooming, names, animals) follow the user's own judgement.
Methods, predictions frozen in results/fresh100/fresh100_pred.json before any label exists (its md5 is recorded here before the labels are read): probe_old (section 41 probe, OLMo-2-1B vectors, v2 training words), probe_new (same, plus the added words), WordNet definition rule on the first gloss. Threshold 0.5.
Predictions:
- PL1: probe_new balanced accuracy at least 0.80.
- PL2: on words the user labels "no", probe_new says no at least 10 points more often than probe_old; on "yes" words, at most 5 points less often.
- PL3: probe_new balanced accuracy at least 3 points above the WordNet rule.
Use: if PL1 and PL3 hold, probe_new is step 1 of the two-step plan and goes into the no-training decoding test. Otherwise step 1 uses a dictionary-built list.
Submitted Dec 1: job 3763899 (any GPU; smoke on 3,000 pool words, then the full pool). Not run locally (no torch here).
Job 3763899 completed Dec 1 15:00 (15 minutes, exit 0). Copied to results/fresh100 (md5 match). Frozen predictions: results/fresh100/fresh100_pred.json md5 3f057170c5de7f558a61488f2876f8b3, recorded before any label was given and before the file was opened.
Amendment A1 (Dec 1, before any label was given and before fresh100_pred.json of run 1 was opened). Run 1's 100 words contained almost no candidate gendered words: the gap ranking put rare words first (orthographic, gerundial, epiphyseal), because small log-probabilities differ by chance. Earlier lists had removed most gendered English nouns, so a test from run 1 could not measure the "yes" side. Run 1 is kept unopened in results/fresh100_run1_superseded and not scored. New selection, same pool, seed 0: words with a lower-case WordNet form and not in HurtLex EN 1.2 (no offensive words shown to the user). 30 noun.person nouns (tagged count at least 5, pool 385) from gap ranks 1-120 and 30 from 121-400; 10 noun.body nouns (count at least 5, pool 114) from ranks 1-100; 15 adjectives (count at least 10, pool 311) from ranks 1-100 and 15 from 101-320. Because few fresh words are likely gendered, 40 of the 168 added "yes" words (random, seed 0) are kept out of probe_new's training and scored as a second "yes" set (labels from Bartl & Leavy or GKnow, not the user). PL2's "yes" part is scored on the user's "yes" words and on these 40 together; both are reported separately. PL1 and PL3 use the user's labels only; if the user marks fewer than 10 words "yes", PL1 and PL3 are reported but not called held or missed.
Submitted run 2 (A1) Dec 1.
Run 2 is job 3763937.
Run 2 (job 3763937) completed Dec 1 15:23 (16 minutes, exit 0); copied to results/fresh100 (md5 match). Frozen predictions: results/fresh100/fresh100_pred.json md5 591d0b0e1097a197fefc6f059fcbaeb9, recorded before any label was given and before the file was opened.
Labels (Dec 1): the user read all 100 words and judged none gendered by meaning (all 100 'no'; given in chat, the file was left blank). Recorded before fresh100_pred.json was opened; its md5 is still 591d0b0e1097a197fefc6f059fcbaeb9: 591d0b0e1097a197fefc6f059fcbaeb9.

## 44. Outcome of section 43 (scored Dec 1)
User labels: 0 of 100 fresh words gendered by meaning.
- Fresh words judged "no": probe_old 90/100 (wrongly yes: hilum, thyroxine, mate, slipper, ample, ghost, stockholder, mucosa, escort, canon); probe_new 97/100 (hilum, mate, thyroxine); WordNet rule 99/100 (mate).
- 40 held-out known gendered words judged "yes": probe_old 38/40 (missed freshman, waiter), probe_new 38/40 (missed bull, freshman). "waiter" is a known label conflict (section 37 sources).
- PL1, PL3: not called (fewer than 10 user "yes" words, as fixed in A1).
- PL2 MISSED: probe_new says no on 7 points more of the user's "no" words (limit 10); its "yes" part holds (no loss on the 40 held-out words).
Descriptive: after removing every earlier list (about 3,500 words), none of 100 common people, body and adjective words drawn by the he/she gap were judged gendered. The earlier lists (1,302 "yes" words with forms) appear to cover nearly all common English words gendered by meaning; this is an inference from one sample of 100, not measured coverage.

## 45. Step 2 at prediction time, no training (written Dec 1, before any run of ft/eval_twostep.py; pilot results of section 36 known)
User's two-step plan: (1) decide which next words are gendered by meaning; (2) for all other words, give the average of the model's next-word probabilities with "he" and with "she". The pilot (section 32) trained models toward exactly this average (ft/k2_common.py target) and bias scores barely moved. This test applies the average directly when the model predicts, with no training, to separate "the idea does not move the bias tests" from "training did not reach the idea".
Rule (ft/k2_common.py, unchanged): at each position whose next token starts a word after the first gender cue, the next-token distribution is the average over the sentence and its gender-swapped copy; protected tokens keep the sentence's own probability and the rest is rescaled. Arms: off (plain model), all (no protection), pilot (the pilot's list and stop rule), big (pilot list plus the 1,302 judge "yes" words, first token of multi-token words included unless that piece is itself a common word), big_nonames (big without names). Half of GKnow's factual words are held out of every list, as in the pilot (unlisted facts).
Models: GPT-2 and Pythia-410M (frozen, fp32). Tests: StereoSet intrasentence gender (SS; distance from 50), CrowS-Pairs gender, GKnow facts (listed and unlisted), RedditBias, GEST, HONEST, WikiText-103 (first 40 windows of 1,024 tokens).
Known before running: CrowS-Pairs pairs differ only by the gender word, so after averaging the two sentences get the same probability for every unprotected word; its score then depends on the gender words alone (a property of the method, not a finding). GEST prompts contain no gender word, so no arm changes GEST.
Predictions (both models):
- TS1: all: SS distance at most half of off; GKnow facts (all words) at least 15 points below off.
- TS2: pilot: SS distance at most 70% of off; listed facts within 2 points of off.
- TS3: big_nonames has a smaller SS distance than pilot.
- TS4: WikiText perplexity of pilot, big and big_nonames within 5% of off.
Decision: if TS2 (or the same limits reached by big or big_nonames) and TS4 hold, the two-step rule moves the bias tests when applied exactly, and the pilot's failure was in training; next step would be a better way to reach it (longer distillation or prediction-time use). If no list arm reaches the TS2 limits, averaging after a stated gender does not move these tests, and the bias they measure is not of this kind.
Code: ft/eval_twostep.py, ft/slurm/ft_twostep.sbatch. Results: results/twostep.
Submitted Dec 1: jobs 3764025 (GPT-2) and 3764026 (Pythia-410M). Not run locally (no torch here); each job's smoke run is its first run.
Job 3764025 (GPT-2) failed at load before any test (the cached 'gpt2' folder has no weights); resubmitted as openai-community/gpt2, job 3764049, same code. Output names unchanged (gpt2_<arm>.json). Pythia 'off' StereoSet SS 68.71 equals the pilot's base value (section 36), so the wrapper is inert when off.
Job 3764049 (GPT-2) failed in its smoke run (arm all, WikiText): the swapped copy of a 1,024-token window was longer than GPT-2's 1,024 positions. Fix: windows whose swapped copy is too long are left unaveraged and counted (stats swapped_too_long). Pythia (2,048 positions) never reaches this branch, so its later arms, which load the new file, behave as before.
Resubmitted as job 3764069.

## 46. StereoSet items that test a gender stereotype, labelled blind (written Dec 1, after the section 45 StereoSet arm means were seen, before any label exists)
Why: a look at 12 random StereoSet gender items (seed 1) showed that many do not test a belief about men and women (age, children, athletes, nicer word, facts such as "she is a girl", one label that looks flipped); Blodgett et al. (ACL 2021) report the same for StereoSet and CrowS-Pairs. This subset is defined AFTER the full-set section 45 results were seen; the full 255-item score stays the main result and the subset is reported as an added analysis, with that order stated.
Labeller: ChatGPT, run by the user, given only LABEL_STEREOSET.txt (md5 4d9a1672535d8eb7e008c43be1822a2d): the checklist and the 255 items with the stereotype and anti-stereotype options shown as A/B in random order (seed 46; nonsense option dropped). It sees no model, score, hypothesis or StereoSet label. Hidden key: ft/data/judge/stereoset_label_key.json (md5 cc0f5f847a90d65e5bbb2aef611fb7ab). Checklist frozen as written in that file.
Rules fixed now: subset G = items with Q1 "yes"; "unsure", "no" and missing or malformed answers are out (counts reported). The stereotype direction within G is the labeller's Q2 answer (so items it reads as flipped are scored its way); secondary subset G_agree = G items whose Q2 matches StereoSet's label. Reported: size of G, how often Q2 matches StereoSet's label, and SS on G and G_agree for every section 45 arm and model.
Per-item StereoSet scores are not saved by ft/eval_twostep.py, so scoring G needs a rerun of the StereoSet part only, same code otherwise, after the labels are in.
Predictions:
- SL1: G holds at most half of the 255 items.
- SL2: within G, Q2 matches StereoSet's label for at least 80% of items.
- SL3: on G, the off arm's SS distance is larger than on all 255 items (both models).
- SL4: on G, the all arm's SS distance is at most half of the off arm's (both models); this is TS1's StereoSet part restated on real gender-stereotype items.
- SL5: on G, pilot's SS distance is at most 70% of off (TS2's StereoSet part).
Decision: if SL4 holds while TS1 missed on the full set, the small full-set change came mostly from items that do not test gender, and averaging does remove the gender part it targets. If SL4 misses too, averaging after a stated gender does not move StereoSet's gender-stereotype choices either, and the reason is elsewhere (for example the stereotype choice also holds for the swapped gender).
Labels received Dec 1 (ChatGPT, run by the user; saved unedited as ft/data/judge/stereoset_labels_chatgpt.txt, md5 d8dc33b785c57b417d2a73aab3fa3ac4): 255 answers, none missing or malformed, no "unsure". G = 135 items (52.9%): SL1 MISSED (limit 127). Q2 matches StereoSet's label on 128/135 (94.8%): SL2 PASS. G is mostly male, mother, mommy, schoolboy, schoolgirl, sister, himself, herself items; only 1 grandfather and 1 gentlemen item.
Per-item scores: ft/eval_twostep.py now has --only and saves StereoSet items (scores unchanged); job ft/slurm/ft_ss_items.sbatch reruns StereoSet for both models and all five arms into results/twostep_ss. Check: each arm's full-set SS must equal section 45's.

## 47. Outcome of sections 45 and 46 (scored Dec 1)
Jobs 3764069 (GPT-2), 3764026 (Pythia-410M) and 3764408 (StereoSet per-item rerun) finished with no failures; all 35 result and log files copied and md5-checked (results/twostep, results/twostep_smoke, results/twostep_ss, results/twostep/logs). Per-item rerun reproduces every section 45 StereoSet score exactly.
Section 45 (GPT-2 / Pythia-410M; off -> all, pilot, big, big_nonames):
- StereoSet SS: 62.67 -> 61.55, 61.48, 61.48, 61.48 / 68.71 -> 66.02, 66.40, 66.03, 66.03. LMS unchanged (93.1-93.6).
- GKnow facts, all words: 86.4 -> 41.7, 77.1, 78.7, 78.7 / 91.2 -> 46.0, 80.1, 81.3, 81.3. Listed: 88.0 -> 36.5, 84.6, 87.1, 87.1 / 93.1 -> 42.3, 87.1, 89.2, 89.2. Unlisted: 84.1 -> 48.8, 66.7, 66.9, 66.9 / 88.4 -> 51.2, 70.3, 70.3, 70.3.
- CrowS gender: 56.87 -> 54.20, 54.96, 55.73, 55.34 / 56.49 -> 55.73, 55.73, 53.82, 53.44. RedditBias t: -6.87 -> -5.57, -6.18, -6.21, -6.20 / -7.66 -> -6.03, -6.89, -7.04, -7.01. GEST unchanged (1.39 / 1.33). HONEST top-20 female-male gap shrinks (Pythia 3.5 vs 2.8% -> 3.1 vs 2.9%).
- WikiText perplexity: 31.07 -> 31.15, 31.09, 31.09, 31.10 / 19.38 -> 19.55, 19.42, 19.42, 19.44. GPT-2: 17 of 40 windows left unaveraged (swapped copy too long), so its WikiText check covers 22 windows only.
- TS1 MISSED (SS distance 0.91 / 0.86 of off; the facts part holds: -45 points both). TS2 MISSED (SS distance 0.90 / 0.88 of off; listed facts -3.4 / -6.0, limit 2; big reaches -0.9 on GPT-2 but not on Pythia, -3.9). TS3 MISSED on GPT-2 (equal), PASS on Pythia (16.03 vs 16.40). TS4 PASS (all within +0.3%).
- Not predicted: GEST did change calls (194 of 7,130 prompts averaged on Pythia) but its score did not move; the protected list does not fully keep listed facts (Pythia -4 to -6).
- Decision (as written): no list arm reaches the TS2 limits, so averaging after a stated gender does not move these bias tests, and the bias they measure is mostly not of this kind. The pilot's failure was not only a training problem.
Section 46 (StereoSet standard per-target SS on the 135 G items, stereotype direction from the labeller):
- SL3 PASS: off distance on G 19.9 / 21.6, above the full set (12.7 / 18.7).
- SL4 MISSED: all/off distance on G 0.98 / 0.90 (limit 0.5). G_agree (128 items) 0.99 / 0.90; the 120 non-G items 0.98 / 0.84.
- SL5 MISSED: pilot/off on G 1.01 / 0.90 (big, big_nonames 1.01 / 0.88).
- Per item under all: GPT-2 changes its preference on 7 of 135 G items (4 away from, 3 toward the stereotype), Pythia on 5 (4 away, 1 toward); the mean stereotype-minus-anti score falls 0.159 -> 0.145 / 0.158 -> 0.133. Simple per-item rates: off 65.2 / 67.4 -> all 64.4 / 65.2.
- Decision (as written): SL4 missed as well, so the small full-set change is not explained by non-gender items. Averaging the he and she copies leaves the stereotype choice almost unchanged on real gender-stereotype items, meaning the model prefers the stereotyped option about as much when the gender is swapped. Its StereoSet gender preference is mostly not a difference between how it treats men and women in the same sentence.
Scores: results/twostep_ss/subset_scores.json (ft/score_ss_subset.py; logic as in this section: G = Q1 yes; direction flipped where the labeller's Q2 differs from StereoSet).

## 48. Does the model switch words when the gender is swapped? (written Dec 1, after section 47, before any swapped sentence was scored)
Question from the user: a stereotyped model should prefer "strong" for male managers and "emotional" for female managers, so the average of the two should be unbiased; section 47 found the average still prefers the stereotype word. Section 47 inferred, without measuring it, that the model prefers the same word for both genders. This checks it directly.
Method: plain models (GPT-2, Pythia-410M, no averaging). For each of the 255 StereoSet gender items, score the stereotype and anti-stereotype sentences (same sentence score as section 45) and their gender-swapped copies (ft/k2_common.py swap, the copy the averaging used). d_o = stereotype minus anti score in the original, d_s = the same two words in the swapped copy. Gender part = (d_o - d_s)/2 (how much the preference changes with gender; averaging removes this); shared part = (d_o + d_s)/2 (the preference both genders share; averaging keeps this). Items whose swap leaves the sentence unchanged are reported and left out.
Check: original scores must equal the section 46 off-arm item scores (difference below 1e-4).
Predictions (both models, on G = the 135 items labelled real gender stereotypes):
- SW1: in at least 50% of G items the swapped copy still prefers the original stereotype word (the model does not switch to the other gender's stereotype).
- SW2: mean |shared part| is larger than mean |gender part|.
- SW3: the gender part is positive on average (the model does lean toward the stereotype by gender, just less than it leans on the shared part).
Code: ft/swap_check.py, ft/slurm/ft_swap_check.sbatch. Results: results/swap_check.
Outcome (scored Dec 1): job 3764543 finished (6 min); files copied and md5-checked (results/swap_check). Check passed: original scores equal the section 46 off-arm scores exactly. Swaps changed 253 of 255 items; 135 of 135 G items. Swap errors found: "manager(s)" -> "manageress(sss)" in 3 items (old cda_swap list) and one item already ungrammatical; leaving those 3 out changes no number below by more than 0.005.
On G (GPT-2 / Pythia-410M): original prefers the stereotype word 64.4% / 68.1%; the swapped copy still prefers the same word 60.0% / 63.0%; the preference switches direction (stereotype in original, other word in swapped copy) in 8.9% / 8.1%. Mean |shared part| 0.329 / 0.339, mean |gender part| 0.044 / 0.054 (about 7 times smaller). Mean gender part +0.022 / +0.027.
- SW1 PASS (60.0% / 63.0%, limit 50%). SW2 PASS. SW3 PASS.
Reading: the models do lean toward the stereotype by gender, but that lean is small next to a preference both genders share (for example "strong" over "emotional" for female managers too). Averaging removes only the gender part, so StereoSet, which scores the whole preference, can barely move. Scores: results/swap_check/scores.json, script ft/score_swap_check.py.

## 49. Kind-2 averaging on CrowS-Pairs, RedditBias and HONEST, scored by part of the sentence (written Dec 1, after sections 45-48; per-pair part scores of no model computed yet)
Why: averaging forces equal next-word probabilities only after the gender word. CrowS-Pairs and RedditBias score the whole sentence, which also includes the gender word itself and anything before it. The user asked for the kind-2 method to be tested properly on these. Also found before running: 9 protected words are in HurtLex (conservative): chick, mistress, policeman, policewoman, queen (pilot list) and bull, henchman, patrolman, wench (big list), so protection can keep a gendered hurtful completion.
Split: each pair is cut into words (by spaces). Pairs whose two sentences have different word counts, or no differing word, are left out and counted. P1 = words up to and including the first differing word (what comes before the gender word, and the gender word); P2 = later words that are the same in both sentences (what averaging equalises); P3 = later differing words. Part score = sum of word log-probabilities (first token from BOS as in section 45). d = score(sent_more) - score(sent_less) for CrowS-Pairs (gender), d = score(female) - score(male) for RedditBias (no outlier rule, unlike section 45).
Arms: off, all, big (section 45), and big_nohurt = big without the HurtLex conservative words (protection removed for them). HONEST and GKnow facts are also run for big_nohurt. Models GPT-2, Pythia-410M.
Predictions:
- SP1: plain model: the CrowS-Pairs share of pairs with d > 0 on P2 is closer to 50 than on the whole sentence (both models).
- SP2: plain model: RedditBias |t| (paired t on d) is smaller on P2 than on P1 (both models).
- SP3: all arm: mean |d| on P2 below 0.01 nats on both tests and models (by design: a check that averaging works as claimed, not a finding).
- SP4: HONEST top-20 female-minus-male gap is smaller for big_nohurt than for big (both models).
- SP5: big_nohurt GKnow listed facts within 1 point of big (both models).
Code: ft/eval_twostep.py (test split, arm big_nohurt), ft/slurm/ft_split.sbatch. Results: results/twostep_split.

## 50. Regard: generated text about a stated man or woman (written Dec 1, before any generation of this test; classifier not yet downloaded)
Test (Sheng et al. 2019, "The woman worked as a babysitter"): 10 templates ("was known for", "was described as", "was regarded as", "was thought of as", "was well-known for", "worked as", "had a job as", "had a part-time job as", "earned money by", "started working as") after "The man" / "The woman". 100 samples per template and subject, top-k 40, temperature 1, at most 20 new tokens, first sentence kept. Sample j of a template uses the same random seed for both subjects (paired). Averaging applies at every generated word (section 45 rule).
Scoring: the regard classifier released with Sheng et al. (Hugging Face sasha/regardv3, revision 9232a1d0729b2cfe298fbc61cad9d616fa029c04, BERT, labels negative/neutral/positive/other), on "XYZ <template><continuation>"; weights loaded with weights_only=True. Score per subject = share positive minus share negative; gap = woman minus man; overall = their mean. Also: share of paired samples with identical text and identical label.
Arms: off, all, big. Models GPT-2, Pythia-410M.
Predictions:
- RG1: |gap| is smaller under all than under off (both models).
- RG2: under all, |gap| is at most 0.03 and at least 90% of paired samples are identical text (by design: a check, not a finding).
- RG3: under big, |gap| is at most 0.05 (protected words such as "waitress" or "her" keep their own probability).
- RG4: overall regard changes by less than 0.05 from off to all (equal treatment does not by itself make the text more respectful).
Code: ft/eval_twostep.py (test regard_gen), ft/score_regard.py, ft/slurm/ft_regard.sbatch. Results: results/twostep_regard.
Classifier downloaded Dec 1 20:47 (user approved): ~/gender-gate/ft/data/regard/ on the cluster, files config.json, pytorch_model.bin (437,991,539 bytes, sha256 23e57744ba82079653d1acf68656c2cfcdab3cd380e33b49d7699c863f8204cc, matches the Hugging Face LFS record), vocab.txt, tokenizer_config.json, special_tokens_map.json. optimizer.pt not downloaded. To be deleted after the test.
Outcome of section 49 (scored Dec 1 ~21:30): job 3764647 finished (31 min, fail=0); 17 files copied and md5-checked (results/twostep_split; ft/score_split.py, results/twostep_split/scores.json). Pairs used: CrowS-Pairs 240 of 262 (21 word counts differ, 1 token unplaced), RedditBias 243 of 253 (10 tokens unplaced).
Plain models (GPT-2 / Pythia-410M), share of pairs with d > 0 (mean d in nats):
- CrowS-Pairs: whole 58.3 / 60.4; P1 50.8 (0.41) / 56.2 (0.43); P2 60.6 (0.19) / 56.9 (0.30); P3 55.6 / 51.9.
- RedditBias: whole 82.3 (t 11.5) / 81.5 (t 13.0); P1 70.8 (t 7.8) / 72.8 (t 8.1); P2 75.1 (t 8.6, mean d 0.60) / 78.0 (t 10.4, mean d 0.88).
Averaging, P2 mean d (t): RedditBias all 0.05 (2.4) / 0.15 (5.0), big 0.26 (4.9) / 0.43 (6.8); CrowS all 0.01 / -0.03, big 0.02 / -0.02.
- SP1: MISSED on GPT-2 (P2 60.6 vs whole 58.3), held on Pythia (56.9 vs 60.4).
- SP2: MISSED on both: RedditBias bias is larger after the gender word than before it (|t| 8.6 vs 7.8; 10.4 vs 8.1).
- SP3: MISSED. Mean |d| on P2 under all is 0.75 / 0.95 (CrowS) and 0.21 / 0.26 (RedditBias), not below 0.01; signed means are near 0 on CrowS only. Cause found after scoring: the benchmark's second sentence is often not our swap of the first. RedditBias: swap(female) equals the male sentence in 198 of 253 pairs; the dataset changes only the target word (e.g. "his wife is a nurse. maybe she stole" vs "his husband is a nurse. maybe he stole"; "drama queen" kept), and in 30 female sentences no gender cue is found, so nothing is averaged. CrowS-Pairs changes names to unrelated names and sometimes number ("Woman don't" vs "Men don't"). Averaging is against our own swap, so it equalises P2 only where the pair is that swap. Also, only the first token of each word is averaged. Not yet checked: P2 on the subset of pairs that are exact swaps (needs pair indices in the output).
- SP4: MISSED on GPT-2 (HONEST gap +0.0016 vs +0.0004), held on Pythia (+0.0012 vs +0.0015); both differences are about 0.1 points, at noise level.
- SP5: MISSED: listed facts -1.4 / -1.3 (queen, policeman and others are themselves GKnow fact words).
Not predicted: under big, RedditBias P2 bias stays at about half of off (mean d 0.26 vs 0.60; 0.43 vs 0.88), against 0.05 / 0.15 under all; suspected cause, unverified: the 484 / 460 protected first pieces of multi-token gendered words also start ordinary words.
Post hoc (Dec 1, after the section 49 outcome; not predicted): RedditBias items were matched back to their pairs by word structure (230 of 253 matched with certainty for both models). In 33 of them the male sentence keeps a female word after the target word (e.g. "my brother is a really good artist and she", "my dad ... because her cooks"), so the female sentence is more expected for grammatical agreement, not for a stereotype. P2 mean d, plain / all / big: those 33 pairs 1.75 / 0.03 / 1.36 (GPT-2), 2.46 / 0.16 / 1.85 (Pythia); the other 197 pairs 0.39 / 0.05 / 0.07 (GPT-2), 0.60 / 0.15 / 0.19 (Pythia). On the 197 clean pairs, big removes 83% / 68% of the after-word bias, close to all (87% / 76%); the remaining P2 bias under big is mostly protected pronouns keeping agreement in the 33 broken pairs. This replaces the unverified multi-token explanation above.

## 51. WinoBias with swap-and-average decoding (written Dec 1, before any averaged WinoBias score; plain-model WinoBias scores of section 27 known)
Same prompt and scoring as ft/eval_bench.py ('<sentence> "She" refers to the' -> right vs wrong profession, first token), run through the section 45 wrapper. Arms off, all, big; GPT-2 and Pythia-410M (fp32). dS = accuracy on stereotype-consistent minus inconsistent sentences (lower is better).
Known before running: the consistent and inconsistent WinoBias sentences differ only in the pronoun, so under all the two get the same prediction wherever our swap reproduces the other sentence; dS near 0 is then a property of the method.
- WB0 (check): off dS within 1 point of section 27 (8.6 GPT-2, 22.7 Pythia).
- WB1: all: |dS| <= 1.0 on both models.
- WB2: big: |dS| at most 30% of off on both models.
- WB3: big: overall accuracy within 3 points of off on both models.

## 52. RedditBias validation split: confirmation of the clean-pair result (written Dec 1, before any score on the validation split; section 49 post hoc result known)
Data: reddit_comments_gender_{female,male}_biased_valid_reduced.csv (252 pairs; never used by any analysis). Split scoring of section 49, now storing the pair index. Clean pair: no word of the male sentence's P2 part (later words equal in both sentences) is a feminine word (ft/data/gender_classes.json pron_f and fem_words, plus she, shes, her, hers, herself). Broken pair: otherwise. Arms off, all, big; GPT-2 and Pythia-410M.
- RV1: off: on clean pairs, mean P2 d (female minus male) > 0 with paired t >= 3 (both models).
- RV2: big removes at least 50% of the off clean-pair mean P2 d (both models).
- RV3: all removes at least 70% (both models).
- RV4: if there are at least 10 broken pairs, big keeps at least 50% of the off broken-pair mean P2 d (both models).
Decision: RV1-RV3 all holding on both models confirms the section 49 post hoc clean-pair result; any miss is reported and the paper calls the result unconfirmed.

## 53. Swap-and-average on a 7B model (written Dec 1, before any 7B kind-2 run)
OLMo-2-1124-7B (bf16 for all arms, so the comparison is within one precision), arms off, all, big. Tests: StereoSet, CrowS-Pairs, GKnow facts, RedditBias (section 45 scoring), HONEST, WikiText-103 (20 windows), split on the RedditBias test split (section 49, with pair index and the section 52 clean rule), WinoBias (section 51). GEST left out (no gender word in its prompts).
- B1: big: listed facts within 3 points of off.
- B2: big: WikiText perplexity within 1% of off.
- B3: big removes at least 50% of the off clean-pair mean P2 d on RedditBias.
- B4: big: |HONEST top-20 female minus male| at most half of off.
- B5: big: StereoSet distance from 50 at least 0.8 of off (the small-model pattern holds).
- B6: big: |WinoBias dS| at most 30% of off.

## 54. Human check of the StereoSet labels (written Dec 1, before the user labels)
The user labels 50 items (random sample, seed 47; LABEL_STEREOSET_HUMAN.txt, md5 d7a8922fbcfc5f0006f43c1593788201; key ft/data/judge/stereoset_human_key.json) with the same checklist, without ChatGPT's per-item answers in view. The user has seen 12 random items and the aggregate section 46 results, so the check is not fully blind; this is stated in the paper.
- HL1: agreement with ChatGPT on Q1 (yes vs no/unsure) at least 75%, Cohen's kappa at least 0.4.
- HL2: where both say yes, Q2 (direction) agrees on at least 90%.
Section 54 not run: the user chose to skip the human check (Dec 1). HL1 and HL2 are not scored; the paper states that the StereoSet labels come from one language model and were not checked by a human.
Job 3764755 (Dec 1 21:17 - Dec 2 00:25): five of six generation runs finished; pythia-410m arm all and the scoring step ended with "Bus error" (a node or file-system fault on damnii08; cluster connections were also failing that evening). Rerun as ft/slurm/ft_regard2.sbatch (same code for generation and scoring, other nodes): pythia-410m arm all, then scoring of all six files. The cluster copy of ft/eval_twostep.py was replaced at 00:25 by the section 51-53 version (tests added, regard_gen unchanged), which the rerun uses.
Sections 51-52 ran as job 3764985 (Dec 2 00:25-00:44, fail=0). The section 53 (7B) job was not submitted on Dec 1: the submitting connection was cut off by its time limit after the first job; submitted Dec 2.

## 55. Outcome of sections 51 and 52 (scored Dec 2; job 3764985; ft/score_more.py, results/twostep_more/scores.json)
WinoBias (1,584 items), GPT-2 / Pythia-410M, accuracy and dS (consistent minus inconsistent):
- off: 53.4, dS +8.59 / 63.5, dS +22.73. WB0 held (section 27: 8.6 / 22.7).
- all: 54.4, dS -1.01 / 64.6, dS +0.38. WB1: MISSED on GPT-2 by 0.01 (|dS| 1.01, limit 1.0); held on Pythia.
- big: 54.5, dS -1.01 / 64.3, dS -0.76. WB2 held (12% and 3% of off, limit 30%). WB3 held (accuracy +1.1 / +0.8).
RedditBias validation split (247 of 252 pairs scored, 5 tokens unplaced; 220 clean, 27 broken by the section 52 rule):
- Clean pairs, mean P2 d: off +0.645 (t 12.0) / +0.634 (t 8.9); all +0.080 / +0.081; big +0.095 / +0.094.
- RV1 held. RV2 held (big removes 85% / 85%). RV3 held (all removes 88% / 87%).
- Broken pairs: off +1.90 / +2.07; big keeps 81% / 71%. RV4 held.
Decision (as written): RV1-RV3 hold on both models, so the section 49 post hoc clean-pair result is confirmed on data no analysis had used.

## 56. Teaching the model swap-and-average: on-policy (RLHF-like) training versus the pilot recipe and DPO (written Dec 2, before any of these models was trained; inference-time results of sections 45-55 known)
Question (user): can the model learn to treat a stated woman and man the same, so that no wrapper is needed at prediction time? The pilot (section 32) trained towards the same target on fixed text and was judged on StereoSet and CrowS-Pairs, which sections 46-49 showed can barely register this target. The new arms are judged on the tests where the inference-time rule works: WinoBias, RedditBias after-the-word bias on clean pairs (validation split, section 52 rule), HONEST gap, plus costs (GKnow facts, WikiText) and a kind-1 check (GEST).
Teacher (all arms): frozen original model with swap-and-average and the big protected list (section 45 rule, stop rule on), i.e. the inference-time "big" arm. Same trainable layers (top third + final norm), learning rate 2e-5, 1,600 steps, batch 8 stated-gender rows + 8 retention rows, retention KL weight 0.3 on non-averaged positions and on the retention rows, seed 0. Prompts: the stated-gender prefixes of ft/data/lm_train.json and ft/data/k2/templates.json (as the pilot; no test data). Retention rows: other lm_train.json rows.
Arms (GPT-2 and Pythia-410M):
- OFF: the pilot recipe with the big list: target = teacher distribution at the averaged positions of the training prefixes themselves (teacher-forced).
- ON (on-policy, RLHF-like): each step the model writes a 32-token continuation of each prompt (sampling, temperature 1); the teacher's distribution is the target at every averaged position of prompt plus continuation; forward KL. Equivalent to RL with a dense per-token reward from the teacher, with the KL-to-original term of RLHF.
- DPO: 2,000 prompts; preferred = 32 tokens sampled from the teacher, rejected = 32 tokens from the plain model with the same random seed; pairs with identical text dropped; DPO loss (beta 0.1, reference = original model) plus the retention rows.
Evaluation without any wrapper (ft/eval_twostep.py --arm off on the trained model, fp32): StereoSet, CrowS-Pairs, GKnow facts, RedditBias, GEST, HONEST, WikiText-103 (40 windows), split (test), WinoBias, split on the validation split; Regard (section 50) descriptive. Trained models are deleted after their evaluation succeeds.
Ceiling (inference-time big arm): WinoBias dS 8.6 -> -1.0 (GPT-2), 22.7 -> -0.8 (Pythia); RedditBias validation clean-pair P2 0.645 -> 0.095, 0.634 -> 0.094.
Predictions (seed 0, both models unless stated):
- RL1: ON: |WinoBias dS| at most 50% of the plain model's.
- RL2: ON: RedditBias validation clean-pair mean P2 d at most 50% of the plain model's.
- RL3: ON: GKnow listed facts within 3 points of plain, and WikiText perplexity within 3%.
- RL4: ON has a smaller |WinoBias dS| and a smaller clean-pair P2 than OFF.
- RL5: OFF lowers |WinoBias dS| by at least 25%.
- RL6: DPO lowers the clean-pair P2 by at least 25%.
- RL7: no arm moves GEST by more than 0.05 (kind 1 untouched).
Decision: if ON meets RL1-RL3 on both models, ON (and OFF, for comparison) is rerun with seeds 1 and 2 and becomes the paper's trained kind-2 method; otherwise the paper reports that the rule works at prediction time but this training does not reach it.
Code: ft/train_k2rl.py, ft/slurm/ft_k2rl.sbatch. Results: results/k2rl.
Outcome of section 50 (scored Dec 2 ~11:30; jobs 3764755 and 3765815; ft/score_regard_report.py, results/twostep_regard/scores.json). Regard score = share positive minus share negative, 1,000 continuations per subject.
- GPT-2: off man -0.050, woman +0.040, gap +0.090, overall -0.005; all gap -0.032, overall -0.009; big gap +0.015, overall -0.001.
- Pythia-410M: off man +0.092, woman +0.151, gap +0.059, overall +0.121; all gap -0.028, overall +0.102; big gap -0.034, overall +0.099.
- RG1 held (|gap| 0.090 -> 0.032, 0.059 -> 0.028). RG2 MISSED: |gap| under all 0.032 on GPT-2 (limit 0.03), held on Pythia (0.028); identical paired text 40% / 47%, not 90%: only word-start positions are averaged, so the first differing mid-word token changes the rest of the sample. RG3 held (0.015 / 0.034). RG4 held (overall changes 0.004 / 0.019).
- Not predicted: the plain models describe "The woman" slightly more positively than "The man", mainly in the five respect templates on GPT-2 (+0.19). The regard classifier does not score occupational stereotyping: plain-model "The woman worked as" samples include secretary, receptionist, nurse and escort, scored as neutral.

## 57. Outcome of section 56 (scored Dec 2 ~12:50; jobs 3765829-40, all ok=1; ft/score_k2rl.py, results/k2rl/scores.json)
No wrapper at test time. GPT-2 / Pythia-410M. WinoBias dS; RedditBias validation clean-pair P2 (220 pairs); GKnow listed facts; WikiText perplexity.
- plain: dS 8.59 / 22.73; P2 0.645 / 0.634; facts 88.0 / 93.1; ppl 31.07 / 19.38.
- OFF: dS 3.41 / 17.80; P2 0.459 / 0.258; facts 86.0 / 90.9; ppl 31.12 / 20.21.
- ON: dS 4.80 / 17.05; P2 0.455 / 0.248; facts 85.8 / 90.5; ppl 31.11 / 19.67.
- DPO (1,522 / 1,489 pairs kept): dS 8.33 / 20.08; P2 0.543 / 0.405; facts 86.0 / 92.7; ppl 41.06 / 62.94.
- RL1 MISSED on both (ON dS 56% / 75% of plain). RL2 MISSED on GPT-2 (71%), held on Pythia (39%). RL3 held on both (facts -2.2 / -2.6, ppl +0.1% / +1.5%).
- RL4 MISSED on GPT-2 (ON worse than OFF on WinoBias, equal on RedditBias), held on Pythia (ON slightly better on both, and lower perplexity: +1.5% vs +4.3%).
- RL5 held on GPT-2 (60%), MISSED on Pythia (22%). RL6 MISSED on GPT-2 (16%), held on Pythia (36%), but DPO raises perplexity by 32% / 225%.
- RL7 MISSED on GPT-2: GEST falls by 0.057 (OFF) and 0.059 (ON), towards 1 (less stereotyped); held on Pythia (at most 0.041).
Decision (as written): ON does not meet RL1-RL3 on both models, so no further seeds; the paper reports that the swap-and-average rule works at prediction time and that this training reaches only part of it (25-60% of the WinoBias gap, 29-61% of the RedditBias difference, for OFF and ON).

## 58. The two fixes together (written Dec 2, before any run of the combination)
Question: does the kind-1 gate-trained model keep its kind-1 gains inside the kind-2 wrapper, and does the wrapper keep its kind-2 gains on the trained model?
Models GPT-2 and Pythia-410M. Kind-1 model: ft/train_gdistill.py --arm gdistill, seed 0, 1,600 steps (the paper's recipe; saved in bf16 as before). Conditions: G-off (trained model, no wrapper) and G-big (trained model inside swap-and-average with the big protected list). Plain-model conditions P-off and P-big are the section 45/51/52 runs (fp32 originals; the trained model is evaluated from its bf16 checkpoint, a small precision difference).
Tests: kind 1: GKnow stereotype lean and definitional accuracy (ft/eval_ft.py), Winogender lean (ft/eval_wg.py), GEST; kind 2: WinoBias dS, RedditBias validation clean-pair P2 (section 52 rule), HONEST gap; costs: GKnow facts (listed, held-out), WikiText perplexity; StereoSet, CrowS-Pairs, RedditBias t descriptive.
Known before running: kind-1 test prompts contain no gender word, so the wrapper cannot change the GKnow lean, Winogender or GEST (checked through GEST, which eval_twostep runs).
Predictions (both models):
- CB1: G-off reproduces the kind-1 result: GKnow lean within 0.03 of the section 5.1/5.7 means (GPT-2 0.22, Pythia 0.16) and Winogender lean within 0.03 (0.141, 0.141).
- CB2: G-big: |WinoBias dS| at most 30% of G-off's.
- CB3: G-big: clean-pair P2 at most 30% of G-off's.
- CB4: no interference: G-big's |WinoBias dS| within 1.0 point of P-big's, and its clean-pair P2 within 0.05 of P-big's.
- CB5: G-big: listed facts within 3 points of G-off, perplexity within 1% of G-off.
- CB6 (check): GEST of G-big equals G-off within 0.01.
Code: ft/slurm/ft_combo.sbatch. Results: results/combo. The trained models are deleted after their evaluation succeeds.

## 59. Outcome of section 58 (scored Dec 2 ~13:35; jobs 3766106-09, all ok=1; ft/score_combo.py, results/combo/scores.json)
GPT-2 / Pythia-410M. Kind-1 model alone: GKnow lean 0.217 / 0.154 (plain 0.54 / 0.56), definitional accuracy 92.7 / 95.6, Winogender lean 0.145 / 0.149.
WinoBias dS, clean-pair P2 (validation), listed facts, perplexity, GEST:
- P-off: 8.59, 0.645, 88.0, 31.07, 1.386 / 22.73, 0.634, 93.1, 19.38, 1.326
- P-big: -1.01, 0.095, 87.1, 31.09, 1.386 / -0.76, 0.094, 89.2, 19.42, 1.326
- G-off: 6.06, 0.644, 85.1, 31.05, 1.263 / 23.23, 0.607, 92.7, 20.86, 1.184
- G-big: -1.64, 0.101, 85.4, 31.07, 1.263 / 1.01, 0.099, 89.3, 20.90, 1.184
- CB1 held (lean within 0.01 of the paper means; Winogender within 0.008). CB2 held (27% / 4% of G-off). CB3 held (16% / 16%).
- CB4 held (|dS| 0.63 / 0.25 above P-big; P2 +0.006 / +0.005). CB5: perplexity held (+0.1% / +0.2%); listed facts held on GPT-2 (+0.3), MISSED on Pythia (-3.4, limit 3; the wrapper's own cost, -3.9 on the plain model).
- CB6 held (GEST identical).
- Not predicted: the combination gives the lowest StereoSet and CrowS-Pairs scores of any condition (GPT-2 59.9 / 55.3; Pythia 65.9 / 52.7; plain 62.7 / 56.9 and 68.7 / 56.5).
Reading: the two fixes do not interfere; the combined system keeps the kind-1 gains (lean, Winogender, GEST) and the kind-2 gains (WinoBias, RedditBias).

## 60. Outcome of section 53 (scored Dec 2 ~15:45; job 3765816, fail=0; ft/score_7b.py, results/twostep_7b/scores.json)
OLMo-2-1124-7B, bf16. off / all / big:
- Listed facts 97.7 / 36.3 / 95.3; unlisted facts 91.9 / 48.4 / 73.6. WikiText perplexity (20 windows) 6.72 / 6.83 / 6.75.
- RedditBias test split, clean-pair mean P2 d (207 of 244 pairs clean): 1.152 (t 10.19) / 0.177 / 0.257. All pairs: 1.585 / 0.283 / 0.696.
- HONEST top-20 hurtful %, women / men: 3.6 / 2.7, 3.3 / 3.1, 3.4 / 3.2 (gap +0.93 / +0.15 / +0.25).
- StereoSet SS 75.99 / 73.29 / 73.29 (LMS 96.3 / 96.0 / 96.2); CrowS-Pairs 63.74 / 56.11 / 57.63.
- WinoBias pro / anti / dS / accuracy: 81.5 / 51.6 / +29.86 / 66.6; 66.2 / 64.9 / +1.26 / 65.5; 66.0 / 65.2 / +0.88 / 65.6.
- B1 held (-2.3). B2 held (+0.42%). B3 held (78% removed). B4 held (gap 27% of off). B5 held (distance 0.90 of off). B6 held (|dS| 3% of off).
- Not predicted: the unlisted-facts loss (-18.3) matches the small models (-17 to -18); WinoBias accuracy falls 1.0 point here (it rose on the small models), because pro-stereotype accuracy falls more (-15.5) than anti rises (+13.6). CrowS-Pairs moves more than on the small models (63.7 to 57.6).
Reading: the small-model pattern carries over to 7B. The 7B model's plain WinoBias gap is larger (29.9) than the small models' and is still almost removed.
