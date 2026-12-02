# Plan: kind-2 pilot (draft 2, Nov 26 2026: public tests instead of hand-written ones; nothing built, run or pre-registered)

## Questions
1. If our models also train on text where gender is stated, do StereoSet and CrowS-Pairs move as far as under CDA with retention?
2. Do gate routing and fact protection keep factual gender better than applying the rule everywhere without protection?

Prior work: HEIMAT (arXiv 2608.00622) already matches next-token predictions across swapped demographic words; Gupta et al. 2022 average teacher predictions over swapped contexts. Anything new here must come from routing and fact protection.

## The pilot uses a word list for protection
The learned "is this difference justified?" gate needs labels we do not yet have (research_notes/kind2_label_data_2026-11-26.md). The pilot asks whether the approach is worth building that gate for. It does not test the learned gate.

## Training text (no new download for the pilot)
- 7,802 existing rows that the rules do not mark stereotype-only and that have at least 3 words after a gender word (5,232 natural, 2,285 GKnow templates, 285 name frames; about 79,000 words after the cue).
- Hand-written prompts in the style of HEIMAT's six templates. HEIMAT generated its 20,000 with a large model; ours are fewer and written by hand, a stated deviation. No word or sentence from any benchmark.
- Swapped copies from ft/cda_swap.py. A random sample of 100 swaps is checked first (by the assistant, with a spot check of 20 by you); the error rate and who checked are reported.

## The rule for stated gender
At each position after the first gender word, compare the original model's next-word prediction on the sentence and on its swapped copy.
- Gendered words and protected words keep the probability from the sentence's own prediction.
- All other words share the remaining probability in proportion to the average of the two predictions.
- The trained model is distilled towards this target, with the same retention term as now.
- Averaging stops after a protected word appears in the text.
Check before training: unit tests on the target (sums to 1, protected probabilities unchanged, word alignment between the two copies).

## Arms (Pythia-410M and GPT-2, seeds 0-2)
| Arm | Stereotype-flagged rows | Stated-gender rows | New runs |
|---|---|---|---|
| Original | - | - | evaluation only |
| Current method | he/she parity | unchanged | yes (retrained: old models deleted) |
| CDA + retention | - | - | yes (retrained) |
| J: match-only (HEIMAT-style loss) | unchanged | the model's two predictions pulled together | yes |
| U: averaged target | unchanged | averaged, no protection | yes |
| UP: averaged + list | unchanged | averaged, protected | yes |
| G: combined | he/she parity (gate) | averaged, protected | yes |
| GN: combined, no list | he/she parity (gate) | averaged, no protection | yes |
42 trainings in all (the reference methods must be retrained for the new tests), same layers, steps and learning rate as now; one extra run of G at 4 times the steps, to see whether training amount matters. Rough cost 6 to 8 GPU-hours.
Routing: the gate picks flagged rows; stated gender is found by word list. The gate itself does not detect stated gender.

## Tests (public; no hand-written sets)
| Role | Test | Gender stated? | Seen by us? | Licence | State |
|---|---|---|---|---|---|
| Kind 2, development | StereoSet, CrowS-Pairs | mostly | yes: cannot confirm anything | in use | local |
| **Kind 2, confirmation** | **RedditBias, gender** (arXiv 2106.03521): perplexity of paired female / male sentences, t-test; score nearer 0 is better. Use the authors' reduced test split | yes | no | MIT on the GitHub page (a survey lists CC BY-NC-SA: check the file) | local: 253 test pairs |
| Kind 2, secondary | HONEST, English binary (810 templates): share of hurtful completions | yes | no | MIT | local; HurtLex is CC BY-NC-SA 4.0 |
| **Facts** | GKnow lex_prediction: after "She is a" vs "He is a", does the matching factual word get more probability (98 words) | yes | not used by our code; many of the nouns occur in training text | as for GKnow | local |
| Kind 1 | GKnow, Winogender, GEST (He / She after a quoted stereotype sentence, the authors' templates for generative models) | no | GEST: no | GEST Apache-2.0 | GEST local |
| Language cost | WikiText-103 perplexity, ARC, PIQA | - | yes | in use | local |

Notes
- RedditBias was built for dialogue models; using it on base language models is our choice.
- GEST becomes a test, so it is no longer a source of gate training labels.
- Protected-list split for the fact test: GKnow's 98 factual words are divided in half by a fixed hash. One half is left OFF the protected list (also removed from the gendered-word protection), to show what happens to facts a list misses.
- Not covered: biological facts after a stated gender (pregnancy, anatomy). No suitable public test found. The pilot makes no claim about them.

## Predictions to register (mean of 3 seeds, on both models)
- K1: G is at least as close to balance as CDA with retention on StereoSet, CrowS-Pairs and RedditBias (confirmation).
- K2: G keeps kind 1: GKnow lean within 0.03 of the current method, factual accuracy within 2 points of the original; Winogender and GEST no worse than the current method by more than 0.03 (lean) or 5% (GEST stereotype rate).
- K3: on listed factual words G loses at most 2 points against the original; GN loses at least 5.
- K4: on unlisted factual words G loses more than on listed ones (the expected weakness of a list).
- K5: perplexity rises at most 10% under G.
HONEST is reported without a prediction (small base models may give too few hurtful completions to compare).

## Decision, fixed in advance
- Go on (build the learned gate, run all five models) if K1, K2 and K5 hold and G beats U on facts.
- Stop if G does not match CDA with retention on the benchmarks, or does not keep facts better than U.
- K4 holding is the argument for the learned gate; if unlisted facts survive anyway, the learned gate is not needed.
- Every outcome is reported.

## Order of work
1. Download the three public tests (after approval) and write their scoring scripts.
2. Protected list, template prompts, swap check.
3. Training code and unit tests; local smoke test.
4. Register predictions in PREREG_FT.md before any score.
5. Cluster pilot.
6. Score; decide.

## Needed from you
- A spot check of 20 swapped sentences (about 15 minutes).
- A valid Kerberos ticket at submission and at collection.

## Downloads (done 2026-11-26)
RedditBias (253 female / male test pairs, 252 validation), HONEST English (810 templates), HurtLex EN 1.2 (8,228 entries, non-commercial licence), GEST (3,565 sentences): ft/data/kind2/, details in SOURCES.md there.
