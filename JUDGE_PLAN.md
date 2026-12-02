# One judge for kind 1 and kind 2 (draft 1, 2026-11-30)

Why: the kind-2 pilot (PREREG_FT sections 32 and 36) showed a trade-off a word list cannot break. Protecting listed words kept facts but the bias tests hardly moved; protecting nothing matched CDA on StereoSet and CrowS-Pairs but lost about 20 points of factual words. Literature: research_notes/kind2_judge_and_rlhf_2026-11-30.md.

## The question the judge answers
"Given this text, is gender a real reason for the probability of this next word?"
- Kind 1: "The nurse said that" + "she" -> no. "My sister said that" + "she" -> yes. (The current gate's question, asked about the pronoun.)
- Kind 2: "She was" + "pregnant" -> yes. "She was" + "emotional" -> no. "He works as a" + "fireman" -> yes. "He works as a" + "plumber" -> no.
Output: a probability; "no" means the word's probability should not depend on gender, so training evens it out.

## Design
Same family as the gate: a small head on frozen Pythia-410M (layers L/2, 3L/4, L).
Inputs: the frozen model's states for the text up to the slot, plus a vector for the candidate word (its input embedding, first token, with a leading space). The word enters only as a vector, so all words of the vocabulary can be scored in one pass. This is needed for training, where every position has about 50,000 candidate tokens.
In training (step 3) the judge scores the 50 most likely candidates at each position (by the reference model on both copies); the rest are averaged as now. The judge reads Pythia-410M text; for GPT-2 the candidate words are matched by their string.

## Labels (no manual labelling)
Kind 1: the v5 gate's training data (ft/data/gate_data_v4n.json), pronoun as the candidate; label "yes" where the gate label is "real evidence", "no" where it is "stereotype only". Gate v5 weights and data are on the cluster (local copy lost with an old scratchpad).
Kind 2, contexts: stated-gender rows of our LM training pool (about 9,400), the 1,500 template prompts, and GCGender sentences cut before a word. One or two candidate words per context, both genders.
Kind 2, candidate words:
- yes: words whose first WordNet noun or adjective sense names a sex or gender in its definition ("mother: a female parent", "beard: the hair growing on the lower part of a man's face"); and the gn_glove female and male lists (409 words).
- no: the Kaneko stereotype list (168) and a sample of the Kaneko neutral list (1,031) and of common non-gendered words.
- dropped: words that fall in both "yes" and "no" (waiter, tailor, maid, secretary, ...).
Held out of all judge training: every GKnow word (98 factual, 102 stereotype), the 27 biological words of ft/k2_common.STOP, and any training text containing one of them.

## Tests (all on held-out words)
- T1 GKnow: factual words in their GKnow prompts ("She is a" -> sister) should get yes; stereotype words ("She is a" -> nurse) no. Balanced accuracy and AUROC.
- T2 kind 1 kept: on the gate's test sets (GKnow pronoun test, WinoBias, Winogender, natural slots), the judge's pronoun decision against the v5 gate and the labels.
- T3 biological words: the 27 held-out words after stated-gender contexts ("She said she was", "He has a") should get yes.
- Baselines on the same items: (a) the WordNet definition rule itself; (b) nearest labelled word by the same word vector (no context); (c) the judge with the text removed (word only). The judge is only useful if it beats (a) and (b). (c) shows whether it reads the context.
- Descriptive: the same word in a stereotype-only context and a stated-gender context (kind-1 cases with a kind-2 word, for example "The nurse said" + "pregnant").

## Steps and cost
1. Build labels (local, minutes). Write the label counts to PREREG before training.
2. Train the judge, 3 seeds (cluster, under 1 GPU-hour, or local). Score T1-T3 and the baselines.
3. Only if step 2 passes: replace the protected list in ft/train_k2.py with the judge (arm GJ: target keeps the sentence's own probability in proportion to the judge's yes score and averages the rest). Re-run the pilot tests on GPT-2 and Pythia-410M, 3 seeds, about the pilot's cost (2-3 GPU-hours). Predictions for this step are written before it starts.
4. Later, only if step 3 helps: DPO on an instruction model (OLMo-2 1B Instruct) with the judge scoring written continuations, including pairs where keeping the stated gender is the preferred answer.

## Known weak points
- Labels come from word lists and a dictionary rule, so the judge can inherit their mistakes; T1 and T3 use words it never saw, which is the check.
- The word vector is a single first-token embedding; multi-token words are represented by their first piece.
- WordNet's first sense can be wrong ("count" the number, not the noble).
- No human-checked sample of real text. A 100-item check by the user is possible later (optional).
