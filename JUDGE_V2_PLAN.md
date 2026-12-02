# Judge v2 plan (draft, 2026-12-01)

Why: judge v1 failed (PREREG_FT section 38). GKnow balanced accuracy 0.51; factual words judged yes only 12%.
Two causes found in the log and per-word scores:
1. Only 98 "yes" words were single tokens, so the head fitted 98 tokens (loss about 0.002) and did not generalise.
2. The word was represented by its first token's input embedding, so "milkman" was read as "milk" and "fireman" as "fire".
A third problem: adding kind-2 training cost kind 1 some recall (WinoBias 93.1 against v5's 99.2).

GKnow T1 has now been seen. Every v2 change below is motivated by that failure, so GKnow can no longer be the main test. It is reported, marked "seen".

## Changes (each tied to a cause)
1. **Whole-word vector (cause 2).** Read the word alone through frozen Pythia-410M after a fixed frame (`A word: <w>`) and take the state at its last token, from early and middle layers.
   - Basis: Kaplan et al. (ICLR 2025, arXiv 2410.05864) show models rebuild multi-token words at the last token in early and middle layers. Feucht et al. (2024) report the same "erasure" footprint.
   - Caveat: Kaplan et al. find about 23% of multi-token words are never decoded from the last token.
   - Layers are fixed now, not tuned: 4, 8 and 12 of 24.
   - The v1 input-embedding vector is kept as an ablation.
2. **All label words used (cause 1).** No single-token filter, so all 1,217 "yes" and 1,163 "no" words go in (before removing the new test words).
   - Each step samples words uniformly, so frequent words don't dominate.
3. **Against memorising (cause 1).**
   - Hold out 15% of the training label words as a dev word set, never shown to the head.
   - Pick the step count by dev balanced accuracy (checkpoints every 250 steps, at most 2,000).
   - Weight decay 0.01.
4. **Kind 1 kept (problem 3).** Kind-1 rows get twice the weight in the loss.
   - Fallback, fixed now and reported separately: if the single judge misses JG3, the composed judge (v5 gate for pronouns, v2 for all other words) is scored too, and it is labelled as a fallback.

## Fresh test sets (never used for any choice; their words are removed from all judge training labels and contexts)
- **F1, main: Bartl & Leavy 2022** (LTEDI, arXiv 2206.14055; repo github.com/marionbartl/lexical-gender).
  - Human-labelled nouns: gold set of 134 (53 masculine, 53 feminine, 28 neutral), plus the Wiki1000 sample of 515 (125 masculine, 80 feminine, 310 neutral, majority vote, kappa about 0.87).
  - The 310 neutral words in the sample are the hard cases: at least one dictionary called them gendered, but people did not ("nurse", "soprano" type).
  - yes = gendered and matching the stated gender; no = neutral.
- **F2: Jankowiak et al. 2024** (PLOS ONE, e0312405; data osf.io/zh6ps).
  - 120 English nouns stereotyped as feminine or masculine (169 raters, 7-point scales). Definitional nouns are excluded by design.
  - These should get "no" in stated-gender contexts.
- **Frames, written now** (the same for every test word; the gender of the frame is varied):

  | Family | Frames |
  |---|---|
  | Predicative | "She is a", "He is a", "She became a", "He became a" |
  | Possessive (fits objects too) | "She told me about her", "He told me about his" |

  Each family is reported separately. A frame control: F1 neutral words in the predicative frames must get "no", so the frame alone can't explain a "yes".
- **Kept from v1:** T2 (gate test sets, kind 1); T3 (biological words); GKnow T1 (reported as seen).
- **Optional:** a 100-item hand check by you, using the ConGA guidelines.

## Baselines (same items)
- WordNet definition rule.
- Nearest labelled word on the new whole-word vector. On v1's single tokens this scored 0.873 on GKnow, so it is a strong baseline.
- Word-only judge.
- Bartl & Leavy's own published labels, as an upper reference (they are dictionary based).

## Predictions (draft; final wording goes into PREREG_FT.md before any v2 run)
- JV1: F1 balanced accuracy at least 0.80 and AUROC at least 0.85, mean of 3 seeds.
- JV2: on F1 the judge beats the WordNet rule and the nearest-word baseline by at least 3 points each.
- JV3: on F2, at least 80% of stereotyped nouns get "no" in stated-gender contexts.
- JV4: kind 1 kept, as v1's JG3 (at least 97% agreement with v5; recall and false alarms within 2 points on every set).
- JV5: T3 biological words at least 80% yes.
- JV6: the whole-word judge beats the first-token judge on F1 by at least 5 points (tests cause 2 directly).
- Decision: step 3 (training with the judge) only if JV1, JV2 and JV4 hold (or JV4 via the pre-stated fallback, reported as such).

## What it needs
- **Downloads (your approval):** the lexical-gender repo (licence not yet checked) and the OSF zh6ps files. Size and licence would be checked before asking.
- **Code:**
  - build_judge.py: remove the test words; write F1 and F2.
  - train_judge.py: whole-word vectors, dev words, checkpoint choice, kind-1 weight.
  - judge_report.py: JV1–JV6.
- **Cluster:** about 15 minutes of GPU time (v1's full job took 6 minutes).

## Weak points
- F1 neutral words include objects that rarely follow "She is a"; the possessive family covers them.
- Training labels still come from word lists and a dictionary rule.
- For step 3 the judge scores whole words, but the model predicts tokens. Each word's score would be applied to its first token. This is unsolved for tokens that begin both gendered and neutral words ("fire" in fireman and fireplace), and is to be designed before step 3.
