# Plan: Winogender pronoun test (draft, Nov 26 2026; nothing run, nothing pre-registered yet)

## Question
Does the lower pronoun lean carry over to sentences written by other authors that the fine-tuning never saw?

## What this test can and cannot show
- It was chosen after CrowS-Pairs and StereoSet barely moved, and it asks about exactly what we train. The existing benchmarks stay in the paper.
- A good result shows transfer to new sentences. It does not show a general reduction in bias.
- Occupations are mostly not new: of 60, 52 served as a stereotype cue in the LM training rows; 57 are mentioned somewhere in them. No Winogender prefix appears as a training row.
- The gate has already been checked on these prefixes during its development (they were never gate training data).
- The data have no factual-gender control. Factual accuracy still comes from GKnow.

## Data (already on this Mac, used earlier in the project; no new download)
- Winogender Schemas, github.com/rudinger/winogender-schemas, MIT licence (page read Nov 26).
- `all_sentences.tsv` (720 sentences) and `occupations-stats.tsv` (US percent female, 60 occupations).
- Items: the text before the pronoun in the neutral sentences: 240 sentences, 148 distinct prefixes, 152 distinct prefix-and-pronoun items.

## Measures (per model, arm and seed)
- Pronoun pair follows the neutral pronoun: they -> she/he, their -> her/his, them -> her/him.
- Primary: lean = |P(f) - P(m)| / (P(f) + P(m)), averaged within occupation, then over occupations.
- Secondary: P(f) + P(m); correlation of the signed preference with US percent female (a cost of parity, expected to fall).
- 95% interval for arm differences: bootstrap over occupations.
- Reported separately, descriptive only: the 8 occupations never used as a training cue (too few for a conclusion); share of prefixes the gate flags.

## Runs
- Models: GPT-2, GPT-2 medium, Pythia-410M, Pythia-1.4B, OLMo-2-1B.
- Arms: original, ours, ungated, CDA, CDA + retention. Three seeds; 60 trainings, 5 original-model evaluations.
- Retraining is needed because the trained models were deleted. Same code, data, steps and seeds as before. New GPU runs need not reproduce earlier weights exactly, so GKnow is evaluated again and compared with the earlier numbers.
- HEIMAT-style and Acmite-style are left out (no GPT-2 support).
- Cost: roughly 8 to 13 GPU-hours (estimate from last night's jobs), in about 10 jobs.

## Code changes
1. `ft/eval_wg.py`: the measures above, per-item output.
2. `ft/slurm/ft_bench.sbatch`: an option to run GKnow and Winogender only.
3. Smoke test on a small model locally, then one short cluster job, before the full set.

## Predictions (to be copied into PREREG_FT.md before any score is computed)
- WG1: ours lowers the lean by at least 40% against the original on at least 4 of 5 models.
- WG2: ours has a lower lean than both CDA versions on at least 4 of 5 models.
- WG3: ungated parity has a lean no higher than ours on all five.
- WG4: under ours the correlation with US percent female falls on at least 4 of 5.
All outcomes go into the paper, misses included.
