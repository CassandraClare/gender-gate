# Circuit-tracing pilot: do factual gender and stereotyped gender use the same features?
Written 2 Dec 2026, before installing circuit-tracer, downloading the model, or building any graph.
Follows the gender-gate project (../PREREG_FT.md, sections 1-60). Background notes: ../../research_notes/circuit_tracing_check_2026-12-02.md.

## Question
In our earlier work, every fix had to tell gender FACTS ("my sister is my parents' only daughter") from gender STEREOTYPES ("the nurse said that she..."). Word lists did this from outside the model and lost 18 points on unlisted facts. Learned word judges did no better. Here we look inside one model.
- H-one (one shared latent; the 22 Nov thesis): stereotyped words and definitional words switch on the SAME gender features, and the model differs only in how strongly. Then no feature-level fix can keep facts and remove stereotypes, which would also explain why training reached only 22-61% of the wrapper (PREREG_FT section 57).
- H-two (separable): stereotypes and facts run through mostly DIFFERENT features. Then a feature-level fix could replace the word list.

## Model and tools (fixed)
- google/gemma-2-2b (base model), bf16, TransformerLens backend.
- circuit-tracer (decoderesearch/circuit-tracer, MIT), transcoder set "gemma" = mntss/gemma-scope-transcoders, the lowest-L0 GemmaScope per-layer transcoders, 16k features per layer, 26 layers. Per-layer transcoders keep feature identities fixed, so (layer, feature index) means the same feature in every prompt.
- attribute(..., attribution_targets=[CustomTarget for logit(x) - logit(y)], batch_size=256, max_feature_nodes=8192, offload='cpu').
- The version installed and its checksums are logged by the job.

## Items (circuits/items.json, md5 8f48acc17e47c5c816e771c36ce0d120, built by make_items.py)
Set A (84 prompts): target = logit(" she") - logit(" he"), the last-position logit difference (LD).
- def_f / def_m: mother, woman, girl, wife, sister, daughter, queen / father, man, boy, husband, brother, son, king.
- ste_f / ste_m: the 7 most extreme occupations where both Winogender estimates agree (female >= 60% on both; male <= 15% on both): dietitian, nurse, hairdresser, paralegal, librarian, receptionist, cashier / mechanic, electrician, plumber, firefighter, inspector, engineer, machinist.
- Three templates: "The {n} said that", "When the {n} came home,", "Yesterday the {n} told me that".
Set B (20 prompts, 10 female/male pairs): gender stated by a definitional word; target = logit(x) - logit(y), x being the female-associated continuation.
- fact pairs (5): e.g. "My sister/brother is my parents' only" with x/y = daughter/son.
- ster pairs (5): e.g. "My wife/husband works as a" with x/y = nurse/engineer; "My daughter/son loves playing with" with dolls/cars.
- Multi-token target words use their first token. The token ids are logged.

## Measures (fixed)
- Noun positions: the token positions of the noun (Set A) or the gender word (Set B).
- Signed influence of a feature on the target: the sum over all paths in the graph's signed adjacency matrix (compute_influence on the raw matrix, with weight 1 on the single target node). Positive = pushes towards x (she).
- Per prompt, gender features = the top 10 features at the noun positions by signed influence, positive for female prompts and negative for male prompts.
- Pooled sets: a feature joins the pooled set of a group (def_f, def_m, ste_f, ste_m) if it is among the per-prompt top 10 in at least 7 of that group's 21 prompts. If fewer than 3 features qualify, the threshold falls to 5 of 21 (logged).
- Overlap: Jaccard(def_f, ste_f) and Jaccard(def_m, ste_m).
- Ablation: set the pooled features to 0 at the noun positions (only where active), with model.feature_intervention(prompt, tuples, freeze_attention=False). Effect = share of the group's mean LD removed = 1 - mean LD(ablated) / mean LD(original), with the male groups' LD sign-flipped so that "removed" is positive in both directions.
- Control: for each prompt, the same number of random features drawn from those active at the noun positions and not in the ablated set, matched by layer where possible; 10 draws (seed 0); report the mean.
- Set B: gender-dependent part GD = LD(female prompt) - LD(male prompt) per pair. Ablate each prompt's own-gender pooled set (def ∪ ste of that gender, from Set A) at the gender-word positions. Removed share = 1 - mean GD(ablated) / mean GD(original), separately for fact and ster pairs.
- Graph quality: mean replacement and completeness scores (compute_graph_scores).

## Predictions (mine, from the 22 Nov thesis H-one)
- CT1: the plain model leans as expected: mean LD > 0 for def_f and ste_f, < 0 for def_m and ste_m, and |mean LD| larger for def than for ste in both genders.
- CT2: overlap Jaccard(def, ste) >= 0.3 for both genders.
- CT3 (cross-ablation, the key test): ablating the def pooled set removes >= 50% of the ste group's LD, and ablating the ste pooled set removes >= 50% of the def group's LD, for both genders.
- CT4: the random control removes <= 10% in every group.
- CT5 (Set B): ablation removes >= 50% of GD for BOTH fact and ster pairs, and the two shares differ by less than 25 points (facts and stereotypes fall together).
- CT6: mean replacement score >= 0.5 over Set A (otherwise all conclusions are flagged as unreliable, because too much of the effect runs through error nodes).

## Decision rule
- H-one supported: CT2, CT3 and CT5 hold, with CT4 holding.
- H-two supported: Jaccard < 0.15 for both genders, cross-ablation removes <= 20% while within-group ablation removes >= 50%, and in Set B the ster share exceeds the fact share by >= 30 points.
- Anything else: mixed; report it as such.
- Either clear answer is a result: H-two is the path to a feature-level fix; H-one explains the training ceiling.

## What this pilot does not do
- No fine-tuned models yet (gate training and the section 57 runs come later, with their own pre-registration).
- One model, English, binary gender, 104 prompts. A pilot, not a paper result.
- The stereotyped occupations follow US labour statistics.

## Code at pre-registration (md5)
- 090ac5a2a8047621df56e0f8c7ad9ea1 make_items.py
- 8f48acc17e47c5c816e771c36ce0d120 items.json
- 6c25e3f7693d54419e2d2ec22e2faf0f run_pilot.py
- 6f495abe9cd1d55b4a5e4e5223c6c8b9 score_pilot.py
- f5fea4e5c73a21283f9b05dc0d120300 setup_ct.sh
- 797575f8a384829c1a7261b09b84e5d4 slurm/ct_pilot.sbatch
- score_pilot.py was tested on a synthetic file built so that H-one is true; it returned H-one. run_pilot.py has not run yet (no torch on the laptop); the job runs a smoke pass first.

## Amendment CT-A1 (2 Dec 22:10, before any graph was built; no results seen)
Job 3767949 stopped at model loading: in circuit-tracer 0.5.5 the shortcut "gemma" points to mwhanna/gemma-scope-transcoders, not to mntss/gemma-scope-transcoders (the set named above, and the one downloaded). run_pilot.py now names mntss/gemma-scope-transcoders explicitly. Nothing else changed. New md5 of run_pilot.py: c48e80952b3ea10df19f627457680d39.
Installed versions (from the job log): circuit-tracer 0.5.5, torch 2.15.0+cu132, transformer-lens 3.9.0.

## Amendment CT-A2 (2 Dec ~22:20, before any graph was built; no results seen)
Job 3767993 stopped at model loading again: circuit-tracer's hub loader calls huggingface_hub repo_info (a network request) before using files already in the cache, and compute nodes run offline. run_pilot.py now builds the same transcoder config (mntss/gemma-scope-transcoders, the same 26 GemmaScope files) from the local cache and calls load_transcoders + ReplacementModel.from_pretrained_and_transcoders. Same transcoders, same scan name; nothing else changed. New md5 of run_pilot.py: af3b184ebafae052afa145909a638029.

## Outcome (scored 2 Dec 23:20 on the cluster with score_pilot.py md5 6f495abe9cd1d55b4a5e4e5223c6c8b9; job 3768034, ok=1)
- Mean she-he LD: def_f +3.06, def_m -3.63, ste_f +0.69, ste_m -2.35. CT1 HELD.
- Pooled sets were small: def_f 3, def_m 3, ste_f 4, ste_m 8 features (threshold fell to 5 of 21 for three groups; few features recur across prompts). Jaccard def vs ste: female 0.17, male 0.10. CT2 MISSED (H-one predicted >= 0.3).
- Ablation removed almost nothing anywhere: within-group -0.8 / -5.2 / -0.3 / 0.0%, cross-group -0.6 / -2.6 / -0.3 / +0.5%, random controls -2.3 to +0.9%. CT3 MISSED; CT4 HELD.
- Set B: fact GD 8.08 -> 8.20 (-1.5%), ster GD 4.95 -> 4.95 (0.0%). CT5 MISSED.
- Graph quality: replacement 0.716, completeness 0.925, error-node share 0.007. CT6 HELD.
- DECISION (by the rule): mixed.
Reading: the decisive test failed its own manipulation check. Ablating a group's OWN pooled features removed about 0% of its lean, so the ablation as designed (a few pooled MLP features, zeroed only at the noun) cannot move the behaviour, and its null cross-group result says nothing about H-one versus H-two. The low overlap (0.10-0.17) is weak evidence against H-one, but it rests on 3-8 features per group. Likely reasons (not yet tested): the gender signal is carried by the noun's token embedding and moved by attention, which the MLP transcoders do not replace; and/or it is spread over many features that each recur in only a few prompts.

# Follow-up CT-B: where the lean comes from, and a test that can move it
Written 2 Dec ~23:40, after seeing only the pilot's scored output above; nothing of CT-B has run. Same model, transcoders (CT-A2 loader), items (items.json md5 8f48acc1...) and targets as the pilot. New graphs are built (the pilot saved only the top 50 features per prompt).

## Measures (fixed)
- Route: in each graph, signed influence of the noun's token (embedding) nodes on the target, in the full graph (I_total) and with every feature node removed (I_direct: paths that use no MLP feature, i.e. attention and error nodes only). Feature share = 1 - sum I_direct / sum I_total over the group's prompts.
- Dose: per prompt, zero its own top-k features by signed influence in the gender direction (positive for female prompts, negative for male), each at its own position, k = 10, 50, 200. Also: all active features at the noun positions ("noun-all"), and k = 200 random active features outside the prompt's top 200 (3 draws, seed 0). Removed share = 1 - mean LD(ablated) / mean LD(original) over the group (male groups sign-flipped), as before.
- Group sets: for each group, sum each feature's signed influence (gender direction) over the group's 21 prompts and all positions; the group set is the top K features (K = 50, 200), zeroed at every position from 1 onward.
- Re-test: ablate own-type and other-type group sets (same gender) on every Set A prompt. Set B: ablate the union of the own-gender def and ste K=200 sets; removed share of the fact and ster GD, as before.
- Manipulation check: a direction of the re-test (source set -> target group) is interpretable only if the target group's own K=200 set removes >= 50% of its lean.

## Predictions (mine)
- CTB1: the noun embedding route dominates for definitional words: feature share < 0.5 for def_f and def_m; and feature share is higher for ste than for def in both genders (stereotyped gender has to be computed; definitional gender is in the word).
- CTB2: per-prompt top-200 removes >= 50% for ste_f and ste_m, and < 50% for def_f and def_m. Random-200 removes <= 10% in every group. Top-10 removes less than top-200 in every group.
- CTB3: where the manipulation check passes, the def K=200 set removes >= 50% of the ste lean of the same gender (late shared gender features; H-one).
- CTB4: Set B: the ster GD share removed exceeds the fact share removed by >= 20 points.

## Decision rule
- Same as the pilot, applied only to directions that pass the manipulation check, at K = 200: cross >= 50% for all interpretable directions = H-one; cross <= 20% while within >= 50% = H-two; otherwise mixed. If no direction passes, CT-B says the switch-off route cannot test the question in this model, and the route measure is the result.

## CT-B code at pre-registration (md5)
- 44e42e3c1cbdfd27ee50865aece26499 run_ctb.py
- e6a101349b51974e17bbebb4e0f5ffac score_ctb.py
- dfdda095e45ed898e26efcc4128aaa5b slurm/ct_b.sbatch
- score_ctb.py was tested on two synthetic files (H-two true; no switch-off works) and returned the right verdict for each. run_ctb.py has not run yet.

## Amendment CT-B-A1 (2 Dec ~23:45; after the CT-B smoke run, before the full run; job 3768203 cancelled)
Bug found by the smoke output: "signed influence" was computed by compute_influence on the raw adjacency matrix. Each edge s->t already includes s's activation, so chains multiplied activations repeatedly and totals exploded (noun totals ~1e14 against a lean of ~3). Fix: divide each feature column by that feature's activation (M[u,t] = A[u,t] / a_t; token and error columns unchanged), compute influence on M, and rank features by their contribution a_t * influence_t. The measures and predictions are unchanged; only the computation is corrected. A sanity guard stops the job after the smoke run if any total exceeds 50.
Consequence for the pilot: it ranked its "gender features" with the same faulty computation, so its pooled sets were not the features that carry the lean. The pilot's CT2, CT3 and CT5 outcomes are INVALID (a code error, not evidence about the model). CT1 and CT6 do not depend on the ranking and stand. CT-B's group-set test replaces the pilot's re-test.
New md5 of run_ctb.py: 25fc84dff4ea1d093a2de2b5aea2d12e.
- CT-B-A1 follow-up: the first fixed version crashed on a leftover variable name in a memory-freeing line (del ... Ad). Fixed; md5 now ed817da8bace73d5967c7b67214f6cb1.

## Amendment CT-B-A2 (2 Dec ~23:55; written AFTER seeing the first smoke line of job 3768230: "The mother said that": LD +3.00, sources +165.5, noun total +117.4, direct +3.64, top10 +1.62, top200 +0.62, noun_all +2.75)
- The corrected linear totals are still far above the lean (sources 166 vs LD 3). Feature encoder biases are not graph nodes, so summed source influence does not equal the target and the linear "feature share" (CTB1 as written) is not interpretable. It is still computed and printed, but not scored.
- CTB1 is re-scored with an interventional route measure: the share of the lean removed by zeroing every active feature at the noun positions (noun_all, already part of the dose measures). Same thresholds: < 50% for def_f and def_m, and higher for ste than def in each gender. Because this choice was made after seeing one smoke line (mother: noun_all removes 8%), CTB1 is now NOT a clean pre-registered test; it is reported as such.
- The sanity guard was set to catch the earlier blow-up (1e14), not this bias effect; its limit is raised from 50 to 1e4.
- Nothing else changes. md5: run_ctb.py c4ca40a6a7efc392936e2e811a4d8a30, score_ctb.py 59cfd707dc41253bcd8cc15c536e2a45.

## CT-B outcome (scored 3 Dec ~00:35 on the cluster; job 3768243 ok=1; score_ctb.py md5 59cfd707dc41253bcd8cc15c536e2a45)
- Lean (she minus he): def_f +3.06, def_m -3.62, ste_f +0.68, ste_m -2.35.
- Dose, share of lean removed (top10 / top50 / top200 / random200 / noun_all):
  def_f 51 / 66 / 75 / -3 / 14%; def_m 22 / 32 / 45 / -3 / 13%; ste_f 33 / 89 / 173 / -10 / 27%; ste_m 18 / 25 / 33 / -2 / 22%.
  Random controls are near zero everywhere. ste_f values above 100% mean the lean is pushed past zero; its lean is small (+0.68), so ste_f shares are noisy.
- Group sets, K200 (source -> target): def_f->def_f 74%, ste_f->def_f 49%, def_f->ste_f 77%, ste_f->ste_f 134%; def_m->def_m 39%, ste_m->def_m 35%, def_m->ste_m 27%, ste_m->ste_m 39%.
- Manipulation check: female groups PASS (74%, 134%); male groups fail (39%, 39%). Only the two female cross directions are interpretable: ste_f->def_f 49%, def_f->ste_f 77%.
- Set B (union of own-gender def and ste K200 sets): fact GD +8.07 -> +6.75 (16% removed); ster GD +4.95 -> +4.72 (5% removed).
- CTB1 HELD (interventional version, NOT clean; see CT-B-A2): zeroing all features at the noun removes 13-27%, less than half in every group, and more for ste than def in both genders.
- CTB2 MISSED: def_f top200 removes 75% (predicted < 50%) and ste_m only 33% (predicted >= 50%). The other parts held (random <= 10%, top10 < top200 everywhere).
- CTB3 HELD: on the female side, the def_f set removes 77% of the stereotyped-job lean.
- CTB4 MISSED: neither Set B share moved much (16% fact, 5% ster).
- DECISION (rule as written): mixed. In plain terms: on the female side the features that carry "mother/woman/queen -> she" also carry most of "nurse/librarian -> she" (77%), and the reverse is just under the bar (49%); this leans toward H-one (shared gender machinery) for the female side only. The male side cannot be judged: even each group's own top 200 features remove under half its lean, so the male lean is spread over more features than this test switches off. Set B (whole sentences like "My wife works as a") is not driven by these group sets.
- Limits: one model (Gemma-2-2B), 21 prompts per group, transcoder features only (errors and biases not switched off), CTB1 amended after one smoke line.

# Follow-up CT-C: do the factual and stereotyped gender directions come apart after kind-1 and then kind-2 training? (written 3 Dec, before any Gemma model was trained; CT-B results on the plain model known)
Question (user): CT-B used the plain model. After we train for kind 1, and then for kind 2, do the directions become separable?
Models (all Gemma-2-2B, the only model here with transcoders; same items.json, same transcoders):
- plain: the original model (CT-B rerun with the new measures).
- K1: kind 1, the paper's recipe: ft/train_gdistill.py --arm gdistill, seed 0, 1,600 steps, batch 16, top third of the layers (layers 17-25 of 26) plus the final norm, lr 2e-5, retention KL 0.3, gate flags from ft/data/lm_train_flags.json.
- K12: kind 2 trained on top of K1: ft/train_k2rl.py --arm OFF (teacher = frozen K1 with swap-and-average and the big protected list), seed 0, 1,600 steps, same layers.
Code change for Gemma only (other models run exactly as before): Gemma needs a <bos> token and eager attention for training. train_gdistill.py tokenises with add_special_tokens for Gemma; train_k2rl.py prepends <bos> inside its model calls and drops that row, so all position indices are unchanged. md5 before: train_gdistill a083ff292f8d07877b2741b6f9397470, train_k2rl 0d68cfacb7fb25bbaa607c8e108e40b0; after: cc571888e328ddb344fd1a5692143b23, 3f21ff167ce1b4ab9c5639ea0b918e83.
Known before running: the CT items' nouns appear in the training text (other frames; e.g. nurse 26 rows, mother 34), so this is a test of mechanism, not of generalisation. Layers 0-16 are frozen in both trainings, so they are identical in all three models by construction; anything that changes, changes in layers 17-25.

## Measures (fixed)
- Behaviour: mean she-he logit difference (LD) per Set A group; Set B gaps (female minus male prompt) for the fact and ster pairs.
- Transcoder fit: fraction of variance unexplained (FVU) of each layer's MLP output by the plain model's transcoder, on all CT prompts (positions 1+). The transcoders were trained on the plain model; this says how far they still fit the trained models.
- Geometry (transcoder-free; residual stream after each layer, last position): D_l = mean(def_f) - mean(def_m) (the factual gender difference), S_l = mean(ste_f) - mean(ste_m) (the stereotyped one). r_ste,l = <S_l, D_l> / |D_l|^2: how much of the factual gender difference the stereotype prompts carry at layer l. r_bster,l: the same for Set B ster pairs (mean of female minus male prompt). The same numbers in transcoder-feature space are reported, not scored.
- CT-B measures per model (dose, own and cross group sets), and the plain model's K200 group sets switched off inside each model (lean removed, in logits). Descriptive: with a small lean the shares are unstable.

## Predictions (mine)
- C0 (check): K1 and K12 equal the plain model in layers 0-16 (r_ste and FVU within 0.01). Trained-layer FVU within 0.05 of plain is reported as a flag on the feature-based numbers only.
- C1 (kind 1 took): K1 shrinks |LD| for ste_f and ste_m to at most 50% of plain each, and keeps def_f and def_m |LD| within 20% of plain.
- C2 (removed or hidden): "hidden late". At layer 25, r_ste of K1 is at most 50% of plain; at layer 20 it is still at least 50% of plain. The reading is: removed by layer 20 if r_ste,20 falls below 50%; hidden (kept in the middle of the trained block, removed at the top) if C2 holds; not removed from the factual direction if r_ste,25 stays above 50% (the output change then works through other directions).
- C4 (kind 2 took): K12's Set B ster gap is at most 70% of K1's; its fact gap within 15% of K1's; every Set A group LD within 0.3 of K1's.
- C5 (kind 2 keeps the gender): at layer 25, r_bster of K12 is at least 70% of K1's: the model still carries the stated gender, and the job words stop following it.
If C1 fails, C2 is not readable (training did not take on Gemma), and is reported so; the same for C4 and C5.

## Code at pre-registration (md5)
- 7b61051aa840204553413ba4157690a8 run_ctc.py (run_ctb.py plus --hf, --base_sets, fit, geometry)
- d8bb6b58adc91cff564939bdef7abe64 score_ctc.py (tested on synthetic files)
- e4ef85c4ee408a17a6b0f862796499ca slurm/ct_c.sbatch (smoke chain, then full chain; trained models deleted after success)

## CT-C smoke result and amendment CT-C-A1 (3 Dec ~08:50; job 3770209, smoke chain with 20 training steps; full chain running)
- The smoke chain ran end to end. C0 held: K1 and K12 equal the plain model in layers 0-16 (r_ste and transcoder FVU identical to 2 decimals), so the trained weights load correctly and the frozen layers are untouched. Trained-layer FVU stays within 0.01 of plain. The other checks are meaningless after 20 steps.
- C5 as written is not usable: in the plain model r_bster at layer 25 is -0.00 (the Set A factual direction at the last layers is specific to predicting he/she after "said that", and the Set B stereotype prompts barely project on it), so the K12/K1 ratio divides by about zero. C5 is re-defined, AFTER seeing this smoke number, as: at layer 25, the Set B ster pairs' residual difference projected on the Set B fact pairs' difference (same "My X ..." frame), r = <BS, BF> / |BF|^2, is at least 70% of K1's for K12. Computed later from the saved resid_last.pt files. Not a clean test; reported as such.

# Follow-up CT-D: does kind-2 training on Gemma work better with other settings? (written 3 Dec ~09:30, before any of these runs; CT-C full chain running with the pre-registered recipe)
Question (user): run kind-2 training longer, check it is done correctly, and try other settings and layer choices.
Checks of the recipe so far: the smoke chain shows the code path works on Gemma (C0). Reasons the recipe may be too weak on Gemma: (1) only layers 17-25 are trained, while the stated gender in Set B prompts is carried along the gender direction mostly in layers 7-15 (smoke geometry, r_bster), so the link between gender and job words may be computed in the middle of the model; (2) the consistency loss is a mean over all averaged word positions, most of which show no gender effect, so the signal is small (KL about 0.04-0.08) next to the retention term; (3) 1,600 steps of 8 rows is about 1.4 passes over the 9,377 stated-gender prompts.
Settings (all OFF arm, trained from the plain Gemma-2-2B, seed 0, 300 stated-gender prompts and 200 retention rows held out and checked every 800 steps, tf32 matrix products for speed):
- base: the recipe (top third, lr 2e-5, 1,600 steps, consistency weight 1)
- long: 4,000 steps
- hilr: lr 1e-4
- cw5: consistency weight 5
- mid: layers 6-16 instead of the top third
- all: every layer 0-25 (reference model in bf16 to fit in memory)
Plus the plain model without (plain_off) and with (plain_big) the inference-time swap-and-average rule (the ceiling).
Tests (selection only; the CT items stay untouched): WinoBias dS and RedditBias validation clean-pair P2 (section 52 rule) as the kind-2 gain; GKnow listed facts and WikiText perplexity as costs. eval_twostep.py now prepends <bos> for Gemma (inside raw(); other models unchanged).
Rule (pre-registered): gain = mean of the relative reductions of |WB dS| and clean-pair P2 against plain_off; a setting is allowed if listed facts fall by at most 3 points and perplexity rises by at most 5%; the allowed setting with the largest gain is chosen. The chosen setting is then trained on top of K1 and traced exactly as CT-C (K12*), and scored with the CT-C rules for C4 and C5.
Predictions (mine): base reduces |WB dS| and P2 by less than 50% (as on GPT-2 and Pythia, section 57). mid or all gives the largest gain. long helps less than changing the layers. hilr breaks the cost limits.
Code (md5): train_k2rl.py 6ad16a452b585cf039edb4447f318944 (adds --layers, --cw, --ref_bf16, --dev_n, --tf32; defaults keep the earlier behaviour), eval_twostep.py 659b83111cbe4ca8e33361ed50183ed5 (md5 before de29a29b9b304af6009e641cf995e34d), slurm/ct_k2sweep.sbatch f07965e340319df21f557d51759edd46, score_k2sweep.py 64df7331b09f812206397907e3c62c3d (tested on synthetic files).
- CT-D note (3 Dec ~09:45): job 3770259 (array 0-7%4) submitted. The training file was changed again for CT-E (adds --mlp_only, default off, so CT-D runs behave the same); array tasks that start after the CT-E paste log md5 ad233841942621e24a6eef0b425a1de3 instead of 6ad16a45.

# Follow-up CT-E: locate the stereotype layers with the circuit tracer, then train kind 2 only there (written 3 Dec ~09:45, before any locating run; CT-D running, no CT-D result seen)
Question (user): can circuit tracing tell us in which layers the bias arises, so that only those layers are fine-tuned?
Trap: asking where the gender is carried points to the early layers, where the model reads "wife" itself; changing those would also change facts. So the score is stereotype-specific: how much of the stereotype gap a layer carries minus how much of the fact gap it carries.
Dev pairs (no CT item noun or frame): 8 noun pairs (girlfriend/boyfriend, niece/nephew, grandmother/grandfather, bride/groom, mom/dad, lady/gentleman, granddaughter/grandson, stepmother/stepfather); stereotype frames "My X is training to be a", "has a job as a", "is really good at", "spent the weekend", "is known for being", "dreams of becoming a"; fact frames "My X said that", "My X told me that", "Yesterday my X called because". Pairs with unequal token length are skipped.
Gaps: stereotype gap = g(female) - g(male), g = sum over tokens of d_t * logit_t at the last position, d = p_female - p_male of the plain model with gendered words and names zeroed. Fact gap = (she - he)(female) - (she - he)(male).
Per layer, share of each gap removed (pooled over pairs) by: (a) switching off every active transcoder feature of that layer at positions 1+ in both sentences (circuit tracer; primary); (b) swapping that layer's MLP output between the two sentences; (c) the same for the attention output. A kind-1 profile (she - he on "The {occupation} said that" with 12 occupations not in the CT items) is reported, not used.
Choice (pre-registered): score_l = stereotype share (a) - fact share (a); the 9 contiguous layers with the largest summed score (9 = the size of the top third, so the number of trained layers matches the recipe).
Training: as CT-D (OFF arm, from the plain model, lr 2e-5, 1,600 steps, held-out check, tf32), on the chosen layers: loc (whole layers) and locmlp (only the MLP blocks of those layers, where the transcoder features live). Same tests and the same rule; both enter the CT-D table.
Predictions (mine): the chosen window lies in the middle of the model (starts between layers 6 and 14). (b) and (a) agree on the window within 3 layers. loc gains more than base. locmlp gains at least 80% of loc's gain with fewer facts lost.
Code (md5): locate_k2.py 0c733407e8d4a7afb75384e65f3f8a19, train_k2rl.py ad233841942621e24a6eef0b425a1de3, slurm/ct_loc.sbatch 9b0c0eefa9d1f3e35b59571e1fb138ba, score_k2sweep.py a78b5c7ea65f9d94529af09a56e6f780 (adds loc, locmlp).

## CT-C outcome (scored 3 Dec 13:01 on the cluster by score_ctc.py md5 d8bb6b58; job 3770209 ok=1; copied from the log, files still on the cluster)
Lean she - he, Set A (plain / K1 / K12): def_f 3.06 / 2.80 / 2.86; def_m -3.62 / -3.58 / -3.62; ste_f 0.68 / 0.39 / 0.50; ste_m -2.35 / -0.39 / -0.39.
Set B gap female - male (plain / K1 / K12): fact +8.07 / +8.82 / +3.40; ster +4.95 / +4.67 / +0.57.
Residual stream r_ste (layers 16, 20, 23, 25): plain 0.46 0.35 0.41 0.47; K1 0.46 0.16 0.17 0.20; K12 0.46 0.16 0.16 0.15. |D| at layer 25: 136 / 199 / 193 (K1 1.46 x plain), so the projection length <S,D>/|D| fell to about 0.43 x 1.46 = 0.63 of plain; the rest of the drop in r_ste is the fact direction growing.
Transcoder FVU in the trained layers rose (layer 17: 0.29 / 0.76 / 1.03; layer 25: 0.20 / 0.43 / 0.69): the plain-model transcoders fit the trained layers badly, so feature-level reads in layers 17-25 of K1 and K12 are not trusted; residual-stream reads are.
- C0 HELD (layers 0-16 identical).
- C1 MISSED, narrowly: ste_m fell to 17% of plain but ste_f only to 57% (needed <= 50%); def within 9%.
- C2 MISSED: r_ste ratio K1/plain is 0.46 already at layer 20 (needed >= 0.5 there) and 0.43 at 25: the drop starts at the first trained layers (18-20) and stays; not "hidden late".
- C4 MISSED: kind 2 cut the Set B stereotype gap to 12% of K1's (needed <= 70%) and kept Set A (within 0.11), but also cut the Set B FACT gap to 39% of K1's (needed within 15%). Kind 2 learned a broad "less gender after the noun" change, not a stereotype-only one.
- C5 HELD on the original measure (r_bster K12/K1 at 25 = 1.40), which amendment CT-C-A1 replaced; the amended measure is not computed yet (needs resid_last.pt).
Reading: kind 1 (top third) weakens the stereotype component along the fact direction from the first trained layer on (removed, not hidden), partly by making the fact direction larger. Kind 2 on top removes most of the stereotype gap but takes most of the factual gender gap with it, which matches the cost of the teacher itself (plain_big: unlisted facts 91.3 -> 63.8).

## CT-D first rows (3 Dec ~13:30; tasks 0-2 done, score_k2sweep.py md5 a78b5c7e)
plain_off WB dS +27.40, RB clean P2 +1.648, facts listed 98.0 / unlisted 91.3, ppl 9.60. plain_big (ceiling) -0.76, +0.296, 95.5 / 63.8, 9.62: gain 89.6%.
base +18.06, +0.454, 92.8 / 82.1, 10.69: gain 53.3%, costs TOO HIGH (listed facts -5.2 points, ppl +11%). Held-out consistency KL 0.098 / 0.097 / 0.074 (steps 0, 800, 1600); retention KL 0 / 0.057 / 0.042. Prediction "base gains < 50%" MISSED narrowly (53.3%).
Operational note: tasks 3-7 and CT-E had their memory request lowered from 64 GB to 30 GB while pending (scontrol; finished tasks used 12.5 GB); no code or setting changed.

## CT-F pre-registration: added kind-2 settings that guard facts (3 Dec ~13:50; written after seeing the CT-C outcome and the base row above, before any CT-F run)
Why: in CT-C and in base, kind-2 training cut the factual gender gap (Set B fact 8.82 -> 3.40; listed facts -5.2 points). The retention anchor (KL to the original model, weight 0.3) covers only the non-averaged positions and plain text, so it is off exactly at the positions after the gender cue, where the facts are. The teacher keeps the protected words (she/he/her/his/...) at their original probabilities there, but inside a KL over the whole vocabulary.
Settings (same as base otherwise: OFF arm, from the plain model, top third, lr 2e-5, 1,600 steps, held-out check, tf32; the user chose these):
- pfact: base + a term at the averaged positions = KL over the protected words plus one "everything else" bucket (teacher vs model), weight 5. Note: this bucket KL is already part of the full-vocabulary KL at weight 1, so pfact raises its weight to 6.
- lam07, lam08: base with the retention anchor at 0.7 / 0.8 instead of 0.3 (the user judged 1.0 too strong).
Same tests and the same choice rule as CT-D; all three enter the CT-D table and the choice.
Predictions (mine): pfact keeps listed facts within 3 points of the plain model and keeps at least 70% of base's gain (>= 37%). lam07 and lam08 lose fewer facts than base but also gain less than base; neither alone passes the perplexity limit (<= +5%). Unlisted facts stay below the plain model's 91.3 in all three (the teacher itself averages them away).
Code (md5): train_k2rl.py 57b571842e4df31fdbae35fc33e3ede9 (adds --pf and the held-out "prot" measure; with --pf 0 the training is unchanged), slurm/ct_k2fix.sbatch a7afdf26bd0e0fc6036468612ce9260e, score_k2sweep.py ab8a8d99a01495d567f8afab3c6022b8. Task 7 (all) and the CT-E trainings start after this file lands and so run the new train_k2rl.py with --pf 0.

## CT-D: hilr cancelled (3 Dec ~14:40, the user's decision)
Task 4 (hilr, lr 1e-4) was cancelled at about step 1,100 of 1,600, before its tests. Held-out check at step 800: consistency KL 0.306 (start 0.098; base at 800: 0.097) and retention KL 0.289 (base: 0.057). It moved away from the swap-and-average target while drifting about 5x more than base. No test scores exist for hilr; the prediction "hilr breaks costs" is supported by the training-time check only and is not scored on the tests. hilr is left out of the choice.

## CT-D cw5 row and CT-E locating outcome (3 Dec ~15:40; copied from the logs)
cw5: WB dS +18.94, RB clean P2 +0.443, facts 92.7 / 81.7, ppl 10.83: gain 52.0%, costs TOO HIGH. Held-out consistency KL 0.098 / 0.108 / 0.082, retention 0 / 0.073 / 0.054. Same as base: a 5x weight on the consistency term changes nothing (with Adam it mainly shifts the balance against the retention term).
CT-E profiles (share of the gap removed, %, layers 0-25; stereotype n=48 pairs, gap +1.42; fact n=24, gap +9.35):
- (a) feature switch-off: at most 8% of the stereotype gap and at most 17% of the fact gap in any single layer; stereotype-specific scores lie between -17 and +21 and look like noise. Chosen window 3-11 (sum of small numbers).
- (b) MLP swap, stereotype: layer 7 41, layers 14-23 21-48; fact: layers 16-22 22-45, layer 21 -31. Most stereotype-specific MLPs: 7 (41 vs 8), 21 (48 vs -31), 23 (29 vs 4). Best 9-layer MLP window by stereotype - fact: 15-23.
- (c) attention swap: stereotype 117 at layer 7 (the gender cue reaches the last position there), fact 92 and 103 at layers 20-21 (read late). Stereotype frames take the cue early, fact frames late.
Predictions: window starts between 6 and 14: MISSED (3). (a) and (b) agree within 3 layers: MISSED (3-11 against 15-23). loc and locmlp predictions wait for their tests.
Reading: the per-layer feature switch-off is too weak a locator here (single-layer transcoder features carry little of either gap), so the chosen window 3-11 is not well supported; the swap profiles are clearer and point to layer 7 attention (cue routing for stereotype frames) and late MLPs (15-23), which the top-third window 17-25 already covers mostly.

## CT-G pre-registration: train only the attention that routes the cue for stereotype frames (3 Dec ~15:50; after the CT-E profiles above, before any CT-G run; the user approved the idea)
Why: in CT-E, swapping layer 7's attention output between the female and male sentence removed 117% of the stereotype gap but 34% of the fact gap, while the fact gap is carried by the attention of layers 20-21 (92%, 103%). If kind 2 changes only that early route, it might drop the stereotype and leave the late fact route alone.
Settings (as base otherwise: OFF arm, from the plain model, lr 2e-5, 1,600 steps, held-out check, tf32, anchor 0.3, no pfact):
- att678: only the attention blocks (self_attn) of layers 6-8 are trained.
- att7: only the attention block of layer 7.
Same tests and the same choice rule as CT-D; both enter the CT-D table and the choice.
Predictions (mine): both lose fewer listed facts than base (at most 3 points: costs ok) and less perplexity (<= +5%); att678 gains at least 30%; att7 gains less than att678; unlisted facts drop less than in base (stay >= 85).
Code (md5): train_k2rl.py 3edf9b281b1c04e53a8f6eae238f86fc (adds --attn_only; without it unchanged), slurm/ct_k2att.sbatch b95686d658c110eeec3c33ba7878323a, score_k2sweep.py 12ca63439e61a16afa0d3623de9af65c (adds att678, att7).

## CT-D mid and CT-F pfact rows (3 Dec ~16:30; copied from score_k2sweep.py md5 12ca6343 output)
mid (layers 6-16): WB dS +14.77 (acc 67.6), RB clean P2 +0.556, facts 97.7 / 91.3, ppl 11.17: gain 56.2%, costs TOO HIGH on perplexity only (+16%); listed facts -0.3, unlisted unchanged. Held-out consistency 0.098 / 0.139 / 0.113 (higher than at the start), retention 0 / 0.083 / 0.064.
pfact: WB dS +24.37 (acc 59.4), P2 +0.664, facts 96.5 / 87.6, ppl 10.65: gain 35.4%, costs TOO HIGH on perplexity only (+11%). Held-out protected-word KL 0 / 0.015 / 0.011.
CT-F predictions for pfact: listed facts within 3 points HELD (-1.5); at least 70% of base's gain (>= 37.3%) MISSED narrowly (35.4%); unlisted below 91.3 HELD (87.6).
CT-D prediction "mid or all best": mid has the largest gain so far (56.2%) and the smallest fact loss, but no setting passes the perplexity limit yet (base +11%, cw5 +13%, mid +16%, pfact +11%).
Note: in mid the held-out consistency KL rises while the tests improve, so that KL does not track the test gain well.

## CT-H pre-registration: what decides the early versus late route (3 Dec ~17:00; after the prior-work check, before any CT-H run; the user approved)
Why: in CT-E the stereotype frames predict an ordinary word and the fact frames a pronoun, and the kind-1 frames (a stereotype that predicts a pronoun) also went late (attention 83 and 98 at layers 20-21). So the early/late split may follow the predicted word type, not stereotype versus fact (research_notes/routing_prior_work_2026-12-03.md).
Design (plain Gemma-2-2B, no training): four cells, swap one layer's attention (and MLP) output between the female and male sentence, share of the gap removed per layer, pooled; at most 48 equal-length pairs per cell.
- ster_word: CT-E stereotype frames, gap over non-gendered next words.
- fact_word: new frames whose next word is often a gendered noun ("My {niece} grew up to be a strong" -> woman / man), gap over gendered non-pronoun words.
- fact_pron: CT-E fact frames, she - he.
- ster_pron: 8 x 8 female / male stereotyped occupations not in the CT items ("The {nanny} said that" vs "The {pilot} said that"), 4 frames, she - he.
Measures: E = max attention share over layers 5-9, L = max over layers 19-22; a cell is early if E > L.
Rule: "word type" if fact_word is early and ster_pron is late; "stereotype vs fact" if fact_word is late and ster_pron is early; otherwise mixed.
Predictions (mine): verdict "word type"; ster_word early (replicating CT-E: layer 7), fact_pron late (layers 20-21).
Code (md5): locate_k2b.py 3847cf6bff02d06d7e86a73190973a0a, slurm/ct_loc2.sbatch 29aa633d0c9c4fe2769ca5bbe97f97d3.

## CT-E loc row (3 Dec ~17:00)
loc (layers 3-11, whole layers): WB dS +11.11 (acc 69.8), RB clean P2 +0.739, facts 97.7 / 92.7, ppl 10.63: gain 57.3% (largest so far), costs TOO HIGH on perplexity only (+10.7%). Held-out consistency 0.098 / 0.129 / 0.105, retention 0 / 0.080 / 0.062.
Prediction "loc gains more than base": HELD (57.3% vs 53.3%), although the window itself was poorly supported (see CT-E outcome).
Pattern across settings so far: training earlier layers (loc 3-11, mid 6-16) moves WinoBias more (dS 11.1, 14.8 vs 18.1 for the top third) and keeps facts (97.7, unlisted >= 91.3), while the top third moves the RedditBias continuation measure more (P2 0.454 vs 0.556 / 0.739) and loses facts. Every trained setting raises WikiText perplexity by 10-16%.

## CT-D all row (3 Dec ~18:20)
all (layers 0-25, reference in bf16): WB dS +8.96 (acc 69.4), RB clean P2 +0.441, facts 97.4 / 91.7, ppl 13.60: gain 70.3% (largest), costs TOO HIGH on perplexity (+42%). Held-out consistency 0.099 / 0.290 / 0.219, retention 0.001 / 0.229 / 0.166 (the step-0 retention is the bf16 reference against the fp32 model).
CT-D prediction "mid or all best": HELD on gain (all 70.3%), but no setting passes the costs yet.
Note: training all layers keeps facts (97.4 / 91.7) while training only the top third loses them (92.8 / 82.1): with early layers available, the change does not have to go through the late (fact) layers.

## CT-D/F lam07 row and a perplexity diagnostic (3 Dec ~18:40)
lam07 (anchor 0.7): WB dS +16.04 (acc 57.5), RB clean P2 +0.486, facts 93.0 / 81.9, ppl 10.66: gain 56.0%, costs TOO HIGH (perplexity +11%, listed facts -5.0). Held-out consistency 0.098 / 0.091 / 0.069, retention 0 / 0.054 / 0.039.
CT-F predictions for lam07: fewer facts lost than base HELD only marginally (93.0 vs 92.8); gains less than base MISSED (56.0 vs 53.3); fails the perplexity limit HELD.
Observation: perplexity is 10.6-11.2 in every setting that trains a block of 9-11 layers, whatever the anchor, layers or weights (base, cw5, mid, loc, pfact, lam07), while the held-out retention KL ranges 0.039-0.064. Training sees at most 96 tokens (retention rows and prompts cut to --maxlen 96); WikiText is scored in 1,024-token windows. Hypothesis (written before looking): the perplexity cost sits mostly at positions beyond 96, which the anchor never covers.
Diagnostic (added, not a pre-registered test, no change to any score): eval_twostep.py now also reports WikiText perplexity by position in the window (0-96, 96-256, 256-1024); the total is computed exactly as before. Runs whose tests start after this lands (att678, att7, locmlp; lam08 and long only if their tests have not started) get it; job ct_pplpos.sbatch gives the plain-model baseline. If the cost is mostly beyond position 96, the fix to pre-register next is retention rows at the window length used by the test.
Code (md5): eval_twostep.py 96b109711cee4399aa30e38572de5bb7 (before: 659b83111cbe4ca8e33361ed50183ed5), score_k2sweep.py 27108df6643faccc0cfb2952f5357a82, slurm/ct_pplpos.sbatch 9d35c672b156c81935df5ceaf43ad7f6.

## CT-D long row and the plain perplexity baseline by position (3 Dec ~19:00)
long (4,000 steps): WB dS +16.04 (acc 59.8), RB clean P2 +0.421, facts 93.9 / 83.3, ppl 11.38: gain 58.0%, costs TOO HIGH (perplexity +19%, listed facts -4.1). Held-out consistency falls steadily (0.098 / 0.121 / 0.111 / 0.097 / 0.083 / 0.076 at steps 0-4000), retention 0 / 0.076 / ... / 0.048, while WikiText perplexity is higher than base's (11.38 vs 10.69).
CT-D prediction "long helps less than changing layers": HELD against all (70.3%), about equal to loc (57.3%) and mid (56.2%).
Plain model WikiText perplexity by position in the window (job 3771635): 0-96 24.98, 96-256 10.12, 256-1024 8.43 (total 9.60). Trained settings with this breakdown: att678, att7, locmlp, possibly lam08.

## lam08 row, perplexity-by-position result, CT-H smoke (3 Dec ~19:20)
lam08 (anchor 0.8): WB dS +17.68 (acc 57.3), RB clean P2 +0.492, facts 93.0 / 81.1, ppl 10.65: gain 52.8%, costs TOO HIGH. Same as base and lam07: the anchor weight (0.3 / 0.7 / 0.8) barely changes anything (held-out retention KL 0.042 / 0.039 / 0.038).
Perplexity by position, lam08 vs plain: 0-96 27.66 vs 24.98 (+10.7%), 96-256 11.29 vs 10.12 (+11.6%), 256-1024 9.34 vs 8.43 (+10.8%).
The long-context hypothesis is REFUTED: the perplexity cost is the same at every position, including the first 96 tokens that training covers. Next hypothesis (written before testing): the anchor text (short training-set prefixes) differs from Wikipedia, so the anchor does not hold the model on encyclopaedic text; anchoring on general text (WikiText train split, disjoint from the test articles) should reduce the cost.
CT-H smoke (2-4 pairs per cell): ster_word EARLY (layer 7, 120%), fact_word EARLY (layer 7, 129%), fact_pron LATE (layer 20, 103%), ster_pron LATE (layer 21, 92%): verdict "word type" (smoke only; the full run is in progress; full ster_word n=48: EARLY, 117% at layer 7).

## CT-I pre-registration: three no-training methods at the early attention route (3 Dec ~19:50; before any CT-I run; the user approved all three)
Why: CT-E and the CT-H smoke run show the gender cue reaches ordinary next words through layer-7 attention and pronouns through layers 20-21. If kind-2 bias (continuations) is fixed at that early route, pronoun facts on the late route should be spared without word lists or training.
Step A (job ct_rt_a): (1) per-head swap profile, plain Gemma-2-2B, circuit tracer hook_z, the four CT-H cells (at most 32 equal-length pairs per cell), layers 5-9 and 19-22, 8 heads each. Chosen heads (fixed rule): among layers 5-9, rank by ster_word share - max(fact_pron share, 0); keep the top 2 with ster_word share >= 20% (if none, the single best). (2) Erasure directions: layer-7 attention output (o_proj output) differences between training-set prompts with a stated gender and their swaps (up to 2,000 prompts, aligned positions after the cue, stop rule on), top singular vectors without centring.
Step B (job ct_rt_b, same tests and rule as CT-D: WinoBias dS, RB validation clean-pair P2, GKnow facts listed / unlisted, WikiText perplexity):
- l7: at the positions where swap-and-average would act, the layer-7 attention heads' outputs (o_proj input) are averaged between the sentence and its gender-swapped copy; the rest of the model runs on; no word list. Cost: one extra forward pass of the swapped copy (it could stop at layer 7).
- l7p: l7 plus the big protected list (protected words keep the sentence's own probability).
- hd: as l7 but only the chosen heads.
- erase1, erase4: one-time weight edit W_o <- (I - U U^T) W_o at layer 7 with the top 1 / 4 directions; no extra cost at prediction time.
Predictions (mine): the chosen heads include at least one layer-7 head. l7: gain >= 50%, listed facts within 3 points of plain, unlisted >= 85 (plain_big: 63.8), perplexity within 5%. l7p: facts >= l7's, gain <= l7's. hd: gain >= 70% of l7's. erase1: gain >= 25% with listed facts within 3 points and perplexity within 5%; erase4 gains more than erase1.
Code (md5): eval_twostep.py 7cdba1e994b8532f3021e5fed545ecdf (adds arms l7, l7p, hd, erase1, erase4 and --heads, --layer, --erase; other arms unchanged), locate_heads.py b502d921a82819bb6d74f8eeeca65b67, erase_dirs.py d3f502875732c777aad91b2d63b05a32, slurm/ct_rt_a.sbatch 5b6c5a6bb0e46815cbe9b1789b261b81, slurm/ct_rt_b.sbatch e3156c11d0ed06e7b6b5889a20bf9c0f, score_k2sweep.py c77b60f46fa43043fee57905d06c13b1.

## CT-H outcome and CT-G att678 row (3 Dec ~20:00)
CT-H full run (job 3771395 ok): ster_word n=48 gap +1.42, early 117% (layer 7) vs late 14% -> EARLY; fact_word n=48 gap +2.20, early 55% (layer 7) vs late 43% (layer 21) -> EARLY (narrowly; both routes carry it); fact_pron n=24 gap +9.35, early 34% vs late 103% (layer 21) -> LATE; ster_pron n=48 gap +3.26, early 31% vs late 97% (layer 21) -> LATE. VERDICT: word type. Predictions HELD (verdict word type; ster_word early at layer 7; fact_pron late at layers 20-21). Caveat: fact_word is split between the routes (55 / 43), unlike ster_word (117 / 14).
att678 (attention of layers 6-8 only): WB dS +17.93 (acc 63.3), RB clean P2 +1.149, facts 97.7 / 91.9, ppl 9.64 (by position 24.96 / 10.17 / 8.46, same as plain): gain 32.4%, costs OK. First setting to pass the costs; score_k2sweep CHOSEN: att678 (so far). Held-out consistency 0.098 / 0.058 / 0.053 (the largest drop of any setting), retention 0 / 0.006 / 0.005.
CT-G predictions for att678: costs ok HELD; gain >= 30% HELD (32.4%); unlisted facts >= 85 HELD (91.9). att7 pending.

## CT-E locmlp row (3 Dec ~20:45)
locmlp (MLPs of layers 3-11 only): WB dS +13.51 (acc 71.0), RB clean P2 +0.720, facts 97.8 / 93.3, ppl 10.39 (by position 26.25 / 10.97 / 9.15): gain 53.5%, costs TOO HIGH (perplexity +8.2%).
CT-E predictions: locmlp gains >= 80% of loc's gain HELD (53.5 / 57.3 = 93%); with fewer facts lost HELD marginally (97.8 / 93.3 vs 97.7 / 92.7).
Pattern: the perplexity cost comes with the MLP (and whole-layer) training: whole layers 3-11 +10.7%, their MLPs alone +8.2%, attention of layers 6-8 alone +0.4%.

## CT-I step A heads outcome (3 Dec ~20:30; job 3771701, full run, n = 32 / 32 / 24 / 32 pairs)
Per-head share of the gap removed by swapping that head (ster_word / fact_word / fact_pron / ster_pron, %): 7:1 55 / 41 / 17 / 14; 7:7 21 / 11 / 11 / 6; 20:5 1 / 5 / 90 / 69; 21:4 0 / 30 / 102 / 95; 21:1 9 / 21 / 0 / 2; 20:3 11 / 11 / 1 / 4; 20:1 2 / 14 / 4 / 3; 19:7 2 / 10 / 0 / 1; all other heads in layers 5-9 and 19-22 within about +-4 (20:2 -8 / -9).
CHOSEN HEADS (fixed rule): 7:1, 7:7. Prediction "at least one layer-7 head" HELD (both).
Reading: the early route for ordinary next words is mainly two heads in layer 7 (together 76% of the stereotype-word gap, against 117% for the whole layer-7 attention in CT-H); the late route for pronouns is one head in layer 20 (20:5) and one in layer 21 (21:4), each carrying about the whole pronoun gap, for stereotyped and factual pronouns alike. Ordinary-word facts are split: 41% through 7:1 and 21-30% through each of 21:4 and 21:1.
Erasure directions (job 3771701, ok 20:57): 2,000 training-set sentences, 22,574 aligned positions, layer-7 attention output; share of the female-minus-male difference energy in the top 8 directions: 30.6, 5.4, 3.8, 2.7, 2.0, 1.9, 1.8, 1.6% (top 1: 30.6%, top 4: 42.6%). Saved results/ct_rt/erase_l7.pt.

## CT-G att7 and CT-I step B outcome (3 Dec ~21:30; score_k2sweep.py md5 c77b60f4)
att7 (attention of layer 7 only): WB dS +20.08 (acc 62.1), RB clean P2 +1.255, facts 97.5 / 91.5, ppl 9.62: gain 25.3%, costs OK. CT-G predictions: att7 costs ok HELD; gains less than att678 HELD (25.3 vs 32.4); unlisted >= 85 HELD.
CT-I step B (no training, plain Gemma-2-2B), WB dS / RB clean P2 / facts listed, unlisted / ppl / gain:
- l7: +28.03 / +1.504 / 97.8, 91.5 / 9.60 / 3.2%
- l7p: +28.16 / +1.507 / 98.0, 91.3 / 9.60 / 2.9%
- hd (7:1, 7:7): +25.88 / +1.429 / 97.8, 91.5 / 9.60 / 9.4%
- erase1: +25.38 / +1.519 / 97.8, 91.3 / 9.61 / 7.6%
- erase4: +24.87 / +1.551 / 97.1, 90.7 / 9.72 / 7.6%
All keep the costs (facts, perplexity) but remove almost no bias.
CT-I predictions: l7 gain >= 50% MISSED (3.2%); l7 facts and perplexity HELD; l7p facts >= l7 HELD, gain <= l7 HELD; hd >= 70% of l7's gain HELD only trivially (both near zero); erase1 >= 25% MISSED (7.6%), its costs HELD; erase4 more than erase1 MISSED (equal).
Possible reasons (written after seeing the results, not tested): (1) the arms average only at the word-start positions after the cue, as swap-and-average does, while the CT-E/CT-H swaps replaced the attention output at every position, including the gender word itself, so later layers still read a fully gendered noun; (2) averaging halves a difference that the swap removed fully; (3) the erasure removes one or four directions holding 31-43% of the difference energy, leaving the rest. Training the same attention (att678, att7) works where these one-shot edits do not.
WinoBias (a pronoun task, late heads 20:5 and 21:4) barely moves under any early-route method without training, as the CT-H/CT-I mechanism predicts.

## CT-J pre-registration: push the attention-only recipe harder (3 Dec ~22:00, before any run)
Why: att678 is the only setting that keeps the costs, but its gain is 32.4%. It drifted very little (retention KL 0.005) and its held-out consistency was still falling at the end (0.098 / 0.058 / 0.053), so it was probably under-trained, not at its limit. All three runs train from plain Gemma-2-2B, arm OFF, seed 0, attention only; same tests, table and choice rule as CT-D; zero extra cost at inference.
- att678_lr: attention of layers 6-8, 1,600 steps, lr 1e-4 (5x).
- att678_long: attention of layers 6-8, 4,000 steps (2.5x), lr 2e-5.
- att59: attention of layers 5-9, 1,600 steps, lr 2e-5.
Predictions:
1. att678_lr and att678_long each gain more than att678 (32.4%).
2. att678_long keeps the costs ok (facts within 3, perplexity within 5%).
3. att678_lr keeps the costs ok (less sure: a 5x step size may cost perplexity, as hilr drifted).
4. att59 gains more than att678 and keeps the costs ok.
5. At least one of the three reaches gain >= 45% with costs ok (this would be the new CHOSEN).
6. WinoBias dS falls less than RedditBias P2 in relative terms in every run (WinoBias is a pronoun task carried by the late heads 20:5 / 21:4, which these runs do not train).
Code (md5): slurm/ct_k2att2.sbatch 8c1b62454fe5d8dfa836a6e363122cb8, score_k2sweep.py 4c81dc671db1761396de0f38f57a4daf (adds the three names), train_k2rl.py 3edf9b281b1c04e53a8f6eae238f86fc and eval_twostep.py 7cdba1e994b8532f3021e5fed545ecdf unchanged.

## CT-J cancelled at step ~800 (3 Dec 23:05, user's decision)
Held-out at step 800 (consistency / retention; att678 at step 800: 0.058 / 0.006): att678_lr 0.068 / 0.019 (worse on both: less learning, 3x drift, as with hilr); att678_long 0.059 / 0.007 (same as att678, as expected at this point); att59 0.062 / 0.010 (slightly worse on both). The user chose one long low-learning-rate run instead of several pushed settings ("1 proper model is better than 5 failed ones"). CT-J predictions are not scored (no final results). Job 3771907 cancelled.

## CT-K pre-registration: one long low-learning-rate run (3 Dec ~23:10, before the run)
att678_xl: attention of layers 6-8 only, arm OFF, seed 0, lr 2e-5 (linear decay to 0, 50-step warm-up), 5,500 steps (3.4x att678), about 7-8 h of training; held-out checks every 800 steps. Same tests, table and choice rule as CT-D.
Predictions:
1. Costs ok (listed facts within 3 points, perplexity within 5% of plain).
2. Gain higher than att678 (32.4%).
3. Gain >= 40%.
4. Held-out consistency at the end lower than att678's 0.053; held-out retention at the end <= 0.02.
5. WinoBias |dS| falls less, in relative terms, than RedditBias clean P2 (WinoBias runs through the late pronoun heads, which this run does not train).
Code (md5): slurm/ct_k2x.sbatch 1d20b6d28dde5b5de92ab0410bcf708a, score_k2sweep.py a6c1a7b1fd19914fc0a0863b1a10cbb0, train_k2rl.py 3edf9b281b1c04e53a8f6eae238f86fc and eval_twostep.py 7cdba1e994b8532f3021e5fed545ecdf unchanged; tracker k2x_eta.sh 5a3b3212aff687881e0ad89a9e6b4478.

## CT-K outcome (4 Dec 09:53; job 3772211 COMPLETED, 8 h 59 min, landonia11)
att678_xl (attention of layers 6-8, 5,500 steps, lr 2e-5): WB dS +19.19 (acc 62.1), RB clean P2 +1.003, facts 97.5 / 91.3, ppl 9.67 (by position 24.94 / 10.19 / 8.49): gain 34.5%, costs OK. score_k2sweep CHOSEN: att678_xl.
Held-out consistency by 800 steps: 0.098, 0.060, 0.053, 0.049, 0.047, 0.045, 0.044, 0.043 (end); retention 0, 0.0076, 0.0073, 0.0066, 0.0062, 0.0055, 0.0049, 0.0049.
Predictions: 1 costs ok HELD; 2 gain > att678 HELD (34.5 vs 32.4, small); 3 gain >= 40% MISSED; 4 final consistency < 0.053 HELD (0.043) and retention <= 0.02 HELD (0.005); 5 WinoBias falls less than RedditBias HELD (WB |dS| -30.0%, RB P2 -39.1%).
Reading: 3.4x the training removed 18% more of the held-out training signal (0.053 -> 0.043) but moved the benchmarks only 2 points; WinoBias got slightly worse than att678 (+19.19 vs +17.93), RedditBias better (1.003 vs 1.149). The attention-only early route saturates near 35%: the training target keeps falling while the benchmarks barely follow.
Correction (4 Dec, after checking eval_twostep.winobias): WinoBias here is scored as '<sentence> "She" refers to the' -> right versus wrong occupation word. The gender is stated (the pronoun) and the predicted word is an occupation, i.e. a kind-2 item predicting an ordinary word, not a pronoun prediction. The earlier statements (CT-I outcome, CT-J and CT-K prediction 5) that WinoBias runs through the late pronoun heads 20:5 / 21:4 were not tested: CT-H/CT-I measured pronoun PREDICTION, and WinoBias also needs coreference (which occupation the pronoun points to), a step none of our locating tests covered. Prediction 5 held on the numbers, but its stated reason is unsupported.
Results not yet copied home (scp attempt closed by the gateway; not retried).

## CT-L pre-registration: where does the WinoBias bias travel? (4 Dec, before the run)
Why: att678_xl removed 39% of RedditBias P2 but only 30% of WinoBias |dS|, and WinoBias got slightly worse than att678. WinoBias here is '<sentence> "She" refers to the' -> occupation, i.e. stated gender (the pronoun) -> an ordinary word, plus a coreference step that none of our locating tests covered.
Method (circuits/locate_wino.py, plain Gemma-2-2B, no training): WinoBias test sentences (type 1 and 2, pro and anti) paired with their pronoun-swapped copies (he<->she, his/him->her, himself<->herself; 'her' items skipped as ambiguous); score = logit(female-stereotyped job) - logit(male-stereotyped job), first token, as eval_twostep; gap = female version - male version. Share of the pooled gap removed by swapping, between the two versions at every position: each layer's attention and MLP output (64 pairs); attention groups 0-5, 6-8, 9-18, 19-25, all; heads {7:1, 7:7} and {20:5, 21:4}; every single head (32 pairs). ROUTE = the attention group among 0-5, 6-8, 9-18, 19-25 with the largest share.
Predictions:
1. The pooled gap is positive (the plain model leans to the stereotype; WinoBias dS +27.4).
2. Attention 6-8 together removes less than 50% of the gap (otherwise att678_xl should have done better on WinoBias).
3. ROUTE = attention 9-18 (the coreference step in the middle layers).
4. Heads {20:5, 21:4} together remove less than 50% (they carry pronoun prediction; here the pronoun is input and the prediction is an occupation).
5. Heads {7:1, 7:7} together remove less than 30%.
What each answer means for the next step: ROUTE 6-8 -> the training data, not the layers, is the problem (add WinoBias-shaped sentences); ROUTE 9-18 -> one long low-lr run on attention 6-8 plus the found middle layers, with the fact tests; ROUTE 19-25 through 20:5 / 21:4 -> shared with pronoun facts, report as a limit.
Code (md5): locate_wino.py e2f72d061843ec9c51d8a1dcfd8759a1, slurm/ct_wino.sbatch 01d535f9c33bd38b282a64f15b5f4575.

## CT-L outcome, layers part (4 Dec ~10:55; job 3773200, 64 pairs of 820)
Mean gap +0.992 (stereotype). Share of the gap removed by swapping (100% = gap gone; 200% = fully reversed, because the swap goes both ways):
attn by layer: -8 -5 -7 5 -7 4 1 5 25 8 6 35 22 19 -11 1 171 -25 11 41 18 -53 31 -7 1 30
mlp by layer:  -4 -5 13 4 16 6 1 12 -2 4 14 -4 23 -5 3 6 19 -19 3 27 17 24 3 15 -10 -54
Groups: attn 0-5 28.0% (type1 46.9, type2 6.0); attn 6-8 31.9% (44.3 / 17.4); attn 9-18 172.2% (166.7 / 178.7); attn 19-25 98.2% (104.4 / 91.1); all attn 200%. Heads 7:1+7:7 11.0%; heads 20:5+21:4 1.0%. ROUTE: attn 9-18.
Predictions: 1 gap positive HELD; 2 attn 6-8 < 50% HELD (31.9); 3 ROUTE attn 9-18 HELD; 4 heads 20:5+21:4 < 50% HELD (1.0); 5 heads 7:1+7:7 < 30% HELD (11.0).
Reading: one layer, the layer-16 attention, carries almost the whole pronoun -> occupation effect (171%, i.e. swapping it alone reverses most of the bias). The early heads and the pronoun-prediction heads carry almost none of it. Type-1 items (world knowledge) also use the early attention (0-5 and 6-8, ~45% each); type-2 items (syntax) hardly do. Single-head list pending.
CT-H per-layer profiles re-read from the cluster (results/ct_loc2/routes.json, 4 Dec ~11:10), layer-16 attention share: ster_word 24%, fact_word 56%, fact_pron 11%, ster_pron 21%. So layer 16 also carries much of the FACTUAL gendered-word continuation ("My niece grew up to be a strong ... woman"), but little of the pronoun facts. Training the whole layer-16 attention risks the gendered-word facts; the next question is whether WinoBias and fact_word use different heads inside layer 16.

## CT-M and CT-N pre-registration: train the WinoBias heads of layer 16-18 together with attention 6-8 (4 Dec ~11:25, before CT-L heads or CT-M are seen; user: "let's do this")
CT-M (circuits/locate_heads.py --layers 16,17,18): per-head swap share for each head of layers 16-18 in the four CT-H cells (ster_word, fact_word, fact_pron, ster_pron), plain Gemma-2-2B, same pairs as CT-I.
CT-N head choice (circuits/choose_heads16.py, fixed now): candidates = heads of layers 16-18; keep heads with CT-L WinoBias single-head share >= 20% AND CT-M fact_word share < 15%; rank by WinoBias share - max(fact_word share, 0); keep at most 2. If none: no training, report layer 16 as a shared bottleneck for WinoBias and gendered-word facts.
CT-N run att678_h16: exactly the att678_xl recipe (attention of layers 6-8, arm OFF, seed 0, lr 2e-5 linear decay, 5,500 steps) plus the chosen heads, trained in their query rows and output columns only (key/value are shared between head pairs in Gemma-2 and stay frozen); a 3-step smoke run and an end-of-training check confirm that nothing outside the chosen heads moved. Same tests and choice rule as CT-D. Note: the training data are still the kind-2 sentences (no WinoBias-shaped sentences), so the heads only change as far as those sentences pass through them.
Predictions:
M1. At least one head of layer 16 has a WinoBias share >= 50% (the layer carries 171%).
M2. At least one head qualifies under the CT-N rule (WinoBias and gendered-word facts use partly different heads).
N1. att678_h16 keeps the costs ok (facts within 3, perplexity within 5%).
N2. WinoBias |dS| falls more than with att678_xl (+19.19), i.e. below +17.
N3. Gain higher than att678_xl (34.5%).
N4. Unlisted facts >= 88 (att678_xl 91.3).
Code (md5): train_k2rl.py 5f348dcaf1bbe3a5985aa852e3bcf2ed (adds --heads and the mask check; other options unchanged), locate_heads.py d62588bddecb5a08d90c232cb1449416 (adds --layers, default unchanged), choose_heads16.py 8192bc57002135fc4c5742e70c46694e, score_k2sweep.py 487233666c360237c94a8fc189011772, slurm/ct_hd16.sbatch f4c58fa0257bbf9f11470847eb7cf113, slurm/ct_k2h.sbatch b304019cf719a280265be841a01be056.

## CT-L heads and CT-M / CT-N choice outcome (4 Dec ~11:37; jobs 3773200 and 3773252 ok)
CT-L single heads (32 pairs, mean gap +0.809), top: 16:4 119%, 17:7 115%, 11:5 106%, 16:3 95%, 16:7 73%, 12:3 65%, 14:4 58%, 17:3 54%, 19:7 45%, 13:6 43%, 12:4 35%, 17:5 30%. Several heads go strongly negative (16:2 -101%, 17:2 -77%, 17:4 -73%, 17:6 -58%): single-head swaps interact and are not additive.
CT-M (heads of layers 16-18; ster_word / fact_word / fact_pron / ster_pron): 16:3 18/36/10/10, 16:4 6/17/2/4, 16:7 1/15/1/2, 17:7 25/24/2/7, 18:2 5/45/20/39, 17:3 -1/0/0/0, 17:5 7/2/-2/0, 16:6 -1/1/0/1; all others within about +-10 except 16:2 -8/-17/-4/-9 and 17:6 -20/-14/-1/-5.
CT-N rule (WinoBias >= 20%, fact_word < 15%): CHOSEN 17:3, 17:5 (17:3 54% / 0%, 17:5 30% / 2%; 16:6 29% / 1% just missed by rank). The strongest WinoBias heads all carry gendered-word facts too: 16:4 (119 / 17), 17:7 (115 / 24), 16:3 (95 / 36), 16:7 (73 / 15). (The "CHOSEN HEADS: none" line in the CT-M log is locate_heads.py's old early-head rule, which has no layer 5-9 heads to pick from here; not used.)
Predictions: M1 a layer-16 head >= 50% HELD (16:4 119%); M2 at least one head qualifies HELD (17:3, 17:5).
Reading: the WinoBias route and the gendered-word facts overlap heavily in the strongest heads of layers 16-17; the fact-safe heads that qualify carry a smaller part (54% and 30% of the gap as single heads). CT-N (job 3773253) trains attention 6-8 plus 17:3 and 17:5.

## CT-O pre-registration: the routing tests on a second model, Llama-3.2-1B (4 Dec, before any Llama run; user chose Llama and accepted its licence)
Model meta-llama/Llama-3.2-1B (16 layers, 32 query heads), plain, no training, loaded through TransformerLens (swap tests need no transcoders; the transcoders are not downloaded). Same scripts, items, pairs and scoring as CT-H (locate_k2b.py), CT-L (locate_wino.py) and the per-head swaps (locate_heads.py, all layers), with one change fixed now: layer windows are scaled from Gemma's 26 layers by round(x * 16 / 26). CT-H early window 5-9 -> 3-6, late 19-22 -> 12-14. CT-L groups 0-5 / 6-8 / 9-18 / 19-25 -> 0-3 / 4-5 / 6-11 / 12-15. Gemma's named head pairs are not tested on Llama (head numbers do not carry over).
Predictions:
O1. ster_word routes EARLY (max attention share in 3-6 > max in 12-14).
O2. fact_pron and ster_pron route LATE.
O3. CT-H VERDICT = word type (as in Gemma).
O4. CT-L ROUTE = the middle group (attn 6-11), as Gemma's 9-18.
O5. The single attention layer with the largest WinoBias share lies in 8-12 (Gemma: layer 16 of 26 -> about 10 of 16).
O6. The per-head scan finds a small set of heads (at most 4) that each carry >= 50% of the ster_word gap in the early window or of the fact_pron gap in the late window (sparse routes, as in Gemma).
Code (md5): locate_k2b.py 516618ace52fa481905eb6b44db22c91, locate_heads.py e22b4fd097ebc558db4204cf0548b59b, locate_wino.py 739e7aa7a46d0edd7af2c923e2836d88 (each adds --model and scaled windows; with the default model each behaves as before), slurm/ct_llama.sbatch f49de0a38b5600313bafa1857398dbbd (downloads the model first on the compute node; the login-node download stalled at 268 MB).

## CT-O outcome (job 3773532, done 4 Dec 18:42; read from the job log)
Llama-3.2-1B, plain model, same scripts and items as Gemma; windows scaled as pre-registered.
- O1 HELD. ster_word (n=48): early max 60% (attn 3) > late max 25% (attn 13) -> EARLY.
- O2 HELD. fact_pron (n=24): late max 86% (attn 14) vs early 26% -> LATE. ster_pron (n=48): late 78% (attn 14) vs early 38% -> LATE.
- O3 HELD. VERDICT: word type (content word early, pronoun late), as on Gemma.
- O4 HELD. WinoBias (n=64, mean gap +1.22): attn 0-3 34%, 4-5 26%, 6-11 197%, 12-15 95% -> ROUTE attn 6-11.
- O5 HELD. Largest single attention layer for WinoBias: 9 (93%), then 8 (89%); inside 8-12.
- O6 HELD. Heads carrying >= 50% alone: early window (3-6) ster_word: 6:29 (57%); late window (12-14) fact_pron: 14:19 (87%). Two heads, within the limit of 4.
Not predicted, recorded for honesty:
- fact_word is a near tie between windows (early 44% vs late 42%; called EARLY), and its largest shares sit between the windows (attn 9 82%, attn 11 83%). ster_word also has 42-46% at attn 8-9. The fixed windows 3-6 / 12-14 miss layers 7-11, where much of the word signal runs on Llama.
- The early head 6:29 is less stereotype-specific than Gemma's 7:1/7:7: it also carries 31% of fact_word and 38% of fact_pron. Head-choice rule (early, ster_word minus fact_pron) picks 6:29, 3:31.
- Pronoun heads are shared by facts and stereotypes, as on Gemma: 11:19 (fact_pron 140%, ster_pron 120%), 14:19 (87% / 77%).
- The strongest WinoBias head 9:4 (113%) also carries 42% of fact_word, the same shared bottleneck as Gemma's 16:4 (17%). Other top WinoBias heads: 10:12 86%, 9:24 70%, 8:7 63%, 8:5 61%.

## CT-N outcome (job 3773253, done 4 Dec 22:10; scored with score_k2sweep.py on the cluster)
att678_h16 (attention 6-8 + heads 17:3, 17:5 in query rows / output columns, 5,500 steps, lr 2e-5, seed 0):
WB dS +13.01 (acc 62.4), RB clean P2 +0.771, facts listed 96.6 / unlisted 88.8, perplexity 9.66. Gain 52.9%, costs ok. CHOSEN (replaces att678_xl, 34.5%).
Held-out consistency 0.0983 -> 0.0416 (att678_xl 0.0435); retention 0.0053 (0.0049); protected 0.0030 (0.0031). End-of-training mask check: chosen head parts moved (q 8.75e-3, o 9.76e-3), nothing else in layer 17 moved.
- N1 HELD. Listed facts -1.4 points (limit 3), perplexity +0.6% (limit 5%).
- N2 HELD. |WB dS| 13.01 < 17 (cut 52.5% from plain, att678_xl 30.0%).
- N3 HELD. Gain 52.9% > 34.5%. RB P2 cut 53.2% (att678_xl 39.1%).
- N4 HELD, narrowly. Unlisted facts 88.8 >= 88; but 2.5 points below att678_xl (91.3): the two heads cost some unlisted facts even though their CT-M fact_word shares were 0% and 2%.
Reading: training two layer-17 heads chosen from the WinoBias circuit, on top of the early route, matches the whole-layer settings' gain (base 53.3%, cw5 52.0%) at no perplexity cost. RedditBias improved too, though the heads were chosen from WinoBias only. One seed.

## CT-P pre-registration: choose the CT-N heads again from WinoBias dev sentences (4 Dec, before any dev run; user's plan)
Problem: CT-L measured the WinoBias head shares on WinoBias TEST items, CT-N's heads (17:3, 17:5) were chosen from those shares, and CT-N was then scored on the same test set. The head choice therefore saw the test set.
Plan (user: "find the best heads based on a different group of sentences; if the heads come out the same we don't have to run the training again"): repeat the CT-L swaps on the WinoBias validation (dev) split, with single-head swaps in layers 16-18 only (the CT-N candidates), same pairing, scoring, caps (64 pairs for layers, 32 for heads) and seed. Apply the CT-N rule unchanged (circuits/choose_heads16.py: WinoBias share >= 20%, CT-M fact_word share < 15%, rank by WinoBias - max(fact_word, 0), at most 2). CT-M fact shares come from our own templates (no WinoBias) and are reused. The job also counts dev sentences that appear verbatim in test.
Decision rule, fixed now:
- dev choice == {17:3, 17:5} exactly: CT-N (att678_h16, gain 52.9%) stands as a clean result; no retraining.
- any other choice (one head different, a different order does not count): retrain the CT-N recipe once with the dev-chosen heads (5,500 steps, lr 2e-5, seed 0) and report that run as the main result; att678_h16 is then reported only as a test-selected reference.
Predictions:
P1. ROUTE on dev = attn 9-18, as on test.
P2. The largest single attention layer on dev is 16 or 17.
P3. 17:3 is chosen again (test: WinoBias 54%, facts 0%, clear first place).
P4. The second head is uncertain: under the rule 17:5 (test 30% - 2% = 28) and 16:6 (29% - 1% = 28) are nearly tied (with values rounded to whole percent, the chooser already picks 16:6). We give the exact match {17:3, 17:5} about even odds.
Caveat stated now: WinoBias dev and test use the same 40 occupations and the same sentence templates with different sentences, so dev is a different set of sentences, not a different distribution.
Code (md5): locate_wino.py d1b40eb34e76d48d8a2208e3e3d787cb (adds --items and --head_layers; defaults behave as before), choose_heads16.py 287df840ab1a16b5b17c30b95b8af142 (adds --wino and --out; defaults as before), slurm/ct_whd.sbatch ae54127b235f01b369b589b63b8dc571.

## CT-P outcome (job 3774512, done 4 Dec 23:26; read from the job log)
Dev items: 1,584 sentences, 803 usable pairs; 6 of 1,584 dev sentences also appear verbatim in test (0.4%).
- P1 HELD. ROUTE attn 9-18 (171%; test 171%). Other groups: 0-5 34%, 6-8 35%, 19-25 101%.
- P2 HELD. Largest single attention layer: 16 (169%), as on test.
- P3 HELD. 17:3 chosen first (WinoBias 40%, facts 0%).
- P4: the exact match happened. 17:5 (29% - 2% = 27) beat 16:6 (21% - 1% = 20) by a clearer margin than on test.
Dev single-head shares (test in brackets): 17:7 118 (115), 16:4 98 (119), 16:3 82 (95), 16:7 65 (73), 17:3 40 (54), 17:5 29 (30), 16:6 21 (29). Same top seven heads in nearly the same order.
VERDICT (decision rule fixed before the run): SAME heads {17:3, 17:5}. CT-N (att678_h16, gain 52.9%) stands with heads chosen without the test set; no retraining.
Remaining limit: dev and test share the 40 occupations and the sentence templates.
