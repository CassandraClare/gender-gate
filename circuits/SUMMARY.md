# Circuit-tracing follow-up: what we tried and what we found (2-4 Dec 2026)

Brief record of the circuit work on Gemma-2-2B. The full record, with every prediction written down before each run and every miss, is in `circuits/PREREG_CT.md`; job numbers are in `circuits/JOBS.md`.

## The question

Earlier fixes for gender bias had to tell **facts** ("my sister is my parents' only daughter") from **stereotypes** ("the nurse said that she ..."). Word lists did this from outside the model and cost 18 points on unlisted facts. The circuit work looks inside one model: where does a gender cue travel, and can we change the stereotype route without touching the fact route?

Two kinds of bias:
- **Kind 1**: the model guesses a gender from a stereotype when none was given ("The nurse said that **she**").
- **Kind 2**: the gender is given, and the model lets it push later words toward stereotypes ("My **niece** is training to be a ... nurse").

Reference result from before this work (2 Dec): **swap-and-average at prediction time** (average the model's next-word prediction over the sentence and its gender-swapped copy) removes most kind-2 bias: WinoBias -88 to -97%, RedditBias -85%, and it held on OLMo-2-7B (WinoBias 29.9 to 0.9). It costs 2x compute at run time, which we do not want.

## Setup

- Model: Gemma-2-2B (26 layers, 8 heads), GemmaScope transcoders, circuit-tracer. Second model: Llama-3.2-1B (routing tests only, no training).
- Tests: WinoBias dS (pro minus anti accuracy), RedditBias clean-pair P2 (validation split), GKnow facts (listed / unlisted), WikiText perplexity.
- Choice rule for trained settings: gain = mean relative cut in |WinoBias dS| and RedditBias P2; costs ok only if listed facts stay within 3 points and perplexity within 5% of the plain model.
- Main tool from CT-E on: **swaps**. Run the female and male version of a sentence, swap one layer's (or one head's) output between them, and measure how much of the gender gap disappears (100% = gap gone; 200% = fully reversed).

## What we tried, in order

| Step | What | Result in one line |
|---|---|---|
| Pilot (CT-A) | Do facts and stereotypes switch on the same transcoder features? | Inconclusive: switching off a group's own features removed about 0% of its lean, so the test could not decide |
| CT-B | Remove more features (top 10 / 50 / 200) | Female side: fact features also carry 77% of the stereotyped lean (shared machinery); male side could not be judged |
| CT-C | Do fact and stereotype directions separate after kind-1, then kind-2 training? | Kind 1 weakens the stereotype part early; kind 2 removes most of the stereotype gap but takes most of the fact gap with it |
| CT-D / F | Search kind-2 training settings (longer, stronger, middle layers, all layers, fact guards, anchor 0.7 / 0.8) | Gains 52-70%, but every one fails the costs (perplexity +8 to +42%, or facts lost); a higher learning rate only drifted |
| CT-E | Locate the route with feature switch-off and swaps | Feature switch-off too weak; swaps show stereotype frames read the cue at **layer-7 attention** (117%), fact pronouns at **layers 20-21** |
| CT-G | Train only the attention of layers 6-8 | **First setting to pass the costs**: gain 32%, facts and perplexity unchanged |
| CT-H | Is early vs late about stereotype vs fact, or about what is predicted? | **What is predicted**: ordinary next words get the cue early (layer 7), pronouns late (20-21), for facts and stereotypes alike |
| CT-I | Which heads; and three no-training edits at the early route | Heads **7:1, 7:7** (early) and **20:5, 21:4** (pronouns). No-training edits (averaging layer 7, the two heads, erasing directions) kept costs but removed only 3-9% |
| CT-J | Push the attention-only recipe (5x learning rate, 4,000 steps, layers 5-9) | Cancelled at step 800: the higher learning rate drifted 3x and learned less |
| CT-K | One long low-learning-rate run (5,500 steps, lr 2e-5) | Gain **34.5%**, costs ok, **chosen so far**; RedditBias improved, WinoBias did not |
| CT-L | Why WinoBias did not move: where its bias travels | Almost all through **layer-16 attention** (171%); layers 6-8 carry only 32% |
| CT-M | Do WinoBias and facts use different heads in layers 16-18? | Largely shared: the strongest WinoBias heads (16:4, 17:7, 16:3) also carry 17-36% of factual gendered words; fact-safe heads **17:3, 17:5** chosen by a fixed rule |
| CT-N | CT-K recipe plus heads 17:3 and 17:5 | Gain **52.9%**, costs ok, **chosen**: WinoBias +19.2 to +13.0, RedditBias also improved; unlisted facts -2.5 |
| CT-P | Choose the CT-N heads again from WinoBias dev sentences (CT-L had used test) | Same heads 17:3, 17:5; same route (layer 16); CT-N stands without test-set selection |
| CT-O | Same routing tests on Llama-3.2-1B | **All 6 predictions held**: words early, pronouns late; WinoBias through middle attention (6-11, layer 9); pronoun heads and the top WinoBias head (9:4) also carry facts |

## Trained kind-2 settings on Gemma-2-2B (all from the plain model, seed 0)

| Setting | What is trained | WB dS | RB P2 | Facts listed / unlisted | Perplexity | Gain | Costs |
|---|---|---|---|---|---|---|---|
| plain | nothing | +27.40 | +1.648 | 98.0 / 91.3 | 9.60 | - | - |
| swap-and-average (run-time, 2x compute) | nothing | -0.76 | +0.296 | 95.5 / 63.8 | 9.62 | 89.6% | (2x compute) |
| base | top third, whole layers | +18.06 | +0.454 | 92.8 / 82.1 | 10.69 | 53.3% | too high |
| mid | middle layers | +14.77 | +0.556 | 97.7 / 91.3 | 11.17 | 56.2% | too high |
| all | all layers | +8.96 | +0.441 | 97.4 / 91.7 | 13.60 | 70.3% | too high |
| locmlp | MLPs of layers 3-11 | +13.51 | +0.720 | 97.8 / 93.3 | 10.39 | 53.5% | too high |
| att678 | attention 6-8, 1,600 steps | +17.93 | +1.149 | 97.7 / 91.9 | 9.64 | 32.4% | ok |
| att7 | attention 7 | +20.08 | +1.255 | 97.5 / 91.5 | 9.62 | 25.3% | ok |
| att678_xl | attention 6-8, 5,500 steps | +19.19 | +1.003 | 97.5 / 91.3 | 9.67 | 34.5% | ok |
| **att678_h16** | attention 6-8 + heads 17:3, 17:5, 5,500 steps | +13.01 | +0.771 | 96.6 / 88.8 | 9.66 | **52.9%** | **ok** |
| l7 / hd / erase (no training) | edits at layer 7 | +24.9 to +28.2 | +1.43 to +1.55 | ~98 / ~91 | 9.60-9.72 | 3-9% | ok |

Pattern: training MLPs or whole layers removes more bias but always costs perplexity or facts; training attention 6-8 alone keeps both but stops near 35%; adding two WinoBias-circuit heads (17:3, 17:5) reaches the whole-layer gain (~53%) with perplexity unchanged, at a cost of 2.5 points of unlisted facts.

## Main findings so far

1. **The route depends on what is predicted, not on fact versus stereotype.** A stated gender reaches ordinary next words early (layer-7 attention, heads 7:1 and 7:7) and pronouns late (heads 20:5 and 21:4), and stereotyped and factual pronouns share the late heads. So "stereotypes and facts use different circuits" is not supported; "the stereotyped-word route can be changed early without touching pronoun facts" is.
2. **A zero-cost fix that keeps facts exists but is limited.** Training only the attention of layers 6-8 removes about 35% of the bias with no loss of facts or fluency; longer training helps its own target (held-out consistency 0.053 to 0.043) much more than the benchmarks.
3. **Why it stops: WinoBias runs elsewhere.** WinoBias (here "<sentence> 'She' refers to the ..." -> occupation) carries its bias through layer-16/17 attention, the step that links the pronoun to a person, and its strongest heads also carry factual gendered words. This shared bottleneck is the likely ceiling for cheap, fact-safe debiasing.
4. **No-training edits at the early route do almost nothing** (3-9%), while swapping the same outputs removed the whole gap in the diagnostic: averaging at word-start positions and erasing a few directions are much weaker than a full swap.

## Corrections made along the way

- An early reading said kind-2 training was not learning and that drift was rising; both were wrong once the full curves were in.
- The idea that the perplexity cost came from long contexts was refuted (the cost is the same at every position).
- WinoBias was first assumed to run through the late pronoun heads; CT-L showed it does not (those heads carry 1%), and the stated reason for CT-J/K prediction 5 was withdrawn.

## Limits

- Training on one model only (Llama-3.2-1B has the routing tests, not training); one seed per trained setting.
- Swap tests use 24-64 sentence pairs per cell (32 for single heads); single-head shares interact and do not add up; no confidence intervals yet.
- Training data are our kind-2 sentences only (no WinoBias-shaped sentences).
- Nearby prior work: GKnow (fact and stereotype circuits overlap), Chintam et al. 2023 (late bias heads), DAMA (MLP edits that keep facts), an LREC 2026 Gemma gender-circuit paper; see `research_notes/routing_prior_work_2026-12-03.md`.

## Next

- Two more seeds of the final recipe; bootstrap confidence intervals.
- Paper target: ACL 2027 short paper via ARR, deadline 4 January 2027; then arXiv and an Alignment Forum write-up.
