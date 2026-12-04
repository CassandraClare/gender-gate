# Cluster jobs, circuit-tracing work (3 Dec 2026)

| Job | Step | What it does | Log file(s) on hastings (~/gender-gate) | Expected length | When done, run |
|---|---|---|---|---|---|
| 3770209 | CT-C | Train Gemma kind 1 (K1), trace; train kind 2 on top (K12, pre-registered recipe), trace; trace plain; score | `ct-c_3770209.out` | started 08:52, about 4 h | scored automatically at the end (`results/ct_c/ctc_scores.json`) |
| 3770259 | CT-D | Kind-2 settings search, 8 tasks (0 plain_off, 1 plain_big, 2 base, 3 long, 4 hilr, 5 cw5, 6 mid, 7 all), 4 at a time | `ct-k2s_3770259_0.out` ... `ct-k2s_3770259_7.out` | about 5-6 h in total | `python3 circuits/score_k2sweep.py` (after 3770261 too) |
| 3770261 | CT-E | Locate stereotype layers with the circuit tracer, then train kind 2 only there (loc, locmlp) | `ct-loc_3770261.out` | about 4 h | same scorer as CT-D |
| 3771062 | CT-F | Fact-guarding kind-2 settings, 3 tasks (0 pfact, 1 lam07, 2 lam08), 30 GB each | `ct-k2f_3771062_0.out` ... `_2.out` | about 2.5-3 h each | same scorer as CT-D |
| 3771290 | CT-G | Attention-only kind-2 training, 2 tasks (0 att678 = attention of layers 6-8, 1 att7 = attention of layer 7), 30 GB each | `ct-k2a_3771290_0.out`, `_1.out` | about 2.5 h each | same scorer as CT-D |
| 3771395 | CT-H | 2 x 2 routing test (stereotype / fact x ordinary word / pronoun), attention and MLP swaps, plain Gemma, no training | `ct-loc2_3771395.out` | about 20 min once started | prints VERDICT; results/ct_loc2/routes.json |
| 3771635 | CT-D note | Plain-model WikiText perplexity by position in the window (baseline for the perplexity diagnostic) | `ct-ppl_3771635.out` | about 10 min | read by score_k2sweep.py (plain_ppl.json) |
| 3771701 | CT-I A | Per-head swap profile -> chosen heads (results/ct_heads/heads.json); erasure directions at layer 7 (results/ct_rt/erase_l7.pt) | `ct-rta_3771701.out` | about 1 h | prints CHOSEN HEADS and direction shares |
| 3771702 | CT-I B | No-training methods, 5 tasks (0 l7, 1 l7p, 2 hd, 3 erase1, 4 erase4); waits for 3771701 | `ct-rtb_3771702_0.out` ... `_4.out` | about 30-40 min each | `python3 circuits/score_k2sweep.py` |
| 3771907 | CT-J | Attention-only kind 2 pushed harder, 3 tasks (0 att678_lr = lr 1e-4, 1 att678_long = 4,000 steps, 2 att59 = attention of layers 5-9), 30 GB each | `ct-k2b_3771907_0.out` ... `_2.out` | CANCELLED 23:05 at step ~800 (user chose one long run, CT-K) | same scorer as CT-D; live: `watch -n 60 bash circuits/k2b_eta.sh` |
| 3772211 | CT-K | One long low-lr run: attention of layers 6-8, 5,500 steps, lr 2e-5 (att678_xl), 30 GB | `ct-k2x_3772211.out` | DONE 4 Dec 08:28 (8 h 59 min): gain 34.5%, costs ok, CHOSEN | same scorer as CT-D; live: `watch -n 60 bash circuits/k2x_eta.sh 3772211` |
| 3773200 | CT-L | WinoBias circuit test on plain Gemma: layer, group and head swaps (pronoun -> occupation); ROUTE line | `ct-wino_3773200.out` | about 30-40 min once started | prints ROUTE and top heads; results/ct_wino/wino_routes.json |
| 3773252 | CT-M | Per-head swaps in layers 16-18 on the four CT-H cells; then CT-N head choice (waits for CT-L results) | `ct-hd16_3773252.out` | about 20-30 min | prints CHOSEN HEADS (CT-N); results/ct_heads16/chosen.txt |
| 3773253 | CT-N | att678_xl recipe + chosen layer 16-18 heads (att678_h16), 5,500 steps lr 2e-5; starts after 3773252 succeeds; exits without training if no head qualifies | `ct-k2h_3773253.out` | about 9 h | same scorer as CT-D |
| 3773532 | CT-O | Llama-3.2-1B routing tests (2x2 cells, WinoBias, per-head scan); downloads the model on the compute node first | `ct-llama_3773532.out` | about 2-3 h once started | results/ct_llama/{loc2,wino,heads} |

Check all at once: `squeue -u s3012810` and `grep -h "== done\|FAILED" ct-c_3770209.out ct-k2s_3770259_*.out ct-loc_3770261.out ct-k2f_3771062_*.out ct-k2a_3771290_*.out`

Earlier, finished: 3767949, 3767993 (pilot, failed: offline loading), 3768034 (pilot, ok), 3768203, 3768215 (CT-B, cancelled/crashed), 3768230 (CT-B, replaced), 3768243 (CT-B, ok).

Next after all three: pick the kind-2 setting (CT-D rule), train it on top of K1 and trace (K12*); fix the C5 measure from resid_last.pt (amendment CT-C-A1); copy results home with md5 checks; delete only this work's files on the cluster by exact path.

Note 3 Dec ~13:20: tasks 3-7 of 3770259 and job 3770261 had their memory request lowered from 64 GB to 30 GB while pending (`scontrol update ... MinMemoryNode=30720`).
Progress of every task: see the loop command in the chat of 3 Dec (latest `step` / `held-out` line of each log).
3 Dec ~14:40: task 4 of 3770259 (hilr) cancelled at the user's request (drifting, moving away from the target).
