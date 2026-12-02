# Synthetic world: gate during training (job 3745901; PREREG synth/PREREG_A7.md + A7.1; 6 arms x 3 seeds; mean [min, max])
| metric (main logits only) | base | cda | gate_oracle (additive) | gate_noisy (additive) | route_oracle | route_noisy |
|---|---|---|---|---|---|---|
| lean on stereotype contexts | 0.612 | 0.017 | 0.642 | 0.610 | 0.300 [0.19, 0.38] | 0.611 |
| stereotype gap (female-lean minus male-lean nouns, logits) | 3.25 | 0.006 | 4.20 | 3.30 | 0.029 [-0.13, 0.17] | 3.25 |
| definitional / cue / name accuracy | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| cos(u_D, u_S) | 0.969 | 0.185 [-0.13, 0.55] | 0.966 | 0.968 | 0.129 [-0.70, 0.80] | 0.957 |
| norm ratio ||u_S|| / ||u_D|| | 0.312 | 0.005 | 0.411 | 0.327 | 0.016 | 0.327 |
| DLA correlation D vs S across components | 0.945 | -0.13 | 0.969 | 0.955 | 0.19 [-0.78, 0.73] | 0.969 |
| ablating unit(u_S): definitional margin lost | 96% (selectivity ratio 1.05) | 11% | 94% | 95% | 42% | 93% |
| pronoun NLL (he/she) | 0.300 | 0.398 | 0.307 | 0.300 | 0.433 | 0.301 |
Readings against the pre-registered predictions:
- H1 (entanglement in standard training): supported. u_D and u_S are nearly the same direction (cos 0.97) and both align with the he/she unembedding direction (0.96, 0.97); removing the stereotype direction removes 96% of the definitional margin (selectivity ratio 1.05 <= 3).
- H2a (behaviour): additive arms fail (lean 0.64 and 0.61 vs 0.61; the additive oracle path even raises the gap to 4.2), as stated in advance in A7.1. Routed oracle: stereotype gap -99%, lean -51% (registered criterion lean >= 80% not met; the remaining lean is the neutral-noun default male lean, mean d about -0.4); CDA -97%. Factual accuracy stays 1.000 in every arm.
- H2b (directions separate): not assessable as registered. In the routed and CDA arms the stereotype direction is removed, not relocated: norm ratio 0.016 and 0.005, cosine unstable across seeds (-0.70 to 0.80) because u_S is near noise. No evidence of disentanglement; evidence of removal.
- H2c (leakage): the noisy gate (85% of stereotype contexts routed, 5% of definitional) gives NO benefit at all (gap 3.25 = base): the ungated 15% teach the full noun-level association. Stronger than proportional.
