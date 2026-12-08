**Round 2: no cheap baseline makes the correction sparser. One weak lead at early layers.**

Exploratory, no pre-registered rule. Script: `wrangle.py`. Layers 2, 5, 8, 11, positions 8–127, 200 eval passages.

## Question

Round 1 showed `x_t - x_{t-1}` is bigger than `x_t - mu`. So: is there any cheap baseline `b_t` for which `x_t - b_t` is small or sparse? Every baseline is scored on one scale:

`explained_state(k) = 1 - ||x_t - (b_t + topk(x_t - b_t))||^2 / ||x_t - mu||^2`

k = 0 is the baseline alone. K is exact (no grid). "OMP" is the oracle on the SAE decoder dictionary (1,000 sampled vectors, k ≤ 64). Each baseline gets its best scalar scale, fitted on the PCA split.

## Median K@0.8, OMP oracle on the SAE dictionary

| Baseline | L2 | L5 | L8 | L11 |
|---|---|---|---|---|
| mean (plain state) | 1 | 4 | 9 | 16 |
| previous state, raw (round 1 hypothesis) | 2 | 9 | 19 | 31 |
| previous state, scaled | 1 | 4 | 7 | 12 |
| running mean of passage | 1 | 4 | 9 | 14 |
| position mean | 1 | 4 | 10 | 17 |
| token lookup (`[BOS, token]` state) | 2 | 5 | 11 | 16 |
| token lookup + running mean of misses | 2 | 6 | 11 | 16 |

## Share of state energy left after the baseline alone (k = 0)

| Baseline | L2 | L5 | L8 | L11 |
|---|---|---|---|---|
| previous state, raw | 1.58 | 1.42 | 1.28 | 1.26 |
| previous state, scaled | 0.95 | 0.92 | 0.87 | 0.86 |
| running mean of passage | 0.97 | 0.97 | 0.95 | 0.91 |
| token lookup | 0.67 | 0.76 | 0.83 | 0.93 |
| token lookup + running mean of misses | 0.49 | 0.65 | 0.74 | 0.81 |

![baselines](plots/wrangle_baselines.png)

## What it says

- The raw previous state is the worst baseline tested. It doubles K against the plain mean at every layer.
- The best cheap baseline (previous state scaled by 0.2–0.4) saves 0 entries at layers 2 and 5, 2 of 9 at layer 8, 4 of 16 at layer 11. That is the whole gain.
- Baselines that remove energy do not reduce K. Token lookup plus running mean removes half the energy at layer 2 and a fifth at layer 11, yet K is the same or worse. They subtract a diffuse component and leave the few large dictionary directions, which is what K counts.
- In the PCA basis the token lookup does help early: K@0.8 falls from 103 to 21 at layer 2, from 151 to 94 at layer 5, and fades after (172 to 131 at layer 8).

## Weak lead

A ridge map from [token lookup, running mean, previous state] leaves only 10% of state energy at layer 2 (K = 0 at 0.8), 35% at layer 5, 59% at layer 8. It is dense, so not cheap as built. But if most of it comes from the token-lookup input, a linear map of a lookup is itself a lookup table. Not separated here. It overfits badly at layer 11 (98% left; 12,000 fit vectors for a 2,304-input map), so treat the deeper numbers as rough.

## Reading

The sparsity found in round 1 is a property of the SAE dictionary applied to any residual vector. Nothing tried here makes "what changed" cheaper to describe than "what is". The delta idea, on the residual stream of GPT-2 small, has no signal beyond a 20–25% saving at late layers.

## Limits

- Same as `REPORT.md`: existence only, GPT-2 small, residual stream only.
- OMP is an oracle; the real SAE encoder does worse and costs a 768 by 24,576 multiply.
- The token lookup uses position 1 with no position correction beyond the scalar fit.
