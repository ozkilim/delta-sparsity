**Round 3: the lead is real and it is the token lookup. It is an early-layer effect.**

Exploratory, no pre-registered rule. Script: `lead.py`. Fit on 800 new passages, ridge strength picked on 100, scored on the same 200 eval passages as before, positions 8–127.

## Question

Round 2's dense ridge left 10% of state energy at layer 2. Which input did the work? A "lookup" model here uses only table reads, indexed by position and token ids, so it costs zero multiplies at inference:

`b_t = pos[t] + T0[tok_t] + T1[tok_{t-1}] + T2[tok_{t-2}] + T3[tok_{t-3}]`

## Share of state energy explained by the baseline alone (zero entries kept)

| Model | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 | L10 | L11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| position table only | 0.33 | 0.16 | 0.12 | 0.08 | 0.06 | 0.04 | 0.03 | 0.03 | 0.02 | 0.01 | 0.01 | 0.01 |
| + current-token table | 1.00 | 0.93 | 0.90 | 0.80 | 0.70 | 0.62 | 0.55 | 0.50 | 0.45 | 0.40 | 0.34 | 0.29 |
| + previous-token table | 1.00 | 0.94 | 0.91 | 0.84 | 0.75 | 0.69 | 0.62 | 0.56 | 0.50 | 0.44 | 0.38 | 0.33 |
| + two more tokens back | 1.00 | 0.94 | 0.92 | 0.85 | 0.77 | 0.71 | 0.64 | 0.58 | 0.52 | 0.46 | 0.40 | 0.35 |
| + scalar × running mean of misses | 1.00 | 0.95 | 0.92 | 0.86 | 0.78 | 0.72 | 0.65 | 0.60 | 0.55 | 0.50 | 0.45 | 0.42 |
| dense: ridge(running mean, previous state), no tokens | 0.38 | 0.25 | 0.24 | 0.25 | 0.26 | 0.29 | 0.30 | 0.31 | 0.32 | 0.32 | 0.33 | 0.31 |
| dense: everything | 1.00 | 0.94 | 0.93 | 0.87 | 0.81 | 0.77 | 0.72 | 0.69 | 0.65 | 0.61 | 0.56 | 0.51 |

![lookup](plots/lead_lookup_by_layer.png)

## Entries needed on top of the baseline, median K@0.8

| Baseline | L2 PCA | L2 OMP | L5 PCA | L5 OMP | L8 PCA | L8 OMP | L11 PCA | L11 OMP |
|---|---|---|---|---|---|---|---|---|
| position table only | 97 | 1 | 144 | 4 | 163 | 9 | 161 | 16 |
| current-token table | 0 | 0 | 37 | 4 | 86 | 10 | 117 | 18 |
| four-token tables | 0 | 0 | 18 | 3 | 74 | 12 | 112 | 20 |
| dense: everything | 0 | 0 | 3 | 1 | 40 | 7 | 77 | 15 |

## What it says

- The current-token table does almost all of it. It alone explains 90% of state energy at layer 2, 80% at layer 3, 62% at layer 5, 45% at layer 8, 29% at layer 11.
- More tokens add little: 1–9 points for three extra tables. The per-token mean correction adds about 1 point over a linear map of the context-free state.
- The dynamic inputs (running mean, previous state) explain 24–38% on their own, and add 0–16 points on top of the tables, growing with depth. Round 2's ridge result was the token input.
- Lookup alone clears 0.8 with zero entries through layer 3. From layer 4 on it does not.
- In the PCA basis, tables cut the entries needed a lot (layer 5: 144 to 18). In the SAE dictionary they barely move (4 to 3), as in round 2.

## Reading

This is mostly the known fact that early GPT-2 layers are close to a function of the current token. It is not delta sparsity. It gives one concrete candidate: replace the residual stream at an early layer with table reads and skip the layers before it. Whether 80–90% of energy is enough is untested: the missing 10–20% is the context, which may be exactly what later layers need.

## Limits

- Energy in the residual stream, not next-token loss. No functional test yet.
- Finding the top PCA coordinates of the remainder is itself a dense 768 by 768 multiply, so K > 0 in PCA is not a saving as it stands.
- Tables for 4 tokens need 4 × 50,257 × 768 floats per layer (about 600 MB).
- Per-token means are fitted on 96,000 tokens; rare tokens fall back to the linear map.
- GPT-2 small, residual stream only, openwebtext.
