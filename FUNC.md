**Round 4: lookup tables can replace the first one or two layers at a small loss cost. Beyond that the cost climbs fast.**

Exploratory, no pre-registered rule. Script: `func.py`. The residual stream entering layer L is replaced by the baseline, the rest of GPT-2 small runs unchanged, and next-token loss is measured on the 200 eval passages (positions 8–126; positions 0–7 keep their true state). Clean loss: 3.164 nats. Patching the true state back in reproduces it exactly at every layer.

## Loss increase in nats (perplexity increase in brackets)

| Replaced input of layer | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| Layers skipped | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
| mean ablation (floor) | +7.02 | +6.39 | +5.55 | +6.98 | +5.33 | +5.00 | +5.11 |
| current-token table | +0.03 (3%) | +0.14 (15%) | +0.75 (111%) | +1.20 | +1.53 | +1.71 | +2.08 |
| four-token tables | +0.02 (2%) | +0.08 (8%) | +0.20 (22%) | +0.41 (51%) | +0.71 (103%) | +0.99 | +1.49 |
| four-token + top 16 PCA coords of remainder | +0.00 | +0.02 | +0.07 | +0.16 | +0.30 | +0.39 | +0.56 |
| four-token + top 64 PCA coords of remainder | +0.00 | +0.01 | +0.03 | +0.06 | +0.10 | +0.13 | +0.20 |
| dense ridge (uses true past states) | +0.02 | +0.05 | +0.13 | +0.23 | +0.35 | +0.46 | +0.75 |
| control: true state + four-token error, shuffled | +0.01 | +0.04 | +0.15 | +0.16 | +0.21 | +0.25 | +0.37 |

Top-1 agreement with the clean model, four-token tables: 0.92, 0.85, 0.76, 0.66, 0.57, 0.49, 0.38.

![loss](plots/func_loss_by_layer.png)

## What it says

- Skipping layer 0 with four-token tables costs 2% perplexity. Skipping layers 0–1 costs 8%. Skipping 0–2 costs 22%, and it roughly doubles per layer after that.
- Energy explained was a fair guide early and a poor one late. 85% of energy at layer 3 still costs 22% perplexity.
- History matters more for function than for energy. Three extra token tables added 1–9 points of energy but cut the loss increase by 2–4x at layers 3–5.
- What the tables miss is the important part. From layer 4 on, the lookup hurts 2.6–4x more than an error of the same size shuffled to an unrelated position (layer 4: +0.41 versus +0.16; layer 8: +1.49 versus +0.37). At layers 1–3 the gap is 1.3–3.6x on small numbers.
- The remainder is low-dimensional in function: adding back 64 PCA coordinates recovers most of the loss at every layer (+0.20 at layer 8). Finding those coordinates costs a dense multiply plus the true state, so this is not a saving as built.

## Reading

There is a real but small effect: the first one or two of twelve layers of GPT-2 small can be swapped for table reads at 2–8% perplexity. That is at most a 17% compute saving, paid for with about 600 MB of tables per replaced input. It is a statement about shallow n-gram structure in early layers, not about delta sparsity, and it does not extend past layer 2 without a real cost.

## Limits

- Tables fitted on 96,000 tokens; rare tokens fall back to a linear map. More data would likely improve them somewhat.
- Positions 0–7 are not patched, so later positions attend to a few true early states.
- The rest of the model is not fine-tuned to the tables; fine-tuning could shrink the gap, and a plain 10-layer model is the fair comparison. Neither was tried.
- GPT-2 small, openwebtext, 200 passages. One seed.
