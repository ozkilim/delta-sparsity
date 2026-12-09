**Round 8: the incremental pass works. After a one-token edit it removes 90% of the output error for 7% of the arithmetic, and beats "recompute a window" at every budget.**

Exploratory, no pre-registered rule. Script: `incr.py`. GPT-2 small, 200 eval passages, one token substituted.

## What was built

The original run is cached. After the edit, each block is updated from the change alone. For every later position three changes are kept per block, each cut by a threshold: the change entering the block (`dx`, 768 coords), the change of the attention heads' mixed values (`dz`, 768), and the change of the MLP activations (`dm`, 3,072). Everything between the cuts is exact by linearity (LayerNorm rescaling, Q/K/V, W_O, W_in, W_out as column sums for the kept coordinates; attention scores recomputed only where the query or the source changed). The edited position is recomputed in full.

Values are computed densely and equal what the sparse algorithm would produce. **Cost is a count of multiply-adds** for that algorithm, from the actual kept entries, as a share of recomputing every position from the edit on (what a key/value cache already allows). The unembedding is excluded from both. With thresholds off the pass reproduces the edited run exactly (KL 0.00000).

## Random edit at position 16 (ignoring the change: KL 0.0761)

| Scheme | Cost | KL | Error removed | Top-1 |
|---|---|---|---|---|
| threshold 0.3 × unit | 2.0% | 0.0386 | 49% | 0.940 |
| threshold 0.1 × unit | 7.3% | 0.0079 | 90% | 0.959 |
| threshold 0.03 × unit | 25.3% | 0.0012 | 98.5% | 0.980 |
| threshold 0.01 × unit | 54.0% | 0.0001 | 99.9% | 0.995 |
| recompute 2 positions in full, reuse the rest | 2.6% | 0.0389 | 49% | 0.945 |
| recompute 8 positions | 7.8% | 0.0240 | 68% | 0.955 |
| recompute 16 positions | 14.7% | 0.0193 | 75% | 0.963 |
| recompute 32 positions | 28.6% | 0.0118 | 85% | 0.973 |

Entries kept per position per block at threshold 0.1: 30 of 768 (`dx`), 53 of 768 (`dz`), 91 of 3,072 (`dm`).

![incr](plots/incr.png)

## Other conditions

| | Threshold 0.1: cost / error removed | Recompute 8 positions: cost / error removed |
|---|---|---|
| near edit, position 16 | 3.6% / 80% | 7.8% / 62% |
| random edit, position 64 | 9.6% / 92% | 13.7% / 77% |
| random edit, position 100 | 19.0% / 94% | 31.4% / 81% |

## What it says

- At matched cost the threshold pass leaves about a third of the window's error at 7% (0.0079 versus 0.0240) and a tenth at 25–29% (0.0012 versus 0.0118). At 2% the two tie.
- The floor is about 0.9%: the edited position itself.
- Most of the remaining error comes from cutting `dx`. With only `dx` cut the KL is 0.0070; cutting `dz` and `dm` as well adds 0.0009. But cutting only `dx` saves little (75% cost): all three cuts are needed for the saving.
- The MLP input matrix dominates what is left: 3.2 of the 7.3 points at threshold 0.1.
- Savings shrink when the edit is late, because the dense positions next to the edit are a larger share of what remains.

## Reading

The idea from the top of this project holds in this form: `W @ new = W @ old + W @ (new - old)`, with `new - old` thresholded in the model's own coordinates, applied to a re-run after a small edit instead of to the next token. No SAE or learned basis is involved. It is a better way to spend a fixed budget than recomputing a window.

## Limits

- Multiply-adds, not time. Sparse column sums have gather and bookkeeping overhead and lose the efficiency of dense matrix kernels, especially on a GPU. A 7% count will not be a 14x speedup, and at 25%+ it may not be a speedup at all. Not measured.
- Memory. The old run's intermediates must be kept per position and block (residual, Q/K/V, head outputs, MLP pre- and post-activations): roughly 8x a key/value cache. Plus one precomputed 3,072 × 768 matrix per block.
- The error being removed is small (0.076 nats for a random one-token edit at position 16). When exactness matters, the dense recompute is the only safe choice.
- Substitutions only. Insertions and deletions shift every later position.
- GPT-2 small, context 128, one threshold multiplier for all layers and all three cuts, no tuning. Attention-score cost is small here only because the context is short.
- KL is averaged over all later positions; a real use would care about specific ones.
