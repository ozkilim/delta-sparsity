**ALIVE, narrowly.** With all 12 layers, the three conditions hold at 7 (layers 0, 1, 2, 3, 4, 6, 8). On the four layers run first (2, 5, 8, 11) it was 2 of 4, which is UNCLEAR; that run is kept in `run4/`. Failures: condition 2 at layers 5, 7, 9; condition 3 at 7, 9; layers 10, 11 cannot reach 0.8 in basis C while basis D does (encoder is the limit).

Setup as specified: gpt2, `gpt2-small-res-jb`, openwebtext (no fallback), 100 PCA / 200 eval passages, position 0 dropped. TransformerLens pinned to 2.18 (v4 removed `HookedTransformer`); SAELens 6.54.

## Median K@0.8 (C adjacent: share of 768 in brackets)

| Layer | A | B PCA | C adjacent | C random | C state | D adjacent | C ceiling | All 3 |
|---|---|---|---|---|---|---|---|---|
| 0 | 256 | 256 | 2 [0.3%] | 4 | 2 | 2 | 0.998 | yes |
| 1 | 256 | 128 | 2 [0.3%] | 4 | 2 | 2 | 0.969 | yes |
| 2 | 256 | 128 | 2 [0.3%] | 4 | 2 | 2 | 0.961 | yes |
| 3 | 256 | 128 | 4 [0.5%] | 8 | 4 | 2 | 0.933 | yes |
| 4 | 256 | 256 | 8 [1.0%] | 16 | 8 | 4 | 0.909 | yes |
| 5 | 256 | 256 | 16 [2.1%] | 16 | 16 | 8 | 0.890 | no |
| 6 | 256 | 256 | 16 [2.1%] | 32 | 16 | 8 | 0.872 | yes |
| 7 | 256 | 256 | 32 [4.2%] | 32 | 16 | 8 | 0.860 | no |
| 8 | 256 | 256 | 32 [4.2%] | 64 | 32 | 16 | 0.846 | yes |
| 9 | 256 | 256 | 64 [8.3%] | 64 | 32 | 16 | 0.830 | no |
| 10 | 256 | 256 | not reached | 128 | 64 | 32 | 0.798 | no |
| 11 | 256 | 256 | not reached | 128 | 64 | 32 | 0.789 | no |

K@0.9 in basis C: reached at layers 0–4 only (2, 4, 8, 16, 32). Quartiles and all targets are in `results.csv`.

![curves](plots/curves_layer8.png)
![k80](plots/k80_by_layer.png)
![lag](plots/lag.png)

## Sanity checks

- A and B at k=768: explained = 1 (error < 1e-6), all layers.
- SAE explained variance of states: 0.978 at layer 0 falling to 0.810 at layer 11; never below 0.7.
- Random-pair / state energy: 1.995–1.999.
- Smoke run (5 passages, layer 8) passed first.

## Surprises

- The difference is not small: `||x_{t+1} - x_t|| / ||x_t - mu||` is 1.12–1.20; adjacent cosine 0.23–0.38.
- "A few features switch, the rest stay put" is false. Adjacent Jaccard overlap is 0.10–0.26, and `df` has about 1.7x as many nonzeros as a state has active features.
- Sparsity degrades steadily with depth: K doubles roughly every two layers.
- Across layers (L to L+1): dense in A and B (256) at layers 1–9.

## Alternative reading (not the decision rule)

ALIVE overstates it. Condition 3 passes only by ties; the difference is never sparser than the state, and at layers 7, 9, 10, 11 it is worse. Condition 2 passes by exactly one grid step. Layer 0 is embeddings only. What the data supports: the SAE dictionary is sparse for any residual vector, and adjacency adds at most 2x.

## Known limits

- This tests whether the sparsity exists. It does not test whether it can be found cheaply. The SAE encoder is itself a 768 by 24,576 multiply, which costs more than the layer it would speed up.
- GPT-2 small is tiny and old. A positive result here is a reason to test a modern model, nothing more.
- Residual stream only. MLP hidden activations and attention are not covered.
- Top-k selection in a non-orthogonal dictionary is greedy and not optimal. Basis D bounds how much that costs.
