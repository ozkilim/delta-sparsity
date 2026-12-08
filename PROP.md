**Round 6: the sparse correction does not survive propagation. Applied at every layer, SAE corrections diverge and PCA/neuron corrections recover almost nothing.**

Exploratory, no pre-registered rule. Script: `prop.py`. Same edit as round 5 (one token at position 16, 200 eval passages). At every layer boundary 1–11 and every later position, the state is replaced by `old state + top-k(scheme's own state − old state)`. The scheme never sees the true edited state. Sanity: keeping the exact change at every layer reproduces the edited run (KL 0.0000).

## Output error, KL from the true edited run (random edit)

| Scheme | KL | top-1 agreement | Error removed |
|---|---|---|---|
| ignore the change at every layer | 0.0738 | 0.937 | 0% |
| every layer: top 4 SAE features | 0.0726 | 0.931 | 2% |
| every layer: top 16 SAE features | 0.603 | 0.741 | worse (8x) |
| every layer: top 64 SAE features | 2.33 | 0.430 | worse (32x) |
| every layer: top 16 PCA coords | 0.0697 | 0.938 | 6% |
| every layer: top 64 PCA coords | 0.0632 | 0.941 | 14% |
| every layer: top 16 neurons | 0.0721 | 0.938 | 2% |
| every layer: top 64 neurons | 0.0678 | 0.941 | 8% |
| every layer: exact change, first 8 positions only | 0.0213 | 0.958 | 71% |
| single layer 5: top 16 SAE features (round 5) | 0.0166 | 0.964 | — |

The near edit behaves the same: 16 and 64 SAE features give KL 0.317 and 1.74 against 0.019 for ignoring the change; 64 PCA coordinates remove 32%.

## Share of the true change missing from the state arriving at each layer

| Scheme | L2 | L5 | L8 | L11 |
|---|---|---|---|---|
| ignore the change | 0.44 | 0.81 | 0.92 | 0.92 |
| top 16 SAE features | 0.24 | 1.48 | 8.98 | 2,935 |
| top 64 SAE features | 0.23 | 2.25 | 44,292 | 1.7e10 |
| top 64 PCA coords | 0.13 | 0.43 | 0.74 | 0.78 |
| top 64 neurons | 0.22 | 0.57 | 0.81 | 0.83 |
| exact change, first 8 positions only | 0.13 | 0.09 | 0.18 | 0.33 |
| single injection at layer 2 (16 SAE features) | 0.00 | 0.14 | 0.07 | 0.05 |
| single injection at layer 5 (16 SAE features) | 0.00 | 0.00 | 0.37 | 0.28 |

![prop](plots/prop.png)

## What it says

- Round 5's result does not compose. One SAE correction at one layer removed two thirds of the error. The same correction at every layer makes the output 8–32x worse than doing nothing.
- The SAE scheme is unstable. Its error multiplies layer after layer (above 1 from layer 4, 10^10 by layer 11) and more features make it worse. Likely cause: features sit near their on/off threshold, so a tiny input change flips whole features, and each layer re-encodes the previous layer's error as if it were signal. Not diagnosed further.
- PCA and neurons are stable but useless here: the change is dense in energy, so 64 of 768 coordinates lose most of it, and by layer 8 about three quarters of the true change is gone.
- The model itself is not the problem. A single correction's error shrinks downstream (0.59 of the change missing at layer 2, 0.05 by layer 11), because later layers keep reading the edited token directly.
- Locality holds up. Keeping the exact change at only the 8 positions after the edit, and reusing old states everywhere else, removes 71% of the error. What remains is spread thinly over the 100 later positions.

## Reading

Across an edit, most states can be reused as they are, and the change that matters is confined to a few positions near the edit. That part is real. Describing the change at those positions with a few numbers is not: the only basis in which it looked sparse (SAE features) breaks when used repeatedly, and the stable bases need it dense. On GPT-2 small, the saving available is "recompute a window, reuse the rest", not "add a sparse correction".

## Limits

- One naive scheme: hard top-k, re-encoded from scratch at every layer. A scheme that tracks a fixed feature set, damps the correction, or thresholds instead of top-k was not tried and might be stable.
- No compute is actually saved here; every layer is still run in full. This tests whether the representation holds up, not speed.
- One edit position, single-token edits, GPT-2 small, 200 passages, `gpt2-small-res-jb` SAEs.
- The window result ignores that later positions attend to the corrected window states only through reused old states of their own.
