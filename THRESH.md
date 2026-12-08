**Round 7: a threshold works in the plain neuron and PCA bases. It does not rescue the SAE.**

Exploratory, no pre-registered rule. Script: `thresh.py`. Same every-layer scheme as round 6 (edit at position 16, layers 1–11, 200 eval passages, the scheme never sees the true edited state), but an entry of the change is kept only if its magnitude exceeds a threshold. Unit for neurons and PCA: the RMS of one coordinate of the centred state at that layer. Unit for the SAE: the median size of an active feature.

## Random edit: output error versus entries kept

"Entries kept" is the mean per position per layer. "Error removed" is against ignoring the change (KL 0.0738).

| Scheme | Entries kept | Share of 768 | KL | Error removed | Top-1 |
|---|---|---|---|---|---|
| neurons above 1.0 × unit | 0.03 | 0.0% | 0.0728 | 1% | 0.937 |
| neurons above 0.3 × unit | 4.8 | 0.6% | 0.0358 | 51% | 0.942 |
| neurons above 0.1 × unit | 32 | 4.2% | 0.0069 | 91% | 0.960 |
| neurons above 0.03 × unit | 146 | 19% | 0.0010 | 99% | 0.982 |
| PCA coords above 0.3 × unit | 5.4 | 0.7% | 0.0283 | 62% | 0.943 |
| PCA coords above 0.1 × unit | 32 | 4.2% | 0.0057 | 92% | 0.962 |
| PCA coords above 0.03 × unit | 144 | 19% | 0.0008 | 99% | 0.983 |
| SAE features above 3 × unit | 0.4 | — | 0.113 | worse | 0.921 |
| SAE features above 1 × unit | 8.4 | — | 0.697 | worse | 0.783 |
| SAE features above 0.1 × unit | 70 | — | 2.32 | worse | 0.446 |
| round 6: top 64 neurons everywhere | 64 | 8.3% | 0.0678 | 8% | 0.941 |
| round 6: exact change, first 8 positions | 55 | 7.2% | 0.0213 | 71% | 0.958 |

Where the kept entries sit (neurons above 0.1 × unit): 604 of 768 one position after the edit, 369 at positions 2–4, 79 at positions 5–16, 10 from position 17 on.

Near edit, same pattern with fewer entries: neurons above 0.1 × unit keep 12.7 (1.7%) and remove 81% of the error; PCA keeps 12.6 and removes 84%.

![thresh](plots/thresh.png)

## What it says

- The threshold fixes the allocation problem. Round 6 spent 64 entries at every position and removed 8% of the error. A threshold spends half as many on average and removes 91%, by putting hundreds next to the edit and about ten far away.
- No learned dictionary is needed. Raw neurons do nearly as well as PCA. The neuron basis costs nothing to compute.
- It is stable. The share of the true change missing stays flat or grows slowly through the layers (neurons at 0.1: 0.09, 0.09, 0.11, 0.17 at layers 2, 5, 8, 11).
- The SAE scheme still diverges at every threshold, worse than with top-k. The instability is in re-encoding through the SAE, not in how entries are chosen.
- The saving is in where the change is, not in what it looks like. Next to the edit the change is dense (604 of 768). The sparsity is across positions: most positions need almost nothing.

## Reading

This is the first version of the idea that holds up end to end on GPT-2 small: after a one-token edit, carrying `old state + thresholded change` through all layers reproduces the edited run to within 9% of the error using 4% of the entries, in the model's own basis. It is a refinement of "recompute near the edit, reuse the rest", with a graded boundary in place of a fixed window.

## Limits

- No compute is saved yet. Every layer is still run in full to obtain the change before thresholding it. A real scheme must compute the change from the sparse input change, through attention and the MLP nonlinearity, and that is untested.
- The error being corrected is small to begin with (0.074 nats of KL on average for a random one-token edit).
- One edit position, single-token substitutions (no insertions or deletions, which shift every later position), GPT-2 small, 200 passages.
- Thresholds are per-layer constants chosen by hand on a coarse grid.
