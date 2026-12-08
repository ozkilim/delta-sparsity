**Round 5: across an edit the change is small but dense. A few SAE features carry most of its effect on the output.**

Exploratory, no pre-registered rule. Script: `edit.py`. One token at position 16 is replaced, the model is rerun, and states at positions 17–127 are compared with the original run at the same position. 200 eval passages, layers 1–11. Two edits: a random corpus token (" bowl" → " inspired") and the nearest token in embedding space (" bowl" → " bowls").

## Size of the change, `||x' - x||² / ||x' - mu||²`

| | L1 | L2 | L5 | L8 | L11 |
|---|---|---|---|---|---|
| random edit, mean over positions | 0.001 | 0.001 | 0.008 | 0.015 | 0.021 |
| near edit, mean over positions | 0.000 | 0.000 | 0.002 | 0.004 | 0.006 |
| adjacent tokens (round 2) | n/a | 1.58 | 1.42 | 1.28 | 1.26 |

By distance from the edit (random edit, median):

| Positions after edit | 1 | 2 | 3–4 | 5–8 | 9–16 | 17–32 | 33–64 | 65+ |
|---|---|---|---|---|---|---|---|---|
| layer 5 | 0.48 | 0.12 | 0.032 | 0.008 | 0.002 | 0.001 | 0.000 | 0.000 |
| layer 8 | 0.63 | 0.19 | 0.059 | 0.018 | 0.005 | 0.002 | 0.001 | 0.000 |
| layer 11 | 0.69 | 0.23 | 0.076 | 0.028 | 0.012 | 0.005 | 0.002 | 0.001 |

SAE feature overlap between the two runs is 87–97% (adjacent tokens: 10–26%). The median state has 0–5 features switched on or off.

![size](plots/edit_size_by_distance.png)

## Is the change sparse? Not in energy

Median entries to explain 80% of the change itself (random edit; near edit is the same within a few entries):

| | L2 | L5 | L8 | L11 |
|---|---|---|---|---|
| A neuron | 227 | 234 | 234 | 233 |
| B PCA (fitted on edit changes) | 188 | 225 | 219 | 218 |
| C SAE top-k | not reached | not reached | not reached | not reached |
| C ceiling (share of the change the SAE captures at all) | 0.14 | 0.16 | 0.22 | 0.22 |
| D OMP oracle, k ≤ 64 | not reached | not reached | not reached | not reached |

The change is denser than the state (state in PCA: 104–174). The SAE feature difference captures only 7–24% of its energy: the change is smaller than the SAE's own reconstruction error.

## Does it matter for the output? Patch test

KL from the true edited run, averaged over positions 17–126 (random edit). "Old state" means the original run's state is patched in at that layer.

| Patched into | L2 | L5 | L8 | L11 |
|---|---|---|---|---|
| old state, no correction | 0.0061 | 0.0504 | 0.0630 | 0.0738 |
| old + top 16 neurons of change | 0.0049 | 0.0449 | 0.0513 | 0.0581 |
| old + top 16 PCA coords | 0.0027 | 0.0339 | 0.0385 | 0.0409 |
| old + top 16 SAE features | 0.0027 | 0.0166 | 0.0209 | 0.0262 |
| old + top 64 neurons | 0.0026 | 0.0298 | 0.0305 | 0.0327 |
| old + top 64 PCA coords | 0.0013 | 0.0170 | 0.0193 | 0.0204 |
| old + top 64 SAE features | 0.0023 | 0.0108 | 0.0123 | 0.0166 |

Ignoring the edit completely gives KL 0.076 (top-1 agreement 0.94). The near edit shows the same pattern at about a quarter of the size.

## What it says

- This is the setting where "old plus a correction" fits. The change is 0.1–2% of state energy on average, against 126–158% for adjacent tokens.
- It is local. Half the state changes one position after the edit, under 3% from five positions on.
- It is not sparse in energy, in any basis tried.
- It is sparse in function. At layers 5–11, 16 SAE features remove about two thirds of the KL and 64 remove about four fifths, while holding under a quarter of the change's energy. PCA needs 64 coordinates to match what 16 SAE features do; neurons do worse than both.
- The effect being corrected is small: a single token 1–110 positions back moves the output by 0.076 nats of KL on average.

## Reading

First result in this project that supports the original idea, in a narrower form: after a one-token edit, later states barely move, and the part of the movement that matters for the output lives in a few SAE features. Energy-based sparsity measures (rounds 1–3) would have missed this.

## Limits

- Top-k features are chosen knowing the true new state. Nothing here finds them cheaply; the SAE encoder is still a 768 by 24,576 multiply.
- Loss against the original next tokens is not a useful metric here (the edited run is the one with the corrupted context), so only KL and top-1 agreement to the edited run are reported.
- One edit position (16), single-token edits, GPT-2 small, 200 passages. KL averages are dominated by the few positions right after the edit.
- A correction at one layer is patched in isolation; whether sparse corrections stay sparse when propagated through layers is untested.
