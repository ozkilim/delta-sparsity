# delta-sparsity

Is the change in a language model's internal state sparse, and can that make inference cheaper?

A linear layer obeys `W @ new = W @ old + W @ (new - old)`. If `new - old` has few nonzero entries in some basis, the second term is cheap. This repo tests that idea on GPT-2 small, in nine short rounds. Each round has one script and one write-up.

## Outcome

- **Token to token, the idea fails.** The change between adjacent tokens is larger than the state itself, and no basis or baseline tried makes it cheap to describe.
- **After a small edit to the prompt, the arithmetic version works.** Carrying a thresholded change through every layer removes 90% of the output error for 7% of the multiply-adds, in the model's own coordinates.
- **It does not save time on a CPU.** A real sparse implementation is slower than recomputing everything, because dense matrix products are already almost free at this model size.

## Rounds

| # | Question | Result | Write-up | Script |
|---|---|---|---|---|
| 1 | Is the token-to-token change sparse in SAE features? (pre-registered rule) | ALIVE by the rule, narrowly (7 of 12 layers). The SAE is sparse for any vector, not for changes in particular. | [REPORT.md](REPORT.md) | `run.py` |
| 2 | Does any cheap baseline make the correction sparser? | No. The previous state is the worst baseline tested. | [WRANGLE.md](WRANGLE.md) | `wrangle.py` |
| 3 | How much of the state is a token lookup? | 90% of the energy at layer 2, 29% at layer 11. | [LEAD.md](LEAD.md) | `lead.py` |
| 4 | Can lookup tables replace early layers? | Layers 0–1 for 8% perplexity; cost roughly doubles per layer after that. | [FUNC.md](FUNC.md) | `func.py` |
| 5 | Is the change across a one-token edit small and sparse? | Small and local, dense in energy, but a few SAE features carry most of its effect at a single layer. | [EDIT.md](EDIT.md) | `edit.py` |
| 6 | Does a top-k correction survive being applied at every layer? | No. SAE corrections diverge; PCA and neuron top-k recover almost nothing. | [PROP.md](PROP.md) | `prop.py` |
| 7 | Does a threshold work where top-k failed? | Yes, in plain neurons or PCA: 91% of the error removed with 4% of entries. The SAE still diverges. | [THRESH.md](THRESH.md) | `thresh.py` |
| 8 | Build the incremental pass and count the arithmetic. | 90% of the error removed for 7.3% of the multiply-adds; beats recomputing a window at every budget above 2%. | [INCR.md](INCR.md) | `incr.py` |
| 9 | Measure wall-clock time. | The sparse pass is 1.5–6x slower than a full dense recompute on an M4 CPU. | [TIMED.md](TIMED.md) | `timed.py` |

Only round 1 had a decision rule fixed in advance. Rounds 2–9 are exploratory.

## Limits

GPT-2 small only. Context of 128 tokens, 200 evaluation passages from openwebtext, one seed. Edits are single-token substitutions. The SAEs are `gpt2-small-res-jb`. Nothing here was tested on a modern or wider model, or on a GPU.

## Running it

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python run.py --layers 0 1 2 3 4 5 6 7 8 9 10 11
```

`run.py` downloads the model, the SAEs and 300 passages, and caches activations in `cache/` (about 1.5 GB). The other scripts read that cache; `lead.py` adds about 4 GB more. Run them in the order of the table.
