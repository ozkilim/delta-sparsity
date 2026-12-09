**Round 9: measured on a CPU, the sparse incremental pass is slower than recomputing everything. The multiply-add saving of round 8 does not turn into time here.**

Script: `timed.py`. The incremental pass of round 8 is implemented for real (scipy CSR × dense for every product with a thresholded change) and timed against dense recomputation in the same framework. Apple M4, CPU, float32, one passage at a time, 200 passages, best of 3 runs per passage, median reported. Timed region: the 12 blocks. Random one-token edit at position 16.

Correctness: every method's output error matches round 8 (dense full: KL 0.0000; thresholds 0.3, 0.1, 0.03: 0.0386, 0.0079, 0.0012).

## Time per edit

| Method | 1 thread, ms | 10 threads, ms | KL | Multiply-adds (round 8) |
|---|---|---|---|---|
| dense, recompute all 112 positions | 46.2 | 41.3 | 0.0000 | 100% |
| dense, window of 2 | 11.3 | 12.9 | 0.0389 | 2.6% |
| dense, window of 8 | 12.6 | 13.6 | 0.0240 | 7.8% |
| dense, window of 16 | 19.7 | 22.9 | 0.0193 | 14.7% |
| dense, window of 32 | 24.5 | 26.5 | 0.0118 | 28.6% |
| sparse incremental, threshold 1.0 (keeps almost nothing) | 71.5 | 80.2 | 0.0743 | 1.0% |
| sparse incremental, threshold 0.3 | 82.9 | 93.8 | 0.0386 | 2.0% |
| sparse incremental, threshold 0.1 | 128.0 | 142.2 | 0.0079 | 7.3% |
| sparse incremental, threshold 0.03 | 288.1 | 307.9 | 0.0012 | 25.3% |

![timed](plots/timed_t1.png)

## Why

One block, 111 positions, single thread, measured separately:

| Operation | ms |
|---|---|
| Q/K/V product (768 → 2,304), dense | 0.17 |
| MLP input product (768 → 3,072), dense | 0.30 |
| MLP output product (3,072 → 768), dense | 0.29 |
| GELU on 111 × 3,072 values | 1.04 |
| attention softmax | about 1 |
| building one sparse matrix from a 111 × 3,072 array | 1.11 |
| sparse product at 8 kept entries per position (1%) | 0.20, plus 0.3 to build it |

- Dense matrix products are almost free on this machine. All of them together are under 1 ms per block, about 9 of the 46 ms for a full recompute. Even a perfect sparse scheme that removed every product would save about 20%.
- The time is in elementwise work (GELU, softmax) and per-operation overhead, which the incremental pass still pays at every position.
- Sparse products lose to dense ones from about 1% density upward: an irregular gather cannot compete with a vectorised dense kernel.
- With nothing kept at all (threshold 1.0) the sparse pass already takes 1.5x a full recompute. That is bookkeeping, not arithmetic.

## Reading

Rounds 7–8 stand as statements about arithmetic and accuracy: the thresholded change is a better use of a multiply-add budget than a window. As a way to save time on this hardware and model size it fails, and the plain window is the practical choice: a window of 8 costs 12.6 ms against 46.2 for everything.

## Limits

- One implementation, in Python with torch and scipy. A hand-written C or GPU kernel would cut the overhead, and could skip untouched positions entirely. It could not recover more than the roughly 20% the products cost.
- GPT-2 small is narrow (768). Product cost grows with width squared and elementwise cost with width, so products matter more in wider models. Not tested.
- The dense window timings carry a fixed overhead of about 0.9 ms per block in this implementation, so small windows look more alike than they should.
- CPU only. No GPU measurement.
