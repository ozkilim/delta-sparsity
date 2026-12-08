"""Round 4: functional test of the lookup lead.

Replace the residual stream entering layer L (blocks.L.hook_resid_pre) with a table-lookup baseline,
run the rest of GPT-2 small unchanged, and measure next-token loss. If this were free, layers
0..L-1 could be skipped.

Patched positions: 8..127 (positions 0..7 keep their true state, since the 4-token tables need history).
Loss is measured at positions 8..126. Same splits as lead.py: fit 800, validation 100, eval 200.

Run:  .venv/bin/python func.py      (needs cache/ from run.py and lead.py)
"""
import numpy as np
import pandas as pd
import torch

SEED, CTX, D = 0, 128, 768
N_OLD, N_FIT = 300, 800
N = N_OLD + N_FIT
LAYERS = [1, 2, 3, 4, 5, 6, 8]
T0 = 8
torch.manual_seed(SEED)
torch.set_grad_enabled(False)
VAL, EVAL, FIT = slice(0, 100), slice(100, 300), slice(300, N)

tokens = np.load(f"cache/tokens_{N}.npy")
uniq, inv = np.unique(tokens[:, 1:], return_inverse=True)
inv = torch.tensor(inv.reshape(N, CTX - 1))
U = len(uniq)
acts_fit = np.load(f"cache/acts_fit{N_FIT}.npy", mmap_mode="r")
cf_all = np.load(f"cache/ctxfree_{N}.npy", mmap_mode="r")
acts_old = np.load("cache/acts_300.npy", mmap_mode="r")
from transformer_lens import HookedTransformer
model = HookedTransformer.from_pretrained("gpt2", device="cpu")
toks_eval = torch.tensor(tokens[EVAL])
fl = lambda t: t.reshape(-1, D)
cnt = torch.arange(1, CTX).float().view(1, -1, 1)
causal_mean = lambda Z: (Z[:, 1:].cumsum(1) / cnt)[:, T0 - 2:-1]


def ridge(feats, Y):
    A = torch.cat(feats, -1)
    p = A.shape[-1]
    Af, Yf = A[FIT].reshape(-1, p), Y[FIT].reshape(-1, D)
    G, C = torch.zeros(p, p, dtype=torch.double), torch.zeros(p, D, dtype=torch.double)
    for i in range(0, len(Af), 20000):
        a = Af[i:i + 20000].double()
        G += a.T @ a
        C += a.T @ Yf[i:i + 20000].double()
    best = None
    for s in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        W = torch.linalg.solve(G + s * G.diagonal().mean() * torch.eye(p, dtype=torch.double), C).float()
        err = float((Y[VAL] - A[VAL] @ W).pow(2).sum())
        if best is None or err < best[0]:
            best = (err, s, W)
    return A @ best[2], best[2]


def token_mean_correction(pred, Y, tok):
    R, ids = (Y[FIT] - pred[FIT]).reshape(-1, D), tok[FIT].reshape(-1)
    S = torch.zeros(U, D).index_add_(0, ids, R)
    n = torch.zeros(U).index_add_(0, ids, torch.ones(len(ids)))
    best = None
    for k in (1.0, 3.0, 10.0, 30.0):
        T = S / (n + k)[:, None]
        err = float((Y[VAL] - pred[VAL] - T[tok[VAL]]).pow(2).sum())
        if best is None or err < best[0]:
            best = (err, T)
    return pred + best[1][tok]


def run(L=None, patch=None):
    """Log-probs at positions T0..CTX-2 for the eval passages, optionally patching resid_pre at layer L."""
    out = []
    for i in range(0, len(toks_eval), 25):
        if patch is None:
            lg = model(toks_eval[i:i + 25])
        else:
            def hook(act, hook, i=i):
                act[:, T0:] = patch[i:i + 25]
                return act
            lg = model.run_with_hooks(toks_eval[i:i + 25], fwd_hooks=[(f"blocks.{L}.hook_resid_pre", hook)])
        out.append(lg[:, T0:-1].log_softmax(-1))
    return torch.cat(out)


tgt = toks_eval[:, T0 + 1:]
lp_clean = run()
loss_of = lambda lp: float(-lp.gather(-1, tgt.unsqueeze(-1)).mean())
loss_clean = loss_of(lp_clean)
top_clean = lp_clean.argmax(-1)
print(f"clean loss {loss_clean:.4f}", flush=True)
rows = []

for L in LAYERS:
    X = torch.cat([torch.tensor(np.array(acts_old[L])), torch.tensor(np.array(acts_fit[L]))])
    mu = X[FIT, 1:].reshape(-1, D).mean(0)
    pos = X[FIT].mean(0)
    Xp = X - pos
    cf = torch.tensor(np.array(cf_all[L]))
    CF = torch.zeros_like(X)
    CF[:, 1:] = (cf - cf[inv[FIT].reshape(-1)].mean(0))[inv]
    lag = lambda j: CF[:, T0 - j:CTX - j]
    tok = inv[:, T0 - 1:]
    Y = Xp[:, T0:]

    chk = loss_of(run(L, X[EVAL, T0:]))          # sanity: patching in the true state must change nothing
    assert abs(chk - loss_clean) < 1e-3, (chk, loss_clean)
    print(f"L{L} sanity: true-state patch loss {chk:.4f}", flush=True)
    lin1, W1 = ridge([lag(0)], Y)
    m1 = token_mean_correction(lin1, Y, tok)
    m4 = token_mean_correction(ridge([lag(0), lag(1), lag(2), lag(3)], Y)[0], Y, tok)
    p1_all = torch.zeros_like(Xp)
    p1_all[:, 1:] = CF[:, 1:] @ W1
    miss = causal_mean(Xp - p1_all)
    r4 = Y - m4
    c = float((miss[FIT] * r4[FIT]).sum() / (miss[FIT] * miss[FIT]).sum())
    dense, _ = ridge([lag(0), lag(1), lag(2), lag(3), causal_mean(Xp), Xp[:, T0 - 1:-1]], Y)

    # PCA basis of what the 4-token tables miss, for adding back the top-k coordinates
    Rf = fl(r4[FIT]).double()
    V = torch.linalg.eigh(Rf.T @ Rf)[1].flip(1).float()
    def topk_back(k):
        C = r4[EVAL] @ V
        keep = torch.zeros_like(C).scatter(-1, C.abs().topk(k, -1).indices, 1.0)
        return m4[EVAL] + (C * keep) @ V.T

    g = torch.Generator().manual_seed(SEED)
    def shuffled(r):                       # same error vectors, moved to unrelated positions
        f = fl(r[EVAL])
        return Y[EVAL] + f[torch.randperm(len(f), generator=g)].reshape(r[EVAL].shape)

    P = {
        "mean ablation (position table only)": torch.zeros_like(Y[EVAL]),
        "current-token table": m1[EVAL],
        "four-token tables": m4[EVAL],
        "four-token tables + scalar x running mean [uses true past states]": (m4 + c * miss)[EVAL],
        "dense ridge on everything [uses true past states]": dense[EVAL],
        "four-token tables + top 16 PCA coords of remainder": topk_back(16),
        "four-token tables + top 64 PCA coords of remainder": topk_back(64),
        "control: true state + current-token table's error, shuffled": shuffled(Y - m1),
        "control: true state + four-token tables' error, shuffled": shuffled(r4),
    }
    den = fl(X[EVAL, T0:] - mu).pow(2).sum()
    loss_mean = None
    for name, pred in P.items():
        explained = float(1 - (Y[EVAL] - pred).pow(2).sum() / den)
        lp = run(L, pred + pos[T0:])
        loss = loss_of(lp)
        loss_mean = loss if loss_mean is None else loss_mean
        kl = float((lp_clean.exp() * (lp_clean - lp)).sum(-1).mean())
        rows.append(dict(layer=L, patch=name, energy_explained=explained, loss=loss, loss_increase=loss - loss_clean,
                         loss_recovered=(loss_mean - loss) / (loss_mean - loss_clean), kl_from_clean=kl,
                         top1_agreement=float((lp.argmax(-1) == top_clean).float().mean())))
        r = rows[-1]
        print(f"L{L} {name:<66} energy {explained:5.2f}  loss {loss:6.3f} (+{r['loss_increase']:.3f})  "
              f"recovered {r['loss_recovered']:5.2f}  KL {kl:.3f}  top1 {r['top1_agreement']:.2f}", flush=True)

res = pd.DataFrame(rows)
res["loss_clean"] = loss_clean
res.to_csv("func_results.csv", index=False)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.figure(figsize=(8, 4.8))
for nm in dict.fromkeys(res.patch):
    d = res[res.patch == nm]
    plt.plot(d.layer, d.loss, marker="o", ms=3, ls=":" if nm.startswith("control") else ("--" if "[" in nm or "PCA" in nm else "-"), label=nm)
plt.axhline(loss_clean, color="k", lw=0.8, label=f"clean model ({loss_clean:.2f})")
plt.yscale("log"); plt.xticks(LAYERS); plt.xlabel("layer whose input is replaced"); plt.ylabel("next-token loss (nats, log scale)")
plt.title("Loss after replacing the residual stream with lookup tables")
plt.legend(fontsize=6.5); plt.tight_layout()
plt.savefig("plots/func_loss_by_layer.png", dpi=150)
print("done")
