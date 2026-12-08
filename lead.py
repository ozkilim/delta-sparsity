"""Round 3: chase the weak lead. How much of the residual state can pure LOOKUP TABLES supply?

Round 2's dense ridge on [token lookup, running mean, previous state] left 10% of state energy at
layer 2. Here the inputs are separated, with 800 extra passages to fit on (round 2 overfit).

A "lookup" model may only use table reads indexed by position and by token ids:
    b_t = pos[t] + T0[tok_t] + T1[tok_{t-1}] + T2[tok_{t-2}] + T3[tok_{t-3}]
T_j = (linear map of the context-free [BOS, token] state), plus a per-token mean correction for T0.
A linear map of a lookup is itself a lookup, so these cost zero multiplies at inference.

Score (same as round 2):  left = ||x_t - b_t||^2 / ||x_t - mu||^2, and K@p = entries needed on top
of the baseline to explain p of the state energy.

Splits: fit = 800 new passages, validation (ridge strength) = round-1 PCA split (100),
eval = round-1 eval split (200). Positions 8..127.

Run:  .venv/bin/python lead.py     (needs cache/ from run.py)
"""
import os
import numpy as np
import pandas as pd
import torch

SEED, CTX, D = 0, 128, 768
N_OLD, N_FIT = 300, 800
N = N_OLD + N_FIT
OMP_LAYERS = [2, 5, 8, 11]
T0 = 8
OMP_K, OMP_N = 64, 1000
PS = [0.5, 0.8, 0.9]
torch.manual_seed(SEED)
torch.set_grad_enabled(False)
NAMES = [f"blocks.{l}.hook_resid_pre" for l in range(12)]
VAL, EVAL, FIT = slice(0, 100), slice(100, 300), slice(300, N)


def get_tokens():
    path = f"cache/tokens_{N}.npy"
    if os.path.exists(path):
        return np.load(path)
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    ds = load_dataset("Skylion007/openwebtext", split="train", streaming=True).shuffle(seed=SEED, buffer_size=10_000)
    rows = []
    for r in ds:
        ids = tok(r["text"])["input_ids"]
        if len(ids) >= CTX - 1:
            rows.append([tok.bos_token_id] + ids[: CTX - 1])
        if len(rows) == N:
            break
    arr = np.array(rows, dtype=np.int64)
    assert (arr[:N_OLD] == np.load("cache/tokens_300.npy")).all(), "stream changed: first 300 passages differ"
    np.save(path, arr)
    return arr


tokens = get_tokens()
uniq, inv = np.unique(tokens[:, 1:], return_inverse=True)
inv = torch.tensor(inv.reshape(N, CTX - 1))
U = len(uniq)


def model_caches():
    p_fit, p_cf = f"cache/acts_fit{N_FIT}.npy", f"cache/ctxfree_{N}.npy"
    if not (os.path.exists(p_fit) and os.path.exists(p_cf)):
        from transformer_lens import HookedTransformer
        model = HookedTransformer.from_pretrained("gpt2", device="cpu")
        out = np.lib.format.open_memmap(p_fit + ".tmp", mode="w+", dtype=np.float32, shape=(12, N_FIT, CTX, D))
        for i in range(0, N_FIT, 25):
            _, c = model.run_with_cache(torch.tensor(tokens[N_OLD + i:N_OLD + i + 25]), names_filter=NAMES)
            for j, nm in enumerate(NAMES):
                out[j, i:i + 25] = c[nm].numpy()
        out.flush(); del out
        os.rename(p_fit + ".tmp", p_fit)
        cf = np.zeros((12, U, D), dtype=np.float32)
        for i in range(0, U, 512):
            t = torch.tensor(np.stack([np.full(len(uniq[i:i + 512]), 50256), uniq[i:i + 512]], 1))
            _, c = model.run_with_cache(t, names_filter=NAMES)
            for j, nm in enumerate(NAMES):
                cf[j, i:i + 512] = c[nm][:, 1].numpy()
        np.save(p_cf, cf)
    return np.load(p_fit, mmap_mode="r"), np.load(p_cf, mmap_mode="r")


acts_fit, cf_all = model_caches()
acts_old = np.load("cache/acts_300.npy", mmap_mode="r")
print(f"passages {N} (fit {N_FIT}, val 100, eval 200), unique tokens {U}", flush=True)


def load_dict(layer):
    from sae_lens import SAE
    r = SAE.from_pretrained(release="gpt2-small-res-jb", sae_id=f"blocks.{layer}.hook_resid_pre", device="cpu")
    W = (r[0] if isinstance(r, tuple) else r).W_dec.detach()
    return (W / W.norm(dim=1, keepdim=True)).double()


def pca_basis(X):
    G = torch.zeros(D, D, dtype=torch.double)
    for i in range(0, len(X), 20000):
        x = X[i:i + 20000].double()
        G += x.T @ x
    return torch.linalg.eigh(G)[1].flip(1).float()


def omp_resid(target, Dn, kmax=OMP_K, bs=500):
    res = []
    for i in range(0, len(target), bs):
        V = target[i:i + bs].double()
        R, sel, out = V.clone(), torch.zeros(len(V), 0, dtype=torch.long), [V.pow(2).sum(1)]
        for t in range(1, kmax + 1):
            corr = (R @ Dn.T).abs()
            if t > 1:
                corr.scatter_(1, sel, -1.0)
            sel = torch.cat([sel, corr.argmax(1, keepdim=True)], 1)
            A = Dn[sel]
            G = A @ A.transpose(1, 2) + 1e-10 * torch.eye(t, dtype=torch.double)
            R = V - (torch.linalg.solve(G, A @ V.unsqueeze(-1)).transpose(1, 2) @ A).squeeze(1)
            out.append(R.pow(2).sum(1))
        res.append(torch.stack(out, 1))
    return torch.cat(res).float()


def k_at(expl, p):
    ok = expl >= p
    return np.where(ok.any(1), ok.argmax(1).astype(float), np.inf)


def med(k):
    v = np.percentile(k, 50, method="lower")
    return v if np.isfinite(v) else "not reached"


def ridge(feats, Y):
    """Ridge from concatenated features to Y. Fit on FIT, strength picked on VAL. Returns prediction for all."""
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
    """Per-token mean of what `pred` missed (shrunk by n/(n+k), k picked on VAL): a table indexed by token."""
    R = (Y[FIT] - pred[FIT]).reshape(-1, D)
    ids = tok[FIT].reshape(-1)
    S = torch.zeros(U, D).index_add_(0, ids, R)
    n = torch.zeros(U).index_add_(0, ids, torch.ones(len(ids)))
    best = None
    for k in (1.0, 3.0, 10.0, 30.0):
        T = S / (n + k)[:, None]
        err = float((Y[VAL] - pred[VAL] - T[tok[VAL]]).pow(2).sum())
        if best is None or err < best[0]:
            best = (err, T)
    return pred + best[1][tok]


g = torch.Generator().manual_seed(SEED)
omp_idx = torch.randperm(200 * (CTX - T0), generator=g)[:OMP_N]
rows, curves = [], []
cnt = torch.arange(1, CTX).float().view(1, -1, 1)
causal_mean = lambda Z: (Z[:, 1:].cumsum(1) / cnt)[:, T0 - 2:-1]     # mean over positions 1..t-1
fl = lambda t: t.reshape(-1, D)

for L in range(12):
    X = torch.cat([torch.tensor(np.array(acts_old[L])), torch.tensor(np.array(acts_fit[L]))])   # [N, CTX, D]
    mu = X[FIT, 1:].reshape(-1, D).mean(0)
    pos = X[FIT].mean(0)                                   # [CTX, D] position table
    Xp = X - pos
    cf = torch.tensor(np.array(cf_all[L]))
    CF = torch.zeros_like(X)
    CF[:, 1:] = (cf - cf[inv[FIT].reshape(-1)].mean(0))[inv]
    lag = lambda j: CF[:, T0 - j:CTX - j]
    tok = inv[:, T0 - 1:]                                  # token id at positions T0..
    Y = Xp[:, T0:]
    RM, PV = causal_mean(Xp), Xp[:, T0 - 1:-1]
    zero = torch.zeros_like(Y)

    M = {}
    M["position table only"] = zero
    M["1 token: linear map of lookup"], W1 = ridge([lag(0)], Y)
    M["1 token: + per-token mean"] = token_mean_correction(M["1 token: linear map of lookup"], Y, tok)
    M["2 tokens (additive tables)"] = token_mean_correction(ridge([lag(0), lag(1)], Y)[0], Y, tok)
    M["4 tokens (additive tables)"] = token_mean_correction(ridge([lag(0), lag(1), lag(2), lag(3)], Y)[0], Y, tok)
    # cheap dynamic term: one scalar times the running mean of what the 1-token table missed so far
    p1_all = torch.zeros_like(Xp)
    p1_all[:, 1:] = CF[:, 1:] @ W1
    miss = causal_mean(Xp - p1_all)
    r4 = Y - M["4 tokens (additive tables)"]
    c = float((miss[FIT] * r4[FIT]).sum() / (miss[FIT] * miss[FIT]).sum())
    M["4 tokens + scalar x running mean of misses"] = M["4 tokens (additive tables)"] + c * miss
    M["dynamic only: ridge(running mean, prev state) [dense]"], _ = ridge([RM, PV], Y)
    M["all: ridge(4 tokens, running mean, prev) [dense]"], _ = ridge([lag(0), lag(1), lag(2), lag(3), RM, PV], Y)

    den = fl(X[EVAL, T0:] - mu).pow(2).sum(1)
    do_k = L in OMP_LAYERS
    if do_k:
        Dn = load_dict(L)
    for name, pred in M.items():
        r = fl(Y[EVAL] - pred[EVAL])
        left = float(r.pow(2).sum() / den.sum())
        row = dict(layer=L, model=name, energy_left=left)
        if do_k and "dynamic only" not in name and "linear map" not in name:
            e = ((r @ pca_basis(fl(Y[FIT] - pred[FIT]))) ** 2).sort(dim=1, descending=True).values.cumsum(1)
            ex_b = (1 - torch.cat([e[:, -1:], e[:, -1:] - e], 1).clamp(min=0) / den[:, None]).numpy()
            ex_d = (1 - omp_resid(r[omp_idx], Dn) / den[omp_idx][:, None]).numpy()
            curves.append(dict(layer=L, model=name, **{f"k{k}": float(np.median(ex_d[:, k])) for k in range(OMP_K + 1)}))
            for p in PS:
                row[f"K{int(p * 100)}_pca"] = med(k_at(ex_b, p))
                row[f"K{int(p * 100)}_omp"] = med(k_at(ex_d, p))
        rows.append(row)
        print(f"L{L:>2} {name:<54} left {left:5.3f}" +
              (f"   K@0.8 pca {row['K80_pca']} omp {row['K80_omp']}   K@0.9 pca {row['K90_pca']} omp {row['K90_omp']}" if "K80_pca" in row else ""),
              flush=True)

res = pd.DataFrame(rows)
res.to_csv("lead_results.csv", index=False)
pd.DataFrame(curves).to_csv("lead_curves.csv", index=False)
piv = res.pivot_table(index="model", columns="layer", values="energy_left", sort=False)
print("\nshare of state energy LEFT after the baseline alone\n" + piv.round(2).to_string())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.figure(figsize=(8, 4.8))
for nm in piv.index:
    dense = "[dense]" in nm
    plt.plot(piv.columns, 1 - piv.loc[nm], marker="o", ms=3, ls="--" if dense else "-", label=nm)
plt.axhline(0.8, color="k", lw=0.5, ls=":")
plt.xticks(range(12)); plt.xlabel("layer (resid_pre)"); plt.ylabel("share of state energy explained, zero entries kept")
plt.title("What lookup tables alone supply (solid = lookups only, dashed = needs dense multiplies)")
plt.ylim(0, 1); plt.legend(fontsize=7); plt.tight_layout()
plt.savefig("plots/lead_lookup_by_layer.png", dpi=150)
print("done")
