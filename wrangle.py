"""Round 2: is there ANY cheap baseline b_t such that the correction x_t - b_t is small or sparse?

The first round showed x_t - x_{t-1} is larger than x_t - mu, so the previous state is a bad
baseline. Here every baseline is scored on the same absolute scale:

    explained_state(k) = 1 - ||x_t - (b_t + topk(x_t - b_t))||^2 / ||x_t - mu||^2

so k = 0 already scores 1 - ||x_t - b_t||^2 / ||x_t - mu||^2, and the plain state target of
round 1 is the baseline b = mu. K@p = smallest k (exact, no grid) reaching p.

Run:  .venv/bin/python wrangle.py     (needs cache/ from run.py)
"""
import os
import numpy as np
import pandas as pd
import torch

SEED, CTX, D = 0, 128, 768
LAYERS = [2, 5, 8, 11]
NP = 100
T0 = 8                    # first position scored (lets the running means warm up)
OMP_K, OMP_N = 64, 1000
PS = [0.5, 0.8, 0.9]
torch.manual_seed(SEED)
torch.set_grad_enabled(False)

tokens = np.load("cache/tokens_300.npy")
acts = np.load("cache/acts_300.npy", mmap_mode="r")
N = len(tokens)
NAMES = [f"blocks.{l}.hook_resid_pre" for l in range(12)] + ["blocks.11.hook_resid_post"]


def context_free():
    """State of each token when the model sees only [BOS, token]: a pure lookup table."""
    path = "cache/ctxfree_300.npy"
    uniq, inv = np.unique(tokens[:, 1:], return_inverse=True)
    inv = inv.reshape(N, CTX - 1)
    if os.path.exists(path):
        return np.load(path, mmap_mode="r"), inv
    from transformer_lens import HookedTransformer
    model = HookedTransformer.from_pretrained("gpt2", device="cpu")
    out = np.zeros((13, len(uniq), D), dtype=np.float32)
    for i in range(0, len(uniq), 512):
        t = torch.tensor(np.stack([np.full(len(uniq[i:i + 512]), 50256), uniq[i:i + 512]], 1))
        _, c = model.run_with_cache(t, names_filter=NAMES)
        for j, nm in enumerate(NAMES):
            out[j, i:i + 512] = c[nm][:, 1].numpy()
    np.save(path, out)
    return out, inv


def load_sae(layer):
    from sae_lens import SAE
    r = SAE.from_pretrained(release="gpt2-small-res-jb", sae_id=f"blocks.{layer}.hook_resid_pre", device="cpu")
    return (r[0] if isinstance(r, tuple) else r).eval()


def pca_basis(X):
    _, V = torch.linalg.eigh(X.double().T @ X.double())
    return V.flip(1).float()


def omp_resid(target, Dn, kmax=OMP_K, bs=500):
    """Residual energy after k = 0..kmax OMP atoms. Returns [n, kmax+1]."""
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
            coef = torch.linalg.solve(G, A @ V.unsqueeze(-1))
            R = V - (coef.transpose(1, 2) @ A).squeeze(1)
            out.append(R.pow(2).sum(1))
        res.append(torch.stack(out, 1))
    return torch.cat(res).float()


def k_at(expl, p):
    """Smallest k (column index) with explained >= p; inf if none."""
    ok = expl >= p
    return np.where(ok.any(1), ok.argmax(1).astype(float), np.inf)


def q(k):
    v = [np.percentile(k, x, method="lower") for x in (25, 50, 75)]
    return [x if np.isfinite(x) else "not reached" for x in v]


cf_all, inv = context_free()
g = torch.Generator().manual_seed(SEED)
n_eval = (N - NP) * (CTX - T0)
omp_idx = torch.randperm(n_eval, generator=g)[:OMP_N]
rows, curves = [], []
fl = lambda t: t.reshape(-1, D)

for L in LAYERS:
    X = torch.tensor(np.array(acts[L]))                       # [N, CTX, D]
    CF = torch.zeros_like(X)
    CF[:, 1:] = torch.tensor(np.array(cf_all[L]))[torch.tensor(inv)]
    mu = X[:NP, 1:].reshape(-1, D).mean(0)
    Xc, CFc = X - mu, CF - mu
    pos_mean = Xc[:NP].mean(0)                                # [CTX, D] mean centred state per position
    cnt = torch.arange(1, CTX).float().view(1, -1, 1)
    tgt = Xc[:, T0:]                                          # what we want to reconstruct (centred)
    Dn = load_sae(L).W_dec.detach()
    Dn = (Dn / Dn.norm(dim=1, keepdim=True)).double()

    def shrink(b):
        """Best scalar c for b (fit on the PCA split), so no baseline is penalised for its scale."""
        c = (b[:NP] * tgt[:NP]).sum() / (b[:NP] * b[:NP]).sum()
        return c * b, float(c)

    def causal_mean(Z):
        """Mean of Z over positions 1..t-1, for t = T0..CTX-1."""
        return (Z[:, 1:].cumsum(1) / cnt)[:, T0 - 2:-1]

    B = {}
    B["mean (state target)"] = (torch.zeros_like(tgt), 1.0)
    B["prev state, raw (round 1)"] = (Xc[:, T0 - 1:-1], 1.0)
    B["prev state, shrunk"] = shrink(Xc[:, T0 - 1:-1])
    B["running mean of passage"] = shrink(causal_mean(Xc))
    B["position mean"] = shrink(pos_mean[T0:].expand_as(tgt))
    tok, c_tok = shrink(CFc[:, T0:])
    B["token lookup"] = (tok, c_tok)
    # token lookup + causal mean of what the lookup missed so far in this passage
    miss = Xc - c_tok * CFc
    r1 = tgt - tok
    cm = causal_mean(miss)
    c2 = float((cm[:NP] * r1[:NP]).sum() / (cm[:NP] * cm[:NP]).sum())
    B["token lookup + running mean of misses"] = (tok + c2 * cm, c2)
    # ceiling for cheap linear prediction: ridge from [token lookup, running mean, prev state] (dense, not cheap)
    Fp = torch.cat([CFc[:, T0:], causal_mean(Xc), Xc[:, T0 - 1:-1]], -1)
    A, Y = Fp[:NP].reshape(-1, 3 * D).double(), fl(tgt[:NP]).double()
    lam = 1e-2 * (A * A).sum() / len(A)
    W = torch.linalg.solve(A.T @ A + lam * torch.eye(3 * D, dtype=torch.double), A.T @ Y).float()
    B["ridge on all three (dense, ceiling)"] = (Fp @ W, float("nan"))

    den = fl(tgt[NP:]).pow(2).sum(1)                          # ||x - mu||^2 per eval vector
    for name, (b, c) in B.items():
        r_fit, r = fl(tgt[:NP] - b[:NP]), fl(tgt[NP:] - b[NP:])
        frac = float(r.pow(2).sum() / den.sum())
        # basis B: PCA fitted on this baseline's own residuals, exact k = 0..768
        e = ((r @ pca_basis(r_fit)) ** 2).sort(dim=1, descending=True).values.cumsum(1)
        rem = torch.cat([e[:, -1:], e[:, -1:] - e], 1).clamp(min=0)
        ex_b = (1 - rem / den[:, None]).numpy()
        # basis D: OMP on the SAE decoder dictionary, k = 0..64, on a fixed sample
        ex_d = (1 - omp_resid(r[omp_idx], Dn) / den[omp_idx][:, None]).numpy()
        curves.append(dict(layer=L, baseline=name, **{f"k{k}": float(np.median(ex_d[:, k])) for k in range(OMP_K + 1)}))
        for p in PS:
            kb, kd = q(k_at(ex_b, p)), q(k_at(ex_d, p))
            rows.append(dict(layer=L, baseline=name, scale=c, resid_energy_frac=frac, p=p,
                             K_pca_median=kb[1], K_omp_p25=kd[0], K_omp_median=kd[1], K_omp_p75=kd[2]))
        r8 = [x for x in rows if x["layer"] == L and x["baseline"] == name and x["p"] == 0.8][0]
        print(f"L{L:>2} {name:<40} resid energy {frac:5.2f}  K@0.8 pca {r8['K_pca_median']:>5}  omp {r8['K_omp_median']}"
              f" ({r8['K_omp_p25']}-{r8['K_omp_p75']})", flush=True)

res = pd.DataFrame(rows)
res.to_csv("wrangle_results.csv", index=False)
cv = pd.DataFrame(curves)
cv.to_csv("wrangle_curves.csv", index=False)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, len(LAYERS), figsize=(4.2 * len(LAYERS), 4.2), sharey=True)
names = list(dict.fromkeys(cv.baseline))
cols = plt.cm.tab10(np.arange(len(names)))
for ax, L in zip(axes, LAYERS):
    for nm, col in zip(names, cols):
        y = cv[(cv.layer == L) & (cv.baseline == nm)].iloc[0, 2:].to_numpy(dtype=float)
        ax.plot(np.arange(OMP_K + 1), y, color=col, label=nm, lw=1.5)
    ax.axhline(0.8, color="k", lw=0.5, ls=":")
    ax.set_xscale("symlog", base=2, linthresh=1); ax.set_ylim(-0.4, 1); ax.set_title(f"layer {L}")
    ax.set_xlabel("k dictionary atoms (OMP oracle)")
axes[0].set_ylabel("median share of state energy explained")
axes[-1].legend(fontsize=6.5, loc="lower right")
plt.suptitle("State recovered from baseline + k SAE-dictionary atoms (k=0 is the baseline alone)")
plt.tight_layout()
plt.savefig("plots/wrangle_baselines.png", dpi=150)
print("done")
