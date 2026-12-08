"""Round 5: deltas across an EDIT instead of across tokens.

Change one token at position E=16 and run the model again. For every later position t > E compare
the state in the edited run, x'_t, with the state in the original run, x_t, at the same position.
Is d_t = x'_t - x_t small, and is it sparse?

Two edits: "random" (a token drawn from the corpus) and "near" (nearest token in embedding space).
Bases as in round 1: A neuron, B PCA (fitted on edit deltas from the 100-passage PCA split),
C SAE top-k (encode both runs, difference the features), D OMP oracle on the SAE dictionary.

Reported per layer:
  size        ||d||^2 / ||x' - mu||^2           (adjacent tokens gave 1.26-1.58; random pairs 2.0)
  K@0.8 own   entries to explain 80% of the delta itself
  K@0.95/0.99 state   entries so that  old state + top-k of delta  is within 5% / 1% of the new state's energy
Functional: patch  old + top-k delta  into layer L for positions > E and compare logits with the true edited run.

Run:  .venv/bin/python edit.py     (needs cache/ from run.py)
"""
import numpy as np
import pandas as pd
import torch

SEED, CTX, D, E = 0, 128, 768, 16
NP, N = 100, 300
LAYERS = list(range(1, 12))            # layer 0 input is embeddings only: an edit changes nothing downstream there
OMP_LAYERS = [2, 5, 8, 11]
OMP_K, OMP_N = 64, 1000
BINS = [1, 2, 3, 5, 9, 17, 33, 65, 112]
torch.manual_seed(SEED)
torch.set_grad_enabled(False)
g = torch.Generator().manual_seed(SEED)

tokens = torch.tensor(np.load("cache/tokens_300.npy"))
acts_old = np.load("cache/acts_300.npy", mmap_mode="r")
from transformer_lens import HookedTransformer
model = HookedTransformer.from_pretrained("gpt2", device="cpu")
NAMES = [f"blocks.{l}.hook_resid_pre" for l in range(12)]

# ---- the two edits
orig = tokens[:, E]
pool = tokens[:, 1:].reshape(-1)
rand = pool[torch.randint(0, len(pool), (N,), generator=g)]
while (rand == orig).any():
    m = rand == orig
    rand[m] = pool[torch.randint(0, len(pool), (int(m.sum()),), generator=g)]
We = torch.nn.functional.normalize(model.W_E, dim=1)
sim = We[orig] @ We.T
sim[torch.arange(N), orig] = -1
near = sim.argmax(1)
EDITS = {"random": rand, "near": near}
for nm, new in EDITS.items():
    print(nm, "examples:", [(model.tokenizer.decode(int(a)), model.tokenizer.decode(int(b))) for a, b in zip(orig[:6], new[:6])])


def edited(new):
    t = tokens.clone()
    t[:, E] = new
    return t


def new_states(toks):
    out = np.zeros((12, N, CTX - E - 1, D), dtype=np.float32)        # positions E+1..
    for i in range(0, N, 25):
        _, c = model.run_with_cache(toks[i:i + 25], names_filter=NAMES)
        for j, nm in enumerate(NAMES):
            out[j, i:i + 25] = c[nm][:, E + 1:].numpy()
    return out


def load_sae(layer):
    from sae_lens import SAE
    r = SAE.from_pretrained(release="gpt2-small-res-jb", sae_id=f"blocks.{layer}.hook_resid_pre", device="cpu")
    return (r[0] if isinstance(r, tuple) else r).eval()


def rem_orth(C):
    """Residual energy after keeping the top k = 0..D coordinates in an orthonormal basis."""
    e = (C ** 2).sort(dim=1, descending=True).values.cumsum(1)
    return torch.cat([e[:, -1:], (e[:, -1:] - e).clamp(min=0)], 1)


def rem_sae(df, W_dec, v, kmax=256, bs=128):
    """Residual energy of v after decoding the top k = 0..kmax feature differences (ranked by |df|*||dec||)."""
    dn, out = W_dec.norm(dim=1), []
    for i in range(0, len(df), bs):
        c, t = df[i:i + bs], v[i:i + bs]
        m = int(min(max((c != 0).sum(1).max().item(), 1), kmax))
        _, idx = (c.abs() * dn).topk(m, dim=1)
        cum = (c.gather(1, idx).unsqueeze(-1) * W_dec[idx]).cumsum(1)
        r = (t.unsqueeze(1) - cum).pow(2).sum(-1)                         # [b, m]
        r = torch.cat([t.pow(2).sum(1, keepdim=True), r, r[:, -1:].expand(-1, kmax - m)], 1)
        out.append(r)
    return torch.cat(out)


def rem_omp(target, Dn, kmax=OMP_K, bs=500):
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


def k_first(ok):
    ok = ok.numpy()
    return np.where(ok.any(1), ok.argmax(1).astype(float), np.inf)


def med(k):
    v = np.percentile(k, 50, method="lower")
    return v if np.isfinite(v) else "not reached"


def k_stats(rem, den, tag):
    """rem [n, K+1] residual energies of the delta; den [n] energy of the new centred state."""
    return {f"K80_own_{tag}": med(k_first(rem <= 0.2 * rem[:, :1])),
            f"K95_state_{tag}": med(k_first(rem <= 0.05 * den[:, None])),
            f"K99_state_{tag}": med(k_first(rem <= 0.01 * den[:, None]))}


def evaluate(toks_new, L=None, patch=None):
    """KL(true edited run || patched run) etc. on eval passages, predictions at positions E+1..CTX-2."""
    kl = dl = agree = 0.0
    n = 0
    for i in range(NP, N, 25):
        tb = toks_new[i:i + 25]
        lt = model(tb)[:, E + 1:-1].log_softmax(-1)
        if L is None:
            lp = patch[i - NP:i - NP + 25]
        else:
            def hook(act, hook, i=i):
                act[:, E + 1:] = patch[i - NP:i - NP + 25]
                return act
            lp = model.run_with_hooks(tb, fwd_hooks=[(f"blocks.{L}.hook_resid_pre", hook)])[:, E + 1:-1].log_softmax(-1)
        tg = tb[:, E + 2:].unsqueeze(-1)
        kl += float((lt.exp() * (lt - lp)).sum(-1).sum())
        dl += float((lt.gather(-1, tg) - lp.gather(-1, tg)).sum())
        agree += float((lt.argmax(-1) == lp.argmax(-1)).float().sum())
        n += lt.shape[0] * lt.shape[1]
    return dict(kl=kl / n, loss_increase=dl / n, top1_agreement=agree / n)


rows, drows, frows = [], [], []
dist = torch.arange(1, CTX - E).repeat(N - NP)                # distance from the edit, per eval vector
omp_idx = torch.randperm((N - NP) * (CTX - E - 1), generator=g)[:OMP_N]
fl = lambda t: t.reshape(-1, D)

for ename, new_tok in EDITS.items():
    toks_new = edited(new_tok)
    new_all = new_states(toks_new)
    # reference: ignore the edit entirely (use the original run's predictions)
    lp_orig = torch.cat([model(tokens[i:i + 25])[:, E + 1:-1].log_softmax(-1) for i in range(NP, N, 25)])
    frows.append(dict(edit=ename, layer=-1, patch="ignore the edit (original run's output)", **evaluate(toks_new, None, lp_orig)))
    print(ename, frows[-1], flush=True)
    del lp_orig
    for L in LAYERS:
        X0 = torch.tensor(np.array(acts_old[L][:, E + 1:]))
        X1 = torch.tensor(new_all[L])
        mu = torch.tensor(np.array(acts_old[L][:NP, 1:])).reshape(-1, D).mean(0)
        d_fit, d = fl(X1[:NP] - X0[:NP]), fl(X1[NP:] - X0[NP:])
        x0, x1 = fl(X0[NP:]), fl(X1[NP:])
        den = (x1 - mu).pow(2).sum(1)
        ratio = d.pow(2).sum(1) / den
        sae = load_sae(L)
        W_dec = sae.W_dec.detach()
        f0 = torch.cat([sae.encode(x0[i:i + 4000]) for i in range(0, len(x0), 4000)])
        f1 = torch.cat([sae.encode(x1[i:i + 4000]) for i in range(0, len(x1), 4000)])
        V = torch.linalg.eigh(d_fit.double().T @ d_fit.double())[1].flip(1).float()
        R = {"A": rem_orth(d), "B": rem_orth(d @ V), "C": rem_sae(f1 - f0, W_dec, d)}
        a0, a1 = f0 > 0, f1 > 0
        row = dict(edit=ename, layer=L,
                   size_mean=float(d.pow(2).sum() / den.sum()), size_median=float(ratio.median()),
                   cos_old_new=float(torch.nn.functional.cosine_similarity(x1 - mu, x0 - mu, dim=1).mean()),
                   L0=float(a1.sum(1).float().median()), nnz_df=float(((f1 - f0) != 0).sum(1).float().median()),
                   features_switched=float((a0 ^ a1).sum(1).float().median()),
                   jaccard=float(((a0 & a1).sum(1).float() / (a0 | a1).sum(1).float().clamp(min=1)).mean()),
                   C_ceiling_own=float((1 - R["C"][:, -1] / R["C"][:, 0]).median()))
        for tag, rem in R.items():
            row.update(k_stats(rem, den, tag))
        # state itself in the same bases, for comparison (K@0.8 of x' - mu)
        Vs = torch.linalg.eigh((fl(X0[:NP]) - mu).double().T @ (fl(X0[:NP]) - mu).double())[1].flip(1).float()
        row["K80_state_itself_B"] = med(k_first(rem_orth((x1 - mu) @ Vs) <= 0.2 * den[:, None]))
        rs = rem_sae(f1, W_dec, x1 - sae.b_dec.detach())
        row["K80_state_itself_C"] = med(k_first(rs <= 0.2 * den[:, None]))
        if L in OMP_LAYERS:
            Dn = (W_dec / W_dec.norm(dim=1, keepdim=True)).double()
            row.update(k_stats(rem_omp(d[omp_idx], Dn), den[omp_idx], "D"))
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            m = (dist >= lo) & (dist < hi)
            drows.append(dict(edit=ename, layer=L, dist_lo=lo, dist_hi=hi - 1, size_median=float(ratio[m].median()),
                              **k_stats(R["C"][m], den[m], "C"), **{k: v for k, v in k_stats(R["B"][m], den[m], "B").items()}))
        if L in OMP_LAYERS:
            sh = X0[NP:].shape
            C = d @ V
            def topk(M, k):
                return M * torch.zeros_like(M).scatter(1, M.abs().topk(k, 1).indices, 1.0)
            dfc = f1 - f0
            def sae_k(k):
                s, idx = (dfc.abs() * W_dec.norm(dim=1)).topk(k, 1)
                return torch.einsum("nk,nkd->nd", dfc.gather(1, idx), W_dec[idx])
            P = {"old state (no correction)": torch.zeros_like(d)}
            for k in (16, 64):
                P[f"old + top {k} neurons of delta"] = topk(d, k)
                P[f"old + top {k} PCA coords of delta"] = topk(C, k) @ V.T
                P[f"old + top {k} SAE features of delta"] = sae_k(k)
            for name, corr in P.items():
                frows.append(dict(edit=ename, layer=L, patch=name, **evaluate(toks_new, L, (x0 + corr).reshape(sh))))
                print(f"   func L{L} {name:<38}", {k: round(v, 4) for k, v in frows[-1].items() if isinstance(v, float)}, flush=True)
        del f0, f1, a0, a1, R

res, dres, fres = pd.DataFrame(rows), pd.DataFrame(drows), pd.DataFrame(frows)
res.to_csv("edit_results.csv", index=False)
dres.to_csv("edit_by_distance.csv", index=False)
fres.to_csv("edit_func.csv", index=False)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, en in zip(axes, EDITS):
    for L in [1, 2, 5, 8, 11]:
        dd = dres[(dres.edit == en) & (dres.layer == L)]
        ax.plot(dd.dist_lo, dd.size_median, marker="o", ms=3, label=f"layer {L}")
    ax.axhline(1.26, color="k", lw=0.6, ls=":"); ax.text(1.05, 1.35, "adjacent tokens (round 1, lowest)", fontsize=7)
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_title(f"edit: {en} token at position {E}")
    ax.set_xlabel("positions after the edit")
axes[0].set_ylabel("median ||x' - x||² / ||x' - mu||²"); axes[0].legend(fontsize=8)
plt.suptitle("Size of the change caused by editing one token, by distance and layer")
plt.tight_layout(); plt.savefig("plots/edit_size_by_distance.png", dpi=150); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
num = lambda s: pd.to_numeric(s, errors="coerce")
for ax, en in zip(axes, EDITS):
    dd = res[res.edit == en]
    for col, lab in [("K95_state_A", "A neuron"), ("K95_state_B", "B PCA"), ("K95_state_C", "C SAE top-k")]:
        ax.plot(dd.layer, num(dd[col]), marker="o", ms=3, label=lab)
    ax.plot(dd.layer, num(dd.K80_state_itself_C), marker="x", ms=4, ls="--", color="k", label="state from scratch, C SAE, to 80%")
    ax.set_yscale("symlog", base=2, linthresh=1); ax.set_xticks(LAYERS); ax.set_xlabel("layer"); ax.set_title(f"edit: {en}")
axes[0].set_ylabel("median entries so old + top-k delta is within 5% of new state"); axes[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig("plots/edit_k_by_layer.png", dpi=150)
print("done")
