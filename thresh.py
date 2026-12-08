"""Round 7: the every-layer scheme of round 6, with a magnitude THRESHOLD instead of top-k.

At each layer boundary L = 1..11 and each position after the edit:

    state_L  <-  old_state_L + keep_if_big( state_L computed by the scheme - old_state_L )

An entry of the change is kept only if its magnitude exceeds tau. Top-k forces k entries everywhere,
including where nothing changed; a threshold keeps many entries next to the edit and none far away.

Thresholds are in natural units per layer:
  SAE     tau = c x (median size of an active feature at that layer, |f| * ||dec||)
  neuron  tau = c x (RMS of one coordinate of the centred state at that layer)
  PCA     same unit as neuron, in the PCA basis fitted on true edit changes (PCA split)

Reported: KL from the true edited run, top-1 agreement, mean entries kept per position (averaged over
layers; overall and by distance from the edit), and the share of the true change missing at each layer.

Run:  .venv/bin/python thresh.py     (needs cache/ from run.py)
"""
import numpy as np
import pandas as pd
import torch

SEED, CTX, D, E = 0, 128, 768, 16
NP, N = 100, 300
LAYERS = list(range(1, 12))
T = CTX - E - 1
torch.manual_seed(SEED)
torch.set_grad_enabled(False)
g = torch.Generator().manual_seed(SEED)

tokens = torch.tensor(np.load("cache/tokens_300.npy"))
acts_old = np.load("cache/acts_300.npy", mmap_mode="r")
OLD = {L: torch.tensor(np.array(acts_old[L][:, E + 1:])) for L in LAYERS}
from transformer_lens import HookedTransformer
from sae_lens import SAE
model = HookedTransformer.from_pretrained("gpt2", device="cpu")
NAMES = [f"blocks.{l}.hook_resid_pre" for l in LAYERS]


def load_sae(layer):
    r = SAE.from_pretrained(release="gpt2-small-res-jb", sae_id=f"blocks.{layer}.hook_resid_pre", device="cpu")
    return (r[0] if isinstance(r, tuple) else r).eval()


SAES = {L: load_sae(L) for L in LAYERS}
DN = {L: SAES[L].W_dec.norm(dim=1) for L in LAYERS}
UNIT = {}
for L in LAYERS:
    x = OLD[L][:NP].reshape(-1, D)
    f = SAES[L].encode(x[:4000]) * DN[L]
    UNIT[L] = dict(sae=float(f[f > 0].median()), dense=float((x - x.mean(0)).pow(2).mean().sqrt()))
print("units (sae, dense):", {L: (round(u["sae"], 2), round(u["dense"], 2)) for L, u in UNIT.items()}, flush=True)

orig = tokens[:, E]
pool = tokens[:, 1:].reshape(-1)
rand = pool[torch.randint(0, len(pool), (N,), generator=g)]
while (rand == orig).any():
    m = rand == orig
    rand[m] = pool[torch.randint(0, len(pool), (int(m.sum()),), generator=g)]
We = torch.nn.functional.normalize(model.W_E, dim=1)
sim = We[orig] @ We.T
sim[torch.arange(N), orig] = -1
EDITS = {"random": rand, "near": sim.argmax(1)}


def sparsify(L, cur, old, basis, c, V):
    """Keep entries of (cur - old) whose magnitude exceeds the threshold. Returns (correction, entries kept [b, T])."""
    delta = cur - old
    if basis == "none":
        return torch.zeros_like(delta), torch.zeros(delta.shape[:2])
    if basis == "neuron":
        keep = delta.abs() > c * UNIT[L]["dense"]
        return delta * keep, keep.sum(-1).float()
    if basis == "pca":
        C = delta @ V[L]
        keep = C.abs() > c * UNIT[L]["dense"]
        return (C * keep) @ V[L].T, keep.sum(-1).float()
    sae = SAES[L]
    df = sae.encode(cur) - sae.encode(old)
    keep = df.abs() * DN[L] > c * UNIT[L]["sae"]
    return (df * keep) @ sae.W_dec, keep.sum(-1).float()


def evaluate(toks_new, cfg, V):
    kl_pos, kept_pos, agree, n = torch.zeros(T - 1), torch.zeros(T), 0.0, 0
    acc = {L: dict(arrive=0.0, den=0.0) for L in LAYERS}
    for i in range(NP, N, 25):
        tb = toks_new[i:i + 25]
        logits, cache = model.run_with_cache(tb, names_filter=NAMES)
        lt = logits[:, E + 1:-1].log_softmax(-1)
        true = {L: cache[f"blocks.{L}.hook_resid_pre"][:, E + 1:].clone() for L in LAYERS}
        del cache, logits
        hooks = []
        for L in LAYERS:
            def hook(act, hook, L=L, i=i):
                cur, old, tru = act[:, E + 1:], OLD[L][i:i + 25], true[L]
                acc[L]["den"] += float((tru - old).pow(2).sum())
                acc[L]["arrive"] += float((cur - tru).pow(2).sum())
                corr, kept = sparsify(L, cur, old, cfg["basis"], cfg["c"], V)
                kept_pos.add_(kept.sum(0))
                act[:, E + 1:] = old + corr
                return act
            hooks.append((f"blocks.{L}.hook_resid_pre", hook))
        lp = model.run_with_hooks(tb, fwd_hooks=hooks)[:, E + 1:-1].log_softmax(-1)
        kl_pos += (lt.exp() * (lt - lp)).sum(-1).sum(0)
        agree += float((lt.argmax(-1) == lp.argmax(-1)).float().sum())
        n += len(tb)
    kl_pos /= n
    kept_pos /= n * len(LAYERS)                    # mean entries kept per position per layer; index j = distance j+1
    out = dict(kl=float(kl_pos.mean()), top1_agreement=agree / (n * (T - 1)),
               kl_d1=float(kl_pos[0]), kl_d2_4=float(kl_pos[1:4].mean()),
               kl_d5_16=float(kl_pos[4:16].mean()), kl_d17plus=float(kl_pos[16:].mean()),
               kept_mean=float(kept_pos.mean()), kept_d1=float(kept_pos[0]), kept_d2_4=float(kept_pos[1:4].mean()),
               kept_d5_16=float(kept_pos[4:16].mean()), kept_d17plus=float(kept_pos[16:].mean()))
    for L in LAYERS:
        out[f"missing_arrive_L{L}"] = acc[L]["arrive"] / acc[L]["den"]
    return out


CONFIGS = [("ignore the change", dict(basis="none", c=0.0))]
CONFIGS += [(f"SAE features above {c} x unit", dict(basis="sae", c=c)) for c in (3.0, 1.0, 0.3, 0.1)]
CONFIGS += [(f"PCA coords above {c} x unit", dict(basis="pca", c=c)) for c in (1.0, 0.3, 0.1, 0.03)]
CONFIGS += [(f"neurons above {c} x unit", dict(basis="neuron", c=c)) for c in (1.0, 0.3, 0.1, 0.03)]
rows = []
for ename, new_tok in EDITS.items():
    toks_new = tokens.clone()
    toks_new[:, E] = new_tok
    V, fit = {}, {L: [] for L in LAYERS}
    for i in range(0, NP, 25):
        _, c = model.run_with_cache(toks_new[i:i + 25], names_filter=NAMES)
        for L in LAYERS:
            fit[L].append((c[f"blocks.{L}.hook_resid_pre"][:, E + 1:] - OLD[L][i:i + 25]).reshape(-1, D))
    for L in LAYERS:
        Df = torch.cat(fit[L]).double()
        V[L] = torch.linalg.eigh(Df.T @ Df)[1].flip(1).float()
    del fit
    for name, cfg in CONFIGS:
        r = dict(edit=ename, config=name, basis=cfg["basis"], c=cfg["c"], **evaluate(toks_new, cfg, V))
        rows.append(r)
        print(f"{ename:<6} {name:<34} KL {r['kl']:.4f}  top1 {r['top1_agreement']:.3f}  kept/pos {r['kept_mean']:7.2f} "
              f"(d1 {r['kept_d1']:.0f}, d2-4 {r['kept_d2_4']:.0f}, d5-16 {r['kept_d5_16']:.1f}, d17+ {r['kept_d17plus']:.2f})"
              f"  missing at L2/5/8/11: " + " ".join(f"{r[f'missing_arrive_L{L}']:.2f}" for L in (2, 5, 8, 11)), flush=True)

res = pd.DataFrame(rows)
res.to_csv("thresh_results.csv", index=False)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=False)
for ax, en in zip(axes, EDITS):
    d = res[res.edit == en]
    base = float(d[d.basis == "none"].kl.iloc[0])
    for b, col, lab in [("sae", "#d62728", "SAE features"), ("pca", "#1f77b4", "PCA coords"), ("neuron", "#888888", "neurons")]:
        dd = d[d.basis == b].sort_values("kept_mean")
        ax.plot(dd.kept_mean.clip(lower=1e-2), dd.kl, marker="o", color=col, label=lab)
    ax.axhline(base, color="k", lw=0.8, ls=":", label="ignore the change")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(f"edit: {en}")
    ax.set_xlabel("mean entries kept per position per layer (of 768 / 24,576)")
axes[0].set_ylabel("KL from the true edited run (nats)"); axes[0].legend(fontsize=8)
plt.suptitle("Threshold corrections at every layer: output error versus entries kept")
plt.tight_layout(); plt.savefig("plots/thresh.png", dpi=150)
print("done")
