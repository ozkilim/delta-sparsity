"""Round 6: does a sparse correction survive being carried through the layers?

Round 5 patched  old state + top-k correction  into ONE layer, with the correction chosen from the
true edited state. An incremental scheme has to do it at EVERY layer, on its own (already
approximate) states. Here, for the edited prompt, at each layer boundary L = 1..11 and each
position after the edit:

    state_L  <-  old_state_L + top-k( state_L computed by the scheme - old_state_L )

so the scheme never sees the true edited state: errors made at one layer feed the next.
Position 16 (the edited token) and everything before it are computed normally.

Configs: top-k in SAE features / PCA / neurons, at all layers; the same restricted to a window of
positions right after the edit; and single-layer injections to trace how the error evolves downstream.

Reported: KL from the true edited run (overall and by distance from the edit), top-1 agreement,
and per layer the share of the true change that is missing from the state arriving at that layer.

Run:  .venv/bin/python prop.py     (needs cache/ from run.py)
"""
import numpy as np
import pandas as pd
import torch

SEED, CTX, D, E = 0, 128, 768, 16
NP, N = 100, 300
LAYERS = list(range(1, 12))
torch.manual_seed(SEED)
torch.set_grad_enabled(False)
g = torch.Generator().manual_seed(SEED)

tokens = torch.tensor(np.load("cache/tokens_300.npy"))
acts_old = np.load("cache/acts_300.npy", mmap_mode="r")
OLD = {L: torch.tensor(np.array(acts_old[L][:, E + 1:])) for L in LAYERS}        # [N, 111, D]
from transformer_lens import HookedTransformer
from sae_lens import SAE
model = HookedTransformer.from_pretrained("gpt2", device="cpu")
NAMES = [f"blocks.{l}.hook_resid_pre" for l in LAYERS]


def load_sae(layer):
    r = SAE.from_pretrained(release="gpt2-small-res-jb", sae_id=f"blocks.{layer}.hook_resid_pre", device="cpu")
    return (r[0] if isinstance(r, tuple) else r).eval()


SAES = {L: load_sae(L) for L in LAYERS}

# ---- same two edits as edit.py (same seed, same draws)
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


def topk_mask(M, k):
    return M * torch.zeros_like(M).scatter(-1, M.abs().topk(k, -1).indices, 1.0)


def sparsify(L, cur, old, basis, k, V):
    """Top-k approximation of (cur - old) in the given basis. cur, old: [b, T, D]."""
    delta = cur - old
    if k == 0:
        return torch.zeros_like(delta)
    if basis == "neuron":
        return topk_mask(delta, k)
    if basis == "pca":
        return topk_mask(delta @ V[L], k) @ V[L].T
    sae = SAES[L]
    W = sae.W_dec
    df = sae.encode(cur) - sae.encode(old)
    _, idx = (df.abs() * W.norm(dim=1)).topk(k, -1)
    out = torch.zeros_like(delta)
    for j in range(0, k, 16):                                   # chunked to bound memory
        out += torch.einsum("btk,btkd->btd", df.gather(-1, idx[..., j:j + 16]), W[idx[..., j:j + 16]])
    return out


def evaluate(toks_new, cfg, V):
    """Run the scheme on the eval passages. cfg: dict(basis, k, layers, window)."""
    T = CTX - E - 1
    kl_pos, agree, n = torch.zeros(T - 1), 0.0, 0
    acc = {L: dict(arrive=0.0, leave=0.0, den=0.0) for L in LAYERS}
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
                if L in cfg["layers"]:
                    corr = sparsify(L, cur, old, cfg["basis"], cfg["k"], V)
                    if cfg.get("window"):
                        corr[:, cfg["window"]:] = 0
                    act[:, E + 1:] = old + corr
                acc[L]["leave"] += float((act[:, E + 1:] - tru).pow(2).sum())
                return act
            hooks.append((f"blocks.{L}.hook_resid_pre", hook))
        lp = model.run_with_hooks(tb, fwd_hooks=hooks)[:, E + 1:-1].log_softmax(-1)
        kl_pos += (lt.exp() * (lt - lp)).sum(-1).sum(0)
        agree += float((lt.argmax(-1) == lp.argmax(-1)).float().sum())
        n += len(tb)
    kl_pos /= n                                                 # index j = prediction made at distance j+1
    out = dict(kl=float(kl_pos.mean()), top1_agreement=agree / (n * (T - 1)),
               kl_d1=float(kl_pos[0]), kl_d2_4=float(kl_pos[1:4].mean()),
               kl_d5_16=float(kl_pos[4:16].mean()), kl_d17plus=float(kl_pos[16:].mean()))
    for L in LAYERS:
        out[f"missing_arrive_L{L}"] = acc[L]["arrive"] / acc[L]["den"]
        out[f"missing_leave_L{L}"] = acc[L]["leave"] / acc[L]["den"]
    return out


ALL = set(LAYERS)
CONFIGS = [
    ("ignore the change at every layer (k=0)", dict(basis="neuron", k=0, layers=ALL)),
    ("every layer: top 4 SAE features", dict(basis="sae", k=4, layers=ALL)),
    ("every layer: top 16 SAE features", dict(basis="sae", k=16, layers=ALL)),
    ("every layer: top 64 SAE features", dict(basis="sae", k=64, layers=ALL)),
    ("every layer: top 16 PCA coords", dict(basis="pca", k=16, layers=ALL)),
    ("every layer: top 64 PCA coords", dict(basis="pca", k=64, layers=ALL)),
    ("every layer: top 16 neurons", dict(basis="neuron", k=16, layers=ALL)),
    ("every layer: top 64 neurons", dict(basis="neuron", k=64, layers=ALL)),
    ("every layer: top 16 SAE features, first 8 positions only", dict(basis="sae", k=16, layers=ALL, window=8)),
    ("every layer: top 64 SAE features, first 8 positions only", dict(basis="sae", k=64, layers=ALL, window=8)),
    ("every layer: exact change, first 8 positions only", dict(basis="neuron", k=D, layers=ALL, window=8)),
    ("layer 2 only: top 16 SAE features", dict(basis="sae", k=16, layers={2})),
    ("layer 5 only: top 16 SAE features", dict(basis="sae", k=16, layers={5})),
    ("layer 8 only: top 16 SAE features", dict(basis="sae", k=16, layers={8})),
    ("sanity: exact change at every layer", dict(basis="neuron", k=D, layers=ALL)),
]
NEAR_SUBSET = {0, 2, 3, 5, 8, 9}
rows = []
for ename, new_tok in EDITS.items():
    toks_new = tokens.clone()
    toks_new[:, E] = new_tok
    # PCA bases from the true changes on the PCA split
    V = {}
    fit = {L: [] for L in LAYERS}
    for i in range(0, NP, 25):
        _, c = model.run_with_cache(toks_new[i:i + 25], names_filter=NAMES)
        for L in LAYERS:
            fit[L].append((c[f"blocks.{L}.hook_resid_pre"][:, E + 1:] - OLD[L][i:i + 25]).reshape(-1, D))
    for L in LAYERS:
        Df = torch.cat(fit[L]).double()
        V[L] = torch.linalg.eigh(Df.T @ Df)[1].flip(1).float()
    del fit
    for ci, (name, cfg) in enumerate(CONFIGS):
        if ename == "near" and ci not in NEAR_SUBSET:
            continue
        r = dict(edit=ename, config=name, **evaluate(toks_new, cfg, V))
        rows.append(r)
        print(f"{ename:<6} {name:<58} KL {r['kl']:.4f} (d1 {r['kl_d1']:.3f}, d2-4 {r['kl_d2_4']:.3f}, d5-16 {r['kl_d5_16']:.4f}, d17+ {r['kl_d17plus']:.4f})"
              f"  top1 {r['top1_agreement']:.3f}  missing arriving at L2/5/8/11: "
              + " ".join(f"{r[f'missing_arrive_L{L}']:.2f}" for L in (2, 5, 8, 11)), flush=True)

res = pd.DataFrame(rows)
res.to_csv("prop_results.csv", index=False)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
d = res[res.edit == "random"]
for _, r in d.iterrows():
    if "sanity" in r.config or "first 8 positions" in r.config and "SAE" in r.config:
        continue                                   # sanity is ~0; windowed SAE overlaps the unwindowed lines
    single = "only:" in r.config
    axes[0].plot(LAYERS, [r[f"missing_arrive_L{L}"] for L in LAYERS], marker="o", ms=3,
                 ls=":" if single else "-", label=r.config)
axes[0].set_yscale("log"); axes[0].set_ylim(0.02, 1e11); axes[0].set_xlim(1.8, 11.2); axes[0].set_xticks(LAYERS); axes[0].set_xlabel("layer")
axes[0].set_ylabel("share of the true change missing from the arriving state")
axes[0].set_title("Error carried through the layers (random edit)"); axes[0].legend(fontsize=6.5, loc='upper left')
dd = d[~d.config.str.contains("only:")]
axes[1].barh(range(len(dd)), dd.kl, color="#1f77b4")
axes[1].set_yticks(range(len(dd))); axes[1].set_yticklabels(dd.config, fontsize=7); axes[1].invert_yaxis()
axes[1].set_xlabel("KL from the true edited run (nats)"); axes[1].set_title("Output error of each scheme")
plt.tight_layout(); plt.savefig("plots/prop.png", dpi=150)
print("done")
