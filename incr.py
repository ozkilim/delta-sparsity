"""Round 8: an incremental forward pass after a one-token edit, with the arithmetic counted.

The original run is cached. After the token at position E changes, each layer is updated from the
CHANGE only, never recomputed from scratch (except position E itself, which is recomputed in full).
For every later position p the pass keeps three sparse changes per layer, each cut by a threshold:

  dx   change of the residual stream entering the block        (768 coords)
  dz   change of the attention heads' mixed values (hook_z)     (12 x 64 coords)
  dm   change of the MLP's post-GELU activations                (3072 coords)

Everything between those three cuts is exact, by linearity:
  LayerNorm      new norm from the old norm and dx; output = rescaled old output + scaled dx
  Q, K, V        old + (columns of W_Q/W_K/W_V for the kept dx coords)        cost ~ (k_x + 2) * 768 each
  scores, mix    recomputed for (p, j) pairs where the query p or the source j changed
  W_O            columns for the kept dz coords                                cost k_z * 768
  W_in           columns of W_in for dx, of (W_in W_O) for dz                  cost (k_x + k_z + 2) * 3072
  GELU           elementwise on the 3072 pre-activations
  W_out          columns for the kept dm coords                                cost k_m * 768

VALUES are computed here with ordinary dense tensor ops: they equal what the sparse algorithm would
produce, because only the three thresholded changes are approximate. COST is the multiply-add count
of that sparse algorithm, from the actual number of kept entries (falling back to the dense cost
when a change is not sparse). No wall-clock claim is made.

Baseline cost: recomputing positions E..127 in full (what a key/value cache already allows).
The unembedding is excluded from both (only the last position's logits are needed in practice).

Run:  .venv/bin/python incr.py
"""
import math
import numpy as np
import pandas as pd
import torch

SEED, CTX, D, H, DH, DM = 0, 128, 768, 12, 64, 3072
NP, N = 100, 300
torch.manual_seed(SEED)
torch.set_grad_enabled(False)

tokens = torch.tensor(np.load("cache/tokens_300.npy"))
from transformer_lens import HookedTransformer
model = HookedTransformer.from_pretrained("gpt2", device="cpu")
assert model.cfg.normalization_type == "LNPre" and model.cfg.act_fn == "gelu_new" and model.cfg.attn_scale == 8.0
EPS = model.cfg.eps
P = torch.arange(CTX)
CAUSAL = torch.tril(torch.ones(CTX, CTX, dtype=torch.bool))


def ln(x):
    x = x - x.mean(-1, keepdim=True)
    return x / (x.pow(2).mean(-1, keepdim=True) + EPS).sqrt()


def gelu_new(x):
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))))


def names(n):
    return n.endswith(("hook_resid_pre", "attn.hook_z", "hook_attn_out", "mlp.hook_post", "hook_mlp_out")) or n == "blocks.11.hook_resid_post"


def units():
    """Natural size of one coordinate of x, z and the MLP activations at each layer (from the PCA split)."""
    _, c = model.run_with_cache(tokens[:50], names_filter=names)
    u = []
    for L in range(12):
        x = c[f"blocks.{L}.hook_resid_pre"][:, 1:]
        u.append(dict(x=float((x - x.mean((0, 1))).pow(2).mean().sqrt()),
                      z=float(c[f"blocks.{L}.attn.hook_z"][:, 1:].pow(2).mean().sqrt()),
                      m=float(c[f"blocks.{L}.mlp.hook_post"][:, 1:].pow(2).mean().sqrt())))
    return u


UNIT = units()
DENSE_POS = lambda p: 3 * D * D + (p + 1) * (2 * D + H) + D * D + D * DM + DM + DM * D + 6 * D   # one block, one position


def incremental(tok_old, tok_new, E, cfg):
    """Returns logits of the incremental pass, cost counters, mean kept entries."""
    b = len(tok_old)
    _, c = model.run_with_cache(tok_old, names_filter=names)
    suffix = (P > E).view(1, CTX, 1)
    after = (P > E)
    win = cfg.get("window")
    live = suffix if win is None else ((P > E) & (P <= E + win)).view(1, CTX, 1)   # where changes may be kept
    cx, cz, cm = cfg["cx"], cfg["cz"], cfg["cm"]
    delta = torch.zeros(b, CTX, D)
    delta[:, E] = model.W_E[tok_new[:, E]] - model.W_E[tok_old[:, E]]
    cost = dict(qkv=0.0, attn=0.0, wo=0.0, win=0.0, gelu=0.0, wout=0.0, misc=0.0)
    kept = dict(x=0.0, z=0.0, m=0.0)
    at_E = (P == E).view(1, CTX)
    for L in range(12):
        blk = model.blocks[L]
        x_old = c[f"blocks.{L}.hook_resid_pre"]
        # ---- cut 1: residual change
        keep = ((delta.abs() > cx * UNIT[L]["x"]) & live) | ~suffix
        delta = delta * keep
        kx = (delta != 0).sum(-1).float()                                   # [b, CTX]
        x = x_old + delta
        y = ln(x)
        q = torch.einsum("bpd,hde->bphe", y, blk.attn.W_Q) + blk.attn.b_Q
        k = torch.einsum("bpd,hde->bphe", y, blk.attn.W_K) + blk.attn.b_K
        v = torch.einsum("bpd,hde->bphe", y, blk.attn.W_V) + blk.attn.b_V
        sc = torch.einsum("bphe,bshe->bhps", q, k) / 8.0
        A = sc.masked_fill(~CAUSAL, float("-inf")).softmax(-1)
        z = torch.einsum("bhps,bshe->bphe", A, v)
        # ---- cut 2: change of the heads' mixed values
        dz = (z - c[f"blocks.{L}.attn.hook_z"]).reshape(b, CTX, D)
        dz = dz * (((dz.abs() > cz * UNIT[L]["z"]) & live) | at_E.unsqueeze(-1))
        dz[:, :E] = 0
        kz = (dz != 0).sum(-1).float()
        dattn = torch.einsum("bphe,hed->bpd", dz.reshape(b, CTX, H, DH), blk.attn.W_O)
        dmid = delta + dattn
        mid = x_old + c[f"blocks.{L}.hook_attn_out"] + dmid
        post = gelu_new(ln(mid) @ blk.mlp.W_in + blk.mlp.b_in)
        # ---- cut 3: change of the MLP activations
        dm = post - c[f"blocks.{L}.mlp.hook_post"]
        dm = dm * (((dm.abs() > cm * UNIT[L]["m"]) & live) | at_E.unsqueeze(-1))
        dm[:, :E] = 0
        km = (dm != 0).sum(-1).float()
        delta = dmid + dm @ blk.mlp.W_out                                   # change of the next block's input

        # ---- cost of the sparse algorithm for this block (positions after E; E itself is dense)
        qchg = (kx > 0) & after                                             # query / key / value changed here
        src = qchg | at_E                                                   # changed sources
        pairs = torch.where(qchg, (P + 1).float().expand(b, CTX), src.float().cumsum(1))
        touched = ((kx + kz) > 0) & after
        cost["qkv"] += float((torch.minimum(3 * (kx + 2) * D, torch.tensor(3.0 * D * D)) * qchg).sum())
        cost["attn"] += float((pairs * (2 * D + H) * live.view(1, CTX)).sum())     # nothing is computed outside the live region
        cost["wo"] += float((kz.clamp(max=D) * D * after).sum())
        cost["win"] += float(((kx + kz + 2).clamp(max=D) * DM * touched).sum())
        cost["gelu"] += float((DM * touched).sum())
        cost["wout"] += float((km.clamp(max=DM) * D * after).sum())
        cost["misc"] += float((6 * D * (touched | qchg)).sum())
        cost["misc"] += b * DENSE_POS(E)                                    # position E, recomputed in full
        for nm, kk in (("x", kx), ("z", kz), ("m", km)):
            kept[nm] += float((kk * after).sum()) / (b * (CTX - E - 1) * 12)
    logits = model.unembed(ln(c["blocks.11.hook_resid_post"] + delta))
    base = b * 12 * sum(DENSE_POS(p) for p in range(E, CTX))
    return logits, cost, kept, base


def evaluate(E, new_tok, cfg):
    kl = agree = n = 0.0
    cost, kept, base = None, None, 0.0
    for i in range(NP, N, 25):
        t_old = tokens[i:i + 25]
        t_new = t_old.clone()
        t_new[:, E] = new_tok[i:i + 25]
        lt = model(t_new)[:, E + 1:-1].log_softmax(-1)
        if cfg == "ignore":
            lp = model(t_old)[:, E + 1:-1].log_softmax(-1)
        else:
            lg, cst, kp, bs = incremental(t_old, t_new, E, cfg)
            lp = lg[:, E + 1:-1].log_softmax(-1)
            cost = cst if cost is None else {k: cost[k] + v for k, v in cst.items()}
            kept = kp if kept is None else {k: kept[k] + v for k, v in kp.items()}
            base += bs
        kl += float((lt.exp() * (lt - lp)).sum(-1).sum())
        agree += float((lt.argmax(-1) == lp.argmax(-1)).float().sum())
        n += lt.shape[0] * lt.shape[1]
    out = dict(kl=kl / n, top1_agreement=agree / n)
    if cost is not None:
        nb = (N - NP) / 25
        out.update(cost_ratio=sum(cost.values()) / base, **{f"cost_{k}": v / base for k, v in cost.items()},
                   **{f"kept_{k}": v / nb for k, v in kept.items()})
    return out


def draw_edits(E, g):
    orig, pool = tokens[:, E], tokens[:, 1:].reshape(-1)
    rand = pool[torch.randint(0, len(pool), (N,), generator=g)]
    while (rand == orig).any():
        m = rand == orig
        rand[m] = pool[torch.randint(0, len(pool), (int(m.sum()),), generator=g)]
    We = torch.nn.functional.normalize(model.W_E, dim=1)
    sim = We[orig] @ We.T
    sim[torch.arange(N), orig] = -1
    return {"random": rand, "near": sim.argmax(1)}


same = lambda c: dict(cx=c, cz=c, cm=c)
INF = float("inf")
CONFIGS = [("ignore the change", "ignore"),
           ("sanity: thresholds off (must be exact)", same(0.0))]
CONFIGS += [(f"threshold {c} x unit on all three", same(c)) for c in (1.0, 0.3, 0.1, 0.03, 0.01)]
CONFIGS += [("threshold 0.1 on dx only (dz, dm exact)", dict(cx=0.1, cz=0.0, cm=0.0)),
            ("threshold 0.1 on dz, dm only (dx exact)", dict(cx=0.0, cz=0.1, cm=0.1)),
            ("dx 0.1, dz 0.03, dm 0.03", dict(cx=0.1, cz=0.03, cm=0.03)),
            ("dx 0.03, dz 0.1, dm 0.1", dict(cx=0.03, cz=0.1, cm=0.1))]
CONFIGS += [(f"recompute {w} positions after the edit in full, reuse the rest", dict(cx=0.0, cz=0.0, cm=0.0, window=w)) for w in (2, 4, 8, 16, 32)]
CONFIGS += [(f"threshold 0.1 inside a {w}-position window, reuse the rest", dict(cx=0.1, cz=0.1, cm=0.1, window=w)) for w in (16, 32)]

rows = []
for E, subset in ((16, None), (64, {0, 4, 5, 13}), (100, {0, 4, 5, 13})):
    edits = draw_edits(E, torch.Generator().manual_seed(SEED))
    for ename, new_tok in edits.items():
        if E != 16 and ename == "near":
            continue
        for ci, (name, cfg) in enumerate(CONFIGS):
            if subset is not None and ci not in subset:
                continue
            r = dict(edit_pos=E, edit=ename, config=name, **evaluate(E, new_tok, cfg))
            rows.append(r)
            print(f"E={E:<3} {ename:<6} {name:<62} KL {r['kl']:.5f}  top1 {r['top1_agreement']:.3f}"
                  + (f"  cost {100 * r['cost_ratio']:5.1f}% of full  kept x/z/m {r['kept_x']:.1f}/{r['kept_z']:.1f}/{r['kept_m']:.1f}"
                     if "cost_ratio" in r else ""), flush=True)
            if name.startswith("sanity"):
                assert r["kl"] < 1e-5, "incremental pass with thresholds off does not reproduce the edited run"

res = pd.DataFrame(rows)
res.to_csv("incr_results.csv", index=False)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, en in zip(axes, ("random", "near")):
    d = res[(res.edit == en) & (res.edit_pos == 16)]
    th = d[d.config.str.contains("on all three")].sort_values("cost_ratio")
    wn = d[d.config.str.startswith("recompute")].sort_values("cost_ratio")
    ax.plot(100 * th.cost_ratio, th.kl, marker="o", color="#d62728", label="incremental, thresholded changes")
    ax.plot(100 * wn.cost_ratio, wn.kl, marker="s", color="#1f77b4", label="recompute a window in full, reuse the rest")
    ax.axhline(float(d[d.config == "ignore the change"].kl.iloc[0]), color="k", lw=0.8, ls=":", label="ignore the change (0% cost)")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(f"edit: {en} token at position 16")
    ax.set_xlabel("multiply-adds, % of recomputing every position after the edit")
axes[0].set_ylabel("KL from the true edited run (nats)"); axes[0].legend(fontsize=8)
plt.suptitle("Incremental forward pass after a one-token edit: output error versus arithmetic")
plt.tight_layout(); plt.savefig("plots/incr.png", dpi=150)
print("done")
