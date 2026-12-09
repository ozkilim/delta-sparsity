"""Round 9: wall-clock time of a real sparse incremental pass versus dense recomputation.

Round 8 counted multiply-adds. Here the incremental pass is actually implemented with sparse
matrices (scipy CSR x dense) and timed on this machine's CPU, one passage at a time, against:

  dense, full     recompute every position from the edit on, reusing cached keys/values of the prefix
  dense, window   recompute only the W positions after the edit, reuse old states for the rest

All three use the same framework (torch dense ops backed by Apple Accelerate; scipy for sparse products),
the same cached intermediates of the original run (built outside the timer), and float32.
Timed region: the 12 transformer blocks. Embedding and unembedding are outside it for all methods.
Correctness is checked: KL from the true edited run is computed from each method's final states.

Run:  .venv/bin/python timed.py [--threads N]
"""
import argparse, math, time
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=0)
args = ap.parse_args()
if args.threads:
    torch.set_num_threads(args.threads)
SEED, CTX, D, H, DH, DM, E = 0, 128, 768, 12, 64, 3072, 16
NP, N = 100, 300
T = CTX - E - 1
torch.manual_seed(SEED)
torch.set_grad_enabled(False)

tokens = torch.tensor(np.load("cache/tokens_300.npy"))
from transformer_lens import HookedTransformer
model = HookedTransformer.from_pretrained("gpt2", device="cpu")
EPS = model.cfg.eps
C = math.sqrt(2.0 / math.pi)


def ln_scale(x):
    xc = x - x.mean(-1, keepdim=True)
    s = (xc.pow(2).mean(-1, keepdim=True) + EPS).sqrt()
    return xc / s, s


def gelu_new(x):
    return 0.5 * x * (1.0 + torch.tanh(C * (x + 0.044715 * x.pow(3))))


# ---- weights, laid out once
Wt = []
for blk in model.blocks:
    a = blk.attn
    flat = lambda W: W.permute(1, 0, 2).reshape(D, D)               # [H, D, DH] -> [D, H*DH]
    Wqkv = torch.cat([flat(a.W_Q), flat(a.W_K), flat(a.W_V)], 1).contiguous()
    bqkv = torch.cat([a.b_Q.reshape(-1), a.b_K.reshape(-1), a.b_V.reshape(-1)])
    WO = a.W_O.reshape(D, D).contiguous()
    Win, Wout = blk.mlp.W_in.contiguous(), blk.mlp.W_out.contiguous()
    Wt.append(dict(Wqkv=Wqkv, bqkv=bqkv, wqkv1=Wqkv.sum(0), WO=WO, bO=a.b_O, Win=Win, bin=blk.mlp.b_in, win1=Win.sum(0),
                   Wout=Wout, bout=blk.mlp.b_out, Wstack=torch.cat([Win, WO @ Win], 0).contiguous(),
                   Wqkv_n=Wqkv.numpy(), WO_n=WO.numpy(), Wstack_n=None, Wout_n=Wout.numpy()))
    Wt[-1]["Wstack_n"] = Wt[-1]["Wstack"].numpy()
UNIT = []


def names(n):
    return n.endswith(("hook_resid_pre", "attn.hook_q", "attn.hook_k", "attn.hook_v", "attn.hook_z", "hook_attn_out",
                       "mlp.hook_pre", "mlp.hook_post", "hook_mlp_out", "ln1.hook_scale", "ln2.hook_scale")) or n == "blocks.11.hook_resid_post"


def old_cache(tok):
    """Intermediates of the original run for one passage (built outside the timed region)."""
    _, c = model.run_with_cache(tok[None], names_filter=names)
    out = []
    for L in range(12):
        g = lambda nm: c[f"blocks.{L}.{nm}"][0]
        out.append(dict(x=g("hook_resid_pre"), qkv=torch.cat([g("attn.hook_q").reshape(CTX, D), g("attn.hook_k").reshape(CTX, D),
                                                             g("attn.hook_v").reshape(CTX, D)], 1).contiguous(),
                        z=g("attn.hook_z").reshape(CTX, D), attn=g("hook_attn_out"), pre=g("mlp.hook_pre"), post=g("mlp.hook_post"),
                        s1=g("ln1.hook_scale"), s2=g("ln2.hook_scale")))
    return out, c["blocks.11.hook_resid_post"][0]


def attention(q, k_all, v_all, first):
    """q: rows for positions first..first+n-1, [n, D]; k_all, v_all: positions 0..first+n-1."""
    n, m = q.shape[0], k_all.shape[0]
    sc = torch.einsum("phe,she->hps", q.view(n, H, DH), k_all.view(m, H, DH)) / 8.0
    mask = torch.arange(m)[None, :] > (first + torch.arange(n))[:, None]
    A = sc.masked_fill(mask, float("-inf")).softmax(-1)
    return torch.einsum("hps,she->phe", A, v_all.view(m, H, DH)).reshape(n, D)


def dense_block(L, x, old, first):
    """Standard block on rows first..first+n-1, using cached keys/values for positions before `first`."""
    w = Wt[L]
    qkv = ln_scale(x)[0] @ w["Wqkv"] + w["bqkv"]
    n = x.shape[0]
    k_all = torch.cat([old[L]["qkv"][:first, D:2 * D], qkv[:, D:2 * D]])
    v_all = torch.cat([old[L]["qkv"][:first, 2 * D:], qkv[:, 2 * D:]])
    mid = x + attention(qkv[:, :D], k_all, v_all, first) @ w["WO"] + w["bO"]
    out = mid + gelu_new(ln_scale(mid)[0] @ w["Win"] + w["bin"]) @ w["Wout"] + w["bout"]
    return out, qkv


def dense_pass(old, final_old, dE, n):
    """Recompute positions E..E+n-1 in full; later positions keep their old final state."""
    x = old[0]["x"][E:E + n].clone()
    x[0] += dE
    for L in range(12):
        x, _ = dense_block(L, x, old, E)
    out = final_old.clone()
    out[E:E + n] = x
    return out


def csr(M):
    return sp.csr_matrix(M.numpy())


def sparse_pass(old, final_old, dE, c):
    """Incremental pass: position E dense, positions after it from thresholded sparse changes."""
    xE = old[0]["x"][E:E + 1].clone()
    xE[0] += dE
    delta = torch.zeros(T, D)
    for L in range(12):
        w, o, u = Wt[L], old[L], UNIT[L]
        xE_next, qkvE = dense_block(L, xE, old, E)
        # cut 1
        delta = torch.where(delta.abs() > c * u["x"], delta, torch.zeros(()))
        xc, s1 = ln_scale(o["x"][E + 1:] + delta)
        Sx = csr(delta)
        lin = torch.from_numpy(Sx @ w["Wqkv_n"]) - delta.mean(1, keepdim=True) * w["wqkv1"]
        qkv = (o["s1"][E + 1:] / s1) * (o["qkv"][E + 1:] - w["bqkv"]) + w["bqkv"] + lin / s1
        k_all = torch.cat([o["qkv"][:E, D:2 * D], qkvE[:, D:2 * D], qkv[:, D:2 * D]])
        v_all = torch.cat([o["qkv"][:E, 2 * D:], qkvE[:, 2 * D:], qkv[:, 2 * D:]])
        # cut 2
        dz = attention(qkv[:, :D], k_all, v_all, E + 1) - o["z"][E + 1:]
        dz = torch.where(dz.abs() > c * u["z"], dz, torch.zeros(()))
        dmid = delta + torch.from_numpy(csr(dz) @ w["WO_n"])
        _, s2 = ln_scale(o["x"][E + 1:] + o["attn"][E + 1:] + dmid)
        lin = torch.from_numpy(csr(torch.cat([delta, dz], 1)) @ w["Wstack_n"]) - dmid.mean(1, keepdim=True) * w["win1"]
        pre = (o["s2"][E + 1:] / s2) * (o["pre"][E + 1:] - w["bin"]) + w["bin"] + lin / s2
        # cut 3
        dm = gelu_new(pre) - o["post"][E + 1:]
        dm = torch.where(dm.abs() > c * u["m"], dm, torch.zeros(()))
        delta = dmid + torch.from_numpy(csr(dm) @ w["Wout_n"])
        xE = xE_next
    out = final_old.clone()
    out[E] = xE[0]
    out[E + 1:] += delta
    return out


# ---- units (same definition as incr.py)
_, c0 = model.run_with_cache(tokens[:50], names_filter=names)
for L in range(12):
    x = c0[f"blocks.{L}.hook_resid_pre"][:, 1:]
    UNIT.append(dict(x=float((x - x.mean((0, 1))).pow(2).mean().sqrt()), z=float(c0[f"blocks.{L}.attn.hook_z"][:, 1:].pow(2).mean().sqrt()),
                     m=float(c0[f"blocks.{L}.mlp.hook_post"][:, 1:].pow(2).mean().sqrt())))
del c0

g = torch.Generator().manual_seed(SEED)
orig, pool = tokens[:, E], tokens[:, 1:].reshape(-1)
rand = pool[torch.randint(0, len(pool), (N,), generator=g)]
while (rand == orig).any():
    m = rand == orig
    rand[m] = pool[torch.randint(0, len(pool), (int(m.sum()),), generator=g)]

METHODS = [("dense, full (112 positions)", lambda o, f, d: dense_pass(o, f, d, CTX - E))]
METHODS += [(f"dense, window of {w} positions", lambda o, f, d, w=w: dense_pass(o, f, d, w + 1)) for w in (2, 4, 8, 16, 32)]
METHODS += [(f"sparse incremental, threshold {c}", lambda o, f, d, c=c: sparse_pass(o, f, d, c)) for c in (1.0, 0.3, 0.1, 0.03)]
times = {n: [] for n, _ in METHODS}
kls = {n: 0.0 for n, _ in METHODS}
kl_ignore = 0.0
for i in range(NP, N):
    tok_new = tokens[i].clone()
    tok_new[E] = rand[i]
    old, final_old = old_cache(tokens[i])
    dE = model.W_E[tok_new[E]] - model.W_E[tokens[i, E]]
    lt = model(tok_new[None])[0, E + 1:-1].log_softmax(-1)
    lpf = lambda xf: model.unembed(model.ln_final(xf[None]))[0, E + 1:-1].log_softmax(-1)
    kl_ignore += float((lt.exp() * (lt - lpf(final_old))).sum(-1).mean())
    for name, fn in METHODS:
        if i == NP:
            fn(old, final_old, dE)                                   # warm-up
        best = float("inf")
        for _ in range(3):                                           # best of 3 per passage
            t0 = time.perf_counter()
            out = fn(old, final_old, dE)
            best = min(best, time.perf_counter() - t0)
        times[name].append(best * 1e3)
        kls[name] += float((lt.exp() * (lt - lpf(out))).sum(-1).mean())
n = N - NP
rows = [dict(method="ignore the change", ms_median=0.0, ms_mean=0.0, kl=kl_ignore / n)]
full = float(np.median(times[METHODS[0][0]]))
for name, _ in METHODS:
    t = np.array(times[name])
    rows.append(dict(method=name, ms_median=float(np.median(t)), ms_mean=float(t.mean()), ms_p10=float(np.percentile(t, 10)),
                     ms_p90=float(np.percentile(t, 90)), time_vs_full=float(np.median(t)) / full, kl=kls[name] / n))
res = pd.DataFrame(rows)
res["threads"] = torch.get_num_threads()
tag = f"t{torch.get_num_threads()}"
res.to_csv(f"timed_results_{tag}.csv", index=False)
print(res.round(4).to_string(index=False))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.figure(figsize=(6.5, 4.6))
d = res[res.method.str.startswith("dense")]
s = res[res.method.str.startswith("sparse")]
plt.plot(d.ms_median, d.kl.clip(lower=1e-7), marker="s", color="#1f77b4", label="dense: recompute a window / everything")
plt.plot(s.ms_median, s.kl, marker="o", color="#d62728", label="sparse incremental, thresholded")
plt.axhline(kl_ignore / n, color="k", lw=0.8, ls=":", label="ignore the change (0 ms)")
plt.xscale("log"); plt.yscale("log"); plt.xlabel("measured time for the 12 blocks, ms per edit (median)")
plt.ylabel("KL from the true edited run (nats)")
plt.title(f"Wall-clock: output error versus time ({torch.get_num_threads()} CPU threads)")
plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(f"plots/timed_{tag}.png", dpi=150)
print("done")
