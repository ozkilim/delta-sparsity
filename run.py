"""Is the token-to-token change in GPT-2 small's residual stream sparse in SAE feature space?

One command:  .venv/bin/python run.py            (full run, layers 2 5 8 11)
Smoke test:   .venv/bin/python run.py --smoke    (5 passages, layer 8)
"""
import argparse, json, os, sys, time
import importlib.metadata as md
import numpy as np
import pandas as pd
import torch

SEED = 0
CTX = 128                      # BOS + 127 tokens
KS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 768]
PS = [0.5, 0.8, 0.9]
LAGS = [2, 4, 8, 16]
OMP_K = 64
OMP_N = 2000
D = 768

ap = argparse.ArgumentParser()
ap.add_argument("--layers", type=int, nargs="+", default=[2, 5, 8, 11])
ap.add_argument("--n-passages", type=int, default=300)
ap.add_argument("--n-pca", type=int, default=100)
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--no-omp", action="store_true")
ap.add_argument("--out", default=".")
args = ap.parse_args()
if args.smoke:
    args.layers, args.n_passages, args.n_pca, args.out = [8], 5, 2, "smoke"
os.makedirs(args.out, exist_ok=True)
os.makedirs(os.path.join(args.out, "plots"), exist_ok=True)
os.makedirs("cache", exist_ok=True)
torch.manual_seed(SEED)
torch.set_grad_enabled(False)
LOG = open(os.path.join(args.out, "log.txt"), "w")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


log("versions: sae_lens", md.version("sae-lens"), "transformer_lens", md.version("transformer-lens"),
    "torch", torch.__version__)

# ---------------------------------------------------------------- data + activations
def get_tokens(n):
    path = f"cache/tokens_{n}.npy"
    if os.path.exists(path):
        return np.load(path), open(path + ".src").read()
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    try:
        ds = load_dataset("Skylion007/openwebtext", split="train", streaming=True)
        ds = ds.shuffle(seed=SEED, buffer_size=10_000)
        it, src = iter(ds), "Skylion007/openwebtext (streaming, shuffle seed 0, buffer 10k)"
        first = next(it)
        def gen():
            yield first["text"]
            for r in it:
                yield r["text"]
        texts = gen()
    except Exception as e:  # allowed fallback, stated in the log and report
        log("openwebtext failed:", repr(e), "-> falling back to NeelNanda/pile-10k")
        ds = load_dataset("NeelNanda/pile-10k", split="train").shuffle(seed=SEED)
        texts, src = (r["text"] for r in ds), "NeelNanda/pile-10k (fallback)"
    rows = []
    for t in texts:
        ids = tok(t)["input_ids"]
        if len(ids) >= CTX - 1:
            rows.append([tok.bos_token_id] + ids[: CTX - 1])
        if len(rows) == n:
            break
    arr = np.array(rows, dtype=np.int64)
    np.save(path, arr)
    open(path + ".src", "w").write(src)
    return arr, src


def get_acts(tokens):
    """resid_pre for blocks 0..11 plus resid_post of block 11 -> [13, N, CTX, D] float32."""
    path = f"cache/acts_{len(tokens)}.npy"
    if os.path.exists(path):
        return np.load(path, mmap_mode="r")
    from transformer_lens import HookedTransformer
    model = HookedTransformer.from_pretrained("gpt2", device="cpu")
    names = [f"blocks.{l}.hook_resid_pre" for l in range(12)] + ["blocks.11.hook_resid_post"]
    out = np.zeros((13, len(tokens), CTX, D), dtype=np.float32)
    for i in range(0, len(tokens), 25):
        _, c = model.run_with_cache(torch.tensor(tokens[i:i + 25]), names_filter=names)
        for j, nm in enumerate(names):
            out[j, i:i + 25] = c[nm].numpy()
    np.save(path, out)
    return out


def load_sae(layer):
    from sae_lens import SAE
    sid = f"blocks.{layer}.hook_resid_pre" if layer < 12 else "blocks.11.hook_resid_post"
    r = SAE.from_pretrained(release="gpt2-small-res-jb", sae_id=sid, device="cpu")
    sae = r[0] if isinstance(r, tuple) else r   # v6: object; older: (sae, cfg, sparsity)
    return sae.eval()


# ---------------------------------------------------------------- bases
def orth_curve(C):
    """Explained(k) for top-k coordinates in an orthonormal basis. C: [n, D] coordinates."""
    e = (C ** 2).sort(dim=1, descending=True).values.cumsum(1)
    return (e[:, [k - 1 for k in KS]] / e[:, -1:]).numpy()


def pca_basis(X):
    """Orthonormal basis [D, D] (columns) from the second moment of X. Targets are
    already zero-mean by construction (differences) or centred (states), so no extra centring:
    that keeps k=768 an exact reconstruction."""
    X = X.double()
    _, V = torch.linalg.eigh(X.T @ X)
    return V.flip(1).float()


def sae_curve(coef, W_dec, target, offset=None, bs=256):
    """Top-k SAE features ranked by |coef_i| * ||dec_i||, decoded with W_dec (+offset).
    Explained is measured against the true target in residual space.
    Returns explained at KS [n, len(KS)], ceiling (all nonzero features) [n], nnz [n]."""
    dn = W_dec.norm(dim=1)
    outs, ceils, nnzs = [], [], []
    for i in range(0, len(coef), bs):
        c, v = coef[i:i + bs], target[i:i + bs]
        if offset is not None:
            v = v - offset                       # residual left for the features to explain
        nnz = (c != 0).sum(1)
        m = int(min(max(nnz.max().item(), 1), 4096))
        score, idx = (c.abs() * dn).topk(m, dim=1)
        contrib = c.gather(1, idx).unsqueeze(-1) * W_dec[idx]        # [b, m, D]
        cum = contrib.cumsum(1)
        tn = target[i:i + bs].pow(2).sum(1)
        ex = []
        for k in KS:
            ex.append(1 - (v - cum[:, min(k, m) - 1]).pow(2).sum(1) / tn)
        outs.append(torch.stack(ex, 1))
        ceils.append(1 - (v - c @ W_dec).pow(2).sum(1) / tn)
        nnzs.append(nnz)
    return torch.cat(outs).numpy(), torch.cat(ceils).numpy(), torch.cat(nnzs).numpy()


def omp_curve(target, W_dec, kmax=OMP_K, bs=500):
    """Batched orthogonal matching pursuit on the SAE decoder dictionary (unit-normalised atoms)."""
    Dn = (W_dec / W_dec.norm(dim=1, keepdim=True)).double()          # [F, D]
    ks = [k for k in KS if k <= kmax]
    res = []
    for i in range(0, len(target), bs):
        V = target[i:i + bs].double()
        b = len(V)
        R = V.clone()
        sel = torch.zeros(b, 0, dtype=torch.long)
        ex = {}
        tn = V.pow(2).sum(1)
        for t in range(1, kmax + 1):
            corr = (R @ Dn.T).abs()
            if t > 1:
                corr.scatter_(1, sel, -1.0)
            sel = torch.cat([sel, corr.argmax(1, keepdim=True)], 1)
            A = Dn[sel]                                              # [b, t, D]
            G = A @ A.transpose(1, 2) + 1e-10 * torch.eye(t, dtype=torch.double)
            coef = torch.linalg.solve(G, (A @ V.unsqueeze(-1)))      # [b, t, 1]
            R = V - (coef.transpose(1, 2) @ A).squeeze(1)
            if t in ks:
                ex[t] = 1 - R.pow(2).sum(1) / tn
        res.append(torch.stack([ex[k] for k in ks], 1))
    out = torch.cat(res).float().numpy()
    full = np.full((len(out), len(KS)), np.nan, dtype=np.float32)   # k > kmax not evaluated
    full[:, : len(ks)] = out
    return full


def k_at(curve, p):
    """First grid k with explained >= p, per vector; inf if never reached on the grid."""
    ok = np.nan_to_num(curve, nan=-np.inf) >= p
    first = ok.argmax(1)
    return np.where(ok.any(1), np.array(KS, dtype=float)[first], np.inf)


ROWS, CURVES = [], {}


def record(layer, target, basis, curve, ceiling=None, kmax=768):
    CURVES[(layer, target, basis)] = np.nanmedian(curve, 0)
    for p in PS:
        k = k_at(curve, p)
        q25, med, q75 = (np.percentile(k, q, method="lower") for q in (25, 50, 75))
        f = lambda x: x if np.isfinite(x) else "not reached"
        ROWS.append(dict(
            layer=layer, target=target, basis=basis, p=p, median_K=f(med), p25=f(q25), p75=f(q75),
            ceiling=np.nan if ceiling is None else float(np.median(ceiling)),
            implied_share=med / D if np.isfinite(med) else "not reached",
            frac_reached=float(np.isfinite(k).mean()), k_max_tested=kmax, n=len(k)))


# ---------------------------------------------------------------- main
tokens, src = get_tokens(args.n_passages)
acts = get_acts(tokens)
log("data:", src, "tokens", tokens.shape, "acts", acts.shape)
N, NP = len(tokens), args.n_pca
NE = N - NP
g = torch.Generator().manual_seed(SEED)
# random pairs from two different eval passages, positions 1..127
n_pairs = NE * (CTX - 2)
pa = torch.randint(0, NE, (n_pairs,), generator=g)
pb = (pa + torch.randint(1, NE, (n_pairs,), generator=g)) % NE
ta = torch.randint(1, CTX, (n_pairs,), generator=g)
tb = torch.randint(1, CTX, (n_pairs,), generator=g)
assert (pa != pb).all()
omp_idx = torch.randperm(n_pairs, generator=g)[:OMP_N]
STATS, SANITY = [], []

for L in args.layers:
    t0 = time.time()
    X = torch.tensor(np.array(acts[L]))                 # [N, CTX, D]
    Xp, Xe = X[:NP], X[NP:]
    mu = Xp[:, 1:].reshape(-1, D).mean(0)
    sae = load_sae(L)
    W_dec, b_dec = sae.W_dec.detach(), sae.b_dec.detach()
    F = torch.cat([sae.encode(Xe[i:i + 20]) for i in range(0, NE, 20)])   # [NE, CTX, Fdim]
    # decoder path check: our manual decode must equal sae.decode
    chk = Xe[0, 1:9]
    assert torch.allclose(sae.decode(sae.encode(chk)), sae.encode(chk) @ W_dec + b_dec, atol=1e-3)

    # ---- targets (position 0 dropped everywhere); feature differences built lazily to save RAM
    fl = lambda t: t.reshape(-1, t.shape[-1])
    TV = {"adjacent": fl(Xe[:, 2:] - Xe[:, 1:-1]), "random_pair": Xe[pa, ta] - Xe[pb, tb]}
    TF = {"adjacent": lambda: fl(F[:, 2:] - F[:, 1:-1]), "random_pair": lambda: F[pa, ta] - F[pb, tb]}
    for n in LAGS:
        TV[f"lag{n}"] = fl(Xe[:, 1 + n:] - Xe[:, 1:-n])
        TF[f"lag{n}"] = lambda n=n: fl(F[:, 1 + n:] - F[:, 1:-n])
    S = fl(Xe[:, 1:] - mu)
    FS = fl(F[:, 1:])
    NNZ = {}

    V_diff = pca_basis((Xp[:, 2:] - Xp[:, 1:-1]).reshape(-1, D))
    V_state = pca_basis((Xp[:, 1:] - mu).reshape(-1, D))

    # ---- sanity checks
    adj = TV["adjacent"]
    for nm, B in [("A", torch.eye(D)), ("B", V_diff)]:
        smp = adj[:512]
        for k in (16, 768):                      # real reconstruction, not the energy shortcut
            C = smp @ B
            keep = torch.zeros_like(C).scatter(1, C.abs().topk(k, 1).indices, 1.0)
            ex = 1 - (smp - (C * keep) @ B.T).pow(2).sum(1) / smp.pow(2).sum(1)
            short = orth_curve(C)[:, KS.index(k)]
            assert np.abs(ex.numpy() - short).max() < 1e-4, (nm, k)
            if k == 768:
                assert (1 - ex).abs().max() < 1e-4, (nm, float((1 - ex).abs().max()))
                s1 = float((1 - ex).abs().max())
        SANITY.append(dict(layer=L, check=f"basis {nm} explained(768)-1 max abs", value=s1))
    xs = Xe[:, 1:].reshape(-1, D)
    rec = FS @ W_dec + b_dec
    ev = float(1 - (xs - rec).pow(2).sum() / (xs - xs.mean(0)).pow(2).sum())
    SANITY.append(dict(layer=L, check="SAE recon explained variance of states", value=ev))
    if ev < 0.7 and not args.smoke:
        log(f"STOP: SAE explained variance {ev:.3f} < 0.7 at layer {L}"); sys.exit(1)
    ratio = float(TV["random_pair"].pow(2).sum(1).mean() / S.pow(2).sum(1).mean())
    SANITY.append(dict(layer=L, check="mean||xa-xb||^2 / mean||x-mu||^2 (expect ~2)", value=ratio))
    log(f"[L{L}] sanity: SAE EV {ev:.4f}  random/state energy ratio {ratio:.3f}")

    # ---- bases A, B, C on every target
    for name, v in TV.items():
        record(L, name, "A_neuron", orth_curve(v))
        record(L, name, "B_pca", orth_curve(v @ V_diff))
        cur, ceil, NNZ[name] = sae_curve(TF[name](), W_dec, v)
        record(L, name, "C_sae", cur, ceil)
    record(L, "state", "A_neuron", orth_curve(S))
    record(L, "state", "B_pca", orth_curve(S @ V_state))
    cur, ceil, l0 = sae_curve(FS, W_dec, S, offset=(b_dec - mu))
    record(L, "state", "C_sae", cur, ceil)

    # ---- basis D (OMP oracle on the same dictionary)
    if not args.no_omp:
        for name, v in [("adjacent", adj), ("random_pair", TV["random_pair"]), ("state", S)]:
            ii = omp_idx[omp_idx < len(v)][:OMP_N] if not args.smoke else torch.arange(min(64, len(v)))
            c = omp_curve(v[ii], W_dec)
            record(L, name, "D_omp", c, c[:, KS.index(OMP_K)], kmax=OMP_K)
        log(f"[L{L}] OMP done {time.time() - t0:.0f}s")

    # ---- cross-layer change: x^{L+1}_t - x^L_t   (bases A, B, D with layer L+1 dictionary)
    X2 = torch.tensor(np.array(acts[L + 1]))
    cv = (X2[NP:, 1:] - Xe[:, 1:]).reshape(-1, D)
    record(L, "cross_layer", "A_neuron", orth_curve(cv))
    record(L, "cross_layer", "B_pca", orth_curve(cv @ pca_basis((X2[:NP, 1:] - Xp[:, 1:]).reshape(-1, D))))
    if not args.no_omp:
        ii = omp_idx[omp_idx < len(cv)][:OMP_N] if not args.smoke else torch.arange(64)
        c = omp_curve(cv[ii], load_sae(L + 1).W_dec.detach())
        record(L, "cross_layer", "D_omp", c, c[:, KS.index(OMP_K)], kmax=OMP_K)

    # ---- extra statistics
    cos = torch.nn.functional.cosine_similarity
    act = F > 0
    def jac(a, b):
        inter, union = (a & b).sum(-1).float(), (a | b).sum(-1).float()
        return float((inter / union.clamp(min=1)).mean())
    STATS.append(dict(
        layer=L,
        cos_adjacent=float(cos(Xe[:, 2:] - mu, Xe[:, 1:-1] - mu, dim=-1).mean()),
        cos_random=float(cos(Xe[pa, ta] - mu, Xe[pb, tb] - mu, dim=-1).mean()),
        diff_over_state_norm=float((adj.norm(dim=1) / (Xe[:, 1:-1] - mu).reshape(-1, D).norm(dim=1)).median()),
        L0_mean=float(l0.mean()), L0_median=float(np.median(l0)),
        jaccard_adjacent=jac(act[:, 2:], act[:, 1:-1]),
        jaccard_random=jac(act[pa, ta], act[pb, tb]),
        nnz_df_adjacent=float(np.median(NNZ["adjacent"])),
        nnz_df_random=float(np.median(NNZ["random_pair"])),
        sae_explained_variance=ev))
    log(f"[L{L}] done in {time.time() - t0:.0f}s")
    del F, FS, TV, TF

# ---------------------------------------------------------------- outputs
res = pd.DataFrame(ROWS)
res.to_csv(os.path.join(args.out, "results.csv"), index=False)
pd.DataFrame(STATS).to_csv(os.path.join(args.out, "stats.csv"), index=False)
pd.DataFrame(SANITY).to_csv(os.path.join(args.out, "sanity.csv"), index=False)
pd.DataFrame([dict(layer=l, target=t, basis=b, **{f"k{k}": c[i] for i, k in enumerate(KS)})
              for (l, t, b), c in CURVES.items()]).to_csv(os.path.join(args.out, "curves.csv"), index=False)
log("\n" + pd.DataFrame(SANITY).to_string(index=False))
log("\n" + pd.DataFrame(STATS).round(3).T.to_string())
m = res[res.p == 0.8].pivot_table(index=["layer", "target"], columns="basis", values="median_K", aggfunc="first")
log("\nmedian K@0.8\n" + m.to_string())
c8 = res[(res.p == 0.8) & (res.basis == "C_sae")].pivot_table(index="layer", columns="target", values="ceiling")
log("\nbasis C ceiling (median explained with all nonzero features)\n" + c8.round(3).to_string())

# decision rule (fixed in the spec), K@0.8 medians, adjacent target
num = lambda x: np.inf if isinstance(x, str) else float(x)
K = {(r.layer, r.target, r.basis): num(r.median_K) for r in res[res.p == 0.8].itertuples()}
verd = []
for L in args.layers:
    c, b = K[(L, "adjacent", "C_sae")], K[(L, "adjacent", "B_pca")]
    cr, cs = K[(L, "random_pair", "C_sae")], K[(L, "state", "C_sae")]
    d = K.get((L, "adjacent", "D_omp"), np.nan)
    verd.append(dict(layer=L, C_adj=c, B_adj=b, C_rand=cr, C_state=cs, D_adj=d,
                     cond1_C_le_B_third=bool(c <= b / 3), cond2_C_25pct_below_rand=bool(c <= 0.75 * cr),
                     cond3_C_le_state=bool(np.isfinite(c) and c <= cs),
                     dead_C_ge_B=bool(c >= b), dead_adj_eq_rand=bool(c == cr)))
verd = pd.DataFrame(verd)
verd.to_csv(os.path.join(args.out, "decision.csv"), index=False)
log("\ndecision rule inputs (inf = 0.8 not reached)\n" + verd.to_string(index=False))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
COL = {"A_neuron": "#888888", "B_pca": "#1f77b4", "C_sae": "#d62728", "D_omp": "#2ca02c"}
LAB = {"A_neuron": "A neuron", "B_pca": "B PCA", "C_sae": "C SAE top-k", "D_omp": "D OMP oracle (k<=64)"}
Lc = 8 if 8 in args.layers else args.layers[0]
plt.figure(figsize=(7, 4.5))
for b in COL:
    for tg, ls in [("adjacent", "-"), ("random_pair", "--")]:
        if (Lc, tg, b) in CURVES:
            plt.plot(KS, CURVES[(Lc, tg, b)], ls, color=COL[b], marker="o", ms=3,
                     label=f"{LAB[b]} ({'adjacent' if ls == '-' else 'random pair'})")
plt.axhline(0.8, color="k", lw=0.5, ls=":")
plt.xscale("log", base=2); plt.xlabel("k entries kept"); plt.ylabel("median explained (residual space)")
plt.title(f"Layer {Lc} resid_pre: explained vs k"); plt.ylim(-0.05, 1.02); plt.legend(fontsize=7); plt.tight_layout()
plt.savefig(os.path.join(args.out, f"plots/curves_layer{Lc}.png"), dpi=150); plt.close()

plt.figure(figsize=(7, 4.5))
for b in COL:
    ys = [K.get((L, "adjacent", b), np.nan) for L in args.layers]
    fin = [y if np.isfinite(y) else np.nan for y in ys]
    plt.plot(args.layers, fin, marker="o", color=COL[b], label=LAB[b])
    for L, y in zip(args.layers, ys):
        if np.isinf(y):
            plt.scatter([L], [1000], marker="x", color=COL[b])
plt.yscale("log", base=2); plt.xticks(args.layers); plt.xlabel("layer"); plt.ylabel("median K@0.8")
plt.title("Adjacent differences: median K@0.8 by layer (x at top = 0.8 not reached)")
plt.legend(fontsize=8); plt.tight_layout()
plt.savefig(os.path.join(args.out, "plots/k80_by_layer.png"), dpi=150); plt.close()

plt.figure(figsize=(7, 4.5))
for L in args.layers:
    ys = [K[(L, "adjacent", "C_sae")]] + [K[(L, f"lag{n}", "C_sae")] for n in LAGS]
    plt.plot([1] + LAGS, [y if np.isfinite(y) else np.nan for y in ys], marker="o", label=f"layer {L}")
    for x, y in zip([1] + LAGS, ys):
        if np.isinf(y):
            plt.scatter([x], [1000], marker="x", color="k")
plt.xscale("log", base=2); plt.yscale("log", base=2); plt.xlabel("lag n"); plt.ylabel("median K@0.8, basis C")
plt.title("Basis C: median K@0.8 vs lag (x at top = 0.8 not reached)"); plt.legend(fontsize=8); plt.tight_layout()
plt.savefig(os.path.join(args.out, "plots/lag.png"), dpi=150); plt.close()
log("done")
