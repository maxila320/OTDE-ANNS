#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

THREADS = int(os.environ.get("OTDE_THREADS", "32"))
os.environ["OMP_NUM_THREADS"]      = str(THREADS)
os.environ["MKL_NUM_THREADS"]      = str(THREADS)
os.environ["OPENBLAS_NUM_THREADS"] = str(THREADS)
os.environ["NUMEXPR_NUM_THREADS"]  = str(THREADS)

import gc, time, struct, sys
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
import torch

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

SOURCE = "./"
DATASETS = os.environ.get("OT_DATASETS", "glove").split(",")
D_MAX    = int(os.environ.get("OT_DMAX", "200"))
D_LIST   = [int(x) for x in os.environ.get("OT_DLIST", "24,48,96,128,144,200").split(",")]

AUTO_TUNE = os.environ.get("OT_AUTO_TUNE", "1") == "1"
SUB_ENV = os.environ.get("OT_SUB", None)
EPS_ENV = os.environ.get("OT_EPS", None)
MAX_ITER_ENV = os.environ.get("OT_MAX_ITER", None)
LR_ENV  = os.environ.get("OT_LR", None)
GD_STEPS_ENV = os.environ.get("OT_GD_STEPS", None)

FULL_MODE = (SUB_ENV is not None and SUB_ENV.lower() == "full")

DATASET_PARAMS = {
    "audio": {
        "sub": 50000, "eps": 0.3, "max_iter": 60, "lr": 0.05, "gd_steps": 1,
    },
    "gist50000": {
        "sub": 50000, "eps": 0.3, "max_iter": 100, "lr": 0.03, "gd_steps": 1,
    },
    "full": {
        "sub": 0, "eps": 0.3, "max_iter": 150, "lr": 0.02, "gd_steps": 1,
    },
}

if FULL_MODE:
    print("=" * 60)
    print("Full computation mode enabled (OT_SUB=full)")
    print("The complete dataset will be used instead of sampling")
    print("=" * 60)

assert max(D_LIST) <= D_MAX, "OT_DLIST values must be <= OT_DMAX"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE_OT = torch.float32
DTYPE_M  = torch.float64

np.random.seed(0)
torch.manual_seed(0)

print(f"Device: {DEVICE}")
print(f"DATASETS  = {DATASETS}")
print(f"D_MAX     = {D_MAX}")
print(f"D_LIST    = {D_LIST}")
print(f"AUTO_TUNE = {AUTO_TUNE}")
print(f"COST      = SRGW / MDS real Euclidean distance difference (Version A)")
if SUB_ENV: print(f"OT_SUB (override) = {SUB_ENV}")


def read_fvecs(fn):
    print(f"Reading - {fn}")
    fv = np.fromfile(fn, dtype=np.float32)
    if fv.size == 0: return np.zeros((0, 0), dtype=np.float32)
    dim = fv.view(np.int32)[0]
    return fv.reshape(-1, 1 + dim)[:, 1:].copy()


def to_fvecs(fn, data):
    os.makedirs(os.path.dirname(fn) or ".", exist_ok=True)
    print(f"Writing - {fn}, shape={data.shape}")
    data = np.asarray(data, dtype=np.float32)
    with open(fn, "wb") as fp:
        for y in data:
            fp.write(struct.pack("I", y.shape[0]))
            fp.write(y.tobytes())


def diagnose(X, Z, n_pairs=10000, name=""):
    N = X.shape[0]
    rng = np.random.RandomState(123)
    pairs = rng.randint(0, N, (2, n_pairs))
    a, b = pairs[0], pairs[1]
    d_o = ((X[a] - X[b]) ** 2).sum(axis=1)
    d_p = ((Z[a] - Z[b]) ** 2).sum(axis=1)
    ratio = d_p / (d_o + 1e-9)
    excess = np.clip(ratio - 1.0, 0, None)
    print(f"  [{name}] ratio mean={ratio.mean():.4f}, "
          f"q05={np.quantile(ratio,0.05):.4f}, q95={np.quantile(ratio,0.95):.4f}, "
          f"q99={np.quantile(ratio,0.99):.4f}, "
          f"needed_eps_95={np.quantile(excess,0.95):.4f}")
    do_r = np.sqrt(d_o); dp_r = np.sqrt(d_p)
    distortion = np.mean((do_r - dp_r) ** 2)
    print(f"  [{name}] SRGW distance distortion mean(d_X - d_Z)^2 = {distortion:.6f}")


def orthonormalize(U):
    Q, R = torch.linalg.qr(U, mode="reduced")
    sign = torch.sign(torch.diagonal(R))
    sign[sign == 0] = 1.0
    return Q * sign.unsqueeze(0)


def srgw_bcd_dist(X_np, k, U_init_np=None, max_iter=100, lr=0.05, gd_steps=1,
                  tol=1e-4, verbose=True, n_clusters=None, min_block_size=50):
    n, D = X_np.shape
    X = torch.from_numpy(X_np).to(DEVICE, dtype=DTYPE_OT)

    if U_init_np is None:
        if verbose: print("  init: SVD-based PCA")
        _, _, Vh = torch.linalg.svd(X.to(DTYPE_M), full_matrices=False)
        U = Vh[:k].T.contiguous().to(DTYPE_OT)
    else:
        U = torch.from_numpy(U_init_np).to(DEVICE, dtype=DTYPE_OT)
    U = orthonormalize(U)

    prev_loss = float('inf')

    use_block = (n > 40000)
    if use_block:
        if n_clusters is None:
            target_block_size = min(40000, n)
            n_clusters = max(2, (n + target_block_size - 1) // target_block_size)
        if verbose:
            print(f"  Using clustered block mode: n_clusters={n_clusters}, "
                  f"min_block_size={min_block_size}")

    for it in range(max_iter):
        t0 = time.time()

        if use_block:
            with torch.no_grad():
                Z_all = (X @ U)
            Z_cpu = Z_all.cpu().numpy()
            kmeans = MiniBatchKMeans(
                n_clusters=n_clusters, n_init=10, max_iter=300,
                batch_size=min(50000, n), random_state=0, compute_labels=True)
            labels = kmeans.fit_predict(Z_cpu)
            del Z_cpu, Z_all
            blocks = []
            for c in range(n_clusters):
                idx = np.where(labels == c)[0]
                if len(idx) >= min_block_size:
                    blocks.append(idx)
            if verbose and it == 0:
                sizes = [len(np.where(labels == c)[0]) for c in range(n_clusters)]
                print(f"  [it 1] Clustering statistics: kept={len(blocks)}/{n_clusters} blocks, "
                      f"size min={min(sizes)}, max={max(sizes)}, mean={np.mean(sizes):.0f}")
        else:
            blocks = [np.arange(n)]

        loss_val = 0.0
        for step in range(gd_steps):
            U_param = U.detach().clone().requires_grad_(True)
            total_loss = torch.zeros((), device=DEVICE, dtype=DTYPE_OT)

            for idx_np in blocks:
                idx_t = torch.from_numpy(idx_np).long()
                X_block = X[idx_t]

                with torch.no_grad():
                    xs = (X_block * X_block).sum(dim=1)
                    D_X = (xs.unsqueeze(0) + xs.unsqueeze(1)
                           - 2.0 * (X_block @ X_block.T)).clamp_min_(0).sqrt()

                Z_block = X_block @ U_param
                zs = (Z_block * Z_block).sum(dim=1)
                D_Z = (zs.unsqueeze(0) + zs.unsqueeze(1)
                       - 2.0 * (Z_block @ Z_block.T)).clamp_min_(1e-12).sqrt()

                diff = (D_X - D_Z)
                total_loss = total_loss + 0.5 * (diff * diff).sum()

                del X_block, D_X, Z_block, D_Z, diff

            total_loss.backward()
            with torch.no_grad():
                g = U_param.grad
                U = U_param - lr * g
                U = orthonormalize(U)
            loss_val = float(total_loss.detach().item())
            del U_param, total_loss
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        with torch.no_grad():
            pass

        if verbose:
            print(f"  [it {it+1:2d}] loss={loss_val:.4e}, lr={lr:.4g}, "
                  f"time={time.time()-t0:.1f}s")

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if it > 0 and abs(prev_loss - loss_val) < tol * (abs(prev_loss) + 1e-12):
            if verbose: print(f"  loss converged at it {it+1}")
            break
        prev_loss = loss_val

    return U.detach().cpu().numpy().astype(np.float32)


def align_within_subspace(U, X_sample):
    Z = X_sample @ U
    Zc = Z - Z.mean(axis=0, keepdims=True)
    Ck = (Zc.T @ Zc) / max(len(Zc) - 1, 1)
    eigvals, V = np.linalg.eigh(Ck)
    order = np.argsort(eigvals)[::-1]
    V = V[:, order].astype(np.float32)
    eigvals = eigvals[order].astype(np.float32)
    return (U @ V).astype(np.float32), eigvals


def run_dataset(dataset, d_max, d_list, sub_size, eps_ewca, max_iter, lr, gd_steps):
    path = os.path.join(SOURCE, dataset)
    base_path = os.path.join(path, f"{dataset}_base.fvecs")
    query_path = os.path.join(path, f"{dataset}_query.fvecs")

    if not os.path.exists(base_path):
        print(f"SKIP {dataset}: no base file"); return

    X_base = read_fvecs(base_path)
    has_query = os.path.exists(query_path)
    X_query = read_fvecs(query_path) if has_query else None
    N, D = X_base.shape
    print(f"\n=========== {dataset}: N={N}, D={D} ===========")
    print(f"  Parameters: SUB={sub_size}, MAX_ITER={max_iter}, LR={lr}, GD_STEPS={gd_steps}")

    if d_max >= D:
        d_max = D - (D % 2)
        d_list = [d for d in d_list if d <= D]
        print(f"  d_max clipped to {d_max}, d_list = {d_list}")

    Xm = X_base.mean(axis=0).astype(np.float32)
    Xn_base = (X_base - Xm).astype(np.float32)
    Xn_query = (X_query - Xm).astype(np.float32) if X_query is not None else None
    del X_base
    if X_query is not None: del X_query
    gc.collect()

    trace_full = float(np.var(Xn_base, axis=0, ddof=1).sum())

    if sub_size == 0:
        print(f"  Full computation mode: using all {N} samples")
        X_sample = Xn_base.copy(); m = N
    else:
        m = min(sub_size, N)
        np.random.seed(0)
        sample_idx = np.random.choice(N, m, replace=False)
        X_sample = Xn_base[sample_idx].copy()
        print(f"  subsample: m={m}/{N} ({100*m/N:.1f}%)")

    print(f"\n  Initializing PCA k={d_max}")
    if m == N:
        print(f"  Using full SVD on the complete dataset...")
        pca = PCA(n_components=d_max, svd_solver="full", random_state=0)
    else:
        pca = PCA(n_components=d_max, svd_solver="randomized", random_state=0)
    pca.fit(X_sample)
    U_init = pca.components_.T.astype(np.float32)
    pca_var = pca.explained_variance_ratio_.sum() * 100
    print(f"  PCA captures {pca_var:.2f}% variance at k={d_max}")

    print(f"\n  SRGW BCD (real distance): max_iter={max_iter}, lr={lr}, gd_steps={gd_steps}")
    t0 = time.time()
    U_srgw = srgw_bcd_dist(X_sample, k=d_max, U_init_np=U_init,
                           max_iter=max_iter, lr=lr, gd_steps=gd_steps,
                           tol=1e-4, verbose=True)
    print(f"  SRGW total time = {time.time()-t0:.1f}s")

    U_aligned, _ = align_within_subspace(U_srgw, X_sample)
    print(f"  U_aligned shape = {U_aligned.shape}")

    for d in d_list:
        if d > d_max: continue
        U_d = U_aligned[:, :d]
        Y_sample = X_sample @ U_d
        trace_d = float(np.var(Y_sample, axis=0, ddof=1).sum())
        scale_sqrt = float(np.sqrt(trace_full / max(trace_d, 1e-12)))
        P_final = (U_d * scale_sqrt).astype(np.float32)

        print(f"\n  --- d={d}, scale_sqrt={scale_sqrt:.4f} ---")
        t0 = time.time()
        Y_base = (Xn_base @ P_final).astype(np.float32)
        print(f"  Y_base shape={Y_base.shape}, time={time.time()-t0:.1f}s")

        diagnose(Xn_base, Y_base, name=f"d={d} full")
        diagnose(Xn_base, Y_base[:, :d//2], name=f"d={d} half={d//2}")

        to_fvecs(os.path.join(path, f"GW{dataset}_{d}_base.fvecs"), Y_base)
        if Xn_query is not None:
            Y_query = (Xn_query @ P_final).astype(np.float32)
            to_fvecs(os.path.join(path, f"GW{dataset}_{d}_query.fvecs"), Y_query)
        to_fvecs(os.path.join(path, f"U_E{dataset}_{d}.fvecs"), P_final)
        LMD = np.var(Y_base, axis=0, ddof=1).astype(np.float32)
        to_fvecs(os.path.join(path, f"LMD_E{dataset}_{d}.fvecs"), LMD[np.newaxis, :])
        print(f"  LMD range: [{LMD.min():.4f}, {LMD.max():.4f}], sum={LMD.sum():.4f}")

    print(f"\n  *** {dataset} completed ***")
    del Xn_base, U_srgw, U_aligned
    if Xn_query is not None: del Xn_query
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    for ds in DATASETS:
        if FULL_MODE:
            params = DATASET_PARAMS["full"].copy()
            print(f"\n[{ds}] Using full computation parameters")
        elif AUTO_TUNE and ds in DATASET_PARAMS:
            params = DATASET_PARAMS[ds].copy()
        else:
            params = {"sub": 30000, "eps": 0.3, "max_iter": 100, "lr": 0.05, "gd_steps": 1}

        if FULL_MODE:
            params["sub"] = 0
        elif SUB_ENV:
            params["sub"] = int(SUB_ENV) if SUB_ENV.lower() != "full" else 0

        if EPS_ENV: params["eps"] = float(EPS_ENV)
        if MAX_ITER_ENV: params["max_iter"] = int(MAX_ITER_ENV)
        if LR_ENV: params["lr"] = float(LR_ENV)
        if GD_STEPS_ENV: params["gd_steps"] = int(GD_STEPS_ENV)

        run_dataset(
            dataset=ds, d_max=D_MAX, d_list=D_LIST,
            sub_size=params["sub"], eps_ewca=params["eps"],
            max_iter=params["max_iter"], lr=params["lr"], gd_steps=params["gd_steps"],
        )

    print("\n" + "="*60)
    print("All datasets have been processed (SRGW real distance version)")
    print("="*60)