import os
import numpy as np
import struct
from tqdm import tqdm

N_s = int(os.environ.get("N_S", "100000"))
significances = [0.01,0.05, 0.10, 0.15, 0.20, 0.25, 0.30,
                 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

SOURCE   = os.environ.get("OT_SOURCE", "./")
DATASETS = [os.environ.get("OT_DATASET", "glove")]
D_TARGETS = [int(x) for x in os.environ.get(
    "OT_DTARGETS", "24,48,96,128,144,200").split(",")]

print(f"N_s        = {N_s}  (DADE default 100000)")
print(f"sigs       = {significances}  (DADE default 0.05..0.60)")
print(f"SOURCE     = {SOURCE}")
print(f"DATASETS   = {DATASETS}")
print(f"D_TARGETS  = {D_TARGETS}")


def read_fvecs(filename, c_contiguous=True):
    fv = np.fromfile(filename, dtype=np.float32)
    if fv.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    dim = fv.view(np.int32)[0]
    assert dim > 0
    fv = fv.reshape(-1, 1 + dim)
    if not all(fv.view(np.int32)[:, 0] == dim):
        raise IOError("Non-uniform vector sizes in " + filename)
    fv = fv[:, 1:]
    if c_contiguous:
        fv = fv.copy()
    return fv


def to_fvecs(filename, data):
    os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
    print(f"  Writing - {filename}, shape={np.asarray(data).shape}")
    with open(filename, 'wb') as fp:
        for y in data:
            d = struct.pack('I', len(y))
            fp.write(d)
            for x in y:
                a = struct.pack('f', x)
                fp.write(a)


if __name__ == "__main__":
    for dataset in DATASETS:
        path = os.path.join(SOURCE, dataset)
        data_path = os.path.join(path, f'{dataset}_base.fvecs')

        if not os.path.exists(data_path):
            print(f"SKIP {dataset}: no base file at {data_path}")
            continue

        print(f"\n=========== {dataset} ===========")
        X_head = read_fvecs(data_path)
        N, D_orig = X_head.shape
        del X_head
        print(f"  N={N}, D_orig={D_orig}")

        for d_full in D_TARGETS:
            np.random.seed(0)

            gw_base_path = os.path.join(path, f'GW{dataset}_{d_full}_base.fvecs')
            lmd_path     = os.path.join(path, f'LMD_E{dataset}_{d_full}.fvecs')
            sig_dir      = os.path.join(path, f'E_{d_full}/')
            os.makedirs(sig_dir, exist_ok=True)

            if not os.path.exists(gw_base_path):
                print(f"  SKIP d_full={d_full}: {gw_base_path} not found")
                continue
            if not os.path.exists(lmd_path):
                print(f"  SKIP d_full={d_full}: {lmd_path} not found")
                continue

            print(f"\n  --- d_full={d_full} ---")
            XP  = read_fvecs(gw_base_path)
            LMD = read_fvecs(lmd_path).flatten().astype(np.float64)
            D   = XP.shape[1]
            assert D == d_full, f"GW dim {D} != d_full {d_full}"
            assert LMD.shape[0] == D, f"LMD dim {LMD.shape[0]} != d_full {d_full}"

            d_half = D // 2

            CDF_LMD = np.cumsum(LMD)
            print(f"  sum(LMD)={CDF_LMD[-1]:.4f}, "
                  f"CDF[d_half-1]/CDF[-1]={CDF_LMD[d_half-1]/CDF_LMD[-1]:.4f}")

            print(f"  Uniformly sample {N_s} integer pairs from range [0, {N-1}]")
            pairs = np.random.randint(0, N, (2, N_s))
            XP0 = XP[pairs[0]].astype(np.float64)
            XP1 = XP[pairs[1]].astype(np.float64)

            print(f"  Compute projected and corrected squared distances for d=1..{D} (DADE unbiased)")
            DP_SQR = np.zeros((N_s, D), dtype=np.float64)
            sumP   = np.zeros(N_s, dtype=np.float64)
            for d in tqdm(range(D)):
                diff = XP0[:, d] - XP1[:, d]
                sumP += diff * diff
                DP_SQR[:, d] = sumP * CDF_LMD[D-1] / CDF_LMD[d]

            DT_SQR = DP_SQR[:, D-1]

            print(f"  DT_SQR  range=[{DT_SQR.min():.4f}, {DT_SQR.max():.4f}], "
                  f"mean={DT_SQR.mean():.4f}")

            for significance in significances:
                DP_SQR_DIF = np.sort(
                    DP_SQR / DT_SQR[:, np.newaxis] - 1.0, axis=0)[::-1]
                EP = DP_SQR_DIF[int(N_s * significance), :][np.newaxis, :]
                EP = EP.astype(np.float32)

                eps_path = os.path.join(sig_dir, f"{significance:.2f}.fvecs")
                to_fvecs(eps_path, EP)

                eps_half = float(EP[0, d_half - 1])
                eps_full = float(EP[0, D - 1])
                to_fvecs(os.path.join(sig_dir, f"half_{significance:.2f}.fvecs"),
                         np.array([[eps_half]], dtype=np.float32))
                to_fvecs(os.path.join(sig_dir, f"full_{significance:.2f}.fvecs"),
                         np.array([[eps_full]], dtype=np.float32))

                print(f"    sig={significance:.2f}: "
                      f"EP[d_half-1]={eps_half:.4f}, EP[d_full-1]={eps_full:.4e}, "
                      f"EP range=[{EP.min():.4f}, {EP.max():.4f}]")

            print(f"  done: {sig_dir}")

        print(f"\n=== {dataset} all done ===")