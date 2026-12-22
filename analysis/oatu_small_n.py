"""docs/OUTLIER_REJECTION_idea.md. .venv-vlabench/bin/python analysis/oatu_small_n.py
Offline: (a) medoid of N' < 20 samples -> how often is the pick an outlier of the full set; (b) do outliers have unusual initial noise?"""

import sys
import glob
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, "flowbased_aac")
from flowbased_aac.ccs import VARIANTS, _pose_distance, select_chunk

W = VARIANTS["medoid"].rot_weight
h = 8
files = sorted(glob.glob("outputs/oatu/random8_r1/collect_T*/candidates/*.npz"))
rng = np.random.default_rng(0)
files = [files[i] for i in rng.choice(len(files), 3000, replace=False)]
Ns = (1, 2, 3, 4, 5, 8, 10, 20)
bins = {n: np.zeros(4) for n in Ns}  # z<3, 3-6, >6 counts ; [3] = n
rho_norm, rho_cent, znoise = [], [], []
for f in files:
    c = np.load(f)
    a = c["action_exec"][:, :h]
    D = _pose_distance(a[:, None], a[None, :], W, "euler")
    med = int(select_chunk(c["action_exec"], h, None, 0, VARIANTS["medoid"]).index)
    dm = D[:, med]
    oth = np.delete(dm, med)
    m = np.median(oth)
    mad = np.median(np.abs(oth - m)) + 1e-9
    z = (dm - m) / mad
    for n in Ns:
        for _ in range(4):
            idx = rng.choice(20, n, replace=False)
            j = idx[int(np.argmin(D[np.ix_(idx, idx)].sum(1)))] if n > 2 else idx[0]
            b = bins[n]
            b[0 if z[j] < 3 else 1 if z[j] < 6 else 2] += 1
            b[3] += 1
    e = c["noise"][:, :, :7].reshape(20, -1).astype(np.float64)
    nn = np.linalg.norm(e, axis=1)
    cen = np.linalg.norm(e - e.mean(0), axis=1)
    rho_norm.append(spearmanr(nn, z)[0])
    rho_cent.append(spearmanr(cen, z)[0])
    # noise of executed steps only, and gripper/position dims
    e8 = c["noise"][:, :h, :3].reshape(20, -1)
    znoise.append(spearmanr(np.linalg.norm(e8, axis=1), z)[0])
loss = np.array(
    [0.004, 0.041, 0.079]
)  # one-shot success loss vs medoid by z-bin (train dose-response; z<3 pooled ~0.4 pp)
print("N'   P(z<3)  P(3-6)  P(>6)   predicted per-decision loss vs medoid-20 (pp)")
base = None
for n in Ns:
    p = bins[n][:3] / bins[n][3]
    l = float(p @ loss) * 100
    base = l if n == 20 else base
    print(f"{n:2d}   {p[0]:.3f}   {p[1]:.3f}   {p[2]:.3f}   {l:.2f}")
print(
    "Spearman(within decision) outlier score z vs: |noise| all steps %.3f, |noise - mean| %.3f, |noise pos dims, exec steps| %.3f"
    % (np.nanmean(rho_norm), np.nanmean(rho_cent), np.nanmean(znoise))
)
