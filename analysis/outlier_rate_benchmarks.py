"""Outlier rate of the 20 native samples per decision, from stored AAC/medoid state banks (docs/OUTLIER_REJECTION_idea.md).
.venv-vlabench/bin/python analysis/outlier_rate_benchmarks.py
Per decision: pairwise ccs pose distance on the first h = 8 actions, medoid, z = (d_to_medoid - median) / MAD over the
other 19 samples. Reported: P(z > 3), P(z > 6), median distance of inliers / outliers to the medoid, chunk path length
(scale), decisions per episode, and the same for a chunk drawn at random (sample 0)."""

import glob
import sys
import numpy as np

sys.path.insert(0, "flowbased_aac")
from flowbased_aac.ccs import VARIANTS, _ROT_MODE, _integrate_libero, _pose_distance

W = VARIANTS["medoid"].rot_weight
# (glob, action space, executed horizon h). RoboCasa365: 12-dim action [eef_pos 0:3, eef_rot 3:6, gripper 6, base 7:10,
# torso 10, control_mode 11] (flowbased_aac/robocasa/eval_robocasa.py); the arm part is an OSC delta like LIBERO, so the
# metric uses dims 0:7 integrated as libero_delta; base / mode are reported separately (mode disagreement).
SETS = {
    "VLABench (5 tracks, sample0_h8)": ("outputs/vlabench/full/T*/sample0_h8/*/state_bank/*.npz", "absolute", 8),
    "LIBERO-10 clean (sample0_h8)": ("outputs/A/libero_10/sample0_h8/state_bank/*.npz", "libero_delta", 8),
    "LIBERO-10 object (sample0_h8)": ("outputs/A/libero_10_object/sample0_h8/state_bank/*.npz", "libero_delta", 8),
    "LIBERO-10 env (sample0_h8)": ("outputs/A/libero_10_env/sample0_h8/state_bank/*.npz", "libero_delta", 8),
    "RoboCasa365 composite (aac), h=50": ("outputs/robocasa/main/aac/*/state_bank/*.npz", "robocasa", 50),
    "RoboCasa365 composite (aac), h=25": ("outputs/robocasa/main/aac/*/state_bank/*.npz", "robocasa", 25),
}
rng = np.random.default_rng(0)
print(
    f"{'set':34s} {'succ':>5s} {'T':>5s} {'P(z>3)':>7s} {'P(z>6)':>7s} {'inlier mm':>9s} {'outl. mm':>9s} {'path mm':>8s} {'outl/path':>9s}"
)
for name, (pat, space, H) in SETS.items():
    robocasa = space == "robocasa"
    space = "libero_delta" if robocasa else space
    files = sorted(glob.glob(pat))
    if not files:
        print(f"{name:34s} no files")
        continue
    files = [files[i] for i in rng.choice(len(files), min(400, len(files)), replace=False)]
    z3, z6, din, dout, path, T, succ, mode_dis = [], [], [], [], [], [], [], []
    for f in files:
        c = np.load(f, allow_pickle=False)
        S = np.asarray(c["aac_samples"], np.float64)  # (D, 20, Hc, 7)
        T.append(len(S))
        succ.append(bool(c["success"]))
        for s in S:
            if robocasa:  # share of samples whose control mode differs from the majority at >= 1 executed step
                mode = s[:, :H, 11] > 0
                mode_dis.append(float((mode != (mode.mean(0) > 0.5)[None]).any(1).mean()))
                s = s[..., :7]
            traj = _integrate_libero(s) if space == "libero_delta" else s
            a = traj[:, :H, :7]
            D = _pose_distance(a[:, None], a[None, :], W, _ROT_MODE[space])
            med = int(np.argmin(D.sum(1)))
            dm = np.delete(D[:, med], med)
            m = np.median(dm)
            mad = np.median(np.abs(dm - m)) + 1e-9
            z = (dm - m) / mad
            z3.append((z > 3).mean())
            z6.append((z > 6).mean())
            din.append(np.median(dm[z <= 3]))
            if (z > 3).any():
                dout.append(np.median(dm[z > 3]))
            pos = a[med, :, :3]
            start = np.zeros(3) if space == "libero_delta" else pos[0]
            path.append(np.linalg.norm(np.diff(np.vstack([start, pos]), axis=0), axis=1).sum())
    print(
        f"{name:34s} {np.mean(succ):5.2f} {np.mean(T):5.1f} {np.mean(z3):7.3f} {np.mean(z6):7.3f} {np.median(din) * 1000:9.1f} "
        f"{np.median(dout) * 1000:9.1f} {np.median(path) * 1000:8.1f} {np.median(dout) / np.median(path):9.2f}"
        + (f"   product P(z>6) x sev x T = {np.mean(z6) * np.median(dout) / np.median(path) * np.mean(T):.3f}")
        + (f"   mode-disagreeing samples {np.mean(mode_dis):.3f}" if mode_dis else "")
    )
