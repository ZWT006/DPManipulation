"""ROUGH wrist-camera calibration from recorded data alone, good enough for umi_dp.overlay pictures.

Visual odometry (VO) of the wrist camera is matched against the recorded gripper poses:
  - focal (equidistant fisheye, no distortion terms): the one whose VO rotations best match the pose rotations,
    unless --focal is given;
  - camera->pose rotation R_X: rotation vectors satisfy r_pose = R_X r_cam (Kabsch fit);
  - camera position t_X: hand-eye least squares with the unit VO translation directions.
Only frame pairs with the gripper OPEN are used: a held object fills the view and moves with the camera, which makes
VO see almost no motion. Features outside the fisheye image circle and on the fingers are masked out.

Not a real calibration. With vendor intrinsics and a known mounting, write calib/<name>.json by hand instead.

--side/--task-regex/--min-motion/--max-episodes/--pose-frame must match the io_umi_to_single_arm.py call that
built --conv. Both pose-frame hypotheses are printed for comparison; T_pose_cam is fitted in --pose-frame.

    python scripts/calib_wrist_from_motion.py --src data/IO-AI-SenseXperience-UMI --conv data/io_umi_right_pick \
        --task-regex '^pick .*right hand' --out data/io_umi_right_pick/wrist_calib_estimated.json
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

from lerobot.datasets.lerobot_dataset import LeRobotDataset

sys.path.insert(0, str(Path(__file__).parent))
from io_umi_to_single_arm import read_export, select_episodes  # noqa: E402


def quat_T(p):
    T = np.tile(np.eye(4), (len(p), 1, 1))
    T[:, :3, :3] = R.from_quat(p[:, 3:7]).as_matrix()
    T[:, :3, 3] = p[:, :3]
    return T


def source_episodes(src, side, task_regex, min_motion, max_episodes):
    """Gripper + head poses of the source episodes, in the converter's order (converted episode k = entry k)."""
    _, data, episodes = read_export(Path(src))
    return [{"grip": np.stack(g[f"observation.pose.{side}_gripper"].values).astype(float),
             "head": np.stack(g["observation.pose.head"].values).astype(float)}
            for _, g, _ in select_episodes(data, episodes, side, task_regex, min_motion, max_episodes)]


def camera_motion(img1, img2, f, cx, cy, mask):
    """Relative camera rotation (cam1->cam2 frame change, R_c1c2) and unit translation, or None."""
    orb = cv2.ORB_create(1500, fastThreshold=10)
    k1, d1 = orb.detectAndCompute(img1, mask)
    k2, d2 = orb.detectAndCompute(img2, mask)
    if d1 is None or d2 is None or len(k1) < 40 or len(k2) < 40:
        return None
    m = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < 0.8 * b.distance]
    if len(good) < 40:
        return None
    p1 = np.float32([k1[g.queryIdx].pt for g in good]).reshape(-1, 1, 2)
    p2 = np.float32([k2[g.trainIdx].pt for g in good]).reshape(-1, 1, 2)
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
    n1 = cv2.fisheye.undistortPoints(p1, K, np.zeros(4)).reshape(-1, 2)
    n2 = cv2.fisheye.undistortPoints(p2, K, np.zeros(4)).reshape(-1, 2)
    E, inl = cv2.findEssentialMat(n1, n2, np.eye(3), cv2.RANSAC, 0.999, 1.0 / f)
    if E is None or E.shape != (3, 3) or inl.sum() < 30:
        return None
    _, Rc, tc, _ = cv2.recoverPose(E, n1, n2, np.eye(3), mask=inl)
    # recoverPose: x2 = Rc x1 + tc  ->  T_c2c1. We want T_c1c2.
    R12 = Rc.T
    t12 = -Rc.T @ tc.ravel()
    return R12, t12 / np.linalg.norm(t12), int(inl.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--conv", required=True, help="converted dataset (frames used for VO)")
    ap.add_argument("--task-regex", default=None)
    ap.add_argument("--side", choices=["left", "right"], default="right")
    ap.add_argument("--min-motion", type=float, default=0.05)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--pose-frame", choices=["raw", "world"], default="world")
    ap.add_argument("--n-episodes", type=int, default=40, help="episodes used (spread over the dataset)")
    ap.add_argument("--gap", type=int, default=15, help="frame gap between VO pairs (larger = more motion per pair)")
    ap.add_argument("--stride", type=int, default=3, help="frame step between pair starts")
    ap.add_argument("--open-thresh", type=float, default=0.45,
                    help="use pairs whose gripper opening (rad) is above this in both frames; negative = all pairs")
    ap.add_argument("--focal", type=float, default=None, help="fix the focal (px at the dataset image size)")
    ap.add_argument("--circle", type=float, default=0.85, help="mask radius, fraction of half the image width")
    ap.add_argument("--fingers", type=float, default=0.60, help="mask everything below this fraction of the height")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    src_eps = source_episodes(args.src, args.side, args.task_regex, args.min_motion, args.max_episodes)
    ds = LeRobotDataset("local/x", root=args.conv)
    assert ds.meta.total_episodes == len(src_eps), "episode mapping mismatch: use the converter's selection arguments"
    H, W = ds.meta.features["observation.images.gripper"]["shape"][:2]
    cx, cy = W / 2, H / 2
    mask = np.zeros((H, W), np.uint8)
    cv2.circle(mask, (W // 2, H // 2), int(args.circle * W / 2), 255, -1)
    mask[int(args.fingers * H):] = 0

    # gripper opening of the converted dataset (state[6])
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "observation.state"])
                    for f in sorted(Path(args.conv, "data").glob("chunk-*/file-*.parquet"))])
    grip_open = {e: np.stack(g.sort_values("frame_index")["observation.state"].values)[:, 6]
                 for e, g in df.groupby("episode_index")}

    pairs = []  # (dataset index a, dataset index b, T_pose(a)^-1 T_pose(b) for both frames)
    ep_ids = np.unique(np.linspace(0, len(src_eps) - 1, min(args.n_episodes, len(src_eps))).astype(int))
    from_idx = ds.meta.episodes["dataset_from_index"]
    for e in ep_ids:
        g, h = quat_T(src_eps[e]["grip"]), quat_T(src_eps[e]["head"])
        op = grip_open[e]
        for t in range(0, len(g) - args.gap, args.stride):
            u = t + args.gap
            if args.open_thresh >= 0 and (op[t] < args.open_thresh or op[u] < args.open_thresh):
                continue
            rel = {"raw": np.linalg.inv(g[t]) @ g[u], "world": np.linalg.inv(h[t] @ g[t]) @ (h[u] @ g[u])}
            pairs.append((int(from_idx[e]) + t, int(from_idx[e]) + u, rel))
    print(f"{len(pairs)} frame pairs from {len(ep_ids)} episodes", flush=True)
    if len(pairs) < 100:
        raise SystemExit("too few pairs: lower --open-thresh or --gap")
    gray = {}
    for a, b, _ in pairs:
        for i in (a, b):
            if i not in gray:
                img = (ds[i]["observation.images.gripper"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                gray[i] = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    def kabsch(A, B):
        """R minimizing sum |A_i - R B_i|^2."""
        U, _, Vt = np.linalg.svd(A.T @ B)
        return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt

    def fit_rotation(f):
        """VO at focal f -> per frame: R_X, median rotation-vector residual (deg), |r_cam|/|r_pose|, VO results."""
        vo = [(camera_motion(gray[a], gray[b], f, cx, cy, mask), rel) for a, b, rel in pairs]
        vo = [(m, rel) for m, rel in vo if m is not None]
        out = {}
        for frame in ("raw", "world"):
            A, B = [], []
            for (Rc, _, _), rel in vo:
                rp = R.from_matrix(rel[frame][:3, :3]).as_rotvec()
                if np.degrees(np.linalg.norm(rp)) > 3:  # rotation must stand out from pose noise
                    A.append(rp)
                    B.append(R.from_matrix(Rc).as_rotvec())
            A, B = np.array(A), np.array(B)
            Rx = kabsch(A, B)
            res = np.degrees(np.median(np.linalg.norm(A - B @ Rx.T, axis=1)))
            ratio = np.median(np.linalg.norm(B, axis=1) / np.linalg.norm(A, axis=1))
            out[frame] = (Rx, res, ratio, len(A))
        return out, vo

    focals = [args.focal] if args.focal else list(np.arange(100, 181, 16))
    print("focal(px)  [raw] median rotvec residual, |r_cam|/|r_pose|   [world] ...")
    best = None
    for f in focals:
        fits, vo = fit_rotation(float(f))
        print(f"{f:6.0f}     " + "     ".join(f"[{k}] {res:4.2f} deg, {ratio:4.2f} (n={n})"
                                            for k, (_, res, ratio, n) in fits.items()), flush=True)
        Rx, res, ratio, n = fits[args.pose_frame]
        if best is None or res < best[0]:
            best = (res, float(f), Rx, ratio, vo)
    res, f, Rx, ratio, vo = best
    print(f"-> f={f:.0f}px (at {W}x{H}), pose frame '{args.pose_frame}': rotation residual {res:.2f} deg, "
          f"VO/pose rotation ratio {ratio:.2f} (1 = consistent)")

    # camera position: (R_A - I) t_X - s_i R_X u_i = -t_A   (u_i = unit VO translation, s_i unknown scale >= 0)
    rows, rhs = [], []
    use = [(m, rel[args.pose_frame]) for m, rel in vo if np.linalg.norm(rel[args.pose_frame][:3, 3]) > 0.03]
    n = len(use)
    for i, ((_, u, _), Tp) in enumerate(use):
        M = np.zeros((3, 3 + n))
        M[:, :3] = Tp[:3, :3] - np.eye(3)
        M[:, 3 + i] = -(Rx @ u)
        rows.append(M)
        rhs.append(-Tp[:3, 3])
    tx = np.linalg.lstsq(np.concatenate(rows), np.concatenate(rhs), rcond=None)[0][:3]
    print(f"camera position in gripper-pose frame: {np.round(tx * 1000, 1)} mm  (from {n} pairs; least reliable part)")
    print(f"camera optical axis (+z) in gripper-pose frame: {np.round(Rx[:, 2], 3)}")

    calib = {
        "note": "ROUGH estimate from data (scripts/calib_wrist_from_motion.py), not a real calibration",
        "image_size_wh": [W, H],
        "K": [[f, 0, cx], [0, f, cy], [0, 0, 1]],
        "D_fisheye": [0, 0, 0, 0],
        "T_pose_cam": np.vstack([np.hstack([Rx, tx[:, None]]), [0, 0, 0, 1]]).tolist(),
        "pose_frame": args.pose_frame,
        "median_rotation_residual_deg": float(res),
        "vo_pose_rotation_ratio": float(ratio),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(calib, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
