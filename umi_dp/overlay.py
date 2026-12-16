"""Project predicted EE trajectories onto the gripper-camera image (3D-Diffuser-Actor style).

Needs a wrist-camera calibration json:
    K            3x3 intrinsics at the dataset image size
    D_fisheye    4 OpenCV fisheye (equidistant) coefficients
    T_pose_cam   4x4 camera pose in the gripper-pose frame (the frame of observation.state)
    tcp_cam      (optional) 3D point in the camera frame to track, e.g. the point between the fingertips

    python -m umi_dp.overlay --ckpt outputs/io_umi_right_pick/last.pt --root data/io_umi_right_pick \
        --calib data/io_umi_right_pick/wrist_calib_estimated.json --episode 159 --n-samples 40
    python -m umi_dp.overlay ... --gt-only     # project ground truth only (calibration sanity check)
"""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .data import load_episode
from .pose import abs7_to_T, rel10_to_T
from .policy import UmiDiffusionPolicy

SCALE = 2  # draw on a 2x upscaled image


class WristCamera:
    def __init__(self, calib_path, image_hw):
        c = json.loads(Path(calib_path).read_text())
        self.K = np.array(c["K"], dtype=np.float64)
        self.D = np.array(c.get("D_fisheye", [0, 0, 0, 0]), dtype=np.float64).reshape(4, 1)
        self.T_pc = np.array(c["T_pose_cam"], dtype=np.float64)
        self.T_cp = np.linalg.inv(self.T_pc)
        h, w = image_hw
        if "tcp_cam" in c:
            self.tcp = np.array(c["tcp_cam"], dtype=np.float64)
        else:  # default: ray through the grasp spot between the fingertips, 12 cm away
            ray = cv2.fisheye.undistortPoints(np.array([[[0.5 * w, 0.78 * h]]], np.float64), self.K, self.D).ravel()
            ray = np.array([ray[0], ray[1], 1.0])
            self.tcp = 0.12 * ray / np.linalg.norm(ray)

    def tcp_pixels(self, T_rel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """T_rel (N,4,4): future gripper poses relative to the current one (pose frame).
        Returns pixel coords (N,2) of the tracked point and a visibility mask."""
        P = self.T_cp[None] @ T_rel @ self.T_pc[None] @ np.append(self.tcp, 1.0)  # (N,4) in current camera frame
        P = np.ascontiguousarray(P[:, :3])  # OpenCV reads raw memory: a strided view would interleave columns
        vis = P[:, 2] > 0.01
        uv = cv2.fisheye.projectPoints(P.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.D)[0].reshape(-1, 2)
        return uv, vis


def draw_traj(img, uv, vis, cmap, lw=1, r=2, alpha=1.0):
    over = img.copy()
    n = len(uv)
    pts = (uv * SCALE).round().astype(int)
    for k in range(n - 1):
        if vis[k] and vis[k + 1]:
            col = tuple(int(255 * c) for c in cmap(k / max(n - 1, 1))[:3][::-1])
            cv2.line(over, tuple(pts[k]), tuple(pts[k + 1]), col, lw, cv2.LINE_AA)
    for k in range(n):
        if vis[k]:
            col = tuple(int(255 * c) for c in cmap(k / max(n - 1, 1))[:3][::-1])
            cv2.circle(over, tuple(pts[k]), r, col, -1, cv2.LINE_AA)
    return cv2.addWeighted(over, alpha, img, 1 - alpha, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--root", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--n-samples", type=int, default=40)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--horizon", type=int, default=31, help="future steps to draw (gt-only mode)")
    ap.add_argument("--gt-only", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if not args.gt_only and args.ckpt is None:
        ap.error("--ckpt is required unless --gt-only")
    imgs, states, task, fps = load_episode(args.root, args.episode)
    L = len(states)
    cam = WristCamera(args.calib, imgs.shape[1:3])
    policy = None if args.gt_only else UmiDiffusionPolicy(args.ckpt)
    n_obs = 2 if policy is None else policy.cfg.n_obs_steps
    # default: next to the checkpoint; gt-only: outputs/<dataset name>/overlay
    out = Path(args.out or (Path(args.ckpt).parent if args.ckpt else Path("outputs") / Path(args.root).name) / "overlay")
    out.mkdir(parents=True, exist_ok=True)
    tag = f"episode_{args.episode}" + ("_gt" if args.gt_only else "")
    samples_cmap, gt_cmap = plt.get_cmap("plasma"), plt.get_cmap("Greys")

    frames = []
    T_all = abs7_to_T(states)
    for t in range(n_obs - 1, L - 1, args.stride):
        img = cv2.resize(cv2.cvtColor(imgs[t], cv2.COLOR_RGB2BGR), None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
        H = args.horizon if policy is None else policy.cfg.horizon - n_obs + 1
        idx = np.arange(t + 1, min(t + 1 + H, L))
        gt_rel = np.linalg.inv(T_all[t])[None] @ T_all[idx]
        if policy is not None:
            res = policy.predict(imgs[t - n_obs + 1:t + 1], states[t - n_obs + 1:t + 1], n_samples=args.n_samples, seed=t)
            for rel in res["rel"]:
                uv, vis = cam.tcp_pixels(rel10_to_T(rel))
                img = draw_traj(img, uv, vis, samples_cmap, lw=1, r=2, alpha=0.8)
        uv, vis = cam.tcp_pixels(gt_rel)
        img = draw_traj(img, uv, vis, lambda x: (1, 1, 1), lw=2, r=3)  # ground truth in white
        cv2.putText(img, f"{task[:60]}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f"t={t / fps:.2f}s  white: ground truth" + ("" if policy is None else
                    f"  color: {args.n_samples} denoised samples (yellow=+1s)"),
                    (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        frames.append(img)
    vw = cv2.VideoWriter(str(out / f"{tag}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps / args.stride,
                         (frames[0].shape[1], frames[0].shape[0]))
    for f in frames:
        vw.write(f)
    vw.release()
    sel = np.linspace(0, len(frames) - 1, 6).astype(int)
    grid = np.concatenate([np.concatenate([frames[i] for i in sel[:3]], 1), np.concatenate([frames[i] for i in sel[3:]], 1)], 0)
    cv2.imwrite(str(out / f"{tag}_grid.jpg"), grid)
    print(f"wrote {out / tag}.mp4 and {tag}_grid.jpg")


if __name__ == "__main__":
    main()
