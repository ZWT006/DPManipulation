"""Offline demo: run the policy along a held-out episode and visualize the denoised EE trajectories.

    python -m umi_dp.viz --ckpt outputs/io_umi_right_pick/last.pt --root data/io_umi_right_pick --episode 9

Per frame it draws: the gripper-camera input | predicted vs. ground-truth trajectory in the CURRENT gripper
frame (several diffusion samples) | gripper opening along the chunk | top-down view of the whole episode.
Writes <out>/episode_<e>.mp4 and a few PNG stills, and prints the position errors.
"""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .data import load_episode
from .pose import to_relative10
from .policy import UmiDiffusionPolicy


def render(img, rel_pred, rel_gt, abs_states, t, abs_pred_mean, task, fps):
    fig = plt.figure(figsize=(17, 4.6), dpi=90)
    ax0 = fig.add_subplot(1, 4, 1)
    ax0.imshow(img)
    ax0.set_title(f"input: gripper camera  t={t / fps:.2f}s", fontsize=9)
    ax0.axis("off")

    # trajectory in the current gripper frame (origin = now)
    ax1 = fig.add_subplot(1, 4, 2, projection="3d")
    for k, r in enumerate(rel_pred):
        ax1.plot(*(1000 * r[:, :3]).T, color="tab:red", alpha=0.35, lw=1, label="denoised samples" if k == 0 else None)
    ax1.plot(*(1000 * rel_pred.mean(0)[:, :3]).T, color="tab:red", lw=2.5, label="sample mean")
    ax1.plot(*(1000 * rel_gt[:, :3]).T, color="k", lw=2, ls="--", label="ground truth")
    ax1.scatter(0, 0, 0, color="tab:blue", s=30, label="current gripper")
    allp = 1000 * np.concatenate([rel_pred[..., :3].reshape(-1, 3), rel_gt[:, :3], np.zeros((1, 3))])
    c, h = allp.mean(0), max(np.ptp(allp, 0).max() / 2, 20)
    ax1.set(xlim=(c[0] - h, c[0] + h), ylim=(c[1] - h, c[1] + h), zlim=(c[2] - h, c[2] + h),
            xlabel="x mm", ylabel="y mm", zlabel="z mm")
    ax1.set_title("future EE trajectory, gripper frame", fontsize=9)
    ax1.legend(fontsize=7, loc="upper left")

    ax2 = fig.add_subplot(1, 4, 3)
    tt = np.arange(rel_gt.shape[0]) / fps
    for r in rel_pred:
        ax2.plot(tt, r[:, 9], color="tab:red", alpha=0.35)
    ax2.plot(tt, rel_gt[:, 9], "k--", lw=2)
    ax2.set(xlabel="time ahead (s)", ylabel="gripper opening", title="gripper along the chunk")
    ax2.title.set_fontsize(9)

    ax3 = fig.add_subplot(1, 4, 4)
    ax3.plot(*(1000 * abs_states[:, :2]).T, color="0.6", lw=1, label="episode (GT)")
    ax3.plot(*(1000 * abs_states[t:t + rel_gt.shape[0], :2]).T, "k--", lw=2, label="GT chunk")
    ax3.plot(*(1000 * abs_pred_mean[:, :2]).T, color="tab:red", lw=2, label="predicted chunk")
    ax3.scatter(*(1000 * abs_states[t, :2]), color="tab:blue", s=30, zorder=5)
    ax3.set(xlabel="x mm", ylabel="y mm", title="top-down, recording frame")
    ax3.title.set_fontsize(9)
    ax3.axis("equal")
    ax3.legend(fontsize=7)
    fig.suptitle(task, fontsize=10)
    fig.tight_layout()
    fig.canvas.draw()
    frame = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--stride", type=int, default=2, help="predict every N frames")
    args = ap.parse_args()
    plt.switch_backend("Agg")

    policy = UmiDiffusionPolicy(args.ckpt)
    n_obs = policy.cfg.n_obs_steps
    out = Path(args.out or Path(args.ckpt).parent / "viz")
    out.mkdir(parents=True, exist_ok=True)
    imgs, states, task, fps = load_episode(args.root, args.episode)
    L = len(states)

    writer, errs, ends = None, [], []
    for t in range(n_obs - 1, L - 1, args.stride):
        res = policy.predict(imgs[t - n_obs + 1:t + 1], states[t - n_obs + 1:t + 1], n_samples=args.n_samples, seed=t)
        H = res["rel"].shape[1]
        gt_idx = np.clip(np.arange(t + 1, t + 1 + H), 0, L - 1)  # action[t+k] = state[t+k+1]
        n_valid = int((np.arange(t + 1, t + 1 + H) < L).sum())
        rel_gt = to_relative10(states[t], states[gt_idx])
        rel_pred = res["rel"]
        d = np.linalg.norm(rel_pred.mean(0)[:n_valid, :3] - rel_gt[:n_valid, :3], axis=-1)
        errs.append(d.mean())
        ends.append(d[-1])
        frame = render(imgs[t], rel_pred[:, :n_valid], rel_gt[:n_valid], states, t,
                       res["abs"].mean(0)[:n_valid], task, fps)
        if writer is None:
            writer = cv2.VideoWriter(str(out / f"episode_{args.episode}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps / args.stride, (frame.shape[1], frame.shape[0]))
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        if len(errs) in (1, 15, 30, 45, 60):
            cv2.imwrite(str(out / f"episode_{args.episode}_t{t:04d}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
    print(f"episode {args.episode} ({L} frames, '{task}'): mean chunk position error {1000 * np.mean(errs):.1f} mm, "
          f"endpoint {1000 * np.mean(ends):.1f} mm  ->  {out}/episode_{args.episode}.mp4")


if __name__ == "__main__":
    main()
