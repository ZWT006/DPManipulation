"""Compare checkpoints against ONE ground truth (e.g. world-frame poses) on the held-out episodes.

Each model reads its inputs from its own dataset (same episodes/frames/images, possibly different pose frame);
all predictions are scored against the relative trajectories of --gt-root.

    python -m umi_dp.compare --gt-root data/io_umi_right_pick_world \
        --model raw=outputs/io_umi_right_pick/last.pt@data/io_umi_right_pick \
        --model world=outputs/io_umi_right_pick_world/last.pt@data/io_umi_right_pick_world
"""

import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .data import RelativeEEDataset, split_episodes
from .policy import UmiDiffusionPolicy, to_model_batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-root", required=True)
    ap.add_argument("--model", action="append", required=True, help="name=ckpt@input_root")
    ap.add_argument("--n-eval", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-every", type=int, default=10, help="must match the training run")
    args = ap.parse_args()

    _, val_eps = split_episodes(args.gt_root, args.val_every)
    results = {}
    gt_ds = None
    for spec in args.model:
        name, rest = spec.split("=", 1)
        ckpt, root = rest.split("@", 1)
        pol = UmiDiffusionPolicy(ckpt)
        n_obs, horizon = pol.cfg.n_obs_steps, pol.cfg.horizon
        in_ds = RelativeEEDataset(root, val_eps, n_obs, horizon)
        if gt_ds is None:
            gt_ds = RelativeEEDataset(args.gt_root, val_eps, n_obs, horizon)
            assert len(gt_ds) == len(in_ds)
            idx = np.linspace(0, len(gt_ds) - 1, min(args.n_eval, len(gt_ds))).astype(int).tolist()
        assert len(in_ds) == len(gt_ds), "datasets are not frame-aligned"
        torch.manual_seed(args.seed)
        pos, end, rot, grip = [], [], [], []
        for b_in, b_gt in zip(DataLoader(Subset(in_ds, idx), batch_size=256, num_workers=8),
                              DataLoader(Subset(gt_ds, idx), batch_size=256, num_workers=8)):
            assert torch.equal(b_in["frame_index"], b_gt["frame_index"])
            with torch.no_grad():
                mb = to_model_batch(b_in, pol.norm, pol.device)
                cond = pol.model._prepare_global_conditioning(mb)
                pred = pol.norm.unnormalize(pol.model.conditional_sample(len(cond), global_cond=cond), "action").cpu()
            fut = slice(n_obs - 1, None)
            gt, valid = b_gt["action"][:, fut], ~b_gt["action_is_pad"][:, fut]
            p = pred[:, fut]
            d = torch.linalg.norm(p[..., :3] - gt[..., :3], dim=-1)
            pos.append(d[valid])
            last = valid.float().cumsum(1).argmax(1)
            end.append(d[torch.arange(len(d)), last])
            c = torch.nn.functional.cosine_similarity(p[..., 3:6], gt[..., 3:6], dim=-1).clamp(-1, 1)
            rot.append(torch.rad2deg(torch.acos(c))[valid])
            grip.append((p[..., 9] - gt[..., 9]).abs()[valid])
        results[name] = [1000 * torch.cat(pos).mean().item(), 1000 * torch.cat(end).mean().item(),
                         torch.cat(rot).mean().item(), torch.cat(grip).mean().item()]

    # "stay still" baseline against the same ground truth
    pos, end = [], []
    for b in DataLoader(Subset(gt_ds, idx), batch_size=256, num_workers=8):
        fut = slice(n_obs - 1, None)
        gt, valid = b["action"][:, fut], ~b["action_is_pad"][:, fut]
        d = torch.linalg.norm(gt[..., :3], dim=-1)
        pos.append(d[valid])
        end.append(d[torch.arange(len(d)), valid.float().cumsum(1).argmax(1)])
    results["stay still"] = [1000 * torch.cat(pos).mean().item(), 1000 * torch.cat(end).mean().item(), float("nan"), float("nan")]

    print(f"\nscored against: {args.gt_root}  ({len(idx)} held-out frames, {len(val_eps)} episodes)")
    print(f"{'model':12s} {'pos err mm':>11s} {'1s endpoint mm':>15s} {'rot err deg':>12s} {'gripper err':>12s}")
    for k, (a, b, c, g) in results.items():
        print(f"{k:12s} {a:11.1f} {b:15.1f} {c:12.2f} {g:12.4f}")


if __name__ == "__main__":
    main()
