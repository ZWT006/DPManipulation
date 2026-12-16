"""Train a single-task UMI-style diffusion policy (relative EE actions) on a LeRobot v3 dataset.

    python -m umi_dp.train --root data/io_umi_right_pick --out outputs/io_umi_right_pick --steps 30000
"""

import argparse
import copy
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .data import RelativeEEDataset, compute_stats, split_episodes, Normalizer
from .policy import ModelCfg, build_model, save_checkpoint, to_model_batch


@torch.no_grad()
def evaluate(model, loader, norm, device, n_obs):
    """Denoise full chunks on held-out episodes; report position/rotation error of the future part."""
    model.eval()
    pos_err, end_err, rot_err = [], [], []
    for batch in loader:
        mb = to_model_batch(batch, norm, device)
        cond = model._prepare_global_conditioning(mb)
        pred = norm.unnormalize(model.conditional_sample(len(cond), global_cond=cond), "action")
        gt = batch["action"].to(device)
        valid = ~batch["action_is_pad"].to(device)
        fut = slice(n_obs - 1, None)
        d = torch.linalg.norm(pred[:, fut, :3] - gt[:, fut, :3], dim=-1)
        v = valid[:, fut]
        pos_err.append(d[v].cpu())
        last = v.float().cumsum(1).argmax(1)  # last valid future step
        end_err.append(d[torch.arange(len(d)), last].cpu())
        # rotation error from the 6D columns (angle between first columns is a cheap proxy)
        c = torch.nn.functional.cosine_similarity(pred[:, fut, 3:6], gt[:, fut, 3:6], dim=-1).clamp(-1, 1)
        rot_err.append(torch.rad2deg(torch.acos(c))[v].cpu())
    model.train()
    return {"val_pos_err_mm": 1000 * torch.cat(pos_err).mean().item(),
            "val_endpoint_err_mm": 1000 * torch.cat(end_err).mean().item(),
            "val_rot_err_deg": torch.cat(rot_err).mean().item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--ema-decay", type=float, default=0.9995)
    ap.add_argument("--num-workers", type=int, default=12)
    ap.add_argument("--val-every", type=int, default=10, help="hold out every N-th episode")
    ap.add_argument("--eval-freq", type=int, default=2500)
    ap.add_argument("--save-freq", type=int, default=5000)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--n-obs", type=int, default=2)
    ap.add_argument("--n-action", type=int, default=16)
    ap.add_argument("--down-dims", type=int, nargs="+", default=[256, 512, 1024])
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = ModelCfg(n_obs_steps=args.n_obs, horizon=args.horizon, n_action_steps=args.n_action,
                   down_dims=tuple(args.down_dims), pretrained_backbone=not args.no_pretrained)
    train_eps, val_eps = split_episodes(args.root, args.val_every)
    print(f"episodes: train {len(train_eps)}  val {len(val_eps)}")
    t0 = time.time()
    stats = compute_stats(args.root, train_eps, cfg.n_obs_steps, cfg.horizon)
    print(f"relative stats computed in {time.time() - t0:.1f}s")
    norm = Normalizer(stats, device)

    train_ds = RelativeEEDataset(args.root, train_eps, cfg.n_obs_steps, cfg.horizon)
    val_ds = RelativeEEDataset(args.root, val_eps, cfg.n_obs_steps, cfg.horizon)
    val_sub = Subset(val_ds, np.linspace(0, len(val_ds) - 1, min(512, len(val_ds))).astype(int).tolist())
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                          pin_memory=True, persistent_workers=True, drop_last=True, prefetch_factor=4)
    val_dl = DataLoader(val_sub, batch_size=128, num_workers=4)
    print(f"samples: train {len(train_ds)}  val(eval subset) {len(val_sub)}")

    model = build_model(cfg).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params / 1e6:.1f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.95, 0.999), weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))

    (out / "config.json").write_text(json.dumps({"model": asdict(cfg), "args": vars(args)}, indent=2))
    log = open(out / "log.jsonl", "a")
    step, t_log, losses = 0, time.time(), []
    model.train()
    while step < args.steps:
        for batch in train_dl:
            mb = to_model_batch(batch, norm, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model.compute_loss(mb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            sched.step()
            step += 1
            # EMA with warmup (decay ramps up from 0)
            d = min(args.ema_decay, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - d)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            losses.append(loss.item())

            if step % 100 == 0:
                rec = {"step": step, "loss": float(np.mean(losses)), "lr": sched.get_last_lr()[0],
                       "it_s": 100 / (time.time() - t_log)}
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n"); log.flush()
                losses, t_log = [], time.time()
            if step % args.eval_freq == 0 or step == args.steps:
                rec = {"step": step, **evaluate(ema, val_dl, norm, device, cfg.n_obs_steps)}
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n"); log.flush()
                t_log = time.time()
            if step % args.save_freq == 0 or step == args.steps:
                save_checkpoint(out / "last.pt", model, ema, cfg, stats, step)
            if step >= args.steps:
                break
    print("done")


if __name__ == "__main__":
    main()
