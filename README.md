# DP_manipulation: UMI-style diffusion policy on LeRobot

A single-task diffusion policy trained on data from the IO-Tech SenseXperience UMI gripper. From the wrist-camera image
and the current end-effector (EE) pose, it denoises the EE trajectory for the next ~1 s, relative to the current
gripper pose. The network is LeRobot's diffusion policy; the data layer and action representation follow UMI.

**How to set up, train and evaluate: [TRAINING.md](TRAINING.md).**

References:
- IO-Tech SenseXperience docs: https://io-ai.tech/sensexperience/en/docs/
- EmbodiFlow data export: https://docs.embodiflow.com/data/export
- Diffusion Policy: https://diffusion-policy.cs.columbia.edu/

## Layout

| Path | Content |
|---|---|
| `umi_dp/` | our code: data layer, model, training, evaluation (`python -m umi_dp.<module>`) |
| `scripts/` | dataset tools: `io_umi_to_single_arm.py` (export → training dataset), `calib_wrist_from_motion.py` |
| `lerobot/` | upstream huggingface/lerobot (v0.7.1), the framework; unmodified |
| `io_gripper_sdk/` | IO gripper SDK (camera + Feetech servo, closed-source C++ for Ubuntu 22.04), reference only; `umi_dp.live` talks to the devices directly |
| `diffusion_policy/`, `umi_ref/` | original Columbia Diffusion Policy and UMI code, reference only (torch 1.12 / CUDA 11.6, does not run on an RTX 5090) |
| `data/` | datasets |
| `calib/` | wrist-camera calibration files |
| `outputs/` | training runs |

## Rules

1. **Data comes in as LeRobot v3.** Every new dataset is a standard LeRobot v3 export with gripper poses
   (`observation.pose.{left,right}_gripper`) and wrist cameras. This repo does no other preprocessing: no SLAM, no
   raw MCAP. An export without gripper poses cannot be used.
2. **Source datasets are read-only.** Keep them in `data/<source>/` as downloaded, e.g. `data/IO-AI-SenseXperience-UMI`.
3. **Converted datasets can be regenerated.** Name them `data/<source>_<side>_<skill>[_<variant>]`, e.g.
   `data/io_umi_right_pick`, `data/io_umi_right_pick_world`. The converter deletes `--dst` before writing, so put
   nothing else inside.
4. **Calibrations live in `calib/<name>.json`**, not inside a converted dataset.
5. **One run per directory: `outputs/<dataset>[_<tag>]/`.** Evaluation outputs (`viz/`, `overlay/`) go inside the run
   directory, which is the default. Delete runs you no longer need.
6. **One model learns one skill.** Select it with `--task-regex` when converting.
7. **Fixed validation split.** Choose `--val-every` once per dataset and use the same value for `train` and `compare`.
   Report results next to the "stay still" baseline printed by `umi_dp.compare`.
8. **Do not edit `lerobot/`.** Change behaviour in `umi_dp/`. `diffusion_policy/` and `umi_ref/` are for reading.
9. Run every command from the repo root in the `lerobot` conda environment.

## Method (`umi_dp/`)

- `pose.py`: relative SE(3) pose `T_now^-1 · T_future` → `[dx,dy,dz, rot6d, gripper]` (10D). Every step of a chunk is
  relative to the current pose, so errors do not accumulate and each episode's world origin drops out.
- `data.py`: wraps `LeRobotDataset` (n_obs frames + horizon actions), converts to relative poses, min-max stats.
- `policy.py`: model (ImageNet ResNet18 with frozen BatchNorm so EMA is safe; UNet 256/512/1024, ~76M params;
  DDIM, 16 steps) and `UmiDiffusionPolicy.predict(images, poses) -> future absolute/relative EE trajectory`.
- `train.py`: AdamW, cosine LR, EMA, bf16; every N-th episode held out for validation.
- `compare.py`: scores checkpoints on the held-out episodes against one ground truth, with a "stay still" baseline.
- `viz.py`: image → denoised trajectories vs. ground truth along a held-out episode (mp4 + png).
- `overlay.py`: projects the trajectories into the wrist-camera image (needs a calibration).
- `live.py`: live test on the gripper camera: denoised samples and denoising steps drawn on the live image.

Defaults: 30 fps, n_obs=2, horizon=32 (~1 s), n_action_steps=16.

## Notes on the IO / EmbodiFlow export

Checked on the public sample `ICRA-WBCD/IO-AI-SenseXperience-UMI` (Hugging Face):

- `observation.pose.{head,left_gripper,right_gripper}` = `[x,y,z,qx,qy,qz,qw]`, 30 fps. Gripper poses span < 0.5 m while
  the head spans > 10 m, so gripper poses appear head-relative. The converter defaults to `--pose-frame world`
  (head pose @ gripper pose); `--pose-frame raw` keeps them as exported.
- `observation.state` = `[L_rad, L_dist, R_rad, R_dist]`; `*_dist` is all zeros, so the gripper opening comes from `*_rad`.
- `observation.images.camera_gripper` is a head view with pose axes drawn on it (a visualization), not a gripper
  camera. Use `camera_left_wrist` / `camera_right_wrist` (fisheye, 2048×1536); the converter picks the one for `--side`.
- No `action` column; the converter sets action = next-frame pose.

## Reproducing the public-sample experiments

```bash
# 308 right-hand "pick" episodes (one skill, different objects), in both pose frames
python scripts/io_umi_to_single_arm.py --src data/IO-AI-SenseXperience-UMI --dst data/io_umi_right_pick_world \
    --side right --task-regex '^pick .*right hand' --workers 12
python scripts/io_umi_to_single_arm.py --src data/IO-AI-SenseXperience-UMI --dst data/io_umi_right_pick \
    --side right --task-regex '^pick .*right hand' --workers 12 --pose-frame raw

python -m umi_dp.train --root data/io_umi_right_pick_world --out outputs/io_umi_right_pick_world --steps 30000
python -m umi_dp.train --root data/io_umi_right_pick --out outputs/io_umi_right_pick --steps 30000

# both models scored against the world-frame ground truth (validation episodes 9, 19, 29, ...)
python -m umi_dp.compare --gt-root data/io_umi_right_pick_world \
    --model raw=outputs/io_umi_right_pick/last.pt@data/io_umi_right_pick \
    --model world=outputs/io_umi_right_pick_world/last.pt@data/io_umi_right_pick_world
python -m umi_dp.viz --ckpt outputs/io_umi_right_pick_world/last.pt --root data/io_umi_right_pick_world --episode 9
```

### Wrist-camera calibration for `overlay.py`

```json
{"K": [[fx,0,cx],[0,fy,cy],[0,0,1]],      // at the dataset image size (e.g. 320x240)
 "D_fisheye": [k1,k2,k3,k4],              // OpenCV fisheye model (IO's device_meta.json uses this form)
 "T_pose_cam": [[...4x4...]],             // camera pose in the dataset's gripper-pose frame (your mounting)
 "tcp_cam": [x,y,z]}                      // optional: tracked point in the camera frame (m)
```

With your own device, take K/D from the IO sensor config (`device_meta.json`, scaled to the training image size) and
T_pose_cam from your mounting. IO exports carry no calibration, so `scripts/calib_wrist_from_motion.py` estimates a
rough one from visual odometry vs. the recorded poses: focal and extrinsic rotation from rotation agreement,
translation from hand-eye least squares, using only frames with the gripper open (a held object moves with the
camera). Good enough for overlay pictures, not for metric use. Its selection and `--pose-frame` arguments must match
the converter call that built `--conv`.

Our device (left wrist, from `IO-ManipulationTest`): `calib/iomt_left_wrist_estimated.json` (f ≈ 148 px at 320×240,
consistent with the factory ≈ 132 px).
Public dataset (right wrist): `calib/io_umi_right_wrist_estimated.json` (f ≈ 116 px). Its translation estimate
was implausible (~30 cm), so the translation of our device's calibration, mirrored for the right hand, was used.

```bash
python scripts/calib_wrist_from_motion.py --src data/IO-AI-SenseXperience-UMI --conv data/io_umi_right_pick_world \
    --task-regex '^pick .*right hand' --pose-frame world --out calib/io_umi_right_wrist_estimated.json
python -m umi_dp.overlay --ckpt outputs/io_umi_right_pick_world/last.pt --root data/io_umi_right_pick_world \
    --calib calib/io_umi_right_wrist_estimated.json --episode 9 --n-samples 40
python -m umi_dp.overlay --root data/io_umi_right_pick_world \
    --calib calib/io_umi_right_wrist_estimated.json --episode 9 --gt-only   # calibration sanity check
```
