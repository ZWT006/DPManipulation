# Training guide: environment → dataset → training → evaluation

This repo trains a single-task, UMI-style diffusion policy with `umi_dp/`. The input is the wrist-camera image plus the
current end-effector (EE) pose. The output is the **relative** EE trajectory over the next ~1 s, in 10D:
`dx,dy,dz` + 6D rotation + gripper opening. The network is LeRobot's diffusion architecture.
[README.md](README.md) covers the design and the directory/naming rules; this guide covers only the steps.
Run every command from the repo root.

---

## 1. Set up the environment

You need an NVIDIA GPU. An RTX 5090 (sm_120) needs a PyTorch build for CUDA ≥ 12.8.

Get the code. `lerobot/`, `diffusion_policy/` and `umi_ref/` are git submodules pinned to upstream commits; training
needs only `lerobot`:

```bash
git clone <this repo> DP_manipulation && cd DP_manipulation
git submodule update --init lerobot              # or --init --recursive for the reference repos as well
```

`data/` and `outputs/` are not in git. Copy the datasets you need from the machine that has them, for example
`rsync -a --info=progress2 <host>:~/rllab/DP_manipulation/data/io_umi_right_pick_world data/`. A converted dataset
is enough to train; a source export is needed only to re-run the converter.

```bash
conda create -y -n lerobot python=3.12 "ffmpeg>=7,<8" -c conda-forge
conda activate lerobot
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e "lerobot[training,diffusion,pi,peft,smolvla,viz]" --extra-index-url https://download.pytorch.org/whl/cu128
# the PyPI torchcodec pulled in above is built for CUDA 13 and fails to load; use the CPU build matching torch 2.11
pip install --force-reinstall --no-deps "torchcodec==0.11.*" --index-url https://pypi.org/simple
pip install pyserial   # only for the live test (4.5): reads the gripper servo
```

Check the install:

```bash
python -c "import torch, torchcodec; print(torch.__version__, torch.cuda.is_available(), torchcodec.__version__)"
# expected: 2.11.0+cu128 True 0.11.1+cpu
```

---

## 2. Prepare a dataset

Datasets arrive in the standard LeRobot v3 format, as exported by EmbodiFlow (record on the IO device → upload →
preprocess → create a version → download as LeRobot v3). Put the export in `data/<export_dir>`.

The export must contain the gripper poses `observation.pose.{left,right}_gripper` (`[x,y,z,qx,qy,qz,qw]`) and the
wrist cameras `observation.images.camera_{left,right}_wrist`. Without poses there is no trajectory to learn.

### Convert to a single-arm training dataset

```bash
python scripts/io_umi_to_single_arm.py --src data/<export_dir> --dst data/io_right_pick \
    --side right --task-regex '^pick .*right hand' --workers 12
```

- `--side left|right`: which hand to use. The camera defaults to the matching `camera_<side>_wrist` (`--camera` overrides it).
  Do not use `camera_gripper`: it is a head view with pose axes drawn on it, a visualization.
- `--task-regex`: keep only episodes whose task description matches. One model learns one skill.
- `--pose-frame world` (default) composes the head pose with the gripper pose; `raw` keeps the exported values
  (which appear to be head-relative).
- `--min-motion` (default 0.05 m): episodes where the hand moves less than this are skipped.

### Training dataset format (what the converter writes)

A LeRobot v3 dataset at 30 fps, one task demonstration per episode:

| Feature | Type | Content |
|---|---|---|
| `observation.images.gripper` | video, 240×320×3 by default | wrist (gripper) camera |
| `observation.state` | float32 (7,) | `[x, y, z, rx, ry, rz, gripper]`: position (m) + rotation vector (rad) + gripper opening |
| `action` | float32 (7,) | same layout as state; the **next frame's** state (the last frame repeats itself) |

Poses can be in any world frame, and the frame may differ between episodes: training converts every step into a
transform relative to the current pose. A dataset already in this layout can be used directly; go straight to
Section 3.

---

## 3. Train

```bash
python -m umi_dp.train --root data/io_right_pick --out outputs/io_right_pick --steps 30000
```

| Argument | Default | Notes |
|---|---|---|
| `--steps` | 30000 | ~13 it/s on an RTX 5090, so 30k steps take ~40 min |
| `--batch-size` | 64 | |
| `--val-every` | 10 | holds out every N-th episode for validation (episodes N−1, 2N−1, …). **Lower it for small datasets**, e.g. 5 for 12 episodes |
| `--horizon` / `--n-obs` / `--n-action` | 32 / 2 / 16 | prediction length (32 frames ≈ 1 s), number of input frames, steps executed per prediction |
| `--eval-freq` / `--save-freq` | 2500 / 5000 | |

Reference settings for a small dataset (12 episodes, ~2k frames): `--steps 15000 --val-every 5 --eval-freq 1500`.

Output directory:

- `config.json`: model config and training arguments
- `log.jsonl`: training loss and validation metrics
- `last.pt`: weights, EMA weights and normalization stats; evaluation needs only this file

---

## 4. Evaluate

Sections 4.1–4.4 are offline: the predicted trajectories are compared with the human demonstrations on held-out
validation episodes. Section 4.5 runs the policy live on the gripper camera, with no ground truth. There is no
closed-loop robot test yet. `--val-every` must match the training run; the commands below assume training used
`--val-every 5`.

### 4.1 Validation metrics during training

Every `--eval-freq` steps, the EMA model denoises full chunks on the validation set and writes to `log.jsonl`:

```bash
grep val_ outputs/io_right_pick/log.jsonl | tail -3
```

- `val_pos_err_mm`: mean position error over the predicted chunk
- `val_endpoint_err_mm`: position error at the last predicted step (~1 s ahead)
- `val_rot_err_deg`: rotation error

### 4.2 Quantitative comparison (with a "stay still" baseline)

```bash
python -m umi_dp.compare --gt-root data/io_right_pick --val-every 5 \
    --model mine=outputs/io_right_pick/last.pt@data/io_right_pick
```

It prints a table of position error, 1 s endpoint error, rotation error and gripper error. The table always includes a
**stay still** baseline: the model has learned the motion only if its errors are clearly below that row. Repeat
`--model name=ckpt@dataset` to compare several models, as long as their datasets are frame-aligned (same episodes and
frames, possibly different pose frames).

### 4.3 Visualization

```bash
# pick a validation episode (4, 9, ... with --val-every 5)
python -m umi_dp.viz --ckpt outputs/io_right_pick/last.pt --root data/io_right_pick --episode 4
```

Writes an mp4 and a few PNGs to `<checkpoint dir>/viz/`. Each frame shows four panels: the input image | several
diffusion samples vs. ground truth (in the current gripper frame) | gripper opening | top-down view of the whole
episode.

### 4.4 Trajectories projected onto the camera image (needs calibration)

```bash
python -m umi_dp.overlay --ckpt outputs/io_right_pick/last.pt --root data/io_right_pick \
    --calib calib/io_right_pick.json --episode 4 --n-samples 40
python -m umi_dp.overlay --root data/io_right_pick --calib calib/io_right_pick.json --episode 4 --gt-only
```

The second command draws ground truth only, to check the calibration: the ground-truth trajectory should land where
the gripper actually goes next. The calibration file format is in [README.md](README.md).

- `K` and `D_fisheye`: the factory intrinsics of the matching wrist camera (IO's `device_meta.json`), scaled to the
  training image size (320×240).
- `T_pose_cam`: the camera pose in the gripper-pose frame, from your mounting.
- Without a wrist calibration, `scripts/calib_wrist_from_motion.py` estimates a rough one from the data (see README).
  For our device's left wrist camera, use `calib/iomt_left_wrist_estimated.json`.

### 4.5 Live test on the gripper camera

Runs the policy on the live gripper camera and draws the denoised trajectories onto the image as it updates. There is
no ground truth here: this shows how the model reacts to the scene in front of it.

```bash
python -m umi_dp.live --ckpt outputs/io_right_pick/last.pt --calib calib/iomt_left_wrist_estimated.json
```

Hardware: the IO gripper (`io_gripper_sdk/` submodule, docs only; the script talks to the devices directly). It has
two USB devices behind one hub:

- camera: `/dev/v4l/by-id/usb-HBVCAM_Camera_USB_HDR_Camera_G2026079-video-index0` (`--camera`). It is captured at
  640×480 (`--capture-size`), which has the same field of view as the 2048×1536 mode of the IO recordings, and
  resized to 320×240.
- gripper servo (Feetech): `/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0`, **ID 11, 115200 baud** (not the ID 1
  in the SDK's `gripper_config.yaml`). The script only reads its position; it never writes to the servo.

What the policy is given:

- images: the last 2 consecutive frames (30 fps).
- EE poses: **assumed stationary.** The model takes the poses of the last 2 frames relative to the current one, so
  apart from the gripper the only information in them is the motion over the last 1/30 s. Nothing tracks the
  gripper pose here, so that motion is set to zero. The predictions are relative to the current gripper frame, so no
  absolute pose is needed.
- gripper opening: from the servo position, mapped linearly onto the training range. Calibrate it once: close the
  gripper fully and press **set closed**, open it fully and press **set open**. The values are saved to
  `calib/io_gripper_servo.json` (`--grip-calib`). Until both are set, or with `--no-servo`, the **gripper** slider
  is used.

Window:

- left: live image with the final samples (plasma: now → +1 s) and their mean (cyan). Projecting onto the image
  needs `--calib`; the projection is only as good as that calibration.
- right: the same samples in the current gripper frame (top view x–y and side view x–z, mm, axes zoom to fit) and
  the predicted gripper opening.
- bottom: the denoising steps. Each thumbnail shows the clean trajectory x0 predicted after that DDIM step; tick
  **noisy x_t** to show the intermediate noisy samples instead.
- controls: number of samples, fixed noise seed (keeps the same initial noise, so changes come from the image),
  space = pause, r = record an mp4 to `<checkpoint dir>/live/`, q = quit.

With 16 samples on an RTX 5090 a prediction takes ~43 ms. The window updates at ~16 Hz, and a frame is ~90 ms old
when it is shown.

