"""Live evaluation: gripper camera (+ gripper servo) -> diffusion policy -> trajectories drawn on the live image.

    python -m umi_dp.live --ckpt outputs/iomt_left_router/last.pt --calib calib/iomt_left_wrist_estimated.json

Window layout:
    live image + final denoised samples (projected, needs --calib)  | trajectories in the current gripper frame
                                                                    | (top-down x-y, side x-z, mm) + gripper
    denoising strip: the clean trajectory x_0 predicted after selected DDIM steps (or the noisy x_t)

Inputs to the policy:
  - images: the last n_obs consecutive camera frames (30 fps), captured at 640x480 (same field of view as the
    camera's 2048x1536 mode used in the IO recordings) and resized to the model's 320x240.
  - EE poses: there is no pose tracking here, so the gripper is assumed STATIONARY (past pose = current pose,
    i.e. zero velocity). Predicted trajectories are relative to the current gripper frame, so no absolute pose
    is needed; only the velocity cue is missing.
  - gripper opening: read from the gripper servo (Feetech, raw position) and mapped linearly to the dataset
    units with --grip-calib (closed/open raw values, set with the buttons in the window). Until both are set,
    or with --no-servo, the "gripper" slider is used.

Keys: space = pause/resume, r = start/stop recording (mp4 next to the checkpoint, in live/), q / Esc = quit.
"""

import argparse
import collections
import json
import threading
import time
import tkinter as tk
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageTk

from .overlay import WristCamera
from .policy import UmiDiffusionPolicy, to_model_batch
from .data import make_sample
from .pose import rel10_to_T

DEFAULT_CAM = "/dev/v4l/by-id/usb-HBVCAM_Camera_USB_HDR_Camera_G2026079-video-index0"
DEFAULT_SERIAL = "/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0"
CMAP = plt.get_cmap("plasma")
MEAN_COL = (255, 255, 0)  # BGR cyan


# ---------------------------------------------------------------------------------------------- devices
class CameraThread:
    """Keeps the last n frames, already resized to the model size (RGB uint8), with capture timestamps."""

    def __init__(self, dev, cap_wh, model_wh, n_keep):
        self.cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open camera {dev}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cap_wh[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cap_wh[1])
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.model_wh = model_wh
        self.frames = collections.deque(maxlen=n_keep)  # (t, rgb, grip_value)
        self.lock = threading.Lock()
        self.fps = 0.0
        self.grip_fn = lambda: 0.0
        self.running = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        last = time.time()
        while self.running:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            now = time.time()
            self.fps = 0.9 * self.fps + 0.1 / max(now - last, 1e-3)
            last = now
            rgb = cv2.cvtColor(cv2.resize(f, self.model_wh, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            with self.lock:
                self.frames.append((now, rgb, self.grip_fn()))

    def latest(self, n):
        with self.lock:
            return list(self.frames)[-n:] if len(self.frames) >= n else None

    def close(self):
        self.running = False
        time.sleep(0.05)
        self.cap.release()


class GripperServo:
    """Polls the present position (raw ticks) of a Feetech SCS/STS servo; read-only, never writes."""

    def __init__(self, port, servo_id, baud):
        import serial  # pyserial

        self.s = serial.Serial(port, baud, timeout=0.05)
        self.id = servo_id
        self.raw = None
        self.ok = False
        self.running = True
        threading.Thread(target=self._run, daemon=True).start()

    def _read(self, addr, n):
        body = [self.id, 4, 2, addr, n]  # id, len, READ, address, count
        self.s.reset_input_buffer()
        self.s.write(bytes([0xFF, 0xFF] + body + [(~sum(body)) & 0xFF]))
        r = self.s.read(6 + n)
        if len(r) != 6 + n or r[:2] != b"\xff\xff" or r[2] != self.id:
            return None
        return int.from_bytes(r[5:5 + n], "little")

    def _run(self):
        while self.running:
            v = self._read(56, 2)  # present position
            self.ok = v is not None
            if v is not None:
                self.raw = v
            time.sleep(0.01)

    def close(self):
        self.running = False
        time.sleep(0.05)
        self.s.close()


# ---------------------------------------------------------------------------------------------- policy
class LivePolicy:
    """UmiDiffusionPolicy with the denoising intermediates kept, and the image encoder run once per call."""

    def __init__(self, ckpt, device="cuda"):
        self.p = UmiDiffusionPolicy(ckpt, device=device)
        self.cfg = self.p.cfg
        self.model = self.p.model
        st = self.p.norm.stats
        self.grip_range = (float(st["state_min"][9]), float(st["state_max"][9]))
        self.pos_extent = float(torch.maximum(st["action_min"][:3].abs(), st["action_max"][:3].abs()).max())

    @torch.no_grad()
    def sample(self, images, grip, n_samples, seed=None):
        """images (n_obs, H, W, 3) uint8; grip (n_obs,) opening per frame.
        Returns final rel (N, H', 10), xt list [(N, H', 10)] per DDIM step, x0 list, inference time."""
        t0 = time.perf_counter()
        n_obs = self.cfg.n_obs_steps
        poses = np.zeros((n_obs, 7))  # stationary: identical poses, only the gripper differs
        poses[:, 6] = grip
        s10, _ = make_sample(poses, poses[-1:])
        img = torch.from_numpy(images).permute(0, 3, 1, 2).float().div(255).unsqueeze(1)
        mb = to_model_batch({"observation.state": torch.from_numpy(s10)[None],
                             "observation.images": img[None]}, self.p.norm, self.p.device)
        cond = self.model._prepare_global_conditioning(mb).expand(n_samples, -1)
        dev = self.p.device
        gen = torch.Generator(dev).manual_seed(seed) if seed is not None else None
        x = torch.randn((n_samples, self.cfg.horizon, 10), device=dev, generator=gen)
        sch = self.model.noise_scheduler
        sch.set_timesteps(self.model.num_inference_steps)
        xts, x0s = [x], []
        for t in sch.timesteps:
            eps = self.model.unet(x, torch.full((n_samples,), t, dtype=torch.long, device=dev), global_cond=cond)
            out = sch.step(eps, t, x, generator=gen)
            x = out.prev_sample
            xts.append(x)
            x0s.append(out.pred_original_sample)
        un = lambda a: self.p.norm.unnormalize(a, "action").float().cpu().numpy()[:, n_obs - 1:]
        xts, x0s = [un(a) for a in xts], [un(a) for a in x0s]
        torch.cuda.synchronize()
        return xts[-1], xts, x0s, time.perf_counter() - t0


# ---------------------------------------------------------------------------------------------- drawing
def draw_on_image(img, rels, cam, scale, alpha=0.8, mean=True):
    """Project all samples (N, H, 10) in one call and blend once. img is the model image upscaled by `scale`."""
    N, H = rels.shape[:2]
    uv, vis = cam.tcp_pixels(rel10_to_T(rels).reshape(-1, 4, 4))
    uv = (uv * scale).reshape(N, H, 2)
    vis = vis.reshape(N, H) & (np.abs(uv) < 4 * max(img.shape)).all(-1)  # drop far off-screen points
    pts = np.nan_to_num(uv).round().astype(int)
    cols = [tuple(int(255 * v) for v in CMAP(k / max(H - 1, 1))[:3][::-1]) for k in range(H)]
    over = img.copy()
    for n in range(N):
        for k in range(H - 1):
            if vis[n, k] and vis[n, k + 1]:
                cv2.line(over, tuple(pts[n, k]), tuple(pts[n, k + 1]), cols[k], 1, cv2.LINE_AA)
    out = cv2.addWeighted(over, alpha, img, 1 - alpha, 0)
    if mean and N > 1:
        uv, vis = cam.tcp_pixels(rel10_to_T(rels.mean(0)))
        p = (uv * scale).round().astype(int)
        for k in range(H - 1):
            if vis[k] and vis[k + 1]:
                cv2.line(out, tuple(p[k]), tuple(p[k + 1]), MEAN_COL, 2, cv2.LINE_AA)
    return out


def plot_panel(rels, axes, extent, size, title):
    """2D projection of the relative trajectories (mm) with fixed axes; axes=(i, j) into xyz."""
    w, h = size
    pan = np.full((h, w, 3), 30, np.uint8)
    c = np.array([w / 2, h / 2])
    s = (min(w, h) / 2 - 12) / (1000 * extent)
    step = 10 if extent < 0.1 else 50
    for g in np.arange(step, 1000 * extent + 1, step):
        for q in (int(c[0] + g * s), int(c[0] - g * s)):
            cv2.line(pan, (q, 0), (q, h), (55, 55, 55), 1)
        for q in (int(c[1] + g * s), int(c[1] - g * s)):
            cv2.line(pan, (0, q), (w, q), (55, 55, 55), 1)
    cv2.line(pan, (0, int(c[1])), (w, int(c[1])), (90, 90, 90), 1)
    cv2.line(pan, (int(c[0]), 0), (int(c[0]), h), (90, 90, 90), 1)

    def pts(r):
        q = 1000 * r[:, list(axes)]
        return np.stack([c[0] + q[:, 0] * s, c[1] - q[:, 1] * s], 1).round().astype(int)

    for r in rels:
        p = pts(r)
        n = len(p)
        for k in range(n - 1):
            col = tuple(int(255 * v) for v in CMAP(k / max(n - 1, 1))[:3][::-1])
            cv2.line(pan, tuple(p[k]), tuple(p[k + 1]), col, 1, cv2.LINE_AA)
    if len(rels) > 1:
        cv2.polylines(pan, [pts(rels.mean(0))], False, MEAN_COL, 2, cv2.LINE_AA)
    cv2.circle(pan, tuple(c.astype(int)), 4, (255, 120, 40), -1)
    lab = "xyz"
    cv2.putText(pan, f"{title}  {lab[axes[0]]}->  {lab[axes[1]]}^  grid {step // 10}cm", (6, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
    return pan


def grip_panel(rels, grip_range, size, fps):
    w, h = size
    pan = np.full((h, w, 3), 30, np.uint8)
    lo, hi = grip_range
    pad = 0.1 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    for r in rels:
        g = r[:, 9]
        x = np.linspace(8, w - 8, len(g))
        y = h - 8 - (g - lo) / (hi - lo) * (h - 28)
        cv2.polylines(pan, [np.stack([x, y], 1).round().astype(int)], False, (60, 60, 230), 1, cv2.LINE_AA)
    n = rels.shape[1]
    cv2.putText(pan, f"gripper {rels[:, 0, 9].mean():.2f} -> {rels[:, -1, 9].mean():.2f} in {n / fps:.1f}s"
                f"  (train {grip_range[0]:.2f}-{grip_range[1]:.2f})",
                (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
    return pan


# ---------------------------------------------------------------------------------------------- app
class App:
    def __init__(self, args):
        self.args = args
        self.policy = LivePolicy(args.ckpt)
        cfg = self.policy.cfg
        self.model_wh = (cfg.image_shape[2], cfg.image_shape[1])
        self.n_obs = cfg.n_obs_steps
        # UI values mirrored into plain Python (tk variables must not be read from worker threads)
        self.ui = {"grip": self.policy.grip_range[1], "ns": args.n_samples, "xt": False, "seed": False}
        self.ext = 0.05  # half-width (m) of the trajectory plots, follows the predictions
        self.cam_model = WristCamera(args.calib, self.model_wh[::-1]) if args.calib else None
        self.camera = CameraThread(args.camera, tuple(args.capture_size), self.model_wh, n_keep=self.n_obs)
        self.servo = None
        if not args.no_servo:
            try:
                self.servo = GripperServo(args.serial, args.servo_id, args.baud)
            except Exception as e:  # noqa: BLE001
                print(f"servo unavailable ({e}); using the gripper slider")
        self.grip_calib_path = Path(args.grip_calib)
        self.grip_calib = json.loads(self.grip_calib_path.read_text()) if self.grip_calib_path.exists() else {}
        self.camera.grip_fn = self.current_grip
        self.out_dir = Path(args.ckpt).parent / "live"

        self.root = tk.Tk()
        self.root.title("umi_dp live")
        self.label = tk.Label(self.root)
        self.label.pack(side=tk.TOP)
        bar = tk.Frame(self.root)
        bar.pack(side=tk.TOP, fill=tk.X)
        g_lo, g_hi = self.policy.grip_range
        self.v_grip = tk.DoubleVar(value=g_hi)
        tk.Scale(bar, label="gripper (manual)", variable=self.v_grip, from_=g_lo, to=g_hi, resolution=0.01,
                 orient=tk.HORIZONTAL, length=220).pack(side=tk.LEFT)
        self.v_ns = tk.IntVar(value=args.n_samples)
        tk.Scale(bar, label="samples", variable=self.v_ns, from_=1, to=64, orient=tk.HORIZONTAL,
                 length=180).pack(side=tk.LEFT)
        self.v_xt = tk.BooleanVar(value=False)
        tk.Checkbutton(bar, text="strip: noisy x_t (instead of predicted x0)", variable=self.v_xt).pack(side=tk.LEFT)
        self.v_seed = tk.BooleanVar(value=False)
        tk.Checkbutton(bar, text="fixed noise seed", variable=self.v_seed).pack(side=tk.LEFT)
        for key, var in [("grip", self.v_grip), ("ns", self.v_ns), ("xt", self.v_xt), ("seed", self.v_seed)]:
            var.trace_add("write", lambda *_, k=key, v=var: self.ui.__setitem__(k, v.get()))
        tk.Button(bar, text="set closed", command=lambda: self.set_grip_raw("raw_closed")).pack(side=tk.LEFT)
        tk.Button(bar, text="set open", command=lambda: self.set_grip_raw("raw_open")).pack(side=tk.LEFT)
        self.root.bind("<space>", lambda e: setattr(self, "paused", not self.paused))
        self.root.bind("r", lambda e: self.toggle_record())
        self.root.bind("q", lambda e: self.quit())
        self.root.bind("<Escape>", lambda e: self.quit())
        self.root.protocol("WM_DELETE_WINDOW", self.quit)

        self.paused = False
        self.writer = None
        self.canvas = None
        self.canvas_lock = threading.Lock()
        self.running = True
        self.inf_hz = 0.0
        threading.Thread(target=self.worker, daemon=True).start()
        self.root.after(15, self.refresh)

    # ---- gripper input
    def grip_mapped(self):
        c = self.grip_calib
        if self.servo is None or self.servo.raw is None or "raw_closed" not in c or "raw_open" not in c:
            return None
        lo, hi = self.policy.grip_range
        a = (self.servo.raw - c["raw_closed"]) / (c["raw_open"] - c["raw_closed"])
        return float(lo + np.clip(a, 0.0, 1.0) * (hi - lo))

    def current_grip(self):
        g = self.grip_mapped()
        return self.ui["grip"] if g is None else g

    def set_grip_raw(self, key):
        if self.servo is None or self.servo.raw is None:
            print("no servo reading")
            return
        self.grip_calib[key] = int(self.servo.raw)
        self.grip_calib["servo_id"] = self.args.servo_id
        self.grip_calib_path.parent.mkdir(parents=True, exist_ok=True)
        self.grip_calib_path.write_text(json.dumps(self.grip_calib, indent=2))
        print(f"{key} = {self.servo.raw} -> {self.grip_calib_path}")

    # ---- inference + rendering (worker thread)
    def worker(self):
        last = time.time()
        while self.running:
            if self.paused:
                time.sleep(0.03)
                continue
            fr = self.camera.latest(self.n_obs)
            if fr is None:
                time.sleep(0.01)
                continue
            images = np.stack([f[1] for f in fr])
            grip = np.array([f[2] for f in fr])
            n = int(self.ui["ns"])
            seed = 0 if self.ui["seed"] else None
            final, xts, x0s, dt = self.policy.sample(images, grip, n, seed)
            canvas = self.render(images[-1], final, xts[1:] if self.ui["xt"] else x0s, dt, grip[-1])
            now = time.time()
            self.inf_hz = 0.9 * self.inf_hz + 0.1 / max(now - last, 1e-3)
            last = now
            with self.canvas_lock:
                self.canvas = canvas
                if self.writer is not None:
                    self.writer.write(canvas)

    def render(self, rgb, final, steps, dt, grip):
        S = 2
        base = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
        H, W = base.shape[:2]  # 480 x 640
        main = draw_on_image(base, final, self.cam_model, S) if self.cam_model else base.copy()
        servo_txt = "servo: off"
        if self.servo is not None:
            raw = self.servo.raw
            mapped = self.grip_mapped()
            servo_txt = (f"servo raw {raw}" + ("" if self.servo.ok else " (no reply)") +
                         (f" -> {mapped:.2f}" if mapped is not None else " (not calibrated: slider used)"))
        hud = [f"cam {self.camera.fps:4.1f} fps | infer {1000 * dt:5.1f} ms, {self.inf_hz:4.1f} Hz | {len(final)} samples",
               f"gripper input {grip:.2f} | {servo_txt}",
               "pose input: stationary (no tracking)" + ("" if self.cam_model else " | no --calib: no projection"),
               ("PAUSED  " if self.paused else "") + ("REC" if self.writer is not None else "")]
        for k, t in enumerate(hud):
            cv2.putText(main, t, (8, 18 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(main, t, (8, 18 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        target = max(0.02, 1.3 * float(np.abs(final[..., :3]).max()))
        self.ext = 0.8 * self.ext + 0.2 * min(target, self.policy.pos_extent)
        ext = self.ext
        pw = 360
        side = np.concatenate([plot_panel(final, (0, 1), ext, (pw, 190), "top"),
                               plot_panel(final, (0, 2), ext, (pw, 190), "side"),
                               grip_panel(final, self.policy.grip_range, (pw, H - 380), 30)], 0)
        top = np.concatenate([main, side], 1)

        # denoising strip
        n_steps = len(steps)
        k_show = min(self.args.strip, n_steps)
        idx = np.unique(np.linspace(0, n_steps - 1, k_show).round().astype(int))
        tw = top.shape[1] // len(idx)
        th = int(tw * 3 / 4)
        thumbs = []
        small = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        what = "x_t" if self.ui["xt"] else "x0"
        for i in idx:
            r = steps[i]
            if self.cam_model:
                th_img = draw_on_image(small, r, self.cam_model, 1, alpha=0.7, mean=False)
            else:
                th_img = plot_panel(r, (0, 1), ext, (W // 2, H // 2), "top")
            th_img = cv2.resize(th_img, (tw, th), interpolation=cv2.INTER_AREA)
            cv2.putText(th_img, f"{what} after DDIM step {i + 1}/{n_steps}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (255, 255, 255), 1, cv2.LINE_AA)
            thumbs.append(th_img)
        strip = np.concatenate(thumbs, 1)
        strip = np.pad(strip, ((0, 0), (0, top.shape[1] - strip.shape[1]), (0, 0)))
        return np.concatenate([top, strip], 0)

    # ---- UI thread
    def refresh(self):
        if not self.running:
            return
        with self.canvas_lock:
            c = self.canvas
        if c is not None:
            self._tkimg = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))
            self.label.configure(image=self._tkimg)
        self.root.after(15, self.refresh)

    def toggle_record(self):
        with self.canvas_lock:
            if self.writer is not None:
                self.writer.release()
                self.writer = None
                print("recording stopped")
            elif self.canvas is not None:
                self.out_dir.mkdir(parents=True, exist_ok=True)
                path = self.out_dir / time.strftime("live_%Y%m%d_%H%M%S.mp4")
                h, w = self.canvas.shape[:2]
                self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
                print(f"recording -> {path}")

    def quit(self):
        self.running = False
        time.sleep(0.2)
        with self.canvas_lock:
            if self.writer is not None:
                self.writer.release()
                self.writer = None
        self.camera.close()
        if self.servo is not None:
            self.servo.close()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--calib", default=None, help="wrist-camera calibration json (for projecting onto the image)")
    ap.add_argument("--camera", default=DEFAULT_CAM)
    ap.add_argument("--capture-size", type=int, nargs=2, default=[640, 480], metavar=("W", "H"),
                    help="every 4:3 mode has the same field of view; 640x480 keeps 30 fps with inference running")
    ap.add_argument("--serial", default=DEFAULT_SERIAL)
    ap.add_argument("--servo-id", type=int, default=11)
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--no-servo", action="store_true", help="do not open the serial port; use the slider")
    ap.add_argument("--grip-calib", default="calib/io_gripper_servo.json",
                    help="servo raw closed/open values, written by the 'set closed'/'set open' buttons")
    ap.add_argument("--n-samples", type=int, default=16)
    ap.add_argument("--strip", type=int, default=5, help="denoising steps shown in the strip")
    App(ap.parse_args()).run()


if __name__ == "__main__":
    main()
