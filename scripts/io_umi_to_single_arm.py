"""Convert an IO-AI SenseXperience UMI LeRobot-v3 export into a single-arm training dataset.

Input : LeRobot v3 dataset as exported by the IO/EmbodiFlow platform
        (features: observation.pose.{head,left_gripper,right_gripper} = [x,y,z,qx,qy,qz,qw],
         observation.state = [L_rad, L_dist, R_rad, R_dist], observation.images.<cam>)
Output: LeRobot v3 dataset with
        observation.images.gripper : video (H, W, 3)  -- resized gripper camera
        observation.state          : [x, y, z, rx, ry, rz, gripper]   (rotvec, absolute)
        action                     : next-frame observation.state     (absolute; the
                                     relative SE(3) transform is applied at training time)

Usage:
    python scripts/io_umi_to_single_arm.py --src data/IO-AI-SenseXperience-UMI --dst data/io_umi_right_pick \
        --side right --task-regex '^pick .*right hand' --workers 12
"""

import argparse
import json
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

from lerobot.datasets.lerobot_dataset import LeRobotDataset


def decode_episode_frames(video_path: Path, t0: float, t1: float, fps: int, n: int, size_wh):
    """Decode the n frames in [t0, t1) of a concatenated per-chunk mp4 and resize them."""
    frames = []
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        container.seek(int(max(t0 - 1.0, 0) / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            t = float(frame.pts * stream.time_base)
            if t < t0 - 0.5 / fps:
                continue
            if t >= t1 - 0.5 / fps or len(frames) >= n:
                break
            img = frame.to_ndarray(format="rgb24")
            frames.append(cv2.resize(img, size_wh, interpolation=cv2.INTER_AREA))
    if len(frames) < n:  # pad with last frame if the video is a few frames short
        frames += [frames[-1]] * (n - len(frames))
    return np.stack(frames)


def _decode_job(video_args):
    return decode_episode_frames(*video_args)


def compose_xyzq(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pose composition a @ b for (N, 7) [x,y,z,qx,qy,qz,qw] arrays."""
    ra, rb = R.from_quat(a[:, 3:7]), R.from_quat(b[:, 3:7])
    pos = a[:, :3] + ra.apply(b[:, :3])
    return np.concatenate([pos, (ra * rb).as_quat()], axis=1)


def read_export(src: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """meta/info.json, all low-dim frames and the per-episode metadata of a LeRobot v3 export."""
    info = json.loads((src / "meta/info.json").read_text())
    data = pd.concat([pd.read_parquet(p) for p in sorted((src / "data").glob("chunk-*/file-*.parquet"))])
    episodes = pd.concat([pd.read_parquet(p) for p in sorted((src / "meta/episodes").glob("chunk-*/file-*.parquet"))])
    return info, data, episodes


def select_episodes(data: pd.DataFrame, episodes: pd.DataFrame, side: str, task_regex: str | None = None,
                    min_motion: float = 0.05, max_episodes: int | None = None):
    """Yield (episode row, its frames sorted by frame_index, task) for the episodes the converter keeps.
    Shared with calib_wrist_from_motion.py so that converted episode k maps to the k-th yielded episode."""
    n = 0
    for _, ep in episodes.iterrows():
        if max_episodes is not None and n >= max_episodes:
            return
        task = ep["tasks"][0] if len(ep["tasks"]) else "manipulate"
        if task_regex and not re.search(task_regex, task):
            continue
        g = data[data.episode_index == ep.episode_index].sort_values("frame_index")
        pose = np.stack(g[f"observation.pose.{side}_gripper"].values)
        if np.ptp(pose[:, :3], axis=0).max() < min_motion:
            continue
        n += 1
        yield ep, g, task


def pose_to_state(pose_xyzq: np.ndarray, grip: np.ndarray) -> np.ndarray:
    rotvec = R.from_quat(pose_xyzq[:, 3:7]).as_rotvec()  # scipy uses (x, y, z, w)
    return np.concatenate([pose_xyzq[:, :3], rotvec, grip[:, None]], axis=1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--repo-id", default="local/io_umi_single_arm")
    ap.add_argument("--side", choices=["left", "right"], default="right")
    ap.add_argument("--camera", default=None,
                    help="video key suffix in the source dataset (default: camera_<side>_wrist; "
                         "camera_gripper is a head-view visualization, not a gripper camera)")
    ap.add_argument("--gripper-field", choices=["rad", "dist"], default="rad",
                    help="'dist' (m) is empty in the public sample, so 'rad' is the default")
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--min-motion", type=float, default=0.05, help="skip episodes where the arm moves < this (m)")
    ap.add_argument("--task-regex", default=None, help="keep only episodes whose task matches, e.g. '^pick .*right hand'")
    ap.add_argument("--workers", type=int, default=8, help="parallel video-decoding processes")
    ap.add_argument("--pose-frame", choices=["raw", "world"], default="world",
                    help="'raw': gripper pose as exported (head-relative); 'world': head_pose @ gripper_pose")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    camera = args.camera or f"camera_{args.side}_wrist"
    if dst.exists():
        shutil.rmtree(dst)

    info, data, episodes = read_export(src)
    fps = info["fps"]
    state_names = info["features"]["observation.state"]["names"]
    grip_col = next(i for i, n in enumerate(state_names)
                    if n.startswith(args.side) and n.endswith("_" + args.gripper_field))

    vkey = f"videos/observation.images.{camera}"
    if f"observation.images.{camera}" not in info["features"]:
        raise SystemExit(f"no observation.images.{camera} in {src}")
    if f"observation.pose.{args.side}_gripper" not in info["features"]:
        raise SystemExit(f"no observation.pose.{args.side}_gripper in {src}: the export has no gripper poses")

    features = {
        "observation.images.gripper": {"dtype": "video", "shape": (args.height, args.width, 3),
                                       "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (7,),
                              "names": ["x", "y", "z", "rx", "ry", "rz", "gripper"]},
        "action": {"dtype": "float32", "shape": (7,),
                   "names": ["x", "y", "z", "rx", "ry", "rz", "gripper"]},
    }
    out = LeRobotDataset.create(repo_id=args.repo_id, fps=fps, features=features, root=dst,
                                robot_type=f"sensexperience_umi_{args.side}", use_videos=True)

    # 1) select episodes and build low-dim arrays (cheap)
    jobs = []
    for ep, g, task in select_episodes(data, episodes, args.side, args.task_regex, args.min_motion, args.max_episodes):
        pose = np.stack(g[f"observation.pose.{args.side}_gripper"].values).astype(np.float64)
        video = src / f"{vkey}/chunk-{int(ep[vkey + '/chunk_index']):03d}/file-{int(ep[vkey + '/file_index']):03d}.mp4"
        if not video.exists():
            raise SystemExit(f"source episode {ep.episode_index}: missing {video}")
        if args.pose_frame == "world":
            # gripper poses are head-relative; compose with the head VIO pose to get world-frame gripper poses
            pose = compose_xyzq(np.stack(g["observation.pose.head"].values).astype(np.float64), pose)
        grip = np.stack(g["observation.state"].values)[:, grip_col]
        state = pose_to_state(pose, grip)
        action = np.concatenate([state[1:], state[-1:]], axis=0)  # target = next pose; last repeats
        jobs.append(dict(src_ep=int(ep.episode_index), task=task, state=state, action=action,
                         video=(video, float(ep[vkey + "/from_timestamp"]), float(ep[vkey + "/to_timestamp"]),
                                fps, len(g), (args.width, args.height))))
    print(f"{len(jobs)} episodes selected")

    # 2) decode videos in parallel, write episodes in order
    n_done = 0
    batch = 2 * args.workers  # bound the number of decoded episodes held in RAM
    with ProcessPoolExecutor(args.workers) as pool:
        for b in range(0, len(jobs), batch):
            sub = jobs[b:b + batch]
            for job, imgs in zip(sub, pool.map(_decode_job, [j["video"] for j in sub])):
                for i in range(len(job["state"])):
                    out.add_frame({"observation.images.gripper": imgs[i], "observation.state": job["state"][i],
                                   "action": job["action"][i], "task": job["task"]})
                out.save_episode()
                n_done += 1
                print(f"[{n_done}/{len(jobs)}] source episode {job['src_ep']}: {len(imgs)} frames, task='{job['task']}'")
    out.finalize()
    print(f"done: {n_done} episodes -> {dst}")


if __name__ == "__main__":
    main()
