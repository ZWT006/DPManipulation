"""Dataset: LeRobot v3 (absolute 7D state/action, one gripper camera) -> relative-EE training samples."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset

from .pose import to_relative10

STATE_KEY = "observation.state"
ACTION_KEY = "action"
IMAGE_KEY = "observation.images.gripper"


def obs_offsets(n_obs: int) -> list[int]:
    return list(range(1 - n_obs, 1))  # e.g. [-1, 0]


def action_offsets(n_obs: int, horizon: int) -> list[int]:
    # LeRobot diffusion convention: the action window starts at the first observation step.
    return list(range(1 - n_obs, 1 - n_obs + horizon))


def make_sample(state_abs: np.ndarray, action_abs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """state_abs (n_obs, 7), action_abs (H, 7) -> relative state (n_obs, 10), relative action (H, 10).

    The reference is the current (last) observed pose.
    """
    ref = state_abs[-1]
    return to_relative10(ref, state_abs), to_relative10(ref, action_abs)


def split_episodes(root: str | Path, val_every: int = 10) -> tuple[list[int], list[int]]:
    """Deterministic split: every `val_every`-th episode is held out."""
    n = LeRobotDataset("local/x", root=root, download_videos=False).meta.total_episodes
    val = list(range(val_every - 1, n, val_every))
    return sorted(set(range(n)) - set(val)), val


def load_episode(root: str | Path, ep: int) -> tuple[np.ndarray, np.ndarray, str, int]:
    """Whole episode for offline evaluation: images (L, H, W, 3) uint8, absolute states (L, 7), task, fps."""
    ds = LeRobotDataset("local/x", root=root, episodes=[ep])
    imgs, states = [], []
    for i in range(len(ds)):
        it = ds[i]
        imgs.append((it[IMAGE_KEY].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
        states.append(it[STATE_KEY].numpy())
    return np.stack(imgs), np.stack(states).astype(np.float64), ds[0]["task"], ds.meta.fps


def _read_lowdim(root: str | Path) -> pd.DataFrame:
    files = sorted(Path(root, "data").glob("chunk-*/file-*.parquet"))
    return pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", STATE_KEY, ACTION_KEY])
                      for f in files]).sort_values(["episode_index", "frame_index"])


def compute_stats(root: str | Path, episodes: list[int], n_obs: int, horizon: int) -> dict[str, np.ndarray]:
    """Min/max of the RELATIVE state/action over every training window (edges padded like LeRobot does)."""
    df = _read_lowdim(root)
    s_min, a_min = np.full(10, np.inf), np.full(10, np.inf)
    s_max, a_max = np.full(10, -np.inf), np.full(10, -np.inf)
    for ep, g in df[df.episode_index.isin(episodes)].groupby("episode_index"):
        S = np.stack(g[STATE_KEY].values)
        A = np.stack(g[ACTION_KEY].values)
        L = len(S)
        for t in range(L):
            si = np.clip(np.array(obs_offsets(n_obs)) + t, 0, L - 1)
            ai = np.clip(np.array(action_offsets(n_obs, horizon)) + t, 0, L - 1)
            s10, a10 = make_sample(S[si], A[ai])
            s_min, s_max = np.minimum(s_min, s10.min(0)), np.maximum(s_max, s10.max(0))
            a_min, a_max = np.minimum(a_min, a10.min(0)), np.maximum(a_max, a10.max(0))
    return {"state_min": s_min, "state_max": s_max, "action_min": a_min, "action_max": a_max}


class Normalizer:
    """Min-max to [-1, 1]; dimensions with ~zero range (e.g. the identity current pose) pass through."""

    def __init__(self, stats: dict[str, np.ndarray], device="cpu"):
        self.stats = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in stats.items()}

    def _scale(self, name):
        lo, hi = self.stats[f"{name}_min"], self.stats[f"{name}_max"]
        rng = hi - lo
        rng = torch.where(rng < 1e-4, torch.full_like(rng, 2.0), rng)
        return lo, rng

    def normalize(self, x, name):
        lo, rng = self._scale(name)
        return (x - lo) / rng * 2 - 1

    def unnormalize(self, x, name):
        lo, rng = self._scale(name)
        return (x + 1) / 2 * rng + lo


class RelativeEEDataset(torch.utils.data.Dataset):
    """Returns un-normalized relative samples:
    observation.state (n_obs, 10), observation.images (n_obs, 1, 3, H, W) in [0,1],
    action (H, 10), action_is_pad (H,), plus the absolute reference pose for visualization.
    """

    def __init__(self, root: str | Path, episodes: list[int], n_obs: int, horizon: int):
        meta_fps = LeRobotDataset("local/x", root=root, download_videos=False).meta.fps
        o, a = obs_offsets(n_obs), action_offsets(n_obs, horizon)
        self.ds = LeRobotDataset(
            "local/x", root=root, episodes=episodes,
            delta_timestamps={IMAGE_KEY: [i / meta_fps for i in o], STATE_KEY: [i / meta_fps for i in o],
                              ACTION_KEY: [i / meta_fps for i in a]},
        )
        self.fps = meta_fps

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]
        state_abs = item[STATE_KEY].numpy().astype(np.float64)
        action_abs = item[ACTION_KEY].numpy().astype(np.float64)
        s10, a10 = make_sample(state_abs, action_abs)
        return {
            "observation.state": torch.from_numpy(s10),
            "observation.images": item[IMAGE_KEY].unsqueeze(1),  # (n_obs, n_cams=1, 3, H, W)
            "action": torch.from_numpy(a10),
            "action_is_pad": item[f"{ACTION_KEY}_is_pad"],
            "ref_pose": torch.from_numpy(state_abs[-1].astype(np.float32)),
            "episode_index": item["episode_index"],
            "frame_index": item["frame_index"],
        }
