"""Model construction, checkpoint I/O, and the inference entry point:

    images (n_obs frames of the gripper camera) + current/past EE poses  ->  denoised EE trajectory
"""

from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torchvision.ops import FrozenBatchNorm2d

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionModel

from .data import Normalizer, make_sample
from .pose import from_relative10

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 1, 3, 1, 1)


@dataclass
class ModelCfg:
    n_obs_steps: int = 2
    horizon: int = 32           # predicted steps (30 fps -> ~1 s), counted from the first obs step
    n_action_steps: int = 16    # steps executed per inference on a robot
    image_shape: tuple = (3, 240, 320)
    crop_shape: tuple = (216, 288)
    down_dims: tuple = (256, 512, 1024)   # "small" UNet (~70M params total); LeRobot default is 512/1024/2048
    pretrained_backbone: bool = True       # ImageNet ResNet18, BatchNorm frozen so EMA is safe
    num_train_timesteps: int = 100
    num_inference_steps: int = 16          # DDIM steps at inference
    extra: dict = field(default_factory=dict)


def _freeze_bn(module: nn.Module) -> None:
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            frozen = FrozenBatchNorm2d(child.num_features, eps=child.eps)
            frozen.weight.copy_(child.weight.data)
            frozen.bias.copy_(child.bias.data)
            frozen.running_mean.copy_(child.running_mean)
            frozen.running_var.copy_(child.running_var)
            setattr(module, name, frozen)
        else:
            _freeze_bn(child)


def build_model(cfg: ModelCfg) -> DiffusionModel:
    dcfg = DiffusionConfig(
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(10,)),
            "observation.images.gripper": PolicyFeature(type=FeatureType.VISUAL, shape=tuple(cfg.image_shape)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(10,))},
        n_obs_steps=cfg.n_obs_steps,
        horizon=cfg.horizon,
        n_action_steps=cfg.n_action_steps,
        drop_n_last_frames=cfg.horizon - cfg.n_action_steps - cfg.n_obs_steps + 1,
        crop_shape=tuple(cfg.crop_shape),
        pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1" if cfg.pretrained_backbone else None,
        use_group_norm=not cfg.pretrained_backbone,
        down_dims=tuple(cfg.down_dims),
        noise_scheduler_type="DDIM",
        num_train_timesteps=cfg.num_train_timesteps,
        num_inference_steps=cfg.num_inference_steps,
        prediction_type="epsilon",
        device="cpu",
        push_to_hub=False,
    )
    model = DiffusionModel(dcfg)
    if cfg.pretrained_backbone:
        _freeze_bn(model.rgb_encoder)
    return model


def to_model_batch(batch: dict, norm: Normalizer, device) -> dict:
    """Relative (un-normalized) batch -> normalized tensors the DiffusionModel expects."""
    imgs = batch["observation.images"].to(device, non_blocking=True)
    imgs = (imgs - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)
    out = {
        "observation.state": norm.normalize(batch["observation.state"].to(device), "state"),
        "observation.images": imgs,
    }
    if "action" in batch:
        out["action"] = norm.normalize(batch["action"].to(device), "action")
        out["action_is_pad"] = batch["action_is_pad"].to(device)
    return out


def save_checkpoint(path, model, ema_model, cfg: ModelCfg, stats, step):
    torch.save({"cfg": asdict(cfg), "model": model.state_dict(), "ema": ema_model.state_dict(),
                "stats": stats, "step": step}, path)


class UmiDiffusionPolicy:
    """Inference wrapper. Use EMA weights by default."""

    def __init__(self, ckpt_path: str, device: str = "cuda", use_ema: bool = True):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.cfg = ModelCfg(**ck["cfg"])
        self.model = build_model(self.cfg)
        self.model.load_state_dict(ck["ema"] if use_ema else ck["model"])
        self.model.to(device).eval()
        self.norm = Normalizer(ck["stats"], device)
        self.device = device

    @torch.no_grad()
    def predict(self, images: np.ndarray, poses_abs: np.ndarray, n_samples: int = 1, seed: int | None = None):
        """
        images    : (n_obs, H, W, 3) uint8 gripper-camera frames, oldest first (already resized to cfg.image_shape)
        poses_abs : (n_obs, 7) absolute EE poses [x,y,z,rx,ry,rz,gripper], oldest first
        returns   : dict with
            'abs'  (n_samples, horizon - n_obs + 1, 7)  future absolute EE trajectory (same frame as poses_abs)
            'rel'  (n_samples, horizon - n_obs + 1, 10) same trajectory relative to the current gripper frame
        """
        n_obs = self.cfg.n_obs_steps
        assert len(images) == n_obs and len(poses_abs) == n_obs
        s10, _ = make_sample(poses_abs.astype(np.float64), poses_abs[-1:].astype(np.float64))
        img = torch.from_numpy(images).permute(0, 3, 1, 2).float().div(255).unsqueeze(1)  # (n_obs,1,3,H,W)
        batch = {"observation.state": torch.from_numpy(s10)[None].repeat(n_samples, 1, 1),
                 "observation.images": img[None].repeat(n_samples, 1, 1, 1, 1, 1)}
        mb = to_model_batch(batch, self.norm, self.device)
        gen = torch.Generator(self.device).manual_seed(seed) if seed is not None else None
        cond = self.model._prepare_global_conditioning(mb)
        sample = self.model.conditional_sample(n_samples, global_cond=cond, generator=gen)
        rel = self.norm.unnormalize(sample, "action").cpu().numpy()[:, n_obs - 1:]  # from the current step on
        abs_ = np.stack([from_relative10(poses_abs[-1], r) for r in rel])
        return {"abs": abs_, "rel": rel}
