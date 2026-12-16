"""UMI-style relative end-effector representation.

Absolute pose  (7D) : [x, y, z, rx, ry, rz, g]      position (m), rotation vector (rad), gripper opening
Relative pose (10D) : [dx, dy, dz, r6d(6), g]        T_ref^-1 @ T, expressed in the reference gripper frame;
                                                     r6d = first two columns of the relative rotation matrix
                                                     (Zhou et al. 2019); gripper stays absolute.

Every pose in a chunk is relative to the SAME reference (the current pose at prediction time), not to the
previous step, so errors do not accumulate and the world origin of each episode drops out.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R


def abs7_to_T(p: np.ndarray) -> np.ndarray:
    """(..., 7) absolute pose -> (..., 4, 4) homogeneous transform (gripper ignored)."""
    p = np.asarray(p, dtype=np.float64)
    T = np.zeros(p.shape[:-1] + (4, 4))
    T[..., :3, :3] = R.from_rotvec(p[..., 3:6].reshape(-1, 3)).as_matrix().reshape(p.shape[:-1] + (3, 3))
    T[..., :3, 3] = p[..., :3]
    T[..., 3, 3] = 1.0
    return T


def T_to_abs7(T: np.ndarray, grip: np.ndarray) -> np.ndarray:
    rv = R.from_matrix(T[..., :3, :3].reshape(-1, 3, 3)).as_rotvec().reshape(T.shape[:-2] + (3,))
    return np.concatenate([T[..., :3, 3], rv, np.asarray(grip)[..., None]], axis=-1)


def rot6d_to_matrix(r6: np.ndarray) -> np.ndarray:
    """(..., 6) -> (..., 3, 3) via Gram-Schmidt; inverse of taking the first two columns."""
    a1, a2 = r6[..., 0:3], r6[..., 3:6]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True).clip(1e-8)
    a2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 = a2 / np.linalg.norm(a2, axis=-1, keepdims=True).clip(1e-8)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1)


def to_relative10(ref_abs7: np.ndarray, abs7: np.ndarray) -> np.ndarray:
    """ref_abs7: (7,) reference pose; abs7: (N, 7) poses -> (N, 10) relative poses."""
    T_rel = np.linalg.inv(abs7_to_T(ref_abs7))[None] @ abs7_to_T(abs7)
    r6 = np.concatenate([T_rel[:, :3, 0], T_rel[:, :3, 1]], axis=-1)
    return np.concatenate([T_rel[:, :3, 3], r6, abs7[:, 6:7]], axis=-1).astype(np.float32)


def rel10_to_T(rel10: np.ndarray) -> np.ndarray:
    """(..., 10) relative pose -> (..., 4, 4) relative transform (gripper ignored)."""
    T = np.zeros(rel10.shape[:-1] + (4, 4))
    T[..., :3, :3] = rot6d_to_matrix(rel10[..., 3:9])
    T[..., :3, 3] = rel10[..., :3]
    T[..., 3, 3] = 1.0
    return T


def from_relative10(ref_abs7: np.ndarray, rel10: np.ndarray) -> np.ndarray:
    """Inverse of to_relative10: (N, 10) relative -> (N, 7) absolute poses in the reference's frame."""
    return T_to_abs7(abs7_to_T(ref_abs7) @ rel10_to_T(rel10), rel10[..., 9])
