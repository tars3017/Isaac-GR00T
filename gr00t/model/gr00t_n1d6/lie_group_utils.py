"""
Lie group utilities for SO(3) and SE(3) operations used in manifold-aware diffusion.

Implements exponential and logarithmic maps for SO(3) and SE(3) using pure PyTorch
(no external dependencies like theseus).

Mathematical background:
- SO(3): 3D rotation group. Lie algebra so(3) ~ R^3 (axis-angle).
- SE(3): 3D rigid body transformation group. Lie algebra se(3) ~ R^6 = [v(3), omega(3)].
  - v: translational component, omega: rotational component
  - SE(3) exp_map couples translation and rotation via the V matrix.
- exp_map: Lie algebra -> Lie group
- log_map: Lie group -> Lie algebra
"""

import torch
from torch import Tensor


def hat(v: Tensor) -> Tensor:
    """
    Hat operator: maps a 3D vector to a 3x3 skew-symmetric matrix.

    [v]_x = [[  0, -v3,  v2],
             [ v3,   0, -v1],
             [-v2,  v1,   0]]

    Args:
        v: (..., 3) tensor

    Returns:
        (..., 3, 3) skew-symmetric matrix
    """
    batch_shape = v.shape[:-1]
    v1, v2, v3 = v.unbind(-1)
    zero = torch.zeros_like(v1)
    mat = torch.stack(
        [zero, -v3, v2, v3, zero, -v1, -v2, v1, zero], dim=-1
    ).reshape(*batch_shape, 3, 3)
    return mat


def vee(mat: Tensor) -> Tensor:
    """
    Vee operator: extracts a 3D vector from a skew-symmetric matrix.
    Inverse of the hat operator.

    Args:
        mat: (..., 3, 3) skew-symmetric matrix

    Returns:
        (..., 3) vector
    """
    return torch.stack([mat[..., 2, 1], mat[..., 0, 2], mat[..., 1, 0]], dim=-1)


def exp_map(v: Tensor) -> Tensor:
    """
    Exponential map from so(3) to SO(3) using the Rodrigues formula.

    R = I + (sin(theta)/theta) * [v]_x + ((1 - cos(theta))/theta^2) * [v]_x^2

    where theta = ||v|| and [v]_x is the skew-symmetric matrix of v.

    Uses Taylor expansions for small angles to ensure numerical stability:
    - sin(theta)/theta ~ 1 - theta^2/6
    - (1 - cos(theta))/theta^2 ~ 0.5 - theta^2/24

    Args:
        v: (..., 3) axis-angle vector in so(3)

    Returns:
        (..., 3, 3) rotation matrix in SO(3)
    """
    theta_sq = (v * v).sum(dim=-1, keepdim=True)  # (..., 1)
    theta = theta_sq.sqrt()  # (..., 1)

    # Determine small angle mask for Taylor expansion
    small = theta_sq.squeeze(-1) < 1e-6  # (...)

    # Safe coefficients: general case
    safe_theta = torch.where(theta < 1e-10, torch.ones_like(theta), theta)
    safe_theta_sq = torch.where(theta_sq < 1e-10, torch.ones_like(theta_sq), theta_sq)

    A_general = torch.sin(safe_theta) / safe_theta  # sin(theta)/theta
    B_general = (1 - torch.cos(safe_theta)) / safe_theta_sq  # (1-cos(theta))/theta^2

    # Taylor expansion for small angles
    A_taylor = 1.0 - theta_sq / 6.0
    B_taylor = 0.5 - theta_sq / 24.0

    A = torch.where(small.unsqueeze(-1), A_taylor, A_general)  # (..., 1)
    B = torch.where(small.unsqueeze(-1), B_taylor, B_general)  # (..., 1)

    V = hat(v)  # (..., 3, 3)
    eye = torch.eye(3, device=v.device, dtype=v.dtype).expand(*v.shape[:-1], 3, 3)

    R = eye + A.unsqueeze(-1) * V + B.unsqueeze(-1) * torch.matmul(V, V)
    return R


def log_map(R: Tensor) -> Tensor:
    """
    Logarithmic map from SO(3) to so(3).

    Computes the axis-angle vector v such that exp_map(v) = R.

    Given (R - R^T)/2 = sin(theta) * [k]_x, we extract k and scale by theta/sin(theta):
      v = (theta / sin(theta)) * vee((R - R^T) / 2)

    where cos(theta) = (trace(R) - 1) / 2.

    Uses the approximation v ~ vee((R - R^T) / 2) for small angles
    (since theta/sin(theta) -> 1 as theta -> 0).

    Args:
        R: (..., 3, 3) rotation matrix in SO(3)

    Returns:
        (..., 3) axis-angle vector in so(3)
    """
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]  # (...)
    cos_theta = ((trace - 1.0) / 2.0).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    theta = torch.acos(cos_theta)  # (...)

    # Extract skew-symmetric part: (R - R^T) / 2 = sin(theta) * [k]_x
    skew = 0.5 * (R - R.transpose(-1, -2))  # (..., 3, 3)
    v = vee(skew)  # (..., 3) = sin(theta) * k

    # Scale by theta / sin(theta) to get v = theta * k
    sin_theta = torch.sin(theta)
    small = theta.abs() < 1e-6

    safe_sin = torch.where(small, torch.ones_like(sin_theta), sin_theta)
    factor = theta / safe_sin  # theta / sin(theta)
    factor = torch.where(small, torch.ones_like(factor), factor)

    return v * factor.unsqueeze(-1)


def so3_geodesic_interpolation(R0: Tensor, R1: Tensor, t: Tensor) -> Tensor:
    """
    Geodesic (SLERP) interpolation between two rotations on SO(3).

    R_t = R0 @ exp_map(t * log_map(R0^T @ R1))

    At t=0: R_t = R0
    At t=1: R_t = R1

    Args:
        R0: (..., 3, 3) start rotation
        R1: (..., 3, 3) end rotation
        t: scalar or broadcastable tensor, interpolation parameter in [0, 1]

    Returns:
        (..., 3, 3) interpolated rotation
    """
    R_rel = torch.matmul(R0.transpose(-1, -2), R1)
    log_R_rel = log_map(R_rel)
    R_t = torch.matmul(R0, exp_map(t * log_R_rel))
    return R_t


def so3_geodesic_velocity(R0: Tensor, R1: Tensor) -> Tensor:
    """
    Compute the geodesic velocity (tangent vector) from R0 to R1 on SO(3).

    This is the constant velocity along the geodesic connecting R0 and R1,
    expressed in the tangent space at R0.

    v = log_map(R0^T @ R1)

    Args:
        R0: (..., 3, 3) start rotation
        R1: (..., 3, 3) end rotation

    Returns:
        (..., 3) geodesic velocity vector in so(3)
    """
    R_rel = torch.matmul(R0.transpose(-1, -2), R1)
    return log_map(R_rel)


# ============================================================
# SE(3) operations
# ============================================================

def se3_exp_map(xi: Tensor) -> Tensor:
    """
    Exponential map from se(3) to SE(3).

    Given a 6D twist xi = [v(3), omega(3)]:
      - omega defines the rotation via SO(3) exp_map (Rodrigues)
      - v defines the translation, coupled with rotation via the V matrix:
          V = I + (1-cos(theta))/theta^2 * [omega]_x
                + (theta-sin(theta))/theta^3 * [omega]_x^2
          t = V @ v

    Args:
        xi: (..., 6) twist vector [v(3), omega(3)]

    Returns:
        (..., 4, 4) SE(3) transformation matrix [[R, t], [0, 1]]
    """
    v = xi[..., :3]      # (..., 3) translational part
    omega = xi[..., 3:]   # (..., 3) rotational part

    theta_sq = (omega * omega).sum(dim=-1, keepdim=True)  # (..., 1)
    theta = theta_sq.sqrt()

    small = theta_sq.squeeze(-1) < 1e-6

    safe_theta = torch.where(theta < 1e-10, torch.ones_like(theta), theta)
    safe_theta_sq = torch.where(theta_sq < 1e-10, torch.ones_like(theta_sq), theta_sq)
    safe_theta_cb = safe_theta_sq * safe_theta

    # SO(3) rotation
    R = exp_map(omega)  # (..., 3, 3)

    # V matrix coefficients
    B_general = (1.0 - torch.cos(safe_theta)) / safe_theta_sq
    C_general = (safe_theta - torch.sin(safe_theta)) / safe_theta_cb

    B_taylor = 0.5 - theta_sq / 24.0
    C_taylor = 1.0 / 6.0 - theta_sq / 120.0

    B = torch.where(small.unsqueeze(-1), B_taylor, B_general)  # (..., 1)
    C = torch.where(small.unsqueeze(-1), C_taylor, C_general)  # (..., 1)

    W = hat(omega)  # (..., 3, 3)
    eye3 = torch.eye(3, device=xi.device, dtype=xi.dtype).expand_as(W)
    V = eye3 + B.unsqueeze(-1) * W + C.unsqueeze(-1) * torch.matmul(W, W)

    # t = V @ v
    t = torch.matmul(V, v.unsqueeze(-1)).squeeze(-1)  # (..., 3)

    # Build 4x4 matrix
    T = torch.zeros(*xi.shape[:-1], 4, 4, device=xi.device, dtype=xi.dtype)
    T[..., :3, :3] = R
    T[..., :3, 3] = t
    T[..., 3, 3] = 1.0
    return T


def se3_log_map(T: Tensor) -> Tensor:
    """
    Logarithmic map from SE(3) to se(3).

    Given a 4x4 transformation matrix T = [[R, t], [0, 1]]:
      - omega = log_map_SO3(R)
      - v = V_inv @ t, where V_inv is the inverse of the V matrix from se3_exp_map

    Args:
        T: (..., 4, 4) SE(3) transformation matrix

    Returns:
        (..., 6) twist vector [v(3), omega(3)]
    """
    R = T[..., :3, :3]   # (..., 3, 3)
    t = T[..., :3, 3]    # (..., 3)

    omega = log_map(R)  # (..., 3)

    theta_sq = (omega * omega).sum(dim=-1, keepdim=True)  # (..., 1)
    theta = theta_sq.sqrt()

    small = theta_sq.squeeze(-1) < 1e-6

    safe_theta = torch.where(theta < 1e-10, torch.ones_like(theta), theta)
    safe_theta_sq = torch.where(theta_sq < 1e-10, torch.ones_like(theta_sq), theta_sq)

    sin_theta = torch.sin(safe_theta)
    cos_theta = torch.cos(safe_theta)

    # V_inv = I - 0.5 [omega]_x + alpha * [omega]_x^2
    # alpha = 1/theta^2 - (1+cos(theta))/(2*theta*sin(theta))
    safe_sin = sin_theta.clamp(min=1e-10)
    alpha_general = 1.0 / safe_theta_sq - (1.0 + cos_theta) / (2.0 * safe_theta * safe_sin)
    alpha_taylor = 1.0 / 12.0 + theta_sq / 720.0

    alpha = torch.where(small.unsqueeze(-1), alpha_taylor, alpha_general)  # (..., 1)

    W = hat(omega)  # (..., 3, 3)
    eye3 = torch.eye(3, device=T.device, dtype=T.dtype).expand_as(W)
    V_inv = eye3 - 0.5 * W + alpha.unsqueeze(-1) * torch.matmul(W, W)

    # v = V_inv @ t
    v = torch.matmul(V_inv, t.unsqueeze(-1)).squeeze(-1)  # (..., 3)

    return torch.cat([v, omega], dim=-1)  # (..., 6)
