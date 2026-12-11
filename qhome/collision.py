"""Collision / clearance queries used by every planner.

Base: 2-D signed-distance grid of everything that reaches below 1.0 m (footprint = 3 disks).
Arm:  capsules of the UR5e (+ held dish) against nearby static primitives, the base deck,
      self-collision pairs, and runtime obstacles (dishes, hand, cat, bottle).
"""
from __future__ import annotations

import numpy as np

from . import robot as RB
from . import ur5e as U
from .geometry import OBB, VCyl, World, obb_sd, seg_seg_dist, seg_points, vcyl_sd
from .scene import fixed_world, Layout

GRID_RES = 0.02


class SDFGrid:
    """Bilinear-interpolated 2-D SDF of floor-level obstacles (x in [0,8], y in [0,6])."""

    def __init__(self, world2d: World, res=GRID_RES, extent=(8.0, 6.0)):
        self.res = res
        self.nx, self.ny = int(extent[0] / res) + 1, int(extent[1] / res) + 1
        xs = np.arange(self.nx) * res
        ys = np.arange(self.ny) * res
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        self.G = world2d.sd_2d(np.stack([X, Y], -1))
        self.gx, self.gy = np.gradient(self.G, res)

    def _interp(self, G, P):
        P = np.asarray(P, float)
        fx = np.clip(P[..., 0] / self.res, 0, self.nx - 1.001)
        fy = np.clip(P[..., 1] / self.res, 0, self.ny - 1.001)
        ix, iy = fx.astype(int), fy.astype(int)
        tx, ty = fx - ix, fy - iy
        return ((1 - tx) * (1 - ty) * G[ix, iy] + tx * (1 - ty) * G[ix + 1, iy]
                + (1 - tx) * ty * G[ix, iy + 1] + tx * ty * G[ix + 1, iy + 1])

    def __call__(self, P):
        return self._interp(self.G, P)

    def grad(self, P):
        return np.stack([self._interp(self.gx, P), self._interp(self.gy, P)], -1)


class BaseChecker:
    """Clearance of the rectangular base footprint for poses (...,3): SDF grid sampled on
    the footprint (boundary every 4 cm + interior; conservative by 2 cm) and exact
    rectangle-to-disk distance for runtime obstacles."""

    def __init__(self, world_floor: World):
        self.sdf = SDFGrid(world_floor)

    def clearance(self, poses, disks=None):
        poses = np.asarray(poses, float)
        d = self.sdf(RB.footprint_points(poses)).min(-1) - RB.FOOT_SPACING_ERR
        if disks is not None and len(disks):
            ctr = np.array([dk[0] for dk in disks])                   # (m,2)
            rad = np.array([dk[1] for dk in disks])
            dd = RB.footprint_dist_to_points(poses, ctr) - rad
            d = np.minimum(d, dd.min(-1))
        return d

    def grad(self, poses, disks=None, eps=1e-3):
        poses = np.asarray(poses, float)
        g = np.zeros_like(poses)
        for k in range(3):
            e = np.zeros(3); e[k] = eps
            g[..., k] = (self.clearance(poses + e, disks) - self.clearance(poses - e, disks)) / (2 * eps)
        return g


def fixed_floor_world():
    B, C = fixed_world()
    return World(B, C).subset(zmax=1.0)


# ------------------------------------------------------------------ arm
SELF_PAIRS = [(7, 0), (7, 1), (7, 2), (6, 0), (6, 1), (6, 2), (5, 0), (5, 1), (7, 3), (8, 0), (8, 1), (8, 2), (8, 3)]
HELD_SELF = [0, 1, 2, 3, 4, 5]
N_SEG_PTS = 6


class ArmChecker:
    """Arm clearance for a fixed base pose against static primitives within reach."""

    def __init__(self, world: World, base_pose, extra: list | None = None, reach=1.35):
        self.pose = np.asarray(base_pose, float)
        T = RB.arm_T(self.pose)
        self.T = T
        o = T[:3, 3]
        boxes = [b for b in world.boxes if _near_obb(b, o, reach)]
        cyls = [c for c in world.cyls if _near_cyl(c, o, reach)]
        if extra:
            boxes += [b for b in extra if isinstance(b, OBB)]
            cyls += [c for c in extra if isinstance(c, VCyl)]
        self.world = World(boxes, cyls)
        self.deck_c, self.deck_h = RB.deck_box_arm_frame()
        self.deck_c_w = T[:3, :3] @ self.deck_c + T[:3, 3]

    def _caps(self, Q, held):
        A, E, r = RB.arm_capsules_world(self.pose, Q, held)
        return A, E, r

    def clearance(self, Q, held=None, dyn_caps=None, return_parts=False, z_shift=0.0):
        """Minimum clearance (m) of configurations Q (B,6). Negative = collision.
        z_shift lifts the arm capsules for the static-world test (lateral clearance to walls
        without counting the floor right under the tool)."""
        Q = np.atleast_2d(Q)
        A, E, r = self._caps(Q, held)                               # (B, 9, 3)
        if z_shift:
            A = A + np.array([0.0, 0.0, z_shift]); E = E + np.array([0.0, 0.0, z_shift])
        P = seg_points(A, E, N_SEG_PTS)                             # (B, 9, n, 3)
        yaw = np.array([self.pose[2]])
        # static world (skip the base link capsule 0 which sits on the deck)
        d_static = (self.world.sd(P[:, 1:]) - r[:, 1:, None]).min(axis=(1, 2))
        # base deck (capsules 3..)
        dd = obb_sd(P[:, 3:], self.deck_c_w[None], self.deck_h[None], yaw)[..., 0] - r[:, 3:, None]
        d_deck = dd.min(axis=(1, 2))
        # self collision
        ds = [seg_seg_dist(A[:, i], E[:, i], A[:, j], E[:, j]) - r[:, i] - r[:, j] for i, j in SELF_PAIRS]
        if held is not None:
            H = RB.held_points_world(self.pose, Q, held)            # (B, P, 3)
            d_static = np.minimum(d_static, self.world.sd(H).min(1))
            d_deck = np.minimum(d_deck, obb_sd(H, self.deck_c_w[None], self.deck_h[None], yaw)[..., 0].min(1))
            for j in HELD_SELF:
                dj = _pt_seg(H, A[:, j], E[:, j]) - r[:, j, None]
                ds.append(dj.min(1))
        d_self = np.min(np.stack(ds, 1), 1)
        d = np.minimum(np.minimum(d_static, d_deck), d_self)
        d_dyn = np.full(len(Q), np.inf)
        if dyn_caps:
            Ao = np.array([c[0] for c in dyn_caps]); Eo = np.array([c[1] for c in dyn_caps])
            ro = np.array([c[2] for c in dyn_caps])
            dist = seg_seg_dist(A[:, 1:, None], E[:, 1:, None], Ao[None, None], Eo[None, None]) \
                - r[:, 1:, None] - ro[None, None]
            d_dyn = dist.min(axis=(1, 2))
            if held is not None:
                dh = _pt_seg(H[:, :, None, :], Ao[None, None], Eo[None, None]) - ro[None, None]
                d_dyn = np.minimum(d_dyn, dh.min(axis=(1, 2)))
            d = np.minimum(d, d_dyn)
        if return_parts:
            return d, dict(static=d_static, deck=d_deck, self=d_self, dyn=d_dyn)
        return d

    def in_limits(self, Q):
        Q = np.atleast_2d(Q)
        return np.all((Q > U.Q_MIN) & (Q < U.Q_MAX), 1) & (np.abs(Q[:, 2]) < 0.95 * np.pi)


def _pt_seg(P, A, B):
    """Distance from points P (..., 3) to segments A-B (broadcast)."""
    if A.ndim == 2 and P.ndim == 3:
        A, B = A[:, None], B[:, None]
    d = B - A
    t = np.clip(np.sum((P - A) * d, -1) / np.maximum(np.sum(d * d, -1), 1e-12), 0, 1)
    return np.linalg.norm(P - (A + t[..., None] * d), axis=-1)


def _near_obb(b, o, reach):
    d = obb_sd(o[None], b.c[None], b.h[None], np.array([b.yaw]))[0, 0]
    return d < reach


def _near_cyl(c, o, reach):
    d = vcyl_sd(o[None], c.c[None], np.array([c.r]), np.array([c.zlo]), np.array([c.zhi]))[0, 0]
    return d < reach


def tool_tilt(Q):
    """Angle (rad) between the tool axis and straight down."""
    F = U.fk_frames(np.atleast_2d(Q))
    z6 = F[:, 6, :3, 2]
    return np.arccos(np.clip(-z6[:, 2], -1, 1))
