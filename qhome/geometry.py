"""Batched signed-distance geometry used by the planners, the safety monitor and the
metrics. Everything is NumPy and works on arrays of query points.

Primitives
* OBB   - box with centre, half extents and a yaw angle about +z (furniture, rack).
* VCyl  - vertical cylinder (bins, plants, stools, table legs, dishes).
* Sphere / Capsule - agents (people, pets, vacuum) and robot links.

A `World` bundles static primitives; agents add capsules/spheres at query time.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class OBB:
    name: str
    c: np.ndarray            # centre (3,)
    h: np.ndarray            # half extents (3,)
    yaw: float = 0.0
    color: tuple = (0.6, 0.6, 0.6, 1.0)
    kind: str = "furniture"

    def __post_init__(self):
        self.c = np.asarray(self.c, float)
        self.h = np.asarray(self.h, float)

    @property
    def zlo(self):
        return self.c[2] - self.h[2]

    @property
    def zhi(self):
        return self.c[2] + self.h[2]


@dataclass
class VCyl:
    name: str
    c: np.ndarray            # centre of the base disk at z = zlo (x, y)
    r: float
    zlo: float
    zhi: float
    color: tuple = (0.5, 0.5, 0.5, 1.0)
    kind: str = "furniture"

    def __post_init__(self):
        self.c = np.asarray(self.c, float)[:2]


def box(name, x, y, z, color=(0.6, 0.6, 0.6, 1.0), kind="furniture", yaw=0.0):
    lo = np.array([x[0], y[0], z[0]], float)
    hi = np.array([x[1], y[1], z[1]], float)
    return OBB(name, 0.5 * (lo + hi), 0.5 * (hi - lo), yaw, color, kind)


def obb_sd(P, c, h, yaw):
    """Signed distance of points P (...,3) to OBBs given by arrays c (B,3), h (B,3), yaw (B,)."""
    d = P[..., None, :] - c                                   # (..., B, 3)
    cy, sy = np.cos(yaw), np.sin(yaw)
    lx = cy * d[..., 0] + sy * d[..., 1]
    ly = -sy * d[..., 0] + cy * d[..., 1]
    q = np.abs(np.stack([lx, ly, d[..., 2]], -1)) - h
    out = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
    ins = np.minimum(q.max(-1), 0.0)
    return out + ins


def vcyl_sd(P, c, r, zlo, zhi):
    """Signed distance of points P (...,3) to vertical cylinders (B)."""
    dxy = np.linalg.norm(P[..., None, :2] - c, axis=-1) - r      # (..., B)
    zc = 0.5 * (zlo + zhi)
    hz = 0.5 * (zhi - zlo)
    dz = np.abs(P[..., None, 2] - zc) - hz
    q = np.stack([dxy, dz], -1)
    out = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
    ins = np.minimum(q.max(-1), 0.0)
    return out + ins


def obb_sd_2d(P, c, h, yaw):
    """2-D signed distance (x, y only) of points P (...,2) to box footprints."""
    d = P[..., None, :] - c[:, :2]
    cy, sy = np.cos(yaw), np.sin(yaw)
    lx = cy * d[..., 0] + sy * d[..., 1]
    ly = -sy * d[..., 0] + cy * d[..., 1]
    q = np.abs(np.stack([lx, ly], -1)) - h[:, :2]
    out = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
    ins = np.minimum(q.max(-1), 0.0)
    return out + ins


def seg_points(A, B, n=5):
    """n points along segments A->B; A, B (..., 3) -> (..., n, 3)."""
    s = np.linspace(0.0, 1.0, n)
    return A[..., None, :] + s[:, None] * (B - A)[..., None, :]


def seg_seg_dist(P1, Q1, P2, Q2):
    """Closest distance between segment sets (broadcasting over leading dims)."""
    d1, d2, r = Q1 - P1, Q2 - P2, P1 - P2
    a = np.sum(d1 * d1, -1); e = np.sum(d2 * d2, -1); f = np.sum(d2 * r, -1)
    c = np.sum(d1 * r, -1); b = np.sum(d1 * d2, -1)
    den = a * e - b * b
    s = np.where(den > 1e-12, np.clip((b * f - c * e) / np.maximum(den, 1e-12), 0, 1), 0.0)
    t = (b * s + f) / np.maximum(e, 1e-12)
    t_c = np.clip(t, 0, 1)
    s = np.where((t < 0) | (t > 1), np.clip((b * t_c - c) / np.maximum(a, 1e-12), 0, 1), s)
    t = t_c
    c1 = P1 + s[..., None] * d1
    c2 = P2 + t[..., None] * d2
    return np.linalg.norm(c1 - c2, axis=-1)


@dataclass
class World:
    """Static primitives with cached arrays for batched distance queries."""
    boxes: list = field(default_factory=list)
    cyls: list = field(default_factory=list)

    def __post_init__(self):
        self.refresh()

    def refresh(self):
        b = self.boxes
        self.bc = np.array([x.c for x in b]).reshape(-1, 3)
        self.bh = np.array([x.h for x in b]).reshape(-1, 3)
        self.byaw = np.array([x.yaw for x in b], float)
        c = self.cyls
        self.cc = np.array([x.c for x in c]).reshape(-1, 2)
        self.cr = np.array([x.r for x in c], float)
        self.czlo = np.array([x.zlo for x in c], float)
        self.czhi = np.array([x.zhi for x in c], float)

    def subset(self, names=None, kinds=None, zmax=None, zmin=None):
        def keep(x):
            if names is not None and x.name not in names:
                return False
            if kinds is not None and x.kind not in kinds:
                return False
            zl = x.zlo if not isinstance(x, OBB) else x.c[2] - x.h[2]
            zh = x.zhi if not isinstance(x, OBB) else x.c[2] + x.h[2]
            if zmax is not None and zl > zmax:
                return False
            if zmin is not None and zh < zmin:
                return False
            return True
        return World([x for x in self.boxes if keep(x)], [x for x in self.cyls if keep(x)])

    def sd(self, P):
        """Minimum signed distance from points P (...,3) to all static primitives."""
        P = np.asarray(P, float)
        out = np.full(P.shape[:-1], np.inf)
        if len(self.bc):
            out = np.minimum(out, obb_sd(P, self.bc, self.bh, self.byaw).min(-1))
        if len(self.cc):
            out = np.minimum(out, vcyl_sd(P, self.cc, self.cr, self.czlo, self.czhi).min(-1))
        return out

    def sd_2d(self, P2):
        """2-D distance of floor points to footprints (only primitives that touch the floor band)."""
        P2 = np.asarray(P2, float)
        out = np.full(P2.shape[:-1], np.inf)
        if len(self.bc):
            out = np.minimum(out, obb_sd_2d(P2, self.bc, self.bh, self.byaw).min(-1))
        if len(self.cc):
            out = np.minimum(out, (np.linalg.norm(P2[..., None, :] - self.cc, axis=-1) - self.cr).min(-1))
        return out

    def grad_sd(self, P, eps=1e-4):
        P = np.asarray(P, float)
        g = np.zeros_like(P)
        for k in range(P.shape[-1]):
            e = np.zeros(P.shape[-1]); e[k] = eps
            g[..., k] = (self.sd(P + e) - self.sd(P - e)) / (2 * eps)
        return g
