"""Mobile manipulator: UR5e on a holonomic base (x, y, yaw), 9 DOF.

* Arm kinematics / point-mass dynamics come from ur5e.py (published UR5e DH, masses, COMs).
* Analytic IK: all 8 UR5e solutions for a flange pose (closed form, as in Hawkins 2013).
* Rim grasp: the two-finger gripper pinches the dish rim, so the held dish's centre is
  offset from the TCP by the dish radius (payload COM is *not* on the tool axis).
* Collision model: base = 3 floor disks (2-D) and a deck box (3-D); arm = 8 capsules
  (ur5e.capsules); held dish = one capsule.
"""
from __future__ import annotations

import numpy as np

from . import ur5e as U
from .scene import ARM_MOUNT, BASE_DECK_Z, BASE_HALF

TOOL_LEN = U.TOOL_LEN
FOOT_X = np.array([-0.155, 0.0, 0.155])
FOOT_R = 0.31
# tucked over the deck, tool down, every arm link inside the base footprint in plan view
# (so a base path that is free for the footprint is free for the arm and the held dish too)
Q_TUCK = np.array([-0.11, -1.58, 1.68, 1.47, np.pi / 2, -0.11])


# ------------------------------------------------------------------ frames
def base_T(pose):
    x, y, th = pose
    c, s = np.cos(th), np.sin(th)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = [x, y, 0.0]
    return T


def arm_T(pose):
    """World transform of the UR5e base frame (aligned with the mobile base)."""
    T = base_T(pose)
    T[:3, 3] = T[:3, :3] @ ARM_MOUNT + T[:3, 3]
    return T


def to_arm(pose, P):
    T = arm_T(pose)
    return (np.asarray(P) - T[:3, 3]) @ T[:3, :3]


def to_world(pose, P):
    T = arm_T(pose)
    return np.asarray(P) @ T[:3, :3].T + T[:3, 3]


def footprint_centers(pose):
    """(3, 2) floor-disk centres of the base footprint (radius FOOT_R)."""
    x, y, th = np.asarray(pose).T if np.ndim(pose) == 1 else (pose[..., 0], pose[..., 1], pose[..., 2])
    c, s = np.cos(th), np.sin(th)
    X = np.asarray(x)[..., None] + np.asarray(c)[..., None] * FOOT_X
    Y = np.asarray(y)[..., None] + np.asarray(s)[..., None] * FOOT_X
    return np.stack([X, Y], -1)


def _footprint_local(spacing=0.04):
    hx, hy = BASE_HALF
    nx, ny = int(np.ceil(2 * hx / spacing)) + 1, int(np.ceil(2 * hy / spacing)) + 1
    xs, ys = np.linspace(-hx, hx, nx), np.linspace(-hy, hy, ny)
    bnd = [np.stack([xs, np.full(nx, -hy)], 1), np.stack([xs, np.full(nx, hy)], 1),
           np.stack([np.full(ny, -hx), ys], 1), np.stack([np.full(ny, hx), ys], 1)]
    gx, gy = np.meshgrid(np.linspace(-hx, hx, 4)[1:-1], np.linspace(-hy, hy, 4)[1:-1])
    return np.concatenate(bnd + [np.stack([gx.ravel(), gy.ravel()], 1)], 0)


FOOT_PTS = _footprint_local()          # boundary every 4 cm + interior points (base frame)
FOOT_SPACING_ERR = 0.02                # SDF is 1-Lipschitz: true clearance >= sampled - 2 cm


def footprint_points(poses):
    """World points covering the rectangular footprint, poses (...,3) -> (..., P, 2)."""
    poses = np.asarray(poses, float)
    c, s = np.cos(poses[..., 2]), np.sin(poses[..., 2])
    X = poses[..., 0, None] + c[..., None] * FOOT_PTS[:, 0] - s[..., None] * FOOT_PTS[:, 1]
    Y = poses[..., 1, None] + s[..., None] * FOOT_PTS[:, 0] + c[..., None] * FOOT_PTS[:, 1]
    return np.stack([X, Y], -1)


def footprint_dist_to_points(poses, P):
    """Exact 2-D distance from the footprint rectangle to points P (m,2): (..., m)."""
    poses = np.asarray(poses, float)
    P = np.asarray(P, float)
    if poses.ndim == 1:
        return footprint_dist_to_points(poses[None], P)[0]
    d = P[None] - poses[..., None, :2]
    c, s = np.cos(poses[..., 2])[..., None], np.sin(poses[..., 2])[..., None]
    lx = c * d[..., 0] + s * d[..., 1]
    ly = -s * d[..., 0] + c * d[..., 1]
    qx, qy = np.abs(lx) - BASE_HALF[0], np.abs(ly) - BASE_HALF[1]
    out = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
    return out + np.minimum(np.maximum(qx, qy), 0)


# ------------------------------------------------------------------ TCP poses
def tcp_frame_down(p, yaw):
    """TCP pose with the tool pointing straight down and gripper closing axis at `yaw`."""
    T = np.eye(4)
    z = np.array([0.0, 0.0, -1.0])
    x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    y = np.cross(z, x)
    T[:3, :3] = np.stack([x, y, z], 1)
    T[:3, 3] = p
    return T


def fk_tcp(q):
    """TCP pose (B,4,4) in the arm base frame."""
    F = U.fk_frames(np.atleast_2d(q))
    T = F[:, 6].copy()
    T[:, :3, 3] = T[:, :3, 3] + TOOL_LEN * T[:, :3, 2]
    return T


# ------------------------------------------------------------------ analytic IK
def _dh(theta, i):
    return U._dh_batch(np.atleast_1d(theta), i)[0]


def ik_flange(T06):
    """All (up to 8) UR5e joint solutions for a flange pose T06. Returns (k, 6)."""
    d1, a2, a3, d4, d5, d6 = U.DH_D[0], U.DH_A[1], U.DH_A[2], U.DH_D[3], U.DH_D[4], U.DH_D[5]
    p06 = T06[:3, 3]
    z6 = T06[:3, 2]
    p05 = p06 - d6 * z6
    rho = np.hypot(p05[0], p05[1])
    if rho < abs(d4) + 1e-9:
        return np.zeros((0, 6))
    psi = np.arctan2(p05[1], p05[0])
    phi = np.arccos(np.clip(d4 / rho, -1, 1))
    sols = []
    for th1 in (psi + phi + np.pi / 2, psi - phi + np.pi / 2):
        T01 = _dh(th1, 0)
        T16 = np.linalg.inv(T01) @ T06
        R = T16[:3, :3]
        cb = np.clip(R[2, 2], -1, 1)
        for sgn in (1.0, -1.0):
            b = sgn * np.arccos(cb)            # b = -theta5
            sb = np.sin(b)
            if abs(sb) < 1e-6:
                continue                       # wrist singularity; skip
            a = np.arctan2(R[1, 2] / sb, R[0, 2] / sb)          # theta234
            c = np.arctan2(R[2, 1] / sb, -R[2, 0] / sb)         # theta6
            th5, th6 = -b, c
            T46 = _dh(th5, 4) @ _dh(th6, 5)
            T14 = T16 @ np.linalg.inv(T46)
            px, py = T14[0, 3], T14[1, 3]
            c3 = (px * px + py * py - a2 * a2 - a3 * a3) / (2 * a2 * a3)
            if abs(c3) > 1:
                continue
            for s3 in (1.0, -1.0):
                th3 = s3 * np.arccos(c3)
                th2 = np.arctan2(py, px) - np.arctan2(a3 * np.sin(th3), a2 + a3 * np.cos(th3))
                th4 = a - th2 - th3
                q = np.array([th1, th2, th3, th4, th5, th6])
                sols.append(U.wrap(q))
    return np.array(sols).reshape(-1, 6)


def ik_tcp(T_tcp):
    T06 = T_tcp.copy()
    T06[:3, 3] = T_tcp[:3, 3] - TOOL_LEN * T_tcp[:3, 2]
    Q = ik_flange(T06)
    if len(Q) == 0:
        return Q
    # verify (drops spurious branches)
    err = np.linalg.norm(fk_tcp(Q)[:, :3, 3] - T_tcp[:3, 3], axis=1)
    return Q[err < 1e-6]


def manipulability(q):
    Jv, Jw = U.jacobian(np.atleast_2d(q))
    J = np.concatenate([Jv, Jw], 1)
    return np.sqrt(np.maximum(np.linalg.det(J @ J.transpose(0, 2, 1)), 0))


# ------------------------------------------------------------------ collision geometry
FINGER_R = 0.008


def arm_capsules_arm(q):
    """9 capsules in the arm base frame: the 8 UR5e housings (gripper body shortened to end
    6.5 cm above the TCP) + one thin capsule for the two fingers."""
    q = np.atleast_2d(q)
    F = U.fk_frames(q)
    A, E, r = U.capsules(q, F)
    z6 = F[:, 6, :3, 2]
    tcp = F[:, 6, :3, 3] + TOOL_LEN * z6
    E = E.copy()
    E[:, 7] = tcp - 0.065 * z6
    A = np.concatenate([A, (tcp - 0.065 * z6)[:, None]], 1)
    E = np.concatenate([E, tcp[:, None]], 1)
    rr = np.broadcast_to(np.r_[r, FINGER_R], A.shape[:2]).copy()
    return A, E, rr


def arm_capsules_world(pose, q, held=None):
    """World capsules (A, B, r) of the arm. q (B,6) or (6,). (Held dish: held_points.)"""
    A, E, rr = arm_capsules_arm(q)
    T = arm_T(pose)
    Aw = A @ T[:3, :3].T + T[:3, 3]
    Ew = E @ T[:3, :3].T + T[:3, 3]
    return Aw, Ew, rr


def held_points_arm(q, held, n_rim=10):
    """Surface sample points of the held dish (cylinder) in the arm base frame (B, P, 3)."""
    T = fk_tcp(np.atleast_2d(q))
    c = np.einsum("bij,j->bi", T[:, :3, :3], held_offset(held)) + T[:, :3, 3]
    r, h = held["r"], held["h"]
    ang = np.linspace(0, 2 * np.pi, n_rim, endpoint=False)
    ring = np.stack([r * np.cos(ang), r * np.sin(ang), np.zeros(n_rim)], 1)
    pts = np.concatenate([ring + [0, 0, -h / 2], ring + [0, 0, h / 2], [[0, 0, -h / 2]], [[0, 0, h / 2]],
                          0.5 * ring[::2] + [0, 0, -h / 2]], 0)
    return c[:, None, :] + pts[None]


def footprint_protrusion(q, held=None):
    """How far (m) any arm capsule (or the held dish) sticks out of the base rectangle in
    plan view; <= 0 means the arm is entirely above the deck."""
    from .geometry import seg_points
    q = np.atleast_2d(q)
    A, E, r = arm_capsules_arm(q)
    P = seg_points(A, E, 8)                                   # (B, 9, 8, 3)
    rr = np.repeat(r[:, :, None], 8, 2)
    xy = P[..., :2] + ARM_MOUNT[:2]
    ex = np.maximum(np.abs(xy[..., 0]) + rr - BASE_HALF[0], np.abs(xy[..., 1]) + rr - BASE_HALF[1])
    out = ex.reshape(len(q), -1).max(1)
    if held is not None:
        H = held_points_arm(q, held)[..., :2] + ARM_MOUNT[:2]
        eh = np.maximum(np.abs(H[..., 0]) - BASE_HALF[0], np.abs(H[..., 1]) - BASE_HALF[1]).max(1)
        out = np.maximum(out, eh)
    return out


def held_points_world(pose, q, held):
    T = arm_T(pose)
    return held_points_arm(q, held) @ T[:3, :3].T + T[:3, 3]


def grasp_depth(h):
    """TCP depth below the rim top for a rim pinch (shallower for flat plates)."""
    return min(0.02, h - 0.014)


def held_offset(held):
    """Dish centre in the TCP frame for a rim grasp (TCP grasp_depth below the rim); the
    offset measured after the grasp replaces the nominal one when available."""
    if "off" in held:
        return np.asarray(held["off"], float)
    r, h = held["r"], held["h"]
    return np.array([-r, 0.0, h / 2 - grasp_depth(h)])     # x_tcp points from dish centre to the grasped rim


def deck_box_arm_frame():
    """Mobile-base deck as an axis-aligned box in the arm base frame: centre, half extents."""
    c = np.array([-ARM_MOUNT[0], -ARM_MOUNT[1], BASE_DECK_Z / 2 - ARM_MOUNT[2]])
    return c, np.array([BASE_HALF[0], BASE_HALF[1], BASE_DECK_Z / 2])


# ------------------------------------------------------------------ dynamics with a general payload point
def point_mass_jacobians(F, payload, offset):
    """As ur5e._point_mass_jacobians but the payload sits at `offset` in the TCP frame."""
    B = F.shape[0]
    Z = F[:, :6, :3, 2]
    O = F[:, :6, :3, 3]
    R = F[:, 1:, :3, :3]
    P = F[:, 1:, :3, 3]
    C = P + np.einsum("blij,lj->bli", R, U.LINK_COM)
    z6 = F[:, 6, :3, 2]
    tool_c = F[:, 6, :3, 3] + U.TOOL_COM_Z * z6
    tcp = F[:, 6, :3, 3] + TOOL_LEN * z6
    dish_c = tcp + np.einsum("bij,j->bi", F[:, 6, :3, :3], offset)
    C = np.concatenate([C, tool_c[:, None], dish_c[:, None]], axis=1)
    parent = np.array([0, 1, 2, 3, 4, 5, 5, 5])
    Jv = np.cross(Z[:, None, :, :], C[:, :, None, :] - O[:, None, :, :])
    mask = (np.arange(6)[None, :] <= parent[:, None]).astype(float)
    Jv = Jv * mask[None, :, :, None]
    m = np.concatenate([np.broadcast_to(U.LINK_MASS, (B, 6)), np.full((B, 1), U.TOOL_MASS), payload[:, None]], 1)
    return Jv, m, C


GVEC = np.array([0.0, 0.0, U.GRAVITY])


def model_terms(q, qd, v, a, payload, offset, armature, link_scale=None, base_acc=None, eps=1e-6):
    """tau = M(q) a + C(q, qd) v + g(q) [+ coupling to a base acceleration], point-mass model.

    Returns tau (B,6), the payload regressor Y_p (B,6) (torque per kg of payload) and the
    dish-point Jacobian. `base_acc` (B,3) is the linear acceleration of the arm base in the
    arm frame: it enters exactly like gravity (each point mass feels -m a_b).
    """
    B = q.shape[0]
    Q3 = np.concatenate([q, q + eps * qd, q - eps * qd], 0)
    F = U.fk_frames(Q3)
    Jv, m, _ = point_mass_jacobians(F, np.concatenate([payload] * 3), offset)
    J, Jp, Jm = Jv[:B], Jv[B:2 * B], Jv[2 * B:]
    m = m[:B]
    if link_scale is not None:
        m = m * np.r_[link_scale, 1.0, 1.0][None]
    Jdot = (Jp - Jm) / (2 * eps)
    lin_a = np.einsum("bljk,bj->blk", J, a)
    lin_v = np.einsum("bljk,bj->blk", Jdot, v)
    g = GVEC if base_acc is None else GVEC + base_acc[:, None, :]
    tau = np.einsum("bljk,blk,bl->bj", J, lin_a + lin_v + g, m) + armature * a
    Jd = J[:, 7]
    gd = GVEC if base_acc is None else GVEC + base_acc
    Yp = np.einsum("bjk,bk->bj", Jd, lin_a[:, 7] + lin_v[:, 7] + gd)
    return tau, Yp
