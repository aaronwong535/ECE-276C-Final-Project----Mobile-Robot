"""PyBullet world: the home scene, the mobile UR5e (URDF generated from the DH
parameters), dishes, and visual-only people/pets.

* Physics at 1 kHz. Arm joints are torque controlled (default motors disabled); the base
  (prismatic x, prismatic y, revolute yaw) is velocity controlled with force limits that
  realise the commanded acceleration, so base acceleration really couples into the arm.
* People and pets are kinematic and visual only: robot-agent contact is detected with the
  analytic geometry in safety.py (a contact is a failure, not something to simulate).
* Furniture, the rack and the dishes collide physically (dishes rest on the table, are
  placed on the rack floor between tines).
"""
from __future__ import annotations

import os
import tempfile

import numpy as np
import pybullet as p

from . import ur5e as U
from .geometry import OBB, VCyl
from .robot import TOOL_LEN
from .scene import ARM_MOUNT, BASE_DECK_Z, BASE_HALF, DISH_TYPES, TABLE_Z, Layout

ARM_LINK_OF_CAPSULE = [1, 1, 2, 2, 3, 4, 5, 6]


def _fmt(v):
    return " ".join(f"{x:.6f}" for x in v)


def _rpy_from_R(R):
    sy = -R[2, 0]
    pitch = np.arcsin(np.clip(sy, -1, 1))
    if abs(np.cos(pitch)) > 1e-6:
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll, yaw = 0.0, np.arctan2(-R[0, 1], R[1, 1])
    return np.array([roll, pitch, yaw])


def _z_to(d):
    """Rotation matrix whose z axis is the unit vector d."""
    z = d / (np.linalg.norm(d) + 1e-12)
    a = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(a, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)


def _fixed_part(i):
    """S_i = Tz(d_i) Tx(a_i) Rx(alpha_i)."""
    ca, sa = np.cos(U.DH_ALPHA[i]), np.sin(U.DH_ALPHA[i])
    T = np.eye(4)
    T[:3, :3] = [[1, 0, 0], [0, ca, -sa], [0, sa, ca]]
    T[:3, 3] = [U.DH_A[i], 0, U.DH_D[i]]
    return T


def write_urdf(path, link_mass_scale=None):
    """Mobile base (x, y, yaw) + UR5e + gripper, generated from the DH table."""
    F = U.fk_frames(np.zeros((1, 6)))[0]               # DH frames at q = 0 (arm base frame)
    A, E, R = U.capsules(np.zeros((1, 6)))
    A, E = A[0], E[0]
    ms = np.ones(6) if link_mass_scale is None else link_mass_scale
    L = []
    w = L.append
    w('<?xml version="1.0"?>\n<robot name="mobile_ur5e">')
    w('<link name="world"/>')
    for nm in ("base_x", "base_y"):
        w(f'<link name="{nm}"><inertial><mass value="0.5"/><inertia ixx="0.001" iyy="0.001" izz="0.001" ixy="0" ixz="0" iyz="0"/></inertial></link>')
    hx, hy = BASE_HALF
    w('<link name="chassis"><inertial><origin xyz="0 0 0.2"/><mass value="45"/>'
      '<inertia ixx="1.2" iyy="1.6" izz="2.4" ixy="0" ixz="0" iyz="0"/></inertial>'
      f'<visual><origin xyz="0 0 {0.08 + (BASE_DECK_Z - 0.08) / 2}"/><geometry><box size="{2 * hx} {2 * hy} {BASE_DECK_Z - 0.08}"/></geometry>'
      '<material name="base"><color rgba="0.22 0.24 0.28 1"/></material></visual>'
      f'<visual><origin xyz="{ARM_MOUNT[0]} {ARM_MOUNT[1]} {(BASE_DECK_Z + ARM_MOUNT[2]) / 2}"/><geometry><cylinder radius="0.075" length="{ARM_MOUNT[2] - BASE_DECK_Z}"/></geometry>'
      '<material name="mount"><color rgba="0.5 0.5 0.55 1"/></material></visual>')
    for sx in (-1, 1):
        for sy in (-1, 1):
            w(f'<visual><origin xyz="{sx * (hx - 0.09)} {sy * (hy + 0.0)} 0.06" rpy="1.5708 0 0"/>'
              '<geometry><cylinder radius="0.06" length="0.05"/></geometry><material name="wheel"><color rgba="0.05 0.05 0.05 1"/></material></visual>')
    w(f'<visual><origin xyz="{hx - 0.02} 0 {BASE_DECK_Z - 0.06}"/><geometry><box size="0.03 {2 * hy - 0.1} 0.04"/></geometry>'
      '<material name="led"><color rgba="0.1 0.8 0.9 1"/></material></visual>')
    w(f'<collision><origin xyz="0 0 {0.08 + (BASE_DECK_Z - 0.08) / 2}"/><geometry><box size="{2 * hx} {2 * hy} {BASE_DECK_Z - 0.08}"/></geometry></collision>')
    w('</link>')
    w('<joint name="jx" type="prismatic"><parent link="world"/><child link="base_x"/><axis xyz="1 0 0"/>'
      '<limit lower="-1" upper="9" effort="5000" velocity="2"/></joint>')
    w('<joint name="jy" type="prismatic"><parent link="base_x"/><child link="base_y"/><axis xyz="0 1 0"/>'
      '<limit lower="-1" upper="7" effort="5000" velocity="2"/></joint>')
    w('<joint name="jyaw" type="continuous"><parent link="base_y"/><child link="chassis"/><axis xyz="0 0 1"/>'
      '<limit effort="5000" velocity="3"/></joint>')
    # UR5e
    parent, origin = "chassis", np.eye(4)
    origin[:3, 3] = ARM_MOUNT
    cols = [(0.35, 0.65, 0.85, 1), (0.85, 0.85, 0.88, 1)]
    for i in range(6):
        Fi = F[i]                                # world(arm) pose of link i+1 frame at q=0
        S = _fixed_part(i)
        com = S @ np.r_[U.LINK_COM[i], 1.0]
        m = U.LINK_MASS[i] * ms[i]
        I = 0.4 * m * 0.05 ** 2
        # reflected rotor inertia about the joint axis (PyBullet has no armature, so it is added to
        # the link). Not for joint 1: its axis is parallel to the base yaw axis, and a link
        # inertia there would (wrongly) resist base rotation, which a real rotor inertia does not.
        arm_i = 0.0 if i == 0 else U.ARMATURE[i]
        Iz = I + arm_i
        Ixy = I + 0.5 * arm_i           # smallest values that keep the tensor physical (Ixx + Iyy >= Izz)
        w(f'<link name="ur_link{i + 1}"><inertial><origin xyz="{_fmt(com[:3])}"/><mass value="{m:.5f}"/>'
          f'<inertia ixx="{Ixy:.6f}" iyy="{Ixy:.6f}" izz="{Iz:.6f}" ixy="0" ixz="0" iyz="0"/></inertial>')
        for k, li in enumerate(ARM_LINK_OF_CAPSULE):
            if li != i + 1:
                continue
            Fi_inv = np.linalg.inv(Fi)
            a = (Fi_inv @ np.r_[A[k], 1])[:3]
            b = (Fi_inv @ np.r_[E[k], 1])[:3]
            Lk = np.linalg.norm(b - a)
            Rz = _z_to(b - a) if Lk > 1e-6 else np.eye(3)
            rpy = _rpy_from_R(Rz)
            mid = 0.5 * (a + b)
            r = U.CAPSULE_RADII[k]
            col = cols[k % 2]
            w(f'<visual><origin xyz="{_fmt(mid)}" rpy="{_fmt(rpy)}"/><geometry><capsule radius="{r}" length="{max(Lk, 1e-3):.5f}"/></geometry>'
              f'<material name="m{k}"><color rgba="{_fmt(col)}"/></material></visual>')
            if k != 7:   # gripper capsule is replaced by the gripper box below (no self-contact with the dish)
                w(f'<collision><origin xyz="{_fmt(mid)}" rpy="{_fmt(rpy)}"/><geometry><capsule radius="{r}" length="{max(Lk, 1e-3):.5f}"/></geometry></collision>')
        w('</link>')
        w(f'<joint name="ur_j{i + 1}" type="revolute"><parent link="{parent}"/><child link="ur_link{i + 1}"/>'
          f'<origin xyz="{_fmt(origin[:3, 3])}" rpy="{_fmt(_rpy_from_R(origin[:3, :3]))}"/><axis xyz="0 0 1"/>'
          f'<limit lower="{U.Q_MIN[i]:.4f}" upper="{U.Q_MAX[i]:.4f}" effort="{U.TAU_MAX[i]}" velocity="3.14"/></joint>')
        parent, origin = f"ur_link{i + 1}", S
    # gripper on the flange (S6 = Tz(d6)), TCP TOOL_LEN further along z
    gm = U.TOOL_MASS
    w(f'<link name="gripper"><inertial><origin xyz="0 0 {U.TOOL_COM_Z}"/><mass value="{gm}"/>'
      '<inertia ixx="0.002" iyy="0.002" izz="0.001" ixy="0" ixz="0" iyz="0"/></inertial>'
      '<visual><origin xyz="0 0 0.05"/><geometry><box size="0.075 0.06 0.10"/></geometry><material name="g"><color rgba="0.15 0.15 0.18 1"/></material></visual>'
      f'<visual><origin xyz="0.035 0 {0.10 + (TOOL_LEN - 0.10) / 2 + 0.01}"/><geometry><box size="0.012 0.03 {TOOL_LEN - 0.08:.3f}"/></geometry><material name="f"><color rgba="0.3 0.3 0.32 1"/></material></visual>'
      f'<visual><origin xyz="-0.035 0 {0.10 + (TOOL_LEN - 0.10) / 2 + 0.01}"/><geometry><box size="0.012 0.03 {TOOL_LEN - 0.08:.3f}"/></geometry><material name="f"/></visual>'
      '<collision><origin xyz="0 0 0.05"/><geometry><box size="0.075 0.06 0.10"/></geometry></collision></link>')
    w(f'<joint name="flange" type="fixed"><parent link="ur_link6"/><child link="gripper"/><origin xyz="{_fmt(origin[:3, 3])}"/></joint>')
    w('<link name="tcp"><inertial><mass value="0.001"/><inertia ixx="1e-7" iyy="1e-7" izz="1e-7" ixy="0" ixz="0" iyz="0"/></inertial></link>')
    w(f'<joint name="tcp_j" type="fixed"><parent link="gripper"/><child link="tcp"/><origin xyz="0 0 {TOOL_LEN}"/></joint>')
    w('</robot>')
    with open(path, "w") as f:
        f.write("\n".join(L))
    return path


def _quat_yaw(yaw):
    return p.getQuaternionFromEuler([0, 0, yaw])


class PBWorld:
    """Owns one PyBullet client with the scene, robot, dishes and agent visuals."""

    def __init__(self, layout: Layout, gui=False, dt=0.001, render=False, link_mass_scale=None):
        self.cid = p.connect(p.GUI if gui else p.DIRECT)
        self.dt = dt
        c = self.cid
        p.setGravity(0, 0, -9.81, physicsClientId=c)
        p.setTimeStep(dt, physicsClientId=c)
        p.setPhysicsEngineParameter(numSolverIterations=30, physicsClientId=c)
        self.layout = layout
        self.render_enabled = render
        # floor
        fl = p.createCollisionShape(p.GEOM_BOX, halfExtents=[5, 4, 0.01], physicsClientId=c)
        fv = p.createVisualShape(p.GEOM_BOX, halfExtents=[5, 4, 0.01], rgbaColor=[0.78, 0.72, 0.62, 1], physicsClientId=c)
        self.floor = p.createMultiBody(0, fl, fv, [4, 3, -0.01], physicsClientId=c)
        rug = p.createVisualShape(p.GEOM_BOX, halfExtents=[1.2, 0.8, 0.002], rgbaColor=[0.55, 0.3, 0.28, 1], physicsClientId=c)
        p.createMultiBody(0, -1, rug, [1.5, 1.7, 0.002], physicsClientId=c)
        self.static_ids = {}
        for b in layout.world.boxes:
            self.static_ids[b.name] = self._add_static(b)
        for cy in layout.world.cyls:
            self.static_ids[cy.name] = self._add_static(cy)
        # robot
        tmp = tempfile.mkdtemp()
        self.urdf = write_urdf(os.path.join(tmp, "mobile_ur5e.urdf"), link_mass_scale)
        self.robot = p.loadURDF(self.urdf, useFixedBase=True,
                                flags=p.URDF_USE_SELF_COLLISION_EXCLUDE_PARENT | p.URDF_USE_INERTIA_FROM_FILE, physicsClientId=c)
        nj = p.getNumJoints(self.robot, physicsClientId=c)
        self.jidx = {p.getJointInfo(self.robot, j, physicsClientId=c)[1].decode(): j for j in range(nj)}
        self.base_j = [self.jidx[n] for n in ("jx", "jy", "jyaw")]
        self.arm_j = [self.jidx[f"ur_j{i}"] for i in range(1, 7)]
        self.tcp_link = self.jidx["tcp_j"]
        self.grip_link = self.jidx["flange"]
        for j in range(nj):
            p.changeDynamics(self.robot, j, linearDamping=0, angularDamping=0, jointDamping=0, physicsClientId=c)
        p.setJointMotorControlArray(self.robot, self.arm_j, p.VELOCITY_CONTROL, forces=[0] * 6, physicsClientId=c)
        # dishes
        self.dish_ids = {}
        for d in layout.dishes:
            self.dish_ids[d.idx] = self._add_dish(d)
        self.grasp_cid = None
        self.held = None
        self.agent_vis = {}

    # ------------------------------------------------------------ scene objects
    def _add_static(self, prim):
        c = self.cid
        if isinstance(prim, OBB):
            cs = p.createCollisionShape(p.GEOM_BOX, halfExtents=prim.h.tolist(), physicsClientId=c)
            vs = p.createVisualShape(p.GEOM_BOX, halfExtents=prim.h.tolist(), rgbaColor=list(prim.color), physicsClientId=c)
            return p.createMultiBody(0, cs, vs, prim.c.tolist(), _quat_yaw(prim.yaw), physicsClientId=c)
        h = prim.zhi - prim.zlo
        cs = p.createCollisionShape(p.GEOM_CYLINDER, radius=prim.r, height=h, physicsClientId=c)
        vs = p.createVisualShape(p.GEOM_CYLINDER, radius=prim.r, length=h, rgbaColor=list(prim.color), physicsClientId=c)
        return p.createMultiBody(0, cs, vs, [prim.c[0], prim.c[1], prim.zlo + h / 2], physicsClientId=c)

    def _add_dish(self, d):
        c = self.cid
        T = DISH_TYPES[d.kind]
        cs = p.createCollisionShape(p.GEOM_CYLINDER, radius=d.r, height=d.h, physicsClientId=c)
        vs = p.createVisualShape(p.GEOM_CYLINDER, radius=d.r, length=d.h, rgbaColor=list(T["color"]), physicsClientId=c)
        bid = p.createMultiBody(d.total_mass, cs, vs, [d.xy[0], d.xy[1], TABLE_Z + d.h / 2 + 0.001],
                                baseInertialFramePosition=[d.com_off[0], d.com_off[1], 0], physicsClientId=c)
        p.changeDynamics(bid, -1, lateralFriction=0.6, rollingFriction=0.001, spinningFriction=0.001, physicsClientId=c)
        if d.liquid > 0:   # leftover liquid drawn as a dark disc at the top
            lv = p.createVisualShape(p.GEOM_CYLINDER, radius=d.r * 0.8, length=0.004, rgbaColor=[0.55, 0.3, 0.12, 1], physicsClientId=c)
            self._liquid_vis = getattr(self, "_liquid_vis", {})
            self._liquid_vis[d.idx] = p.createMultiBody(0, -1, lv, [d.xy[0], d.xy[1], TABLE_Z + d.h + 0.002], physicsClientId=c)
        return bid

    # ------------------------------------------------------------ robot state / commands
    def set_state(self, base_pose, q, qd=None):
        c = self.cid
        for j, v in zip(self.base_j, base_pose):
            p.resetJointState(self.robot, j, v, 0.0, physicsClientId=c)
        qd = np.zeros(6) if qd is None else qd
        for j, v, w in zip(self.arm_j, q, qd):
            p.resetJointState(self.robot, j, v, w, physicsClientId=c)

    def state(self):
        c = self.cid
        bs = p.getJointStates(self.robot, self.base_j, physicsClientId=c)
        js = p.getJointStates(self.robot, self.arm_j, physicsClientId=c)
        return (np.array([s[0] for s in bs]), np.array([s[1] for s in bs]),
                np.array([s[0] for s in js]), np.array([s[1] for s in js]))

    def command(self, base_vel, base_force, tau):
        c = self.cid
        p.setJointMotorControlArray(self.robot, self.base_j, p.VELOCITY_CONTROL, targetVelocities=list(base_vel),
                                    forces=list(base_force), physicsClientId=c)
        p.setJointMotorControlArray(self.robot, self.arm_j, p.TORQUE_CONTROL, forces=list(tau), physicsClientId=c)

    def step(self):
        p.stepSimulation(physicsClientId=self.cid)

    def tcp_pose(self):
        ls = p.getLinkState(self.robot, self.tcp_link, computeLinkVelocity=1, physicsClientId=self.cid)
        return np.array(ls[4]), np.array(ls[5]), np.array(ls[6]), np.array(ls[7])

    # ------------------------------------------------------------ grasp
    def grasp(self, dish_idx):
        c = self.cid
        bid = self.dish_ids[dish_idx]
        tp, tq, _, _ = self.tcp_pose()
        dp, dq = p.getBasePositionAndOrientation(bid, physicsClientId=c)
        inv_tp, inv_tq = p.invertTransform(tp.tolist(), tq.tolist())
        rel_p, rel_q = p.multiplyTransforms(inv_tp, inv_tq, dp, dq)
        for j in range(-1, p.getNumJoints(self.robot, physicsClientId=c)):
            p.setCollisionFilterPair(self.robot, bid, j, -1, 0, physicsClientId=c)
        self.grasp_cid = p.createConstraint(self.robot, self.tcp_link, bid, -1, p.JOINT_FIXED, [0, 0, 0],
                                            rel_p, [0, 0, 0], rel_q, physicsClientId=c)
        # friction grip: about 4x the weight of the heaviest dish; beyond that the dish slips in the gripper
        p.changeConstraint(self.grasp_cid, maxForce=80, physicsClientId=c)
        self.held = dish_idx
        if hasattr(self, "_liquid_vis") and dish_idx in self._liquid_vis:
            p.resetBasePositionAndOrientation(self._liquid_vis[dish_idx], [0, 0, -5], [0, 0, 0, 1], physicsClientId=c)

    def release(self):
        c = self.cid
        if self.grasp_cid is not None:
            p.removeConstraint(self.grasp_cid, physicsClientId=c)
            bid = self.dish_ids[self.held]
            self.grasp_cid = None
            self._released = (bid, 0)
        self.held = None

    def restore_dish_collision(self, dish_idx):
        c = self.cid
        bid = self.dish_ids[dish_idx]
        for j in range(-1, p.getNumJoints(self.robot, physicsClientId=c)):
            p.setCollisionFilterPair(self.robot, bid, j, -1, 1, physicsClientId=c)

    def dish_pose(self, dish_idx):
        pos, q = p.getBasePositionAndOrientation(self.dish_ids[dish_idx], physicsClientId=self.cid)
        return np.array(pos), np.array(q)

    def dish_velocity(self, dish_idx):
        v, w = p.getBaseVelocity(self.dish_ids[dish_idx], physicsClientId=self.cid)
        return np.array(v), np.array(w)

    def apply_dish_force(self, dish_idx, f, pos):
        p.applyExternalForce(self.dish_ids[dish_idx], -1, list(f), list(pos), p.WORLD_FRAME, physicsClientId=self.cid)

    def contact_force(self, body_a, body_b):
        cps = p.getContactPoints(body_a, body_b, physicsClientId=self.cid)
        return sum(cp[9] for cp in cps)

    # ------------------------------------------------------------ agent visuals
    def update_agents(self, shapes):
        c = self.cid
        used = set()
        for s in shapes:
            for k, (A, B, r) in enumerate(s.caps):
                key = (s.name, k)
                used.add(key)
                L = float(np.linalg.norm(B - A))
                col = AGENT_COLORS.get(s.cls, (0.8, 0.4, 0.2, 1))
                if s.name.startswith("person_B") and k == 3:
                    col = (0.95, 0.75, 0.6, 1)
                ent = self.agent_vis.get(key)
                if ent is None or abs(ent[1] - L) > 0.01 or abs(ent[2] - r) > 1e-3:
                    if ent is not None:
                        p.removeBody(ent[0], physicsClientId=c)
                    if L < 1e-3:
                        vs = p.createVisualShape(p.GEOM_SPHERE, radius=r, rgbaColor=list(col), physicsClientId=c)
                    else:
                        vs = p.createVisualShape(p.GEOM_CAPSULE, radius=r, length=L, rgbaColor=list(col), physicsClientId=c)
                    bid = p.createMultiBody(0, -1, vs, [0, 0, -5], physicsClientId=c)
                    ent = (bid, L, r)
                    self.agent_vis[key] = ent
                mid = 0.5 * (A + B)
                R = _z_to(B - A) if L > 1e-3 else np.eye(3)
                q = p.getQuaternionFromEuler(_rpy_from_R(R).tolist())
                p.resetBasePositionAndOrientation(ent[0], mid.tolist(), q, physicsClientId=c)
        for key, ent in self.agent_vis.items():
            if key not in used:
                p.resetBasePositionAndOrientation(ent[0], [0, 0, -5], [0, 0, 0, 1], physicsClientId=c)

    # ------------------------------------------------------------ rendering
    def render(self, width=640, height=400, target=(3.8, 2.9, 0.4), dist=6.4, yaw=-30, pitch=-48, fov=55):
        c = self.cid
        view = p.computeViewMatrixFromYawPitchRoll(list(target), dist, yaw, pitch, 0, 2, physicsClientId=c)
        proj = p.computeProjectionMatrixFOV(fov, width / height, 0.1, 30, physicsClientId=c)
        img = p.getCameraImage(width, height, view, proj, renderer=p.ER_TINY_RENDERER,
                               lightDirection=[2, -3, 6], shadow=0, physicsClientId=c)
        return np.reshape(np.array(img[2], dtype=np.uint8), (height, width, 4))[:, :, :3]

    def close(self):
        p.disconnect(self.cid)


AGENT_COLORS = {"adult": (0.85, 0.45, 0.30, 1), "adult_seated": (0.30, 0.55, 0.75, 1), "child": (0.95, 0.75, 0.2, 1),
                "dog": (0.62, 0.42, 0.22, 1), "cat": (0.35, 0.35, 0.38, 1), "vacuum": (0.1, 0.1, 0.1, 1),
                "bottle": (0.2, 0.6, 0.3, 1)}
