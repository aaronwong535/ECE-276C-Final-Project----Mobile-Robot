"""Human-robot and pet-robot interaction layer (shared by every method in E1).

* Speed and separation monitoring in the spirit of ISO/TS 15066: the allowed robot speed
  v_r solves  d - C - Z = v_h (T_r + T_s) + v_r T_r + v_r^2 / (2 a_brake)
  where d is the measured separation, v_h the class speed bound (adult 1.6 m/s, child
  2.0, dog 2.0, cat 3.0), C the class intrusion margin, Z sensing uncertainty, and the
  reaction time T_r = tracking latency + ONE DECISION STEP + actuation latency. A slower
  decision rate (50 or 25 Hz instead of 100 Hz) therefore needs a larger separation for
  the same speed: that is the safety cost of slowing the loop down for quantum hardware.
* Proxemics: planners see people with a social margin, pets with an uncertainty margin
  that grows with the prediction horizon (Tracker.predict).
* Metrics: exact robot-agent distances (base rectangle, arm capsules, held dish) and
  contact events.
"""
from __future__ import annotations

import numpy as np

from . import robot as RB
from .agents import CLASS_PARAMS, Tracker
from .geometry import seg_seg_dist
from .scene import BASE_DECK_Z

T_TRACK = 0.10          # perception + tracking latency (s)
T_ACT = 0.01            # actuation latency (s)
Z_SENSE = 0.05          # sensing uncertainty (m)
A_BRAKE_BASE = 1.0      # m/s^2 (0.7 when carrying a dish)
# planning margins (comfort); the hard safety margin is enforced by SSM, not by the planner
# planning margins = the SSM protective distance at crawl speed (+5 cm), so planned paths never
# pass closer than the safety layer lets the robot move (otherwise the robot deadlocks)
SOCIAL = {"adult": 0.25, "adult_seated": 0.22, "child": 0.35, "dog": 0.30, "cat": 0.25, "vacuum": 0.08, "bottle": 0.0}


def reaction_time(step_hz):
    return T_TRACK + 1.0 / step_hz + T_ACT


def ssm_speed(d, cls, step_hz, a_brake=A_BRAKE_BASE, v_h=None):
    p = CLASS_PARAMS.get(cls, CLASS_PARAMS["adult"])
    v_h = p["v_max"] if v_h is None else v_h
    Tr = reaction_time(step_hz)
    rhs = d - p["C"] - Z_SENSE - v_h * Tr
    if rhs <= 0:
        return 0.0
    return float(a_brake * (-Tr + np.sqrt(Tr * Tr + 2 * rhs / a_brake)))


def closing_speed_bound(cls, v_agent, u_robot_to_agent):
    """Agent speed used in the separation distance: its measured closing speed towards the
    robot plus a 0.5 m/s margin, capped at the class bound (ISO/TS 15066 would use the
    constant 1.6 m/s for every person; using the tracked speed is the usual relaxation and
    is a stated assumption of this project)."""
    p = CLASS_PARAMS.get(cls, CLASS_PARAMS["adult"])
    v_close = float(max(-(np.asarray(v_agent) @ u_robot_to_agent), 0.0))
    return min(p["v_max"], v_close + 0.5)


def base_agent_distance(pose, shape):
    """Distance from the base rectangle (z 0..deck) to an agent's floor disk / low capsules."""
    if shape.r2d <= 0 and shape.z_range[0] > BASE_DECK_Z + 0.1:
        return np.inf
    if shape.r2d > 0:
        return float(RB.footprint_dist_to_points(np.asarray(pose), shape.xy[None])[0] - shape.r2d)
    return np.inf


def arm_agent_distance(pose, q, shape, held=None):
    """Distance from arm capsules (+ held dish points) to an agent's 3-D capsules."""
    A, E, r = RB.arm_capsules_world(pose, q)
    A, E, r = A[0, 1:], E[0, 1:], r[0, 1:]
    best = np.inf
    for (Ao, Eo, ro) in shape.caps:
        d = seg_seg_dist(A, E, Ao[None], Eo[None]) - r - ro
        best = min(best, float(d.min()))
        if held is not None:
            H = RB.held_points_world(pose, q, held)[0]
            dv = Eo - Ao
            t = np.clip(((H - Ao) @ dv) / max(dv @ dv, 1e-12), 0, 1)
            dh = np.linalg.norm(H - (Ao + t[:, None] * dv), axis=1) - ro
            best = min(best, float(dh.min()))
    return best


def runtime_disks(shapes, predict=False, horizons=(0.0,), social=True):
    """Floor disks for the base planners: snapshot (B/N) or predicted swept disks (P)."""
    out = []
    for s in shapes:
        if s.r2d <= 0:
            continue
        m = SOCIAL.get(s.cls, 0.1) if social else 0.0
        for tau in (horizons if predict else (0.0,)):
            shift, infl = Tracker.predict(s, tau)
            out.append((s.xy + shift, s.r2d + m + (infl if predict else 0.0)))
    return out


def runtime_caps(shapes, predict=False, horizons=(0.0,), margin=0.03):
    """3-D capsules of agents that can enter the arm workspace (hand, cat, bottle, people)."""
    out = []
    for s in shapes:
        for tau in (horizons if predict else (0.0,)):
            shift, infl = Tracker.predict(s, tau)
            sh = np.r_[shift, 0.0]
            for A, B, r in s.caps:
                out.append((A + sh, B + sh, r + margin + (infl if predict else 0.0)))
    return out
