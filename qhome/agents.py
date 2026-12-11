"""People, pets and other moving obstacles in the home.

All agents are simulated at a fixed 100 Hz world clock that does not depend on the
robot's control rate. None of their paths are known to the robot: it only receives
noisy tracked positions (see Tracker) and predicts them itself.

Agents
* Walker  - adult walking between rooms (0.5-1.2 m/s), pauses at destinations. Not
            attentive to a moving robot; walks around a robot that is standing still.
* Diner   - seated at the table, reaches towards the dishes every few seconds (hand and
            forearm enter the arm's workspace); stands up and leaves at a random time.
* SinkPerson - stands at the sink and slides a bottle along the counter next to the
            dishwasher; leaves later.
* Child   - small, fast (0.8-1.8 m/s), changes direction abruptly (hard layouts).
* Dog     - rests, wanders, drinks; follows the robot while it carries food and
            sometimes sits down in front of it ("begging").
* Cat     - sleeps on the sofa, dashes across the room, jumps onto the dining table and
            sits among the dishes for a while.
* Vacuum  - robot vacuum on a bump-and-turn random walk.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np

from .robot import footprint_dist_to_points
from .scene import TABLE_C, TABLE_H, TABLE_Z, Layout

DT_WORLD = 0.01


# ------------------------------------------------------------------ navigation grid for agents
class NavGrid:
    def __init__(self, world2d, inflate, res=0.05, extent=(8.0, 6.0)):
        self.res = res
        nx, ny = int(extent[0] / res), int(extent[1] / res)
        xs = (np.arange(nx) + 0.5) * res
        ys = (np.arange(ny) + 0.5) * res
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        P = np.stack([X, Y], -1)
        self.sd = world2d.sd_2d(P)
        self.free = self.sd > inflate
        self.nx, self.ny = nx, ny

    def cell(self, p):
        return (int(np.clip(p[0] / self.res, 0, self.nx - 1)), int(np.clip(p[1] / self.res, 0, self.ny - 1)))

    def center(self, c):
        return np.array([(c[0] + 0.5) * self.res, (c[1] + 0.5) * self.res])

    def nearest_free(self, p):
        c = self.cell(p)
        if self.free[c]:
            return c
        idx = np.argwhere(self.free)
        d = np.sum((idx - np.array(c)) ** 2, 1)
        return tuple(idx[np.argmin(d)])

    def astar(self, a, b, extra_block=None):
        free = self.free if extra_block is None else (self.free & ~extra_block)
        s, g = self.nearest_free(a), self.nearest_free(b)
        openq = [(0.0, s)]
        came, cost = {s: None}, {s: 0.0}
        nbrs = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
        while openq:
            _, c = heapq.heappop(openq)
            if c == g:
                break
            for dx, dy, w in nbrs:
                n = (c[0] + dx, c[1] + dy)
                if not (0 <= n[0] < self.nx and 0 <= n[1] < self.ny) or not free[n]:
                    continue
                nc = cost[c] + w
                if nc < cost.get(n, 1e18):
                    cost[n] = nc
                    came[n] = c
                    heapq.heappush(openq, (nc + np.hypot(n[0] - g[0], n[1] - g[1]), n))
        if g not in came:
            return None
        path = [g]
        while came[path[-1]] is not None:
            path.append(came[path[-1]])
        P = np.array([self.center(c) for c in path[::-1]])
        return self.shortcut(P, free)

    def shortcut(self, P, free):
        out = [P[0]]
        i = 0
        while i < len(P) - 1:
            j = len(P) - 1
            while j > i + 1 and not self.line_free(P[i], P[j], free):
                j -= 1
            out.append(P[j])
            i = j
        return np.array(out)

    def line_free(self, a, b, free):
        n = int(np.linalg.norm(b - a) / (0.5 * self.res)) + 2
        for s in np.linspace(0, 1, n):
            if not free[self.cell(a + s * (b - a))]:
                return False
        return True


def _avoid_robot(pos, v_des, radius, ctx):
    """Pets do not run into the robot's body: remove the velocity component that would
    bring them within 8 cm of the base and slide along it instead."""
    if ctx is None:
        return v_des
    rpose = np.r_[ctx["robot_xy"], ctx["robot_yaw"]]
    look = pos + v_des * 0.35
    dl = float(footprint_dist_to_points(rpose, look[None])[0])
    if dl > radius + 0.30:
        return v_des
    eps = 1e-3
    g = np.array([(footprint_dist_to_points(rpose, (pos + [eps, 0])[None])[0] - footprint_dist_to_points(rpose, (pos - [eps, 0])[None])[0]),
                  (footprint_dist_to_points(rpose, (pos + [0, eps])[None])[0] - footprint_dist_to_points(rpose, (pos - [0, eps])[None])[0])]) / (2 * eps)
    n = g / (np.linalg.norm(g) + 1e-9)               # points away from the robot
    vn = v_des @ n
    if vn < 0:
        v_des = v_des - vn * n                        # slide along the robot
    return v_des


# ------------------------------------------------------------------ shapes
@dataclass
class Shape:
    """Geometry of one agent at one instant."""
    name: str
    cls: str                       # adult / child / dog / cat / vacuum / hand / bottle
    xy: np.ndarray                 # floor position (2D disk centre)
    r2d: float                     # 2D radius for base planning (0 = not on the floor)
    vel: np.ndarray                # floor velocity (2,)
    caps: list                     # [(A(3), B(3), r)] 3-D capsules
    z_range: tuple = (0.0, 1.8)


POI = {  # destinations people walk between
    "hallway": (0.35, 4.8), "fridge": (7.0, 4.15), "sink": (6.75, 5.05), "sofa": (1.6, 1.15),
    "window": (6.6, 0.7), "island_s": (5.45, 1.95), "tv": (3.8, 0.85), "table_w": (1.0, 3.4),
    "pantry": (7.6, 2.4), "plant": (0.9, 5.3)}


class Agent:
    cls = "agent"

    def __init__(self, name, rng):
        self.name, self.rng = name, rng
        self.pos = np.zeros(2)
        self.vel = np.zeros(2)
        self.active = True

    def step(self, t, dt, ctx):
        pass

    def shape(self):
        raise NotImplementedError


class PathFollower(Agent):
    def __init__(self, name, rng, nav, speed=(0.5, 1.2), radius=0.25):
        super().__init__(name, rng)
        self.nav, self.speed_rng, self.radius = nav, speed, radius
        self.path, self.k, self.speed = None, 0, 1.0
        self.pause_until = 0.0
        self.blocked_since = None

    def go(self, goal, ctx=None, block=None):
        P = self.nav.astar(self.pos, np.asarray(goal, float), block)
        if P is None or len(P) < 2:
            self.path = None
            return False
        self.path, self.k = P, 1
        self.speed = self.rng.uniform(*self.speed_rng)
        return True

    def follow(self, t, dt, ctx, robot_aware=True):
        if self.path is None or t < self.pause_until:
            self.vel = 0.85 * self.vel
            self.pos = self.pos + self.vel * dt
            return True
        tgt = self.path[self.k]
        d = tgt - self.pos
        dist = np.linalg.norm(d)
        if dist < 0.05:
            self.k += 1
            if self.k >= len(self.path):
                self.path = None
                self.n_brakes = 0
                return True
            return False
        v_des = self.speed * d / dist
        brake = False
        # people see a slow robot in their way and walk around it (they do not anticipate a
        # fast-moving one: the robot's own SSM has to handle that case)
        if robot_aware and ctx is not None:
            rpose = np.r_[ctx["robot_xy"], ctx["robot_yaw"]]
            rv = ctx["robot_speed"]
            look = self.pos + v_des * 1.0
            dl = float(footprint_dist_to_points(rpose, look[None])[0])
            dn = float(footprint_dist_to_points(rpose, self.pos[None])[0])
            if rv < 0.35 and dl < self.radius + 0.15 and dl < dn + 0.05:
                brake = True
                if self.blocked_since is None:
                    self.blocked_since = t
                if t - self.blocked_since > 0.5:
                    block = self._robot_block(rpose)
                    goal = self.path[-1]
                    self.n_brakes = getattr(self, "n_brakes", 0) + 1
                    if self.n_brakes >= 4 and hasattr(self, "where"):
                        # kept running into the robot on this leg: do something else for now
                        self.n_brakes = 0
                        self.path = None
                        self.pause_until = t + self.rng.uniform(1.0, 3.0)
                    elif self.go(goal, ctx, block):
                        self.n_blocked = 0
                    elif getattr(self, "n_blocked", 0) >= 2 and hasattr(self, "where"):
                        # blocked by the robot twice in a row: give up on this destination and
                        # do something else for now (Walker.step picks another one)
                        self.n_blocked = 0
                        self.path = None
                        self.pause_until = t + self.rng.uniform(1.0, 3.0)
                    else:
                        self.n_blocked = getattr(self, "n_blocked", 0) + 1
                        # no way around (narrow passage): step back and let the robot pass
                        away = self.pos - ctx["robot_xy"]
                        away = away / (np.linalg.norm(away) + 1e-9)
                        back = self.pos + 0.6 * away
                        if self.nav.free[self.nav.cell(back)]:
                            self.path, self.k = np.array([self.pos.copy(), back, goal]), 1
                        else:
                            self.path, self.k = np.array([self.pos.copy(), goal]), 1
                        self.pause_until = t + self.rng.uniform(1.5, 3.0)
                    self.blocked_since = None
                v_des = np.zeros(2)
            else:
                self.blocked_since = None
        if not robot_aware and ctx is not None and self.cls in ("dog", "cat"):
            v_des = _avoid_robot(self.pos, v_des, self.radius, ctx)
            if np.linalg.norm(v_des) < 0.05:
                self.stuck = getattr(self, "stuck", 0.0) + dt
                if self.stuck > 3.0:          # blocked by the robot: go somewhere else
                    self.stuck = 0.0
                    away = self.pos - ctx["robot_xy"]
                    g = self.pos + 1.5 * away / (np.linalg.norm(away) + 1e-9) + self.rng.normal(0, 0.5, 2)
                    g = np.clip(g, [0.6, 0.6], [7.2, 5.0])
                    self.go(g)
                    return False
            else:
                self.stuck = 0.0
        a = (v_des - self.vel) / (0.2 if brake else 0.4)
        a = a * min(1.0, (3.5 if brake else 2.5) / (np.linalg.norm(a) + 1e-9))
        self.vel = self.vel + a * dt
        self.pos = self.pos + self.vel * dt
        return False

    def _robot_block(self, rpose):
        g = self.nav
        xs = (np.arange(g.nx) + 0.5) * g.res
        ys = (np.arange(g.ny) + 0.5) * g.res
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        m = (np.abs(X - rpose[0]) < 1.2) & (np.abs(Y - rpose[1]) < 1.2)
        out = np.zeros_like(m)
        P = np.stack([X[m], Y[m]], 1)
        out[m] = footprint_dist_to_points(rpose, P) < self.radius + 0.30     # detour with room to spare
        return out


class Walker(PathFollower):
    cls = "adult"

    def __init__(self, name, rng, nav, start="hallway", height=1.72):
        super().__init__(name, rng, nav, (0.5, 1.2), 0.24)
        self.pos = np.array(POI[start], float)
        self.height = height
        self.where = start

    def step(self, t, dt, ctx):
        done = self.follow(t, dt, ctx)
        if done and self.path is None and t >= self.pause_until:
            choices = [k for k in POI if k != self.where]
            self.where = choices[self.rng.integers(len(choices))]
            self.go(POI[self.where], ctx)
            self.pause_until = t + self.rng.uniform(4.0, 25.0)

    def shape(self):
        p = self.pos
        return Shape(self.name, self.cls, p.copy(), self.radius, self.vel.copy(),
                     [(np.r_[p, 0.15], np.r_[p, self.height - 0.35], 0.21),
                      (np.r_[p, self.height - 0.2], np.r_[p, self.height - 0.12], 0.11)], (0, self.height))


class Child(Walker):
    cls = "child"

    def __init__(self, name, rng, nav, start="sofa"):
        super().__init__(name, rng, nav, start, height=1.15)
        self.speed_rng, self.radius = (0.8, 1.8), 0.18
        self.retarget_at = 0.0

    def step(self, t, dt, ctx):
        if t > self.retarget_at:       # abrupt direction changes; mostly plays in the living corner
            self.retarget_at = t + self.rng.uniform(3.0, 8.0)
            if self.rng.random() < 0.75:
                g = np.array([self.rng.uniform(0.6, 3.0), self.rng.uniform(1.1, 2.4)])
            else:
                g = np.array([self.rng.uniform(0.5, 7.2), self.rng.uniform(0.5, 5.0)])
            self.go(g, ctx)
        self.follow(t, dt, ctx)

    def shape(self):
        p = self.pos
        return Shape(self.name, self.cls, p.copy(), self.radius, self.vel.copy(),
                     [(np.r_[p, 0.12], np.r_[p, 0.85], 0.16), (np.r_[p, 0.95], np.r_[p, 1.02], 0.09)], (0, 1.15))


class Diner(PathFollower):
    """Seated person who reaches across the table and eventually leaves."""
    cls = "adult"

    def __init__(self, name, rng, nav, chair, t_leave):
        super().__init__(name, rng, nav, (0.6, 1.0), 0.24)
        x, y, yaw = chair
        self.chair = np.array([x, y]); self.yaw = yaw
        self.fwd = np.array([np.cos(yaw), np.sin(yaw)])
        self.pos = self.chair - 0.05 * self.fwd
        self.t_leave = t_leave
        self.seated = True
        self.reach_t0, self.reach_T = rng.uniform(2, 6), 2.4
        self.reach_target = self._pick_target()
        self.hand = None

    def _pick_target(self):
        p = TABLE_C + self.rng.uniform(-1, 1, 2) * (TABLE_H - 0.15)
        return np.r_[p, TABLE_Z + 0.12]

    def step(self, t, dt, ctx):
        if self.seated and t >= self.t_leave:
            self.seated = False
            self.pos = self.chair - 0.35 * self.fwd
            self.go(POI["hallway"] if self.rng.random() < 0.5 else POI["sofa"], ctx)
        if not self.seated:
            self.follow(t, dt, ctx)
            self.hand = None
            return
        self.vel = np.zeros(2)
        sh = np.r_[self.pos + 0.12 * self.fwd, 1.05]
        # hand trajectory: rest -> target -> rest over reach_T, repeated every 6-12 s
        if t > self.reach_t0 + self.reach_T:
            self.reach_t0 = t + self.rng.uniform(4.0, 10.0)
            self.reach_target = self._pick_target()
        rest = np.r_[self.pos + 0.38 * self.fwd, TABLE_Z + 0.10]
        if self.reach_t0 <= t <= self.reach_t0 + self.reach_T:
            s = np.sin(np.pi * (t - self.reach_t0) / self.reach_T) ** 2
            tgt = self.reach_target
            v = tgt - sh
            L = np.linalg.norm(v)
            tgt = sh + v * min(1.0, 0.68 / L)      # arm length limit
            hand = rest + s * (tgt - rest)
        else:
            hand = rest
        self.hand = (sh, hand)

    def shape(self):
        p = self.pos
        if not self.seated:
            return Shape(self.name, self.cls, p.copy(), self.radius, self.vel.copy(),
                         [(np.r_[p, 0.15], np.r_[p, 1.37], 0.21), (np.r_[p, 1.5], np.r_[p, 1.58], 0.11)], (0, 1.7))
        caps = [(np.r_[p - 0.05 * self.fwd, 0.5], np.r_[p - 0.05 * self.fwd, 1.05], 0.20),
                (np.r_[p - 0.05 * self.fwd, 1.2], np.r_[p - 0.05 * self.fwd, 1.28], 0.11),
                (np.r_[p + 0.15 * self.fwd, 0.47], np.r_[p + 0.42 * self.fwd, 0.47], 0.08)]   # thighs
        if self.hand is not None:
            sh, hd = self.hand
            caps.append((sh, hd, 0.055))
        return Shape(self.name, "adult_seated", p.copy(), 0.30, np.zeros(2), caps, (0, 1.4))


class SinkPerson(PathFollower):
    cls = "adult"

    def __init__(self, name, rng, nav, t_leave):
        super().__init__(name, rng, nav, (0.6, 1.0), 0.24)
        self.pos = np.array(POI["sink"], float)
        self.t_leave, self.left = t_leave, False
        self.bottle_period = rng.uniform(6.0, 10.0)
        self.bottle_x = 5.95

    def step(self, t, dt, ctx):
        if not self.left and t >= self.t_leave:
            self.left = True
            self.where = "fridge" if self.rng.random() < 0.5 else "hallway"
            self.go(POI[self.where], ctx)
        if self.left:
            # after the dishes at the sink: moves around the home like the walking person
            done = self.follow(t, dt, ctx)
            if done and self.path is None and t >= self.pause_until:
                choices = [k for k in POI if k not in (self.where, "sink")]
                self.where = choices[self.rng.integers(len(choices))]
                self.go(POI[self.where], ctx)
                self.pause_until = t + self.rng.uniform(4.0, 25.0)
        else:
            self.vel = np.zeros(2)
            self.bottle_x = 5.95 + 0.33 * np.sin(2 * np.pi * t / self.bottle_period)

    def shape(self):
        p = self.pos
        return Shape(self.name, self.cls, p.copy(), self.radius, self.vel.copy(),
                     [(np.r_[p, 0.15], np.r_[p, 1.37], 0.21), (np.r_[p, 1.5], np.r_[p, 1.58], 0.11)], (0, 1.7))

    def bottle(self):
        b = np.array([self.bottle_x, 5.50])
        return Shape("bottle", "bottle", b, 0.0, np.zeros(2),
                     [(np.r_[b, 0.92], np.r_[b, 1.16], 0.04)], (0.9, 1.2))


class Dog(PathFollower):
    cls = "dog"

    def __init__(self, name, rng, nav):
        super().__init__(name, rng, nav, (0.5, 1.6), 0.28)
        self.pos = np.array([3.30, 0.75])
        self.mode, self.until = "rest", rng.uniform(5, 20)
        self.heading = 0.0
        self.beg_pos = None

    def step(self, t, dt, ctx):
        carrying = ctx is not None and ctx.get("carrying_food", False)
        rp = ctx["robot_xy"] if ctx else None
        if carrying and self.mode not in ("follow", "beg") and self.rng.random() < 0.004:
            self.mode, self.until = "follow", t + self.rng.uniform(6, 15)
        if self.mode == "follow":
            if not carrying or t > self.until:
                self.mode, self.until = "wander", t
            else:
                hd = np.array([np.cos(ctx["robot_yaw"]), np.sin(ctx["robot_yaw"])])
                if self.rng.random() < 0.0015:          # run ahead and sit in front of the robot
                    self.mode, self.until = "beg", t + self.rng.uniform(3, 8)
                    self.beg_pos = rp + 0.95 * hd
                tgt = rp - 0.85 * hd + 0.4 * np.array([-hd[1], hd[0]])
                self._chase(tgt, dt, vmax=1.3, ctx=ctx)
        elif self.mode == "beg":
            if t > self.until:
                self.mode, self.until = "wander", t
            else:
                self._chase(self.beg_pos, dt, vmax=1.5, ctx=ctx)
        else:
            if self.path is None and t > self.until:
                r = self.rng.random()
                if r < 0.55:
                    self.mode = "rest"; self.go((3.30, 0.75)); self.until = t + self.rng.uniform(15, 45)
                elif r < 0.5:
                    self.mode = "drink"; self.go((7.35, 3.55)); self.until = t + self.rng.uniform(3, 8)
                else:
                    self.mode = "wander"
                    g = np.array([self.rng.uniform(0.6, 7.2), self.rng.uniform(0.6, 5.0)])
                    self.go(g); self.until = t + self.rng.uniform(1, 4)
            self.follow(t, dt, ctx, robot_aware=False)
        sp = np.linalg.norm(self.vel)
        if sp > 0.05:
            self.heading = np.arctan2(self.vel[1], self.vel[0])

    def _chase(self, tgt, dt, vmax, ctx=None):
        d = tgt - self.pos
        dist = np.linalg.norm(d)
        v_des = (d / (dist + 1e-9)) * min(vmax, 1.2 * dist)
        free_here = self.nav.sd[self.nav.cell(self.pos + v_des * 0.2)] > self.radius - 0.05
        if not free_here:
            v_des = np.zeros(2)
        v_des = _avoid_robot(self.pos, v_des, self.radius, ctx)
        a = (v_des - self.vel) / 0.25
        a = a * min(1.0, 4.0 / (np.linalg.norm(a) + 1e-9))
        self.vel = self.vel + a * dt
        self.pos = self.pos + self.vel * dt

    def shape(self):
        p, h = self.pos, np.array([np.cos(self.heading), np.sin(self.heading)])
        a, b = p - 0.22 * h, p + 0.22 * h
        return Shape(self.name, self.cls, p.copy(), self.radius, self.vel.copy(),
                     [(np.r_[a, 0.36], np.r_[b, 0.36], 0.14), (np.r_[p + 0.36 * h, 0.52], np.r_[p + 0.44 * h, 0.50], 0.09),
                      (np.r_[p, 0.05], np.r_[p, 0.30], 0.10)], (0, 0.6))


class Cat(PathFollower):
    cls = "cat"

    def __init__(self, name, rng, nav, dishes_xy):
        super().__init__(name, rng, nav, (1.8, 2.8), 0.15)
        self.pos = np.array([1.2, 0.6])
        self.z = 0.45                      # sleeping on the sofa
        self.mode, self.until = "sleep", rng.uniform(5, 25)
        self.dishes_xy = dishes_xy
        self.heading = 0.0
        self.table_spot = None

    def step(self, t, dt, ctx):
        if self.mode == "table":
            self.vel = np.zeros(2)
            if t > self.until:
                self.mode, self.z = "dash", 0.0
                self.pos = self.table_spot + 0.0
                self.pos = self._edge_point(self.pos)
                self.go(np.array([self.rng.uniform(0.6, 7.2), self.rng.uniform(0.6, 5.0)]))
            return
        if self.mode == "to_table" and self.path is None:
            spot = self._free_table_spot(ctx)
            if spot is not None:
                self.mode, self.table_spot, self.z = "table", spot, TABLE_Z
                self.pos = spot.copy()
                self.until = t + self.rng.uniform(4, 10)
                return
            self.mode = "dash"
        if self.path is None and t > self.until:
            r = self.rng.random()
            self.z = 0.0
            if r < 0.20:
                self.mode = "to_table"
                self.go(self._edge_point(TABLE_C + self.rng.uniform(-1, 1, 2) * TABLE_H))
            elif r < 0.55:
                self.mode = "dash"
                self.go(np.array([self.rng.uniform(0.6, 7.2), self.rng.uniform(0.6, 5.0)]))
                self.until = t + self.rng.uniform(1, 3)
            else:
                self.mode = "sleep"; self.go((1.2, 1.15)); self.until = t + self.rng.uniform(20, 60)
        self.follow(t, dt, ctx, robot_aware=False)
        if np.linalg.norm(self.vel) > 0.05:
            self.heading = np.arctan2(self.vel[1], self.vel[0])

    def _edge_point(self, p):
        q = np.clip(p - TABLE_C, -TABLE_H, TABLE_H)
        side = np.argmax(np.abs(q) / TABLE_H)
        q[side] = np.sign(q[side] + 1e-9) * (TABLE_H[side] + 0.25)
        return TABLE_C + q

    def _free_table_spot(self, ctx):
        dishes = ctx.get("dishes_xy", self.dishes_xy) if ctx else self.dishes_xy
        for _ in range(40):
            p = TABLE_C + self.rng.uniform(-1, 1, 2) * (TABLE_H - 0.15)
            if all(np.linalg.norm(p - d) > 0.22 for d in dishes):
                return p
        return None

    def shape(self):
        p, h = self.pos, np.array([np.cos(self.heading), np.sin(self.heading)])
        z = self.z
        r2d = 0.0 if z > 0.3 else self.radius
        return Shape(self.name, self.cls, p.copy(), r2d, self.vel.copy(),
                     [(np.r_[p - 0.13 * h, z + 0.14], np.r_[p + 0.13 * h, z + 0.14], 0.09),
                      (np.r_[p + 0.2 * h, z + 0.24], np.r_[p + 0.22 * h, z + 0.24], 0.06)], (z, z + 0.3))


class Vacuum(Agent):
    cls = "vacuum"

    def __init__(self, name, rng, nav):
        super().__init__(name, rng)
        self.nav = nav
        self.pos = np.array([6.8, 1.5])
        self.heading = rng.uniform(0, 2 * np.pi)
        self.speed = 0.28

    def step(self, t, dt, ctx):
        if not hasattr(self, "phase_until"):
            self.phase_until, self.cleaning = self.rng.uniform(40, 90), True
        if t > self.phase_until:
            self.cleaning = not self.cleaning
            self.phase_until = t + (self.rng.uniform(40, 90) if self.cleaning else self.rng.uniform(60, 120))
        if not self.cleaning:
            self.vel = np.zeros(2)
            return
        h = np.array([np.cos(self.heading), np.sin(self.heading)])
        nxt = self.pos + h * self.speed * dt
        hit = self.nav.sd[self.nav.cell(nxt + 0.05 * h)] < 0.17
        if ctx is not None and np.linalg.norm(nxt - ctx["robot_xy"]) < 0.17 + 0.40:
            hit = True
        if hit:
            self.heading += np.pi / 2 + self.rng.uniform(0, np.pi)
            self.vel = np.zeros(2)
        else:
            self.pos, self.vel = nxt, h * self.speed
        if self.rng.random() < 0.002:
            self.heading += self.rng.normal(0, 0.8)

    def shape(self):
        p = self.pos
        return Shape(self.name, self.cls, p.copy(), 0.17, self.vel.copy(),
                     [(np.r_[p, 0.05], np.r_[p, 0.05], 0.17)], (0, 0.1))


# ------------------------------------------------------------------ the crowd
class Household:
    """All moving agents of one layout, advanced on a fixed 100 Hz world clock."""

    def __init__(self, layout: Layout, enable=None, t_offset=0.0):
        cfg = layout.agents_cfg
        rng = np.random.default_rng(1000 + cfg.get("seed", 0))
        enable = {"walker", "diner", "sink", "dog", "cat", "vacuum", "child"} if enable is None else set(enable)
        hard = cfg.get("difficulty", "normal") == "hard"
        self.nav_person = NavGrid(layout.world_floor, 0.26)
        self.nav_pet = NavGrid(layout.world_floor, 0.20)
        self.agents = []
        if "walker" in enable:
            self.agents.append(Walker("person_A", np.random.default_rng(rng.integers(1 << 30)), self.nav_person,
                                      start=["hallway", "sofa", "fridge"][rng.integers(3)]))
        if "diner" in enable and layout.diner_chair is not None:
            self.agents.append(Diner("person_B", np.random.default_rng(rng.integers(1 << 30)), self.nav_person,
                                     layout.chairs[layout.diner_chair], t_leave=rng.uniform(40, 160)))
        if "sink" in enable:
            self.agents.append(SinkPerson("person_C", np.random.default_rng(rng.integers(1 << 30)), self.nav_person,
                                          t_leave=rng.uniform(20, 70)))
        if "child" in enable and hard:
            self.agents.append(Child("child", np.random.default_rng(rng.integers(1 << 30)), self.nav_person))
        if "dog" in enable:
            self.agents.append(Dog("dog", np.random.default_rng(rng.integers(1 << 30)), self.nav_pet))
        if "cat" in enable:
            self.agents.append(Cat("cat", np.random.default_rng(rng.integers(1 << 30)), self.nav_pet,
                                   [d.xy for d in layout.dishes]))
        if "vacuum" in enable:
            self.agents.append(Vacuum("vacuum", np.random.default_rng(rng.integers(1 << 30)), self.nav_pet))
        self.t = 0.0
        # warm-up so that the scene is "alive" at t = 0
        for _ in range(int(t_offset / DT_WORLD)):
            self.step(None)

    def step(self, ctx):
        for a in self.agents:
            a.step(self.t, DT_WORLD, ctx)
        self.t += DT_WORLD

    def advance_to(self, t, ctx):
        while self.t < t - 1e-9:
            self.step(ctx)

    def shapes(self):
        S = [a.shape() for a in self.agents]
        for a in self.agents:
            if isinstance(a, SinkPerson) and not a.left:
                S.append(a.bottle())
        return S


# ------------------------------------------------------------------ robot-side tracking / prediction
CLASS_PARAMS = {
    # max speed used for SSM, 2-D social radius, unpredictability (acc bound m/s^2), intrusion margin C
    "adult": dict(v_max=1.6, social=0.45, acc=1.5, C=0.10),
    "adult_seated": dict(v_max=0.3, social=0.30, acc=1.0, C=0.08),
    "child": dict(v_max=2.0, social=0.60, acc=3.0, C=0.20),
    "dog": dict(v_max=2.0, social=0.40, acc=4.0, C=0.20),
    "cat": dict(v_max=3.0, social=0.30, acc=6.0, C=0.20),
    "vacuum": dict(v_max=0.3, social=0.10, acc=0.5, C=0.05),
    "bottle": dict(v_max=0.3, social=0.0, acc=1.0, C=0.03),
}


class Tracker:
    """Noisy observation of agent shapes + constant-velocity prediction with
    class-dependent uncertainty growth (pets and children grow fastest)."""

    def __init__(self, rng, pos_noise=0.02):
        self.rng, self.noise = rng, pos_noise
        self.est = {}

    def observe(self, shapes, t):
        out = []
        for s in shapes:
            z = s.xy + self.noise * self.rng.standard_normal(2) * (1.5 if s.cls in ("dog", "cat") else 1.0)
            e = self.est.get(s.name)
            if e is None:
                v = np.zeros(2)
            else:
                dt = max(t - e["t"], 1e-3)
                v_raw = (z - e["xy"]) / dt
                a = min(1.0, dt / 0.15)
                v = (1 - a) * e["v"] + a * v_raw
            self.est[s.name] = dict(xy=z, v=v, t=t)
            shift = np.r_[z - s.xy, 0.0]
            caps = [(A + shift, B + shift, r) for A, B, r in s.caps]
            out.append(Shape(s.name, s.cls, z, s.r2d, v, caps, s.z_range))
        return out

    @staticmethod
    def predict(shape: Shape, tau: float):
        """Predicted centre shift and inflation radius after tau seconds."""
        p = CLASS_PARAMS.get(shape.cls, CLASS_PARAMS["adult"])
        shift = shape.vel * tau
        infl = min(0.5 * p["acc"] * tau ** 2, 0.6) + 0.02
        return shift, infl
