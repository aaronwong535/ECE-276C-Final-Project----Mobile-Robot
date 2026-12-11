"""Home scene: open-plan dining room, kitchen and living corner (8 m x 6 m).

Fixed obstacles (every layout): walls with a hallway door, kitchen counter with sink and
an open dishwasher (door down, lower rack pulled out), fridge, trash bin, kitchen island
with two bar stools, dining table, sofa, coffee table, floor lamp, two potted plants,
a dog bed and the pets' food/water bowls.

Randomised per layout (seeded): chair positions and angles (pushed out, turned), floor
clutter (a backpack, a toy box, shoes), the dishes on the table (type, position, mass,
leftover liquid), which chair a seated person uses, and the schedules of the moving
agents (see agents.py).

World frame: x east, y north, z up, floor at z = 0. Units: m, kg, s.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import OBB, VCyl, World, box

ROOM = (8.0, 6.0)
WOOD = (0.62, 0.45, 0.30, 1.0)
DARK_WOOD = (0.40, 0.28, 0.18, 1.0)
WHITE = (0.92, 0.92, 0.90, 1.0)
STEEL = (0.72, 0.74, 0.76, 1.0)
WALL = (0.85, 0.83, 0.78, 1.0)
FABRIC = (0.35, 0.45, 0.58, 1.0)
GREEN = (0.25, 0.55, 0.30, 1.0)

# ------------------------------------------------------------------ fixed geometry
TABLE_C = np.array([2.6, 3.4])
TABLE_H = np.array([0.8, 0.45])          # half size (x, y)
TABLE_Z = 0.75                           # top surface height
DW_X = (5.01, 5.59)                      # dishwasher / rack x range
RACK_Y = (4.88, 5.36)                    # pulled-out lower rack (on the open door)
RACK_FLOOR_Z = 0.22
DOOR_TIP_Y = 4.86
BASE_HALF = np.array([0.31, 0.26])       # mobile base half length / half width
BASE_DECK_Z = 0.42
ARM_MOUNT = np.array([0.20, 0.0, 0.48])  # UR5e base in the mobile-base frame
STANDOFF = 0.08                          # base front to table edge / door tip when parked


def fixed_world() -> tuple[list, list]:
    B, C = [], []
    W, H = ROOM
    t = 0.10
    # walls (west wall has a hallway door between y = 4.3 and 5.3)
    B.append(box("wall_s", (0, W), (-t, 0), (0, 2.5), WALL, "wall"))
    B.append(box("wall_n", (0, W), (H, H + t), (0, 2.5), WALL, "wall"))
    B.append(box("wall_e", (W, W + t), (0, H), (0, 2.5), WALL, "wall"))
    B.append(box("wall_w1", (-t, 0), (0, 4.3), (0, 2.5), WALL, "wall"))
    B.append(box("wall_w2", (-t, 0), (5.3, H), (0, 2.5), WALL, "wall"))
    # kitchen counter along the north wall, x 4.0..7.3, depth 0.6, top at 0.90
    B.append(box("counter_w", (4.0, DW_X[0]), (5.4, 6.0), (0, 0.90), WHITE, "counter"))
    B.append(box("dw_top", DW_X, (5.4, 6.0), (0.86, 0.90), WHITE, "counter"))
    B.append(box("dw_tub_back", DW_X, (5.9, 6.0), (0.05, 0.86), STEEL, "dishwasher"))
    B.append(box("counter_e1", (DW_X[1], 6.3), (5.4, 6.0), (0, 0.90), WHITE, "counter"))
    B.append(box("counter_sink_l", (6.3, 7.3), (5.4, 6.0), (0, 0.70), WHITE, "counter"))
    B.append(box("sink_rim_front", (6.3, 7.3), (5.4, 5.47), (0.70, 0.90), WHITE, "counter"))
    B.append(box("sink_rim_back", (6.3, 7.3), (5.93, 6.0), (0.70, 0.90), WHITE, "counter"))
    B.append(box("faucet", (6.75, 6.82), (5.82, 5.9), (0.90, 1.22), STEEL, "counter"))
    B.append(box("upper_cabinets", (4.0, 7.3), (5.65, 6.0), (1.45, 2.2), WHITE, "counter"))
    # dishwasher: open door (horizontal, hinged at the floor line) and the lower rack on it
    B.append(box("dw_door", DW_X, (DOOR_TIP_Y, 5.4), (0.08, 0.12), STEEL, "dishwasher"))
    B.append(box("dw_side_w", (DW_X[0] - 0.01, DW_X[0]), (5.4, 5.9), (0.05, 0.86), STEEL, "dishwasher"))
    B.append(box("dw_side_e", (DW_X[1], DW_X[1] + 0.01), (5.4, 5.9), (0.05, 0.86), STEEL, "dishwasher"))
    B.extend(rack_boxes())
    # fridge, trash bin
    B.append(box("fridge", (7.3, 8.0), (4.5, 6.0), (0, 1.85), STEEL, "appliance"))
    C.append(VCyl("trash_bin", (3.62, 5.62), 0.18, 0.0, 0.62, (0.3, 0.3, 0.3, 1), "clutter"))
    # kitchen island + bar stools on its south side
    B.append(box("island", (4.6, 6.4), (2.6, 3.5), (0, 0.92), DARK_WOOD, "island"))
    C.append(VCyl("stool_1", (5.0, 2.30), 0.19, 0.0, 0.76, (0.2, 0.2, 0.22, 1), "furniture"))
    C.append(VCyl("stool_2", (5.95, 2.30), 0.19, 0.0, 0.76, (0.2, 0.2, 0.22, 1), "furniture"))
    # dining table: top + 4 legs
    (cx, cy), (hx, hy) = TABLE_C, TABLE_H
    B.append(box("table_top", (cx - hx, cx + hx), (cy - hy, cy + hy), (TABLE_Z - 0.04, TABLE_Z), WOOD, "table"))
    for i, (sx, sy) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
        lx, ly = cx + sx * (hx - 0.06), cy + sy * (hy - 0.06)
        B.append(box(f"table_leg{i}", (lx - 0.03, lx + 0.03), (ly - 0.03, ly + 0.03), (0, TABLE_Z - 0.04), WOOD, "table"))
    # living corner
    B.append(box("sofa_seat", (0.4, 2.6), (0.1, 0.95), (0, 0.45), FABRIC, "sofa"))
    B.append(box("sofa_back", (0.4, 2.6), (0.1, 0.30), (0.45, 0.85), FABRIC, "sofa"))
    B.append(box("coffee_table", (1.0, 2.0), (1.35, 1.85), (0, 0.42), DARK_WOOD, "furniture"))
    C.append(VCyl("floor_lamp", (0.30, 1.55), 0.14, 0.0, 1.60, (0.9, 0.85, 0.6, 1), "furniture"))
    C.append(VCyl("plant_1", (3.95, 0.40), 0.24, 0.0, 1.05, GREEN, "plant"))
    C.append(VCyl("plant_2", (0.35, 5.65), 0.22, 0.0, 1.20, GREEN, "plant"))
    C.append(VCyl("dog_bed", (3.30, 0.75), 0.36, 0.0, 0.14, (0.55, 0.35, 0.35, 1), "pet"))
    C.append(VCyl("pet_bowl_food", (7.65, 3.70), 0.10, 0.0, 0.08, (0.8, 0.2, 0.2, 1), "pet"))
    C.append(VCyl("pet_bowl_water", (7.65, 3.40), 0.10, 0.0, 0.08, (0.2, 0.4, 0.8, 1), "pet"))
    B.append(box("tv_stand", (3.2, 4.4), (0.0, 0.40), (0, 0.55), DARK_WOOD, "furniture"))
    B.append(box("robot_dock", (7.55, 7.95), (0.7, 1.3), (0, 0.12), (0.15, 0.15, 0.15, 1), "dock"))
    return B, C


# ------------------------------------------------------------------ dishwasher rack
RACK_COLS = np.array([5.11, 5.30, 5.49])
RACK_ROWS = np.array([5.24, 5.00])        # back row, front row
SLOT_KIND = ["large", "large", "large", "large", "large", "small"]   # back 0-2, front 3-5


def rack_boxes():
    z0, zt = RACK_FLOOR_Z, RACK_FLOOR_Z + 0.025      # low pegs between slots (dishes lie flat)
    gray = (0.55, 0.57, 0.60, 1.0)
    B = [box("rack_floor", DW_X, RACK_Y, (z0 - 0.02, z0), gray, "rack"),
         box("rack_wall_front", DW_X, (RACK_Y[0], RACK_Y[0] + 0.01), (z0, z0 + 0.12), gray, "rack"),
         box("rack_wall_back", DW_X, (RACK_Y[1] - 0.01, RACK_Y[1]), (z0, z0 + 0.12), gray, "rack"),
         box("rack_wall_w", (DW_X[0], DW_X[0] + 0.01), RACK_Y, (z0, z0 + 0.12), gray, "rack"),
         box("rack_wall_e", (DW_X[1] - 0.01, DW_X[1]), RACK_Y, (z0, z0 + 0.12), gray, "rack")]
    for i, x in enumerate([5.205, 5.395]):            # tine rows between columns
        B.append(box(f"tines_col{i}", (x - 0.004, x + 0.004), RACK_Y, (z0, zt), gray, "tines"))
    B.append(box("tines_row", DW_X, (5.118, 5.126), (z0, zt), gray, "tines"))
    return B


def rack_slots():
    """Slot centres on the rack floor, in fill-order numbering (back row first)."""
    P = []
    for y in RACK_ROWS:
        for x in RACK_COLS:
            P.append([x, y, RACK_FLOOR_Z])
    return np.array(P)


# ------------------------------------------------------------------ dishes
DISH_TYPES = {
    #           radius  height  grasp (rim) depth below rim   mass range       slot kinds
    "bowl":   dict(r=0.072, h=0.065, mass=(0.30, 0.90), kinds=("large",), color=(0.95, 0.95, 0.98, 1)),
    "cup":    dict(r=0.042, h=0.095, mass=(0.20, 0.45), kinds=("small", "large"), color=(0.95, 0.85, 0.55, 1)),
    "plate":  dict(r=0.075, h=0.030, mass=(0.35, 0.80), kinds=("large",), color=(0.85, 0.92, 0.98, 1)),
    "deepbowl": dict(r=0.072, h=0.085, mass=(0.60, 1.20), kinds=("large",), color=(0.80, 0.90, 0.85, 1)),
}


@dataclass
class Dish:
    idx: int
    kind: str
    xy: np.ndarray
    mass: float
    liquid: float            # kg of leftover liquid (0 = dry)
    com_off: np.ndarray      # centre-of-mass offset in the dish frame (x, y)

    @property
    def r(self):
        return DISH_TYPES[self.kind]["r"]

    @property
    def h(self):
        return DISH_TYPES[self.kind]["h"]

    @property
    def total_mass(self):
        return self.mass + self.liquid


# ------------------------------------------------------------------ parking poses
def table_poses():
    """K = 4 candidate base poses around the table (x, y, yaw): east, north, south, west."""
    (cx, cy), (hx, hy) = TABLE_C, TABLE_H
    d = STANDOFF + BASE_HALF[0]
    return {"E": np.array([cx + hx + d, cy, np.pi]),
            "N": np.array([cx, cy + hy + d, -np.pi / 2]),
            "S": np.array([cx, cy - hy - d, np.pi / 2]),
            "W": np.array([cx - hx - d, cy, 0.0])}


def dishwasher_pose():
    return np.array([np.mean(DW_X), DOOR_TIP_Y - STANDOFF - BASE_HALF[0], np.pi / 2])


DOCK_POSE = np.array([7.05, 1.0, np.pi])


def arm_base_world(base_pose):
    x, y, th = base_pose
    c, s = np.cos(th), np.sin(th)
    return np.array([x + c * ARM_MOUNT[0] - s * ARM_MOUNT[1], y + s * ARM_MOUNT[0] + c * ARM_MOUNT[1], ARM_MOUNT[2]])


# ------------------------------------------------------------------ layouts
CHAIR_NOMINAL = [  # (x, y, yaw of the seat's front direction = towards the table)
    (1.93, 4.12, -np.pi / 2), (3.27, 4.12, -np.pi / 2),
    (1.93, 2.68, np.pi / 2), (3.27, 2.68, np.pi / 2)]


def chair_prims(i, x, y, yaw):
    """A chair = seat box + backrest box (oriented) + nothing below (legs are inside seat footprint)."""
    c, s = np.cos(yaw), np.sin(yaw)
    seat = OBB(f"chair{i}_seat", np.array([x, y, 0.225]), np.array([0.22, 0.22, 0.225]), yaw + np.pi / 2,
               WOOD, "chair")
    bx, by = x - 0.20 * c, y - 0.20 * s       # backrest on the side away from the table
    back = OBB(f"chair{i}_back", np.array([bx, by, 0.70]), np.array([0.025, 0.22, 0.25]), yaw,
               DARK_WOOD, "chair")
    return [seat, back]


@dataclass
class Layout:
    seed: int
    chairs: list                       # [(x, y, yaw)]
    dishes: list                       # [Dish]
    clutter: list                      # [OBB]
    diner_chair: int | None            # chair used by a seated person (None = nobody)
    agents_cfg: dict = field(default_factory=dict)
    world: World = None
    world_floor: World = None          # footprint-relevant (touches the floor band 0..1.0 m)

    @property
    def n_dishes(self):
        return len(self.dishes)


def make_layout(seed: int, n_dishes: int | None = None, difficulty: str = "normal") -> Layout:
    rng = np.random.default_rng(seed)
    B, C = fixed_world()
    # chairs: pushed out 0..0.22 m and turned +-25 deg
    chairs = []
    for (x, y, yaw) in CHAIR_NOMINAL:
        push = rng.uniform(0.0, 0.22)
        dyaw = rng.uniform(-0.40, 0.40)
        dx = rng.uniform(-0.06, 0.06)
        chairs.append((x + dx - push * np.cos(yaw), y - push * np.sin(yaw), yaw + dyaw))
    for i, ch in enumerate(chairs):
        B.extend(chair_prims(i, *ch))
    # floor clutter at random free spots (backpack, toy box, shoes)
    clutter = []
    items = [("backpack", (0.17, 0.13, 0.22), (0.25, 0.25, 0.5, 1)),
             ("toy_box", (0.20, 0.15, 0.12), (0.9, 0.5, 0.1, 1)),
             ("shoes", (0.16, 0.12, 0.06), (0.15, 0.1, 0.1, 1))]
    n_cl = {"easy": 1, "normal": 2, "hard": 3}[difficulty]
    tmp_world = World(B, C)
    for name, half, col in items[:n_cl]:
        for _ in range(200):
            p = np.array([rng.uniform(0.6, 7.2), rng.uniform(0.6, 5.0)])
            if tmp_world.sd_2d(p[None])[0] < 0.55:
                continue
            # keep the parking poses and the dishwasher approach clear
            if min(np.linalg.norm(p - q[:2]) for q in list(table_poses().values()) + [dishwasher_pose(), DOCK_POSE]) < 0.9:
                continue
            ob = OBB(name, np.array([p[0], p[1], half[2]]), np.array(half), rng.uniform(0, np.pi), col, "clutter")
            clutter.append(ob)
            break
    B.extend(clutter)
    # dishes: N in 4..6, non-overlapping, 0.10 m from the table edge
    N = int(rng.integers(4, 7)) if n_dishes is None else n_dishes
    kinds = list(DISH_TYPES)
    dishes = []
    tries = 0
    while len(dishes) < N and tries < 5000:
        tries += 1
        k = kinds[rng.integers(len(kinds))] if len(dishes) >= 2 else ("bowl" if len(dishes) == 0 else "cup")
        r = DISH_TYPES[k]["r"]
        p = TABLE_C + rng.uniform(-1, 1, 2) * (TABLE_H - 0.10 - r)
        if any(np.linalg.norm(p - d.xy) < r + d.r + 0.10 for d in dishes):
            continue
        lo, hi = DISH_TYPES[k]["mass"]
        liquid = float(rng.uniform(0.05, 0.25)) if (k in ("bowl", "deepbowl", "cup") and rng.random() < 0.5) else 0.0
        dishes.append(Dish(len(dishes), k, p, float(rng.uniform(lo, hi)), liquid,
                           rng.normal(0, 0.008, 2)))
    diner = int(rng.integers(0, 4)) if rng.random() < 0.85 else None
    world = World(B, C)
    lay = Layout(seed, chairs, dishes, clutter, diner, world=world)
    lay.world_floor = world.subset(zmax=1.0)
    lay.agents_cfg = dict(seed=seed, difficulty=difficulty)
    return lay


def dish_prims(dishes, exclude=()):
    """Dishes still on the table as vertical cylinders (for arm planning / runtime obstacles)."""
    return [VCyl(f"dish{d.idx}", d.xy, d.r, TABLE_Z, TABLE_Z + d.h, DISH_TYPES[d.kind]["color"], "dish")
            for d in dishes if d.idx not in exclude]
