"""Fast checks of the pieces added for the one-dish-per-trip home version."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qhome import iksel as IK  # noqa: E402
from qhome import robot as RB  # noqa: E402
from qhome import safety as SF  # noqa: E402
from qhome import taskplan as TP  # noqa: E402
from qhome.collision import ArmChecker  # noqa: E402
from qhome.scene import dish_prims, dishwasher_pose, make_layout, rack_slots, table_poses  # noqa: E402


def test_slower_step_needs_more_separation():
    for cls in ("adult", "child", "dog", "cat"):
        v = [SF.ssm_speed(0.9, cls, hz, a_brake=0.7) for hz in (100, 50, 25)]
        assert v[0] >= v[1] >= v[2]
    assert SF.reaction_time(25) - SF.reaction_time(100) > 0.029


def test_one_hot_task_plan_is_one_dish_per_trip():
    lay = make_layout(1, n_dishes=4)
    plan = TP.make_plan(lay, "exact")
    assert sorted(plan.order) == list(range(4))                  # every dish exactly once
    assert len(set(plan.slots)) == 4                              # one dish per slot
    E = TP.rack_effort(lay)
    assert all(E[d, s] < TP.UNREACH for d, s in enumerate(plan.slots))


def test_ik_chain_keeps_tool_yaw_on_cartesian_moves():
    lay = make_layout(0, n_dishes=4)
    rp = dishwasher_pose()
    chk_r = ArmChecker(lay.world, rp)
    plan = TP.make_plan(lay, "greedy")
    for d in lay.dishes[:2]:
        pose = table_poses()[TP.POSES[plan.poses[d.idx]]]
        chk_t = ArmChecker(lay.world, pose, extra=dish_prims(lay.dishes, exclude=(d.idx,)))
        cand = IK.candidates_with_nearest(d, pose, rp, rack_slots()[plan.slots[d.idx]], chk_t, chk_r, M=4)
        sel = IK.nearest_ik(cand, RB.Q_TUCK)
        assert sel is not None
        for a, b in (("G0", "G1"), ("G1", "G2"), ("L0", "L1")):
            assert IK._same_yaw(sel[a].yaw, sel[b].yaw)
        # exact IK-QUBO optimum is never worse than the nearest chain under the same cost
        pq = IK.build_ik_qubo(cand)
        x_opt, e_opt = pq.exact()[:2]
        bits_near = np.zeros(pq.n, int)
        for wi, w in enumerate(IK.WAYPOINTS):
            k = next(i for i, c in enumerate(cand[w]) if c is sel[w])
            bits_near[pq.meta["off"][wi] + k] = 1
        assert e_opt <= pq.energy_bits(bits_near[None])[0] + 1e-9
