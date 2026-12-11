"""Uniform interface to every planner used in the experiments.

  plan(method, space, start, goal, rng, kind, ctx) -> (path or None, info)

kind: "base" | "free" | "carry". ctx: dict with layout, context key (E/N/S/W/D),
base pose, dishes on the table, held dish, and the runtime-obstacle clearance function
(predicted obstacles for the proposed planner; a snapshot for the others).

Methods: rrtstar, rrtc, mpnet, ariadne (plain: no beacons / obstacle operator / fallback),
proposed, and ablations ab_nobeacon, ab_noobst, ab_nofallback, ab_nocorr.
"""
from __future__ import annotations

import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import planning as PL
from .learned import (CONTEXTS, CPConfig, ManifoldPlanner, NPScore, Roadmap, dfeat_arm, dfeat_base,
                      feat_arm, feat_base)
from .mpnet import MPNetModel, env_arm, env_base, mpnet_plan

ROOT = Path(__file__).resolve().parents[1]
_CACHE = {}

BASE_CFG = CPConfig(arc_step=0.05, d_safe=0.08, beacon_spacing=1.6, phi_max=1.5)
ARM_CFG = CPConfig(arc_step=0.06, d_safe=0.04, beacon_spacing=1.8, phi_max=1.2)

ABLATIONS = {
    "proposed": {},
    "ariadne": dict(use_beacons=False, use_obstacle_op=False, use_fallback=False),
    "ab_nobeacon": dict(use_beacons=False),
    "ab_noobst": dict(use_obstacle_op=False),
    "ab_nofallback": dict(use_fallback=False),
    "ab_nocorr": dict(use_correction=False),
}


def load_scores():
    if "scores" not in _CACHE:
        with open(ROOT / "data" / "score_models.pkl", "rb") as f:
            _CACHE["scores"] = pickle.load(f)
    return _CACHE["scores"]


def load_mpnet():
    if "mpnet" not in _CACHE:
        import torch
        sd = torch.load(ROOT / "data" / "mpnet.pt", weights_only=False)
        models = {}
        for k, v in sd.items():
            d_env = v["enc"]["0.weight"].shape[1]
            m = MPNetModel(v["kind"], d_env, v["d_x"])
            m.load(v)
            models[k] = m
        _CACHE["mpnet"] = models
    return _CACHE["mpnet"]


def manifold_planner(kind, context, method="proposed"):
    key = (kind, context, method)
    if key in _CACHE:
        return _CACHE[key]
    S = load_scores()
    if kind == "base":
        m = S["base"]
        score = NPScore(m["W"], m["sigma"], m["scale"])
        rm = Roadmap.from_adj(*m["roadmap"])
        cfg = replace(BASE_CFG, **ABLATIONS[method])
        P = ManifoldPlanner(score, lambda x: feat_base(x)[0], dfeat_base, rm, cfg)
    else:
        m = S[kind]
        score = NPScore(m["W"], m["sigma"], m["scale"])
        oh = np.zeros(len(CONTEXTS)); oh[CONTEXTS.index(context)] = 1
        rm = Roadmap.from_adj(*m["roadmaps"][context])
        cfg = replace(ARM_CFG, **ABLATIONS[method])
        P = ManifoldPlanner(score, lambda x, oh=oh: feat_arm(x, oh)[0], lambda x: dfeat_arm(x, len(CONTEXTS)), rm, cfg)
    _CACHE[key] = P
    return P


def plan(method, space, start, goal, rng, kind, ctx, time_limit=None):
    import time as _t
    start = np.asarray(start, float); goal = np.asarray(goal, float)
    if kind != "base":
        goal = start + space.diff(start, goal)              # same configuration, reached the short way
        goal = np.where(goal > space.vhi, goal - 2 * np.pi, goal)   # ... unless that leaves the joint range
        goal = np.where(goal < space.vlo, goal + 2 * np.pi, goal)
    P, info = _plan(method, space, start, goal, rng, kind, ctx, time_limit)
    if P is not None and len(P) > 2:
        t0 = _t.time()
        P = PL.greedy_shortcut(space, P)                     # same post-processing for every planner
        info["time"] = info.get("time", 0.0) + (_t.time() - t0)
    if P is not None and kind != "base":
        P = PL.unwrap_path(P, space)
        P[0] = start
    return P, info


def _plan(method, space, start, goal, rng, kind, ctx, time_limit=None):
    if method == "rrtc":
        return PL.rrt_connect(space, start, goal, rng, time_limit=time_limit or 3.0)
    if method == "rrtstar":
        it = 1500 if kind == "base" else 2500
        P, info = PL.rrt_star(space, start, goal, rng, max_iter=it, step=0.45 if kind == "base" else 0.4,
                              time_limit=time_limit or (2.0 if kind == "base" else 4.0))
        if P is not None:
            P = PL.shortcut(space, P, rng, tries=20)
        return P, info
    if method == "mpnet":
        model = load_mpnet()[kind]
        env = env_base(ctx["layout"]) if kind == "base" else env_arm(ctx["layout"], ctx["context"], ctx["pose"],
                                                                     ctx.get("dishes", []), ctx.get("held"))
        return mpnet_plan(model, space, start, goal, env, rng, fallback_time=time_limit or 3.0)
    if method in ABLATIONS:
        P = manifold_planner(kind, ctx.get("context", "E"), method)
        if kind != "base":
            # the score model was trained on the +-pi box; keep queries inside it
            pass
        clear = ctx.get("clearance_fn") or space.clearance
        return P.plan(space, start, goal, rng, clearance_fn=clear, fallback_time=time_limit or 3.0)
    raise ValueError(method)
