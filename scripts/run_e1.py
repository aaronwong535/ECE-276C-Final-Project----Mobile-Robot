"""E1: full task (clear the table into the dishwasher, one dish per trip) for every
configuration, plus the decision-rate study (100 / 50 / 25 Hz) for the full system F.

Each run is a separate process (PyBullet isolation); results go to results/e1/*.json and
existing results are skipped, so the script can be resumed.

  python scripts/run_e1.py                 # default job list
  python scripts/run_e1.py --layouts 0-5 --configs B,F --rates 50
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "e1"


def job_name(cfg, lay, seed, hz):
    return f"{cfg}_L{lay}_s{seed}_{int(hz)}Hz"


def run_job(args):
    cfg_name, lay_seed, seed, hz, record = args
    os.environ["OMP_NUM_THREADS"] = "1"
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from qhome.executive import Run, RunConfig
    from qhome.scene import make_layout
    name = job_name(cfg_name, lay_seed, seed, hz)
    path = OUT / f"{name}.json"
    if path.exists() and not record:
        return name, "skip"
    skip = ROOT / "results" / "e1_skip.txt"          # layouts to leave out of this batch
    if not record and skip.exists() and str(lay_seed) in skip.read_text().split():
        return name, "skipped (layout excluded)"
    t0 = time.time()
    try:
        gp = None
        if cfg_name in ("Q2", "F", "R"):
            with open(ROOT / "data" / "residual_gps.pkl", "rb") as f:
                G = pickle.load(f)
            gp = G["rbf"] if cfg_name == "R" else G["qk"]
        lay = make_layout(lay_seed, n_dishes=4, difficulty="hard" if lay_seed % 4 == 3 else "normal")
        cfg = RunConfig.make(cfg_name, step_hz=hz, seed=seed, gp=gp,
                             base_speed=0.6 if lay_seed % 2 == 0 else 0.45,
                             record_every=0.1 if record else 0.0, max_time=600.0)
        r = Run(lay, cfg)
        out = r.execute()
        if record:
            frames = r.frames
            with open(ROOT / "results" / f"frames_{name}.pkl", "wb") as f:
                pickle.dump(dict(frames=frames, log=r.log, events=r.events, layout_seed=lay_seed,
                                 summary=out), f)
        r.close()
        out["wall_total"] = time.time() - t0
        with open(path, "w") as f:
            json.dump(out, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        return name, f"ok {out['dishes_done']}/{out['n_dishes']} t={out['cycle_time']:.0f}s wall={time.time() - t0:.0f}s"
    except Exception as e:
        return name, "ERROR " + "".join(traceback.format_exception(e))[-800:]


def parse_range(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layouts", default="0-3")
    ap.add_argument("--configs", default="B,N,P,Q1,Q2,F,R")
    ap.add_argument("--rates", default="50")
    ap.add_argument("--rate-configs", default="F")
    ap.add_argument("--rate-values", default="100,25")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--record", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    lays = parse_range(a.layouts)
    if a.record:
        c, L, hz = a.record.split(":")
        jobs.append((c, int(L), a.seed, float(hz), True))
    else:
        for L in lays:
            for c in a.configs.split(","):
                for hz in a.rates.split(","):
                    jobs.append((c, L, a.seed, float(hz), False))
            for c in a.rate_configs.split(","):
                for hz in a.rate_values.split(","):
                    if c and hz:
                        jobs.append((c, L, a.seed, float(hz), False))
    print(f"{len(jobs)} jobs", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers, maxtasksperchild=1) as pool:
        for name, msg in pool.imap_unordered(run_job, jobs):
            print(f"{time.strftime('%H:%M:%S')} {name}: {msg}", flush=True)


if __name__ == "__main__":
    main()
