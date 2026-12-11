"""Figures for the README from the result files (skips any experiment that has not run)."""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIG = ROOT / "figures"
RES = ROOT / "results"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "text.color": "#191919"})
# categorical slots in fixed order (validated default palette), one per configuration
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
C = dict(zip(["B", "N", "P", "Q1", "Q2", "F", "R"], SLOTS))
SEQ = ["#9cc4f2", "#4f97e8", "#1a5fb0"]          # one hue, light -> dark: 100, 50, 25 Hz (slower = darker)


def fig_scene():
    from qhome.scene import make_layout, table_poses, dishwasher_pose, rack_slots, DOCK_POSE
    from qhome.geometry import OBB
    from qhome.agents import Household
    from qhome.pbworld import PBWorld
    from qhome import robot as RB
    lay = make_layout(4)
    fig = plt.figure(figsize=(13, 5.6))
    ax = fig.add_axes([0.0, 0.02, 0.52, 0.86])
    W = PBWorld(lay)
    hh = Household(lay, t_offset=12.0)
    W.set_state(table_poses()["E"], RB.Q_TUCK)
    W.update_agents(hh.shapes())
    img = W.render(900, 620, target=(3.9, 2.9, 0.3), dist=6.6, yaw=-25, pitch=-52, fov=55)
    W.close()
    ax.imshow(img); ax.axis("off")
    ax.set_title("PyBullet home: dining table, kitchen with open dishwasher, living corner,\n"
                 "people (orange: walking, blue: seated), dog, cat, robot vacuum", fontsize=9)
    ax2 = fig.add_axes([0.55, 0.1, 0.43, 0.8]); ax2.grid(False)
    kind_col = {"wall": "#555555", "chair": "#a0785a", "table": "#c8a27a", "clutter": "#e0a030", "rack": "#888888",
                "tines": "#888888", "dishwasher": "#aab", "counter": "#ddd", "island": "#7a5a3a", "sofa": "#5a7aa0",
                "pet": "#c08080", "plant": "#5a9a5a"}
    for b in lay.world.boxes:
        if b.c[2] - b.h[2] > 1.2:
            continue
        cy, sy = np.cos(b.yaw), np.sin(b.yaw)
        P = [b.c[:2] + np.array([cy * a * b.h[0] - sy * c * b.h[1], sy * a * b.h[0] + cy * c * b.h[1]])
             for a, c in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        ax2.add_patch(plt.Polygon(P, color=kind_col.get(b.kind, "#bbbbbb"), alpha=0.9, lw=0))
    for c in lay.world.cyls:
        ax2.add_patch(plt.Circle(c.c, c.r, color=kind_col.get(c.kind, "#999999"), alpha=0.9, lw=0))
    for d in lay.dishes:
        ax2.add_patch(plt.Circle(d.xy, d.r, fc="white", ec="k", lw=0.6))
    for k, p in list(table_poses().items()) + [("D", dishwasher_pose())]:
        ax2.add_patch(plt.Polygon(RB.footprint_points(p)[:, :][[0, 15, 31, 47][:4]] if False else _rect(p), fill=False,
                                  ec=SLOTS[0], lw=1.2, ls="--"))
        ax2.text(p[0], p[1], k, ha="center", va="center", color="#191919", fontsize=9, weight="bold")
    S = rack_slots()
    ax2.plot(S[:, 0], S[:, 1], "s", ms=5, mfc="none", mec="g")
    from qhome.agents import POI
    for k, v in POI.items():
        ax2.plot(*v, "x", color=SLOTS[7], ms=4)
    fig.text(0.765, 0.035, "x = places people walk to   dashed = candidate parking poses (E, N, S, W, D = dishwasher)   "
             "squares = rack slots", fontsize=7, ha="center", color="#666666")
    ax2.set_xlim(0, 8); ax2.set_ylim(0, 6); ax2.set_aspect("equal")
    ax2.set_title("Layout 4 (top view, m)", fontsize=9)
    fig.savefig(FIG / "fig1_scene.png", dpi=150)
    plt.close(fig)


def _rect(p):
    from qhome.scene import BASE_HALF
    c, s = np.cos(p[2]), np.sin(p[2])
    return [p[:2] + np.array([c * a * BASE_HALF[0] - s * b * BASE_HALF[1], s * a * BASE_HALF[0] + c * b * BASE_HALF[1]])
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def load_e1():
    rows = []
    for f in glob.glob(str(RES / "e1" / "*.json")):
        rows.append(json.load(open(f)))
    return rows


def fig_e1(rows):
    if not rows:
        return
    cfgs = [c for c in ["B", "N", "P", "Q1", "Q2", "F", "R"] if any(r["config"] == c and r["step_hz"] == 50 for r in rows)]
    sel = lambda c, hz=50: [r for r in rows if r["config"] == c and r["step_hz"] == hz]
    fig, axs = plt.subplots(1, 5, figsize=(15, 3.2))
    def bar(ax, f, title, ylab=""):
        vals = [np.mean([f(r) for r in sel(c)]) for c in cfgs]
        err = [np.std([f(r) for r in sel(c)]) / max(np.sqrt(len(sel(c))), 1) for c in cfgs]
        ax.bar(cfgs, vals, yerr=err, color=[C[c] for c in cfgs], capsize=2)
        ax.set_title(title); ax.set_ylabel(ylab)
    bar(axs[0], lambda r: r["dishes_done"] / r["n_dishes"], "dishes in the rack (fraction)")
    bar(axs[1], lambda r: r["cycle_time"] / max(r["dishes_done"], 1), "time per placed dish", "s")
    bar(axs[2], lambda r: r["collisions_robot_moving"], "contacts with robot moving", "count / run")
    bar(axs[3], lambda r: r["stop_time"], "SSM stop time", "s / run")
    bar(axs[4], lambda r: 1000 * (r.get("tcp_err_acc_rms") or 0), "TCP error during base accel.", "mm (RMS)")
    fig.tight_layout(); fig.savefig(FIG / "fig6_e1_full_task.png", dpi=150); plt.close(fig)
    # rate study
    hz = sorted({r["step_hz"] for r in rows if r["config"] == "F"}, reverse=True)
    if len(hz) > 1:
        fig, axs = plt.subplots(1, 4, figsize=(12, 3))
        lab = [f"{int(h)} Hz" for h in hz]
        for ax, f, t in zip(axs, [lambda r: r["dishes_done"] / r["n_dishes"], lambda r: r["cycle_time"] / max(r["dishes_done"], 1),
                                  lambda r: r["stop_time"],
                                  lambda r: 1000 * (r.get("tcp_err_acc_rms") or np.nan)],
                            ["dishes in rack (fraction)", "s per placed dish", "SSM stop time (s per run)", "TCP err. during base accel. (mm)"]):
            v = [np.nanmean([f(r) for r in sel("F", h)]) for h in hz]
            ax.bar(lab, v, color=SEQ[:len(hz)], edgecolor="white", linewidth=2)
            ax.set_title(t)
        fig.suptitle("Full system F at three decision rates (torque loop 500 Hz in every case)")
        fig.tight_layout(); fig.savefig(FIG / "fig8_rate_study.png", dpi=150); plt.close(fig)


def fig_e2():
    files = sorted(glob.glob(str(RES / "e2_*.json")))
    S = {}
    for f in files:
        if f.endswith("_raw.json"):
            continue
        S.update(json.load(open(f)))
    if not S:
        return
    keys = [k for k in ["base_static", "arm_pick", "carry", "arm_random"] if k in S]
    methods = ["rrtstar", "rrtc", "mpnet", "ariadne", "proposed", "ab_nobeacon", "ab_noobst", "ab_nofallback", "ab_nocorr"]
    fig, axs = plt.subplots(2, len(keys), figsize=(3.6 * len(keys), 5.6), squeeze=False)
    for j, k in enumerate(keys):
        ms = [m for m in methods if m in S[k]]
        x = np.arange(len(ms))
        axs[0, j].bar(x, [S[k][m]["success"] for m in ms], color=SEQ[0], label="with fallback")
        axs[0, j].bar(x, [S[k][m]["learned_only"] for m in ms], color=SEQ[2], width=0.5, label="planner alone")
        axs[0, j].set_xticks(x); axs[0, j].set_xticklabels(ms, rotation=60, fontsize=7); axs[0, j].set_title(k)
        axs[0, j].set_ylim(0, 1.05)
        axs[1, j].bar(x, [1000 * S[k][m]["time_median"] for m in ms], color=SLOTS[1])
        axs[1, j].set_xticks(x); axs[1, j].set_xticklabels(ms, rotation=60, fontsize=7)
        axs[1, j].set_ylabel("median planning time (ms)")
    axs[0, 0].legend(fontsize=7); axs[0, 0].set_ylabel("success")
    fig.tight_layout(); fig.savefig(FIG / "fig3_e2_planning.png", dpi=150); plt.close(fig)


def fig_e3():
    p = RES / "e3.json"
    if not p.exists():
        return
    R = json.load(open(p))
    A = R["A"]
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.3))
    labels, ratio, approx, bestopt = [], [], [], []
    for key in ("table", "rack"):
        for pp in (1, 2):
            for w in (False, True):
                rows = [next(x for x in r[key]["runs"] if x["p"] == pp and x["warm"] == w) for r in A]
                labels.append(f"{key}\np={pp}{' warm' if w else ''}")
                ratio.append(np.median([x["p_opt"] / x["p_opt_uniform"] for x in rows]))
                approx.append(np.mean([x["approx"] for x in rows]))
                bestopt.append(np.mean([x["best_is_opt"] for x in rows]))
    ik = [x for r in A for x in r["ik"]]
    for pp in (1, 2):
        rows = [x["runs"][pp - 1] for x in ik]
        labels.append(f"IK\np={pp}")
        ratio.append(np.median([x["p_opt"] / x["p_opt_uniform"] for x in rows]))
        approx.append(np.mean([x["approx"] for x in rows]))
        bestopt.append(np.mean([x["best_is_opt"] for x in rows]))
    x = np.arange(len(labels))
    axs[0].bar(x, ratio, color=SLOTS[0]); axs[0].set_yscale("log"); axs[0].set_title("P(optimum) / uniform (median)")
    axs[1].bar(x, approx, color=SLOTS[0]); axs[1].set_title("approximation ratio"); axs[1].set_ylim(0, 1)
    axs[2].bar(x, bestopt, color=SLOTS[0]); axs[2].set_title("best of 1,024 samples = optimum"); axs[2].set_ylim(0, 1.05)
    for ax in axs[:3]:
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=6)
    B = R["B"]
    ks = ["penalty_p1", "penalty_p2", "xy_p1", "xy_p2"]
    axs[3].bar(["X + penalty\np=1", "X + penalty\np=2", "XY mixer\np=1", "XY mixer\np=2"], [np.mean([b[k]["p_feasible"] for b in B]) for k in ks], color=[SLOTS[1], SLOTS[1], SLOTS[0], SLOTS[0]])
    axs[3].set_title("feasible probability mass (16 qubits)"); axs[3].tick_params(axis="x", labelsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fig4_e3_qaoa.png", dpi=150); plt.close(fig)


def fig_e4():
    p = RES / "carry_test.json"
    if not p.exists():
        return
    R = json.load(open(p))
    ctrls = [c for c in ["sl", "model", "rbf", "qk", "qk_fb", "qk_nogate", "qk_noacc"] if any(r["controller"] == c for r in R)]
    names = {"sl": "Slotine-Li", "model": "+ model FF", "rbf": "+ RBF GP", "qk": "+ QK GP", "qk_fb": "+ QK GP\n(meas. inputs)",
             "qk_nogate": "+ QK GP\n(no gate)", "qk_noacc": "+ QK GP\n(no base acc.)"}
    rates = sorted({r["step_hz"] for r in R}, reverse=True)
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
    w = 0.8 / len(rates)
    for i, hz in enumerate(rates):
        v = [np.mean([1000 * r["tcp_acc_rms"] for r in R if r["controller"] == c and r["step_hz"] == hz]) if any(
            r["controller"] == c and r["step_hz"] == hz for r in R) else np.nan for c in ctrls]
        axs[0].bar(np.arange(len(ctrls)) + i * w, v, w, label=f"{int(hz)} Hz", color=SEQ[i], edgecolor="white", linewidth=1)
        v2 = [np.mean([r["tilt_max"] for r in R if r["controller"] == c and r["step_hz"] == hz]) if any(
            r["controller"] == c and r["step_hz"] == hz for r in R) else np.nan for c in ctrls]
        axs[1].bar(np.arange(len(ctrls)) + i * w, v2, w, label=f"{int(hz)} Hz", color=SEQ[i], edgecolor="white", linewidth=1)
    for ax, t in zip(axs, ["TCP error during base acceleration (mm RMS)", "peak dish tilt (deg)"]):
        ax.set_xticks(np.arange(len(ctrls)) + 0.4 - w / 2); ax.set_xticklabels([names[c] for c in ctrls], fontsize=7)
        ax.set_title(t); ax.legend(fontsize=7, title="decision rate", title_fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "fig5_e4_residual.png", dpi=150); plt.close(fig)


def fig_e5():
    p = RES / "e5.json"
    if not p.exists():
        return
    R = json.load(open(p))
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    for k, v in R.items():
        if k == "fixed":
            continue
        axs[0].plot(np.convolve(v["curve"], np.ones(5) / 5, mode="valid"), color=SLOTS[0] if k.startswith("vqc") else SLOTS[1],
                    label=k, alpha=0.8)
    axs[0].axhline(R["fixed"]["cost"], color="k", ls="--", label="fixed impedance")
    axs[0].set_xlabel("iteration"); axs[0].set_ylabel("insertion cost"); axs[0].legend(fontsize=6)
    ks = ["fixed"] + [k for k in R if k != "fixed"]
    axs[1].bar(ks, [R[k]["cost"] if k == "fixed" else R[k]["eval"]["cost"] for k in ks],
               color=["#666666"] + [SLOTS[0] if k.startswith("vqc") else SLOTS[1] for k in ks[1:]])
    axs[1].set_title("held-out cost (400 insertions)"); axs[1].tick_params(axis="x", rotation=45, labelsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fig7_e5_impedance.png", dpi=150); plt.close(fig)


def fig_e6():
    """E6: the QPU run of main.py (results/hardware_qpu.json), no IBM access needed."""
    p = RES / "hardware_qpu.json"
    if not p.exists():
        return
    R = json.load(open(p))
    W, QPU_C = R["workloads"], dict(zip(("ibm_kingston", "ibm_fez", "ibm_marrakesh"), SLOTS[:3]))
    GRAY = "#9c9c9c"
    fig, axs = plt.subplots(2, 3, figsize=(15, 7.4))

    # (a) P(optimum) relative to uniform sampling: ideal circuit vs hardware, p = 1 and p = 2
    keys = [k for k in ("table", "table_p2", "rack", "ik", "ik_p2") if k in W]
    lab = [f"{k.split('_')[0]}\np={W[k]['p']}\n{W[k]['two_qubit_mean']:.0f} CZ" for k in keys]
    x, w = np.arange(len(keys)), 0.38
    ideal = [W[k]["p_opt_ideal"] / W[k]["p_opt_uniform"] for k in keys]
    hw = [W[k]["p_opt"] / W[k]["p_opt_uniform"] for k in keys]
    ax = axs[0, 0]
    ax.bar(x - w / 2, ideal, w, color=GRAY, label="ideal circuit", edgecolor="white", linewidth=1)
    ax.bar(x + w / 2, hw, w, color=SLOTS[0], label="QPU", edgecolor="white", linewidth=1)
    for xi, v in zip(x, hw):
        ax.text(xi + w / 2, v * 1.08, f"{v:.1f}x", ha="center", va="bottom", fontsize=7, color="#191919")
    ax.axhline(1, color="#191919", lw=0.8, ls="--"); ax.text(keys.index("rack") + w / 2 if "rack" in keys else 0, 1.05, "uniform", fontsize=7, ha="center", va="bottom")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=7)
    ax.set_title("P(optimum) / uniform sampling"); ax.legend(fontsize=7, frameon=False, loc="upper left")

    # (b) P(feasible) on the QPU, p = 1 vs p = 2 (noise leaves the one-hot subspace)
    ax = axs[0, 1]
    pf = [W[k]["p_feasible"] for k in keys]
    ax.bar(x, pf, 0.6, color=[SLOTS[0] if W[k]["p"] == 1 else SLOTS[1] for k in keys], edgecolor="white", linewidth=1)
    for xi, v in zip(x, pf):
        ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=7); ax.set_ylim(0, 1)
    ax.set_title("feasible probability mass on the QPU")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=SLOTS[0]), plt.Rectangle((0, 0), 1, 1, color=SLOTS[1])],
              labels=["p = 1", "p = 2"], fontsize=7, frameon=False)

    # (c) QPU choice: predicted ESP (marker) vs measured P(feasible) (bar), 3 instances per QPU
    ax = axs[0, 2]
    fams = [f for f in ("table", "rack", "ik") if f in R["cross_qpu"]]
    qs = list(R["cross_qpu"][fams[0]]["per_qpu"])
    w3 = 0.8 / len(qs)
    for i, q in enumerate(qs):
        xs = np.arange(len(fams)) + (i - (len(qs) - 1) / 2) * w3
        pq = [R["cross_qpu"][f]["per_qpu"][q] for f in fams]
        ax.bar(xs, [d["p_feasible"] for d in pq], w3, color=QPU_C.get(q, SLOTS[i]), label=q, edgecolor="white", linewidth=1)
        ax.scatter(xs, [d["esp"] for d in pq], s=36, marker="D", facecolor="white", edgecolor="#191919", linewidth=1,
                   zorder=3, label="predicted ESP" if i == 0 else None)
    ax.set_xticks(np.arange(len(fams)))
    ax.set_xticklabels([f"{f}\n" + ("same order" if R["cross_qpu"][f]["same_order"] else "order differs") for f in fams], fontsize=7)
    ax.set_ylim(0, 1); ax.set_title("QPU choice: measured P(feasible) vs predicted ESP")
    ax.legend(fontsize=7, frameon=False, ncol=2)

    # (d) the plan the robot takes: lowest-cost QPU sample vs the classical baseline (optimal of 6 layouts)
    ax = axs[1, 0]
    D = R["decisions"]
    fams = [f for f in ("table", "rack", "ik") if f in D]
    x = np.arange(len(fams))
    n = [D[f]["summary"]["instances"] for f in fams]
    qo = [D[f]["summary"]["qpu_optimal"] for f in fams]
    bo = [D[f]["summary"]["baseline_optimal"] for f in fams]
    ax.bar(x - w / 2, bo, w, color=GRAY, label="classical baseline", edgecolor="white", linewidth=1)
    ax.bar(x + w / 2, qo, w, color=SLOTS[0], label="best QPU sample", edgecolor="white", linewidth=1)
    for xi, a, b in zip(x, bo, qo):
        ax.text(xi - w / 2, a + 0.1, str(a), ha="center", va="bottom", fontsize=7)
        ax.text(xi + w / 2, b + 0.1, str(b), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels([f"{f}\n(vs {D[f]['summary']['baseline']})" for f in fams], fontsize=7)
    ax.set_ylim(0, max(n) + 2.2); ax.set_ylabel("layouts with the optimal plan")
    ax.set_title(f"decision quality ({max(n)} layouts each)"); ax.legend(fontsize=7, frameon=False, loc="upper left")

    # (e) quantum kernel: hardware estimate vs exact value
    ax = axs[1, 1]
    K = W["kernel"]
    P = np.array(K["pairs"])
    lim = max(P.max() * 1.08, 1e-3)
    ax.plot([0, lim], [0, lim], color="#191919", lw=0.8, ls="--", label="exact")
    ax.scatter(P[:, 0], P[:, 1], s=22, color=SLOTS[0], edgecolor="white", linewidth=0.8,
               label=f"QPU raw (MAE {K['kernel_mae']:.4f}, r {K['corr']:.3f})", zorder=3)
    if P.shape[1] > 2 and K.get("mitigated"):
        m = K["mitigated"]
        ax.scatter(P[:, 0], P[:, 2], s=22, marker="s", color=SLOTS[1], edgecolor="white", linewidth=0.8,
                   label=f"readout-mitigated (MAE {m['kernel_mae']:.4f}, r {m['corr']:.3f})", zorder=3)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_xlabel("exact kernel value"); ax.set_ylabel("QPU estimate")
    ax.set_title(f"ZZ kernel on {K['qpu']} ({len(P)} pairs, {K['qubits']} qubits)"); ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.grid(True, axis="both")

    # (f) decision rate: QPU seconds per call against the decision-step budgets
    ax = axs[1, 2]
    rows = R["decision_rates"]["per_workload"]
    ks = [k for k in ("table", "rack", "ik", "kernel") if k in rows]
    y = np.arange(len(ks))
    sec = [rows[k]["seconds_per_call"] for k in ks]
    ax.barh(y, sec, 0.55, color=SLOTS[0], label="QPU time per call", edgecolor="white", linewidth=1)
    wall = [(i, rows[k]["wall_s_per_call"]) for i, k in enumerate(ks) if rows[k].get("wall_s_per_call")]
    if wall:
        ax.scatter([v for _, v in wall], [i for i, _ in wall], marker="D", s=36, facecolor="white", edgecolor="#191919",
                   zorder=3, label="IK wall clock (queue incl.)")
    for hz, ls in zip((100, 50, 25), (":", "--", "-.")):
        ax.axvline(1 / hz, color="#191919", lw=0.8, ls=ls)
        ax.text(1 / hz * 0.93, -0.95, f"{hz} Hz", fontsize=6.5, ha="right", va="top", rotation=90)
    for yi, v in zip(y, sec):
        ax.text(v * 1.1, yi, f"{v:.2f} s", va="center", fontsize=7)
    ax.set_xscale("log"); ax.set_xlim(5e-3, 100)
    ax.set_yticks(y); ax.set_yticklabels([f"{k}\n{rows[k]['circuits']}x{rows[k]['shots']}" for k in ks], fontsize=7)
    ax.set_ylim(len(ks) - 0.5, -1.0); ax.grid(True, axis="x"); ax.grid(False, axis="y"); ax.set_xlabel("seconds per decision (log)")
    ax.set_title("decision rate: no QPU call fits a 10-40 ms step"); ax.legend(fontsize=7, frameon=False, loc="upper right")

    fig.suptitle(f"E6 on IBM Heron QPUs ({R['created'][:10]}, {R['shots']} shots, {R.get('qpu_seconds_used', 0):.0f} QPU-s used)",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "fig9_e6_hardware.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["scene", "e1", "e2", "e3", "e4", "e5", "e6"]
    if "scene" in which:
        fig_scene()
    if "e1" in which:
        fig_e1(load_e1())
    if "e2" in which:
        fig_e2()
    if "e3" in which:
        fig_e3()
    if "e4" in which:
        fig_e4()
    if "e5" in which:
        fig_e5()
    if "e6" in which:
        fig_e6()
    print("figures written to", FIG)
