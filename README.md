# Clearing a dining table into a dishwasher with a mobile UR5e among people and pets

**Learned-manifold motion planning, QAOA task and IK selection, and a quantum-kernel residual
model for carrying, at a decision rate quantum hardware can live with.**
ECE 276C final project (Prof. Michael Yip), Aaron Huang.

**Presentation video:** [youtu.be/JBO17fPlZsg](https://youtu.be/JBO17fPlZsg) (2 min 50 s, narrated) ·
**Paper:** [`paper.pdf`](../paper.pdf)

[![Presentation video on YouTube](https://img.youtube.com/vi/JBO17fPlZsg/hqdefault.jpg)](https://youtu.be/JBO17fPlZsg)

This repository implements the November 17, 2026 proposal *"Learned-Manifold Motion Planning
and Quantum Optimization for a Mobile Manipulator Clearing a Dining Table into a Dishwasher"*
with three requested changes:

| # | Change | What it became in the system |
|---|---|---|
| 1 | Grab dishes and bowls **one at a time**, never several | The tray and stacking are gone. The robot picks exactly one dish by its rim, lifts it, tucks the arm over its own deck with the dish level, drives to the dishwasher, sets that dish into its rack slot and drives back. The task-plan QUBOs were re-derived for one dish per trip (Section 3). |
| 2 | A **realistic home** with fixed and moving obstacles, **people and pets**, to show human-robot and pet-robot interaction | An 8 x 6 m open-plan dining room + kitchen + living corner with about 50 fixed objects (furniture, counters, appliances, the dishwasher rack) and random floor clutter; a walking adult, a seated diner whose hand reaches across the table, a person at the sink sliding a bottle along the counter, a child (hard layouts), a dog that follows the robot when it carries food and begs at it, a cat that dashes around and jumps onto the table, and a robot vacuum. The robot uses class-aware speed-and-separation monitoring, social planning margins, occupied-pose detection, waiting, yielding and deferral (Section 2). |
| 3 | Quantum computers cannot run a **100 Hz** step: use **50 Hz**, or **25 Hz** if needed | The decision loop (base command, arm reference, residual feed-forward, safety scaling) runs at 50 Hz by default and is also run at 25 Hz and 100 Hz; the joint torque loop stays a classical 500 Hz loop. The reaction time in the safety layer includes one decision step, so a slower rate costs separation distance. Measured on IBM Heron r2 (E6): the fastest QPU call takes 1.05 s, 26x a 25 Hz step, so the quantum parts stay off the 20-40 ms path (Section 5). |

Everything runs in simulation: PyBullet (500 Hz physics), NumPy/SciPy/PyTorch, Qiskit for the
circuits. QAOA and the quantum kernel are simulated exactly (state vectors); [`main.py`](main.py) builds,
checks and transpiles the same circuits for IBM Heron and can run them on a noise model or on an
IBM Quantum account.

**Course requirements and lectures.** The project follows the ECE 276C project description:
the output is a control action (base velocity and arm torque commands), every improvement is
compared against a baseline taught in class, and the deliverables are the 4-page IEEE paper
([`paper.pdf`](../paper.pdf)), the 2-3 minute narrated video ([on YouTube](https://youtu.be/JBO17fPlZsg)) and this code. The table maps each
component to the lecture it builds on; the notation in the paper and below follows the slides.

| component | baseline (from class) | lecture | improvement tested here |
|---|---|---|---|
| arm and base paths | RRT\* and RRT-Connect; on the level-dish constraint, projection `dq <- J_F(q)^+ F(q)` (Berenson CBiRRT style) | 11, 12 | learned-manifold planner (score network + annealed Tweedie correction, beacons, RRT-Connect repair) |
| neural planning | MPNet with beacon states and hybrid replanning | 12 | (same as above) |
| carrying controller | Slotine-Li adaptive control: `qd_ref = qd_des + Lambda (q_des - q)`, `qdd_ref = qdd_des + Lambda (qd_des - qd)`, `tau = Y(q, qd, qd_ref, qdd_ref) theta_hat + K_d (qd_ref - qd)`, `theta_hat_dot = Gamma Y^T (qd_ref - qd)`, with the payload mass as the adapted parameter | 13 | GP residual feed-forward with a quantum (ZZ-fidelity) or RBF kernel, `mu = K_*^T (K + sigma^2 I)^-1 y`, gated by the predictive variance | 
| GP / model learning | GP regression, offline vs online model learning | 14, 15 | quantum feature-map kernel; residual targets from carrying data |
| placing | stiffness / impedance control `tau = J^T F + G(q)`, `F = K_x (x_ref - x) - D x_dot` | 6 | integral action and bumpless transfer; VQC-scheduled gains (E5, secondary) |
| base motion | MPC on the path | 9 | (baseline used as is) |
| picking | position-based servoing to the measured rim point | 7 | (baseline used as is) |
| arm IK | analytic UR5e IK, nearest solution to the current configuration | 2, 3 | IK selection over the whole chain as a QUBO, solved with XY-mixer QAOA |
| task plan | greedy assignment | - | facility-location and slot-order QUBOs, XY-mixer QAOA |

**Deliverables.**

| file | what it is |
|---|---|
| [`paper.pdf`](../paper.pdf) (one folder up, next to this repository) | 4-page IEEE conference paper (IEEEtran): introduction and background, baseline and new methods, results (including the IBM hardware run), discussion and next steps (quantum multi-agent control for robot teams), references |
| [presentation video on YouTube](https://youtu.be/JBO17fPlZsg) | 2 min 50 s narrated video (1280x720): task, baseline methods, the three improvements with their equations, the rate change, the comparison results, the IBM hardware results and the next step |
| [`figures/fig9_e6_hardware.png`](figures/fig9_e6_hardware.png), [`figures/circuits/`](figures/circuits/) | the IBM hardware study (E6) and pictures of every circuit: block overview, every gate, and what the QPU ran |
| [`figures/video_F_L1_s1_50Hz.mp4`](figures/video_F_L1_s1_50Hz.mp4) | one complete recorded run (configuration F, layout 1, 50 Hz) at 4x speed with a status overlay and a top-view map |

The narration is Aaron's voice cloned from a 10 s slice of a 43 s recording with Kyutai Pocket TTS
(best of up to 6 takes per sentence, chosen by a Whisper transcript).

---

## 1. Results at a glance

| question | answer from this work |
|---|---|
| Does the full system clear a table one dish at a time in a busy home? | Partly. At 50 Hz, 73 % of the dishes reached the rack over 7 configurations x 3 layouts (61 of 84; B, P and Q2 placed 10 of 12, the full system F 9 of 12), and none was placed outside its slot (mean error 1.0 cm), but only 8 of 21 runs cleared all four dishes within 600 s. The losses come from routes blocked by people in a crowded home and from IK chains with no level carry path, not from placing. |
| Is it safe around people and pets? | The base never touched anyone while moving (0 in 27 runs). The arm touched the child, the cat or the seated diner's hand 5 times, at 0.06-0.38 m/s at the tool. The other 39 contacts were people or pets walking into a robot that had already stopped. |
| What does slowing the decision step to 50 / 25 Hz cost? | In the full task, nothing measurable within the noise of 3 layouts (F placed 9 of 12 dishes at 100, 50 and 25 Hz, with the same tracking error). The real costs are wider safety margins (+7 cm of separation for an adult at 0.6 m/s going from 100 to 25 Hz) and a constraint on how learned models may be wired in (E4). |
| Can a QPU run inside that loop at 50 or 25 Hz? | No. Measured on IBM Heron r2, the fastest call (1 circuit x 1,024 shots) takes 1.05 s of QPU time, 26x a 25 Hz step; an IK decision in closed loop came back in 7-22 s. Once-per-dish (IK QAOA) and once-per-layout (task plan) calls fit. |
| Does QAOA improve the task plan? | On the rack side, yes against greedy: greedy is 44 % above the optimum, the best of 1,024 QAOA samples is within 0.4 % (exact solvers are still instantaneous at this size). On the table side greedy is already within 0.6 %. |
| Does QAOA improve IK selection? | QAOA finds the optimum of the IK QUBO in 95 % of dishes at p = 2, and that optimum has 40 % fewer wrist/elbow branch changes than nearest-IK. In the full task, however, the QUBO chains more often had no level carry path, and the nearest-IK configurations placed more dishes (E1). |
| Does the quantum-kernel residual help while carrying? | -30 to -35 % TCP error during base acceleration at every rate, the same as an RBF kernel; a rigid-body feed-forward of the measured base acceleration does better (-47 to -54 %). The GP must be fed from the reference, not the measured state, or its benefit collapses at 50 Hz. |
| Is the learned-manifold planner better? | For the free arm: as reliable as RRT-Connect, as fast (7-9 ms), 60x faster than RRT*. For the 3-DOF base: no. On the level-dish manifold every planner struggles; MPNet with its fallback did best. |
| Does it run on hardware? | Yes (E6, three IBM Heron r2 QPUs, Dec 7 2026, 110 QPU-seconds). Noise leaves 21-51 % of QAOA samples feasible, but among the feasible samples the optimum is 79-98 % as over-represented as with the ideal circuit, and the lowest-cost sample was optimal on all 18 instances (greedy slots: 0 of 6, nearest IK: 1 of 6). The deepest circuit (rack, 314 two-qubit gates) samples the optimum less often than uniform random sampling, and p = 2 does not pay. The 8-qubit kernel correlates at r = 0.994 with its exact value but shrinks large entries by about 25 %. |

---

## 2. The home, the people and the pets

![scene](figures/fig1_scene.png)

A 2.5-minute video of the full system at 50 Hz (layout 1, 4x speed, with a heads-up display of
the stage, the closest person and pet, and a top-down map) is in
[`figures/video_F_L1_s1_50Hz.mp4`](figures/video_F_L1_s1_50Hz.mp4). In that run the robot placed 3 of 4 dishes in 600 s; it
shows the dog following the robot while it carries food (it came within 0.21 m), the seated
diner, the robot vacuum bumping into the stopped robot, a deep bowl tilting against the rack
on the way in, and two minutes of waiting for a blocked route.

### 2.1 Scene ([`qhome/scene.py`](qhome/scene.py))

* **Room** 8 x 6 m, walls, hallway opening. **Dining area**: a 1.6 x 0.9 m table (top at 0.75 m)
  with six chairs whose positions are randomized per layout (pushed in, pulled out, rotated).
  **Kitchen** along the north and east walls: counters, upper cabinets, sink with faucet,
  fridge, an island, and the dishwasher with its door open and a pulled-out lower rack.
  **Living corner**: sofa, coffee table, TV stand. A trash bin, a plant, the robot's charging dock.
* **Clutter** at random free floor spots per layout: backpack, toy box, shoes.
* **Dishes**: bowl, cup, flat plate, deep bowl, with randomized mass (0.2-1.2 kg), position and
  liquid fill (slosh). The rack has six slots (2 rows x 3 columns, five large and one small)
  separated by low pegs; dishes lie flat.
* `make_layout(seed, n_dishes, difficulty)` gives reproducible layouts. Layouts 0-199 are for
  development and training, 200+ are held out (E2).

### 2.2 Agents ([`qhome/agents.py`](qhome/agents.py))

All agents plan on an occupancy grid with A* and move with bounded acceleration. People and the
vacuum walk around a slow or stopped robot; they do not anticipate a fast one, so the robot's
safety layer has to handle that case.

| agent | behaviour | what it tests |
|---|---|---|
| walking adult | walks between kitchen, hallway, sofa, window and so on at 0.5-1.2 m/s, pauses 4-25 s at each stop | crossing traffic, a person standing in a corridor or at a parking pose |
| seated diner | sits at one of the chairs (that pose is then occupied) and every few seconds reaches a hand across the table | arm-human proximity, pick deferral, the arm SSM |
| person at the sink | slides a bottle along the counter next to the dishwasher, then leaves | moving obstacle in the arm's workspace at the rack |
| child (hard layouts) | runs at up to 2 m/s, changes direction every 3-8 s | fast, erratic human; larger margins |
| dog | rests, wanders, **follows the robot when it carries food and begs next to it** | a pet that is attracted to the robot |
| cat | sleeps, dashes at up to 3 m/s, **jumps onto the table** | unpredictable pet in the base and arm workspace |
| robot vacuum | cleans in sweeps, returns to charge | a low, slow moving obstacle |

The robot observes agents through a tracker with position noise and a constant-velocity
prediction whose uncertainty grows fastest for pets and children.

### 2.3 Interaction layer ([`qhome/safety.py`](qhome/safety.py), [`qhome/executive.py`](qhome/executive.py))

* **Speed and separation monitoring (ISO/TS 15066 style).** The allowed speed solves
  `d - C - Z = v_h (T_r + T_s) + v_r T_r + v_r^2 / (2 a_brake)` for every agent, with a
  class-dependent intrusion margin C (adult 0.10 m, child, dog and cat 0.20 m) and the agent
  speed `v_h` = its tracked closing speed + 0.5 m/s, capped at the class bound (adult 1.6,
  child and dog 2.0, cat 3.0 m/s). It is directional: an agent behind the robot's direction
  of motion does not slow it. The base brakes at 0.7 m/s^2 when it carries a dish (1.0 otherwise).
  The arm has the same check against hands, the cat and the bottle.
* **Reaction time includes one decision step**: `T_r = 0.10 s tracking + 1/f_step + 0.01 s`.
  Going from 100 to 25 Hz adds 30 ms, and the separation needed for a given speed grows
  accordingly. This is the safety price of a slower loop.
* **Planning margins** (people 0.22-0.35 m, pets 0.25-0.30 m, vacuum 0.08 m) equal the SSM
  protective distance at crawl speed, so planned paths do not pass closer than the safety layer
  lets the robot move.
* **Behaviours.** A parking pose with a person within 0.35 m is unusable: the robot picks
  the next pose for that dish, or defers the dish and comes back later. When the route is
  blocked it waits and replans; after 6 s blocked it replans with tighter (body-only) margins
  ("squeeze"). It never puts a dish down in the middle of the room unless it has to give up
  (three blocked attempts). Pets do not block poses (they move on), but they slow the robot.
* **Metrics.** Exact robot-agent distances (base rectangle, arm capsules, held dish), contacts
  split into "robot moving" and "agent walked into a stopped robot", per-class minimum
  separation, intrusion time, stops.

---

## 3. One dish per trip: task plan and QUBOs ([`qhome/taskplan.py`](qhome/taskplan.py), [`qhome/iksel.py`](qhome/iksel.py), [`qhome/qaoa_xy.py`](qhome/qaoa_xy.py))

With one dish per trip, the tray capacity constraints of the proposal disappear, and the problem
splits into two small assignment problems:

* **Table side (uncapacitated facility location).** `x_dk = 1` if dish d is picked from parking
  pose k (E, N, S, W), `z_k = 1` if pose k is used at all. Cost = arm effort `a_dk` (reach,
  manipulability) + round-trip base travel to the dishwasher `h_k` per dish + a re-parking cost
  `b_k` per pose used. One-hot per dish; `x_dk <= z_k` as a penalty. Unreachable pairs are
  removed from the variable set, and the pose of an occupied chair is excluded.
* **Rack side (slot + order assignment).** `y_ds = 1` if dish d goes to slot s. Cost =
  placement effort and slot compatibility (cups prefer the small slot) + a **blocking
  precedence** term: a dish in a front slot placed before the back slot behind it is filled
  makes that placement harder. One-hot per dish, at most one dish per slot.
* **IK selection.** Six waypoints per dish (pre-grasp, grasp, lift, carry, pre-place, place) x
  4 IK candidates, one-hot per waypoint, quadratic cost = weighted joint travel between
  consecutive waypoints + wrist-flip penalties + the **expected planning difficulty** of each
  segment (fraction of the straight joint-space edge that is in collision, plus a short
  RRT-Connect probe on the two hard segments). The candidates themselves are filtered so the
  carry pose keeps the dish over the robot's deck.

**QAOA with an XY mixer.** Each one-hot group is a W-state register mixed by XX+YY (ring)
terms, so every sample is feasible by construction. The parameters are trained with CVaR
(alpha = 0.2) from an LP-relaxation warm start. Sizes: table 16-28 qubits, rack 24-36, IK 24
([`main.py`](main.py) uses reduced instances of 16 / 18 / 12 qubits for hardware). An exact tensor
simulator in the one-hot subspace matches Qiskit `Statevector` to 1e-12 ([`tests/test_qaoa_xy.py`](tests/test_qaoa_xy.py)).

---

## 4. Planning and control

* **Planners** ([`qhome/planning.py`](qhome/planning.py), [`qhome/mpnet.py`](qhome/mpnet.py), [`qhome/learned.py`](qhome/learned.py), [`qhome/planners.py`](qhome/planners.py)):
  RRT*, RRT-Connect, MPNet (environment encoder + planning network, bidirectional, lazy
  states contraction, hybrid replanning) and the proposed **learned-manifold planner**:
  denoising score networks for the free, carrying and base spaces, an annealed Tweedie
  correction onto the valid-configuration manifold, a CP-ODE interpolant between beacons of a
  roadmap, an obstacle "push" operator for agents that appear at run time, and an RRT-Connect
  repair fallback. For the carrying arm every state is projected onto the level-dish manifold
  `z_tool = (0, 0, -1)` (full 3-vector residual, so the upside-down solution is excluded), and
  the executed reference is re-projected between nodes. All planners share the same shortcutting.
* **Base**: velocity-controlled holonomic base with a small MPC on the path, docking pre-poses
  in front of each parking pose.
* **Arm**: torque control at 500 Hz with a Slotine-Li adaptive controller (payload mass
  estimated online) and joint friction, armature and cable drag in the plant. Picking is
  visual-servo-like (Cartesian approach to the measured rim point), the dish's offset in the
  gripper is measured after the grasp, and placement aligns above the slot in joint space,
  then descends under Cartesian impedance with integral action and releases on contact.
* **Residual model** ([`qhome/control.py`](qhome/control.py), [`qhome/qml.py`](qhome/qml.py)): per-joint GP on 8 features (one
  qubit each: base acceleration x, y in the arm frame, yaw rate and acceleration, joint velocity
  and acceleration, gravity configuration, payload estimate). The quantum kernel is the
  fidelity kernel of Qiskit's ZZ feature map with ARD bandwidths and depth chosen by marginal
  likelihood; the classical reference is an ARD-RBF GP. The prediction is gated by the GP's
  variance and applied as a feed-forward torque at the decision rate.
* **Slosh**: spherical pendulum per dish with liquid, driven by the measured base
  acceleration; spill = dish tilt > 10 deg or tilt + slosh > 25 deg.

---

## 5. The decision rate and the quantum hardware

**What runs at which rate.**

| loop | rate | contents |
|---|---|---|
| physics | 500 Hz | PyBullet step |
| joint torque loop | 500 Hz | Slotine-Li law (or Cartesian impedance when placing) on the latest reference, plus the held residual feed-forward |
| **decision step** | **50 Hz** (also 25 and 100 Hz) | tracker update, speed and separation monitoring for base and arm, base MPC command, arm reference advance, residual-GP feed-forward (computed once per step and held), impedance target |
| people, pets, vacuum | 100 Hz | agent simulation (independent of the robot's rate) |
| replanning | event-driven | when the route is blocked or an agent comes near the planned path |
| QAOA task plan | once per table layout | before the robot moves |
| QAOA IK selection | once per dish | before the pick |
| quantum-kernel GP training | offline | marginal-likelihood fit on logged carrying data |

**Why 50 Hz or 25 Hz still does not put a QPU in the loop.** The bottleneck is not the circuit
(microseconds) but the job: every IBM Quantum job pays about a second of compile, load and
readout overhead even on a reserved device, and the shared Open Plan adds a queue. A 25 Hz step
is 40 ms, so no quantum call fits in it, at any of the three rates ([`scripts/latency_budget.py`](scripts/latency_budget.py), output in [`results/latency_budget.json`](results/latency_budget.json);
assumptions: 250 us repetition delay, or 50 us with a short `rep_delay`; >= 1 s job overhead on a
reserved device, >= 10 s on the shared cloud):

| quantum workload | circuits x shots per call | latency, reserved QPU | latency, shared cloud | fits a 10 / 20 / 40 ms step | fits once per dish trip (~60 s) |
|---|---|---|---|---|---|
| residual GP, exact kernel vector (6 joints x 250 support points) | 1,500 x 200 | 16-76 s | 25-85 s | no | only with a short rep delay |
| residual GP, Nystrom (16 inducing points per joint) | 96 x 200 | 2-6 s | 11-15 s | no | yes |
| VQC impedance policy | 1 x 200 | ~1.0 s | ~10 s | no | yes |
| IK-selection QAOA (per dish) | 1 x 512 | 1.0-1.1 s | ~10 s | no | yes |
| task-plan QAOA (per layout) | 2 x 1,024 | 1.1-1.5 s | 10.1-10.5 s | no | yes |

What does fit is everything that happens once per dish trip
(about 60 s) or once per layout: the IK-selection QAOA (~1 s on a reserved device, ~10 s
shared), the two task-plan circuits (~1.5 s / ~10.5 s) and a 2-qubit VQC policy. The exact
quantum-kernel vector for the residual GP would need 1,500 circuits per step (6 joints x 250
support points; 16-85 s), and even a 16-point Nyström approximation needs ~2-15 s. So the
quantum kernel is used the way it can be used today: trained offline, and evaluated at run time
by exact classical simulation of its 8-qubit state (5 ms per step for all six joints on this
machine, which fits in a 20 ms step and does not fit comfortably in a 10 ms one once the rest of
the step is added). Lowering the step rate is therefore what makes the *simulated* quantum
feed-forward and the safety layer fit in one step on a CPU; it does not make a cloud QPU fit.

**Measured on IBM Heron r2 (E6, Dec 7 2026).** The estimates above roughly hold up. QPU time is 0.77 s of
per-job overhead plus about 0.28 ms per shot, and the queue was short (1.2-1.9 s):

| quantum workload | circuits x shots per call | QPU time per call | wall clock per call | fits a 10 / 20 / 40 ms step | how often it is needed |
|---|---|---|---|---|---|
| task-plan QAOA | 1 x 1,024 | 1.05 s | - | no | once per table layout |
| IK-selection QAOA | 1 x 512 | 2.0 s | 7.4, 22.2, 9.4 s (3 calls in a row) | no | once per dish trip (~60 s) |
| residual GP, Nystrom kernel refresh | 96 x 200 | 5.4 s | - | no | every step, so it stays classical |

**What the slower step costs.** (1) Safety: the reaction time grows from 120 to 150 ms, so the
separation needed before the base may move at 0.6 m/s while carrying grows from 0.67 to
0.74 m for an adult, 0.82 to 0.90 m for a child or dog and 0.94 to 1.05 m for a cat (and more
for the arm near a hand). In a cluttered home this means more stopping and waiting. (2) Control:
the residual feed-forward is computed from a state that is up to one step old and held for the
whole step; how much that matters depends on how the GP is fed (E4 below). (3) Placement and
tracking: references advance in coarser increments; the 500 Hz torque loop hides most of this.
The measured effect of 100 / 50 / 25 Hz on the full task is in E1 and on carrying in E4.

---

## 6. Experiments

The configurations of the proposal, unchanged:

| ID | task plan | IK goal | path planner | carry controller | role |
|---|---|---|---|---|---|
| B | greedy | nearest | RRT* | Slotine-Li | all-course baseline |
| N | greedy | nearest | MPNet | Slotine-Li | neural planner |
| P | greedy | nearest | proposed | Slotine-Li | isolates the planner |
| Q1 | QAOA | QAOA | RRT* | Slotine-Li | isolates the two QUBO families |
| Q2 | greedy | nearest | RRT* | + quantum-kernel GP | isolates the controller |
| F | QAOA | QAOA | proposed | + quantum-kernel GP | full proposed system |
| R | exact | exact | proposed | + RBF GP | best classical reference |

### E1. The full task in the home ([`scripts/run_e1.py`](scripts/run_e1.py), per-run logs in [`results/e1/`](results/e1/))

Layouts 0, 1 and 3 (layout 3 is the hard one: two flat plates and the child), four dishes
each (bowl, cup, deep bowl, plate; 0.2-1.3 kg, some with liquid), all seven agents active,
600 s limit, base speed 0.6 m/s on even layouts and 0.45 m/s on odd ones. Every configuration
runs at 50 Hz; the full system F also runs at 100 and 25 Hz. One run per configuration and
layout (seed 0). Contacts are split into those while the robot (base or arm) was moving and
those where a person or pet walked into the stopped robot.

| config | runs | dishes in rack | all dishes | time per placed dish (s) | contacts (robot moving) | contacts (robot still) | min sep. people (m) | min sep. pets (m) | SSM stop time (s) | spills | peak tilt (deg) | TCP err. during base accel. (mm RMS) | place err. (cm) | wrist flips | planner fallbacks | plan time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B @ 50 Hz | 3 | 10/12 | 2/3 | 171 | 0 | 5 | -0.26 | -0.34 | 80 | 0 | 9.1 | 1.5 | 1.1 | 9 | 0/538 | 113 |
| N @ 50 Hz | 3 | 7/12 | 1/3 | 307 | 1 | 6 | -0.18 | -0.25 | 23 | 1 | 90.3 | 1.2 | 0.7 | 8 | 377/688 | 508 |
| P @ 50 Hz | 3 | 10/12 | 2/3 | 191 | 0 | 3 | -0.42 | 0.01 | 76 | 1 | 90.3 | 1.6 | 0.9 | 7 | 221/565 | 238 |
| Q1 @ 50 Hz | 3 | 6/12 | 0/3 | 189 | 1 | 3 | -0.43 | -0.20 | 15 | 3 | 13.2 | 1.6 | 1.6 | 10 | 0/503 | 123 |
| Q2 @ 50 Hz | 3 | 10/12 | 2/3 | 178 | 1 | 4 | -0.31 | -0.33 | 71 | 0 | 8.4 | 1.5 | 1.2 | 5 | 0/544 | 109 |
| F @ 50 Hz | 3 | 9/12 | 0/3 | 189 | 0 | 4 | -0.44 | 0.12 | 104 | 3 | 89.8 | 1.2 | 1.1 | 12 | 325/667 | 266 |
| R @ 50 Hz | 3 | 9/12 | 1/3 | 204 | 0 | 3 | -0.11 | -0.13 | 93 | 4 | 90.2 | 1.6 | 0.8 | 9 | 380/767 | 270 |
| F @ 100 Hz | 3 | 9/12 | 1/3 | 190 | 1 | 5 | -0.43 | -0.04 | 74 | 3 | 89.8 | 1.2 | 1.0 | 12 | 267/466 | 163 |
| F @ 25 Hz | 3 | 9/12 | 1/3 | 178 | 1 | 6 | -0.35 | -0.13 | 89 | 3 | 90.4 | 1.2 | 1.0 | 7 | 230/595 | 142 |

("Time per placed dish" divides the episode time by the dishes placed, at least 1, so MPNet's empty run on layout 1 counts 600 s.)

Dishes in the rack per run (of 4) and cycle time (s; 600 = time limit reached):

| config | layout 0 | layout 1 | layout 3 (hard) |
|---|---|---|---|
| B @ 50 Hz | 4 (368 s) | 2 (600 s) | 4 (486 s) |
| N @ 50 Hz | 4 (489 s) | 0 (600 s) | 3 (595 s) |
| P @ 50 Hz | 4 (600 s) | 2 (600 s) | 4 (487 s) |
| Q1 @ 50 Hz | 2 (363 s) | 2 (337 s) | 2 (435 s) |
| Q2 @ 50 Hz | 4 (377 s) | 2 (600 s) | 4 (563 s) |
| F @ 50 Hz | 3 (528 s) | 3 (575 s) | 3 (600 s) |
| R @ 50 Hz | 4 (518 s) | 2 (600 s) | 3 (551 s) |
| F @ 100 Hz | 3 (481 s) | 2 (600 s) | 4 (438 s) |
| F @ 25 Hz | 3 (376 s) | 2 (558 s) | 4 (521 s) |

Events counted from the full logs:

| event | B @ 50 Hz | N @ 50 Hz | P @ 50 Hz | Q1 @ 50 Hz | Q2 @ 50 Hz | F @ 50 Hz | R @ 50 Hz | F @ 100 Hz | F @ 25 Hz |
|---|---|---|---|---|---|---|---|---|---|
| dishes not in the rack at the end | 2 | 5 | 2 | 6 | 2 | 3 | 3 | 3 | 3 |
| base route blocked, robot waited (10 s each) | 1 | 12 | 10 | 7 | 4 | 4 | 9 | 3 | 7 |
| navigation attempt failed | 11 | 24 | 13 | 15 | 10 | 15 | 16 | 12 | 11 |
| no level carry path: dish set back down | 1 | 1 | 3 | 6 | 1 | 3 | 3 | 2 | 3 |
| dish tilted > 10 deg (spill flag) | 0 | 1 | 1 | 3 | 0 | 3 | 4 | 3 | 3 |
| placed outside its slot | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| parking pose occupied by a person: re-parked | 0 | 8 | 1 | 1 | 1 | 5 | 8 | 5 | 1 |
| dish deferred (all poses occupied) | 1 | 3 | 2 | 1 | 4 | 1 | 0 | 0 | 0 |
| arm path failed, other IK solution tried | 7 | 6 | 12 | 10 | 11 | 10 | 12 | 4 | 10 |
| base touched furniture | 0 | 55 | 5 | 0 | 0 | 0 | 2 | 25 | 6 |
| contact with a person or pet | 5 | 7 | 3 | 4 | 5 | 4 | 3 | 6 | 7 |

**Human-robot and pet-robot interaction**, pooled over all runs at each rate:

| rate | runs | min sep. adult (m) | min sep. adult_seated (m) | min sep. child (m) | min sep. dog (m) | min sep. cat (m) | min sep. vacuum (m) | time near people (s/run) | time near pets (s/run) | SSM stop time (s/run) | contacts, robot moving | contacts, agent into stopped robot |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 Hz | 3 | 0.00 | 0.35 | -0.43 | 0.11 | -0.04 | -0.00 | 76 | 132 | 74 | 1 | 5 |
| 50 Hz | 21 | -0.18 | -0.09 | -0.44 | 0.13 | -0.34 | -0.00 | 82 | 94 | 66 | 3 | 28 |
| 25 Hz | 3 | 0.05 | 0.00 | -0.35 | 0.21 | -0.13 | 0.04 | 93 | 78 | 89 | 1 | 6 |

![E1](figures/fig6_e1_full_task.png)
![rate study](figures/fig8_rate_study.png)

What E1 shows (27 runs; read differences of one or two dishes as noise):

* **73 % of the dishes reached the rack at 50 Hz (61 of 84), none outside its slot**, with
  a mean placement error of 1.0 cm (max 3.1 cm). The best configurations placed 10 of 12
  (B, P, Q2), the full system F 9 of 12, the exact-solver reference R 9, MPNet (N) 7 and Q1 6.
  Layout 1 was the hardest for everyone: most configurations ran out of time there while
  waiting for a corridor between the kitchen and the table to clear.
* **The IK-selection QUBO made the full task worse, not better.** Configurations that pick
  the IK chain with the QUBO (Q1 and F with QAOA, R exact) set a lifted dish back down more
  often because the chosen carry pose had no level path from the grasp (3-6 times vs 1-3 for
  nearest-IK), and Q1 lost half its dishes. The QUBO's chain cost (joint travel, branch flips,
  a straight-line difficulty estimate and a 0.15 s planning probe) does not capture
  "reachable on the level-dish manifold" well enough; E3's better chain cost did not
  translate into executability.
* **The learned-manifold planner (P) matched RRT\* (B)** in dishes placed (10/12 each) with a
  little more time per dish; **MPNet (N) was the weakest**: its base paths grazed furniture
  (55 touches over 3 runs) and it placed nothing on layout 1.
* **The quantum-kernel residual (Q2 vs B) made no measurable difference in the full task**
  (10/12 both, TCP error during base acceleration 1.5 mm both): in E1 that error is dominated
  by arm motion and contact events rather than by the base-arm coupling the GP models (E4
  isolates it).
* **Decision rate: no measurable effect on the full system F** within this sample: 9 of 12
  dishes at 100, 50 and 25 Hz, 178-190 s per placed dish, 1.2 mm tracking error in all three.
  The SSM stop time varied (74, 104 and 89 s per run) without a trend.
* **Grip and placement problems are not specific to one method:** in 6 of 27 runs (N, P, R and F) a heavy
  dish swung to ~90 deg in the force-limited grip during the move from lift to carry pose, and
  deep bowls going into front slots sometimes tilted against the rack on the way down (both
  counted as spills).
* **People and pets.** The base never touched anyone while it was moving (0 in 27 runs). The
  arm touched someone 5 times at low speed: the child twice (0.16 and 0.38 m/s at the tool),
  the cat twice (0.06 and 0.14 m/s) and the seated diner's reaching hand once (0.06 m/s). The
  arm's SSM assumes 1.0 m/s for a person's hand or body, which a running child exceeds. The
  other 39 contacts were people or pets (mostly the child and the cat) or the vacuum running
  into a robot that had already stopped. Parking poses taken by a person caused 30 re-parkings and 12
  deferrals; the robot waited a total of 57 times (10 s each) for a blocked route to clear.


### E2. Path planning on held-out layouts ([`scripts/run_e2.py`](scripts/run_e2.py))

Layouts 200-205 were never used to train the score networks or MPNet. Static base: docking
pre-pose queries (dock -> dishwasher, dishwasher -> each table pose). Arm: 3 layouts, every
dish from every table pose: tuck -> pre-grasp among the other dishes (half with a reaching
hand), lift -> carry pose and carry pose -> pre-place on the level manifold, plus random
free-arm pairs. Dynamic base: 18 runs among one or two walking people (slow or fast) with
replanning at the planner's real latency and directional SSM at 50 Hz. "Without fallback" is
the planner's own success before any RRT-Connect repair.

**base_static**

| planner | queries | success | success without fallback | fallback rate | median time (ms) | p90 time (ms) | path length | mean clearance (m) |
|---|---|---|---|---|---|---|---|---|
| rrtstar | 30 | 0.90 | 0.90 | 0.00 | 53 | 269 | 4.37 | 0.038 |
| rrtc | 30 | 0.93 | 0.93 | 0.00 | 17 | 91 | 4.53 | 0.037 |
| mpnet | 30 | 0.97 | 0.30 | 0.70 | 21 | 284 | 4.22 | 0.041 |
| ariadne | 30 | 0.17 | 0.17 | 0.00 | 49 | 72 | 1.74 | 0.033 |
| proposed | 30 | 0.90 | 0.63 | 0.37 | 97 | 289 | 4.56 | 0.038 |
| ab_nobeacon | 30 | 0.90 | 0.33 | 0.67 | 78 | 277 | 4.60 | 0.035 |
| ab_noobst | 30 | 0.93 | 0.30 | 0.70 | 102 | 333 | 4.72 | 0.037 |
| ab_nofallback | 30 | 0.63 | 0.63 | 0.00 | 94 | 142 | 3.55 | 0.039 |
| ab_nocorr | 30 | 0.90 | 0.63 | 0.37 | 27 | 292 | 4.58 | 0.036 |

**arm_pick**

| planner | queries | success | success without fallback | fallback rate | median time (ms) | p90 time (ms) | path length | mean clearance (m) |
|---|---|---|---|---|---|---|---|---|
| rrtstar | 15 | 0.93 | 0.93 | 0.00 | 442 | 706 | 3.65 | 0.051 |
| rrtc | 15 | 0.93 | 0.93 | 0.00 | 7 | 14 | 3.62 | 0.045 |
| mpnet | 15 | 0.93 | 0.93 | 0.00 | 23 | 40 | 3.35 | 0.051 |
| ariadne | 15 | 0.87 | 0.87 | 0.00 | 7 | 10 | 3.61 | 0.045 |
| proposed | 15 | 0.93 | 0.93 | 0.00 | 7 | 10 | 3.63 | 0.046 |
| ab_nobeacon | 15 | 0.93 | 0.93 | 0.00 | 6 | 9 | 3.62 | 0.043 |
| ab_noobst | 15 | 0.93 | 0.93 | 0.00 | 7 | 10 | 3.63 | 0.046 |
| ab_nofallback | 15 | 0.93 | 0.93 | 0.00 | 7 | 10 | 3.63 | 0.046 |
| ab_nocorr | 15 | 0.93 | 0.93 | 0.00 | 7 | 11 | 3.63 | 0.044 |

**carry**

| planner | queries | success | success without fallback | fallback rate | median time (ms) | p90 time (ms) | path length | mean clearance (m) |
|---|---|---|---|---|---|---|---|---|
| rrtstar | 30 | 0.10 | 0.10 | 0.00 | 4002 | 4006 | 4.82 | 0.017 |
| rrtc | 30 | 0.10 | 0.10 | 0.00 | 3002 | 3007 | 5.37 | 0.016 |
| mpnet | 30 | 0.37 | 0.20 | 0.80 | 6263 | 7304 | 4.06 | 0.034 |
| ariadne | 30 | 0.13 | 0.13 | 0.00 | 96 | 222 | 3.41 | 0.019 |
| proposed | 30 | 0.23 | 0.13 | 0.87 | 3366 | 3633 | 4.75 | 0.013 |
| ab_nobeacon | 30 | 0.23 | 0.13 | 0.87 | 3304 | 3533 | 4.56 | 0.012 |
| ab_noobst | 30 | 0.23 | 0.13 | 0.87 | 3205 | 3323 | 4.29 | 0.018 |
| ab_nofallback | 30 | 0.13 | 0.13 | 0.00 | 346 | 532 | 3.33 | 0.013 |
| ab_nocorr | 30 | 0.13 | 0.00 | 1.00 | 3327 | 3397 | 6.35 | 0.011 |

**arm_random**

| planner | queries | success | success without fallback | fallback rate | median time (ms) | p90 time (ms) | path length | mean clearance (m) |
|---|---|---|---|---|---|---|---|---|
| rrtstar | 36 | 0.78 | 0.78 | 0.00 | 619 | 4001 | 3.70 | 0.047 |
| rrtc | 36 | 0.83 | 0.83 | 0.00 | 10 | 3002 | 3.87 | 0.043 |
| mpnet | 36 | 0.83 | 0.64 | 0.36 | 34 | 6188 | 4.50 | 0.041 |
| ariadne | 36 | 0.64 | 0.64 | 0.00 | 10 | 83 | 3.36 | 0.054 |
| proposed | 36 | 0.83 | 0.72 | 0.28 | 9 | 3290 | 4.19 | 0.044 |
| ab_nobeacon | 36 | 0.83 | 0.67 | 0.33 | 10 | 3243 | 4.25 | 0.044 |
| ab_noobst | 36 | 0.83 | 0.72 | 0.28 | 9 | 3167 | 3.90 | 0.045 |
| ab_nofallback | 36 | 0.72 | 0.72 | 0.00 | 11 | 398 | 3.43 | 0.050 |
| ab_nocorr | 36 | 0.83 | 0.72 | 0.28 | 10 | 3271 | 4.03 | 0.045 |

**base_dynamic**

| planner | episodes | reached | contacts (robot moving) | min sep. (m) | time (s) | replans | median / max latency (s) | stop time (s) |
|---|---|---|---|---|---|---|---|---|
| rrtstar | 18 | 0.94 | 0 | 0.21 | 11.4 | 0.7 | 0.06 / 0.60 | 1.1 |
| rrtc | 18 | 1.00 | 0 | 0.16 | 11.4 | 1.1 | 0.02 / 0.97 | 0.1 |
| mpnet | 18 | 0.67 | 0 | -0.05 | 9.3 | 0.4 | 0.03 / 1.89 | 0.3 |
| proposed | 18 | 0.94 | 0 | -0.00 | 12.9 | 0.9 | 0.17 / 1.00 | 0.2 |

![E2](figures/fig3_e2_planning.png)

* **Free arm (pick, random pairs): the learned planner is as reliable as RRT-Connect and as
  fast (7-9 ms median), 60x faster than RRT\*** (442-619 ms) at equal or better success; its
  learned part alone solves 72-93 % of the queries. Plain Ariadne (no beacons, no fallback)
  loses 6-19 points, which is what the roadmap beacons and the repair step buy.
* **Base (3-DOF): no benefit from learning.** RRT-Connect solves 93 % in 17 ms; the proposed
  planner reaches 90 % but needs its fallback on 37 % of queries and is slower (97 ms). In a
  3-D configuration space sampling is already cheap; the score model's value is in the arm.
* **Carrying arm on the level manifold: hard for everyone, and partly by construction.** The
  benchmark pairs the *first* IK candidate of each waypoint, and those often sit on different
  elbow branches, between which no level path exists (this is exactly what the IK-selection
  difficulty term and the executive's branch checks avoid in E1). Success is therefore low
  for all planners (10-37 %); MPNet with its replanning fallback does best (37 %), the proposed
  planner is second (23 %), projection-based RRT\*/RRT-Connect 10 %.
* **Moving people: no contact while the robot moves, for every planner.** RRT-Connect reached
  the goal in all 18 runs, the proposed planner and RRT\* in 17, MPNet in 12 (its paths are
  longer-latency in the worst case, 1.9 s). The negative minimum separations are people
  walking into a robot that had already stopped.
* Against the proposal's targets: success within 5 points of RRT\* at >= 5x lower median time
  holds for the free arm, not for the base (slower) ; >= 95 % collision-free runs with moving
  people holds (100 %); "higher success than MPNet on held-out pairs" holds without
  fallbacks (base 63 % vs 30 %) but not with them (base 90 % vs 97 %, carry 23 % vs 37 %).


### E3. QAOA on the task-plan and IK-selection QUBOs ([`scripts/run_e3.py`](scripts/run_e3.py))

12 layouts (62 dishes) for the solver statistics, 6 layouts for the mixer comparison, 10
layouts (47 dishes) for the downstream IK study. All circuits are simulated exactly in the
one-hot subspace (identical to Qiskit `Statevector`, Section 3), 1,024 samples per circuit.

| QUBO | qubits | init | p | P(opt) | P(opt)/uniform (median) | approx. ratio | best of 1,024 = optimum | best-sample gap | greedy/nearest gap to optimum |
|---|---|---|---|---|---|---|---|---|---|
| table | 20-28 | uniform one-hot | 1 | 0.0013 | 21x | 0.766 | 0.58 | 1.32 % | 0.6 % |
| table | 20-28 | LP warm start | 1 | 0.2092 | 5443x | 0.910 | 1.00 | 0.00 % | 0.6 % |
| table | 20-28 | uniform one-hot | 2 | 0.0029 | 25x | 0.807 | 0.50 | 1.23 % | 0.6 % |
| table | 20-28 | LP warm start | 2 | 0.2569 | 5732x | 0.912 | 1.00 | 0.00 % | 0.6 % |
| rack | 24-36 | uniform one-hot | 1 | 0.0026 | 8x | 0.857 | 0.75 | 0.07 % | 43.7 % |
| rack | 24-36 | LP warm start | 1 | 0.0245 | 10x | 0.938 | 0.75 | 0.04 % | 43.7 % |
| rack | 24-36 | uniform one-hot | 2 | 0.0047 | 13x | 0.889 | 1.00 | 0.00 % | 43.7 % |
| rack | 24-36 | LP warm start | 2 | 0.0338 | 7x | 0.935 | 0.67 | 0.36 % | 43.7 % |
| IK selection | 24 | uniform one-hot | 1 | 0.0084 | 12x | 0.628 | 0.79 | 2.71 % | 10.0 % |
| IK selection | 24 | uniform one-hot | 2 | 0.0228 | 20x | 0.692 | 0.95 | 2.51 % | 10.0 % |

12 layouts, 62 dishes.

Penalty vs XY mixer (16-qubit table QUBO, N = 3 dishes, 6 layouts):

| ansatz | p | P(opt) | P(feasible) | uniform P(opt) |
|---|---|---|---|---|
| X mixer + penalties | 1 | 0.0004 | 0.317 | 0.000015 |
| X mixer + penalties | 2 | 0.0006 | 0.500 | 0.000015 |
| XY mixer (one-hot preserving) | 1 | 0.0089 | 1.000 | 0.000977 |
| XY mixer (one-hot preserving) | 2 | 0.0130 | 1.000 | 0.000977 |

Downstream effect of the IK choice (three arm segments per dish planned with RRT-Connect):

| IK choice | dishes | all segments planned | joint path length (rad) | wrist/elbow flips | wrist-3 wrap (rad) | QUBO chain cost |
|---|---|---|---|---|---|---|
| nearest | 47 | 0.70 | 9.33 | 0.89 | 0.55 | 26.11 |
| qaoa | 47 | 0.66 | 9.24 | 0.68 | 1.11 | 23.92 |
| exact | 47 | 0.74 | 9.45 | 0.51 | 1.29 | 23.60 |

![E3](figures/fig4_e3_qaoa.png)

* **The XY mixer is what makes QAOA usable here.** With penalties and the X mixer, half to
  two thirds of the probability mass is infeasible (P(feasible) 0.32-0.50) and P(optimum) is
  ~20x lower than with the one-hot-preserving XY mixer, which keeps every sample feasible.
* **Table side: nothing to win.** With one dish per trip the facility-location problem is
  easy: greedy is already within 0.6 % of the optimum. QAOA with an LP warm start returns
  the optimum as its best sample on every layout; from a uniform start only on half of them.
* **Rack side: QAOA beats greedy clearly.** The blocking-precedence term makes greedy
  44 % worse than the optimum on average, while the best of 1,024 QAOA samples is within
  0.0-0.4 % of the optimum (it is the optimum on 67-100 % of layouts depending on p and
  initialisation). P(optimum) itself is small (0.3-3 %), so this is "sampling finds it",
  not "the state concentrates on it"; an exact solver on 24-36 binary variables is still
  instantaneous classically, so this is a validated formulation, not a speed-up.
* **IK selection: a better chain, a small downstream effect.** Nearest-IK chains cost 10 %
  more than the optimum of the IK QUBO; QAOA at p = 2 finds the optimum in 95 % of dishes.
  Downstream (three arm segments per dish planned with RRT-Connect, 3 s each), the optimal
  chain has fewer wrist/elbow branch changes (0.51 per dish vs 0.89 for nearest) and slightly
  more segments planned (74 % vs 70 %); the p = 1 QAOA chain used here sits in between on
  flips (0.68) but plans no better (66 %). The QUBO also accepts more wrist-3 rotation
  (1.29 vs 0.55 rad), a cost term that is weighted lightly. In the full task (E1) the QUBO
  chains were *less* executable than nearest-IK chains: a lower chain cost did not mean a
  reachable carry pose.
* **Approximation ratio** at p = 1-2 is 0.63-0.94 depending on the family, consistent with
  shallow QAOA on frustrated assignment problems; the useful output is the best sample.


### E4. Residual learning while carrying ([`scripts/run_carry.py`](scripts/run_carry.py), [`scripts/run_e4.py`](scripts/run_e4.py))

The robot holds a dish (bowl, deep bowl, cup or plate with liquid) in the carry pose and drives
a fixed route between the table poses and the dishwasher (no agents), so every controller sees
the same base accelerations. Data for the GPs: 6 collection runs at 50 Hz (39k samples); test:
3 different seeds at each rate. "TCP error during base acceleration" is the RMS tracking error
of the tool while the base accelerates faster than 0.15 m/s^2.

| controller | rate | runs | TCP err. during base accel. (mm RMS) | max (mm) | TCP err. overall (mm RMS) | peak tilt (deg) | peak slosh (deg) | spills | payload estimate / true (kg) | GP evaluations |
|---|---|---|---|---|---|---|---|---|---|---|
| Slotine-Li only | 100 Hz | 3 | 0.42 | 1.7 | 0.29 | 0.14 | 5.8 | 0 | 0.66 / 0.60 | 0 |
| + rigid-body base-accel. feed-forward | 100 Hz | 3 | 0.21 | 1.1 | 0.20 | 0.14 | 5.8 | 0 | 0.66 / 0.60 | 0 |
| + RBF GP | 100 Hz | 3 | 0.29 | 1.3 | 0.20 | 0.12 | 5.8 | 0 | 0.68 / 0.60 | 10208 |
| + quantum-kernel GP | 100 Hz | 3 | 0.29 | 1.5 | 0.22 | 0.14 | 5.8 | 0 | 0.78 / 0.60 | 10724 |
| + quantum-kernel GP, measured-state inputs | 100 Hz | 3 | 0.14 | 1.1 | 0.12 | 0.12 | 5.8 | 0 | 0.65 / 0.60 | 10724 |
| Slotine-Li only | 50 Hz | 3 | 0.47 | 1.0 | 0.30 | 0.14 | 4.1 | 0 | 0.66 / 0.60 | 0 |
| + rigid-body base-accel. feed-forward | 50 Hz | 3 | 0.21 | 0.5 | 0.20 | 0.13 | 4.1 | 0 | 0.66 / 0.60 | 0 |
| + RBF GP | 50 Hz | 3 | 0.32 | 1.0 | 0.21 | 0.12 | 4.1 | 0 | 0.68 / 0.60 | 5337 |
| + quantum-kernel GP | 50 Hz | 3 | 0.32 | 0.9 | 0.23 | 0.18 | 4.1 | 0 | 0.77 / 0.60 | 5194 |
| + quantum-kernel GP, measured-state inputs | 50 Hz | 3 | 0.49 | 1.3 | 0.42 | 0.29 | 4.1 | 0 | 0.61 / 0.60 | 5194 |
| + quantum-kernel GP, no variance gate | 50 Hz | 3 | 0.32 | 0.9 | 0.23 | 0.14 | 4.1 | 0 | 0.77 / 0.60 | 5337 |
| + quantum-kernel GP, no base-accel. inputs | 50 Hz | 3 | 0.47 | 1.0 | 0.31 | 0.12 | 4.1 | 0 | 0.55 / 0.60 | 5194 |
| Slotine-Li only | 25 Hz | 3 | 0.46 | 0.9 | 0.33 | 0.14 | 5.1 | 0 | 0.65 / 0.60 | 0 |
| + rigid-body base-accel. feed-forward | 25 Hz | 3 | 0.25 | 0.7 | 0.22 | 0.13 | 5.1 | 0 | 0.67 / 0.60 | 0 |
| + RBF GP | 25 Hz | 3 | 0.31 | 0.9 | 0.23 | 0.12 | 5.1 | 0 | 0.67 / 0.60 | 1949 |
| + quantum-kernel GP | 25 Hz | 3 | 0.30 | 0.8 | 0.25 | 0.16 | 5.1 | 0 | 0.76 / 0.60 | 1946 |
| + quantum-kernel GP, measured-state inputs | 25 Hz | 3 | 0.38 | 1.3 | 0.32 | 0.33 | 5.1 | 0 | 0.66 / 0.60 | 1949 |

![E4](figures/fig5_e4_residual.png)

What this says:

* **Both GPs meet the proposal's targets** with their inputs taken from the reference
  trajectory and the base IMU: the TCP error during base acceleration drops by
  **30-35 % at every rate** (100 Hz 0.42 -> 0.29 mm, 50 Hz 0.47 -> 0.32 mm, 25 Hz
  0.46 -> 0.30 mm), and the quantum kernel is within 3 % of the RBF kernel (target: within
  10 %). Without the base-acceleration inputs the gain disappears (0.47 mm at 50 Hz), so
  what the GP learns is the base-arm coupling. The variance gate made no measurable
  difference on these routes (the test inputs stay inside the training distribution).
* **A rigid-body feed-forward of the measured base acceleration does better than either GP
  (-47 to -54 %)** and needs no data. The GP is the right tool only for the part the model
  does not know; here the model (with nominal link masses and the estimated payload) already
  captures most of the coupling. This is the honest answer to "does the quantum kernel buy
  anything": not over a physics model, and not over an RBF kernel.
* **How the GP is fed matters more than the kernel, and it is a rate effect.** The first fit
  used the *measured* joint state, including the term `lam (qd - qd_d)` hidden in the
  reference acceleration. That GP is effectively in the feedback path: at 100 Hz it was the
  best controller (0.14 mm), at 50 Hz it was no better than Slotine-Li alone (0.49 mm) and at
  25 Hz in between, with twice the tilt. Fed from the reference and the IMU instead, the GP is
  a pure feed-forward and its benefit no longer depends on the rate. Anything slowed down to
  suit quantum hardware should be kept out of the feedback loop.
**E4 held-out residual error (train: 5 collection runs, test: the 6th)**

| kernel | support points | inputs | residual RMS (Nm) | during base accel. (Nm) | zero-model RMS (Nm) | normalised MSE | fit time (s) |
|---|---|---|---|---|---|---|---|
| quantum (ZZ fidelity) | 50 | all 8 | 1.463 | 1.526 | 1.288 | 1.226 | 28 |
| RBF | 50 | all 8 | 1.312 | 1.460 | 1.288 | 1.088 | 1 |
| quantum (ZZ fidelity) | 100 | all 8 | 1.371 | 1.537 | 1.288 | 1.338 | 48 |
| RBF | 100 | all 8 | 1.329 | 1.461 | 1.288 | 1.223 | 5 |
| quantum (ZZ fidelity) | 200 | all 8 | 1.430 | 1.481 | 1.288 | 1.325 | 135 |
| RBF | 200 | all 8 | 1.290 | 1.401 | 1.288 | 1.170 | 27 |
| quantum (ZZ fidelity) | 200 | no base acceleration | 1.311 | 1.478 | 1.288 | 1.111 | - |
| RBF | 200 | no base acceleration | 1.298 | 1.446 | 1.288 | 1.105 | - |
| quantum (ZZ fidelity) | 200 | all 8 (random-sample split) | 1.343 | 1.539 | 1.225 | 1.216 | - |
| RBF | 200 | all 8 (random-sample split) | 1.255 | 1.344 | 1.225 | 1.093 | - |

Zero-model RMS on the held-out high-acceleration samples: 1.430 Nm.

Kernel concentration (ZZ feature map, reps 2, 200 uniform inputs): variance of the off-diagonal kernel values

| bandwidth | 2 q | 4 q | 6 q | 8 q | 10 q | 12 q | 14 q |
|---|---|---|---|---|---|---|---|
| 1.0 | 5.9e-02 (mean 0.323) | 7.4e-03 (mean 0.078) | 1.0e-03 (mean 0.022) | 8.5e-05 (mean 0.005) | 1.0e-05 (mean 0.001) | 1.0e-06 (mean 0.000) | 1.2e-07 (mean 0.000) |
| 0.3 | 9.2e-02 (mean 0.434) | 1.5e-02 (mean 0.101) | 1.9e-03 (mean 0.027) | 2.2e-04 (mean 0.007) | 2.5e-05 (mean 0.002) | 3.1e-06 (mean 0.001) | 3.2e-07 (mean 0.000) |

* **As an offline regressor the GP is weak.** On a held-out run, and even on a random split,
  neither kernel predicts the logged residual torque better than zero (normalised MSE
  1.09-1.34; more support points do not help). The label is dominated by noise from the
  finite-difference acceleration and run-specific effects (payload estimate, cable drag), and
  the small, consistent base-acceleration component that the closed loop benefits from is a
  small fraction of its variance. The proposal's "held-out residual error vs support size"
  curve is therefore flat; the closed-loop metric is the meaningful one.
* **Kernel concentration.** For the ZZ feature map with unit bandwidth the variance of the
  off-diagonal kernel values falls by about 10x per two qubits (5.9e-2 at 2 qubits, 8.5e-5 at
  8, 1.2e-7 at 14). At the 8 qubits used here the kernel is already concentrated at unit
  bandwidth; the marginal-likelihood fit compensates by choosing small bandwidths for most features
  (typically 0.0-0.6, with one or two features at the 3.0 cap per joint), which also keeps
  the kernel close to a classical smooth kernel.
* The GP feed-forward biases the adaptive payload estimate upward (0.77 vs 0.60 kg true):
  the two compete for the gravity-like part of the residual.


### E5. Impedance schedule for setting a dish down (secondary, [`scripts/run_e5.py`](scripts/run_e5.py))

A reduced-order insertion model (vertical impedance axis, unknown dish mass 0.25-1.4 kg,
stiff rack floor, lateral misalignment that makes the dish rub a peg) lets a policy rescale
stiffness and damping every 50 ms. A 6-qubit data re-uploading circuit (54 parameters,
parameter-shift gradients) and a 6-6-2 tanh MLP (56 parameters) are trained with REINFORCE,
3 seeds each, and evaluated on 400 held-out insertions.

| policy | params | held-out cost | mean peak force (N) | p95 peak force (N) | settling (s) | contact reached |
|---|---|---|---|---|---|---|
| fixed impedance | 0 | 5.12 | 15.0 | 18.5 | 1.08 | 0.91 |
| vqc_s0 | 54 | 5.02 | 14.6 | 16.6 | 1.32 | 0.98 |
| vqc_s1 | 54 | 4.65 | 10.9 | 13.6 | 1.19 | 0.91 |
| vqc_s2 | 54 | 5.04 | 14.7 | 16.7 | 1.31 | 0.98 |
| mlp_s0 | 56 | 3.14 | 9.6 | 13.2 | 0.83 | 1.00 |
| mlp_s1 | 56 | 4.66 | 8.5 | 11.0 | 1.32 | 0.90 |
| mlp_s2 | 56 | 4.89 | 14.8 | 16.6 | 1.28 | 1.00 |

![E5](figures/fig7_e5_impedance.png)

The VQC improves on the fixed schedule in all three seeds (held-out cost 4.65-5.04 vs 5.12)
but by less than the MLP with the same parameter count (3.14-4.89), and it costs about 50x
more training time in simulation. The variance across seeds is larger than the difference
between the two learners, so the defensible claim is "comparable to a small MLP on this
task, not better". In the full system, placement uses the fixed schedule with the bumpless
joint-to-impedance transfer and integral action described in Section 4.


### E6. IBM quantum hardware ([`main.py`](main.py))

[`main.py`](main.py) rebuilds the three circuit families at hardware-friendly sizes (table QUBO 16 qubits,
rack QUBO 18, IK QUBO 12 with two candidates per waypoint, one of them the nearest-IK baseline's
choice, and the 8-qubit kernel circuits), checks every circuit against the exact simulator,
transpiles each for ibm_kingston, ibm_fez and ibm_marrakesh with their current calibration, and
runs each workload on the QPU with the highest estimated success probability (ESP, the product of
gate and readout fidelities). All circuits for one QPU go into one Sampler job; dynamical
decoupling is on, twirling off; every job carries a `max_execution_time` so the run cannot use up
the account. Run on Dec 7 2026 (`--profile showcase`, 4,096 shots, 110 QPU-seconds;
[`results/hardware_qpu.json`](results/hardware_qpu.json), [`results/qpu_decision_rates.json`](results/qpu_decision_rates.json), [`figures/fig9_e6_hardware.png`](figures/fig9_e6_hardware.png)):

| family (QPU) | qubits | two-qubit gates | P(feasible) | P(opt) / uniform, all samples | P(opt) / uniform, feasible samples | P(opt) / uniform, ideal circuit | best sample optimal | baseline optimal |
|---|---|---|---|---|---|---|---|---|
| table, p = 1 (kingston) | 16 | 146 | 0.51 | 5.0 | 9.7 | 11.8 | 6 / 6 | 6 / 6 (greedy pose) |
| rack, p = 1 (kingston) | 18 | 314 | 0.21 | 0.4 | 1.8 | 2.1 | 6 / 6 | 0 / 6 (greedy slot, 33 % above) |
| IK, p = 1 (kingston) | 12 | 121 | 0.46 | 2.4 | 5.2 | 5.3 | 6 / 6 | 1 / 6 (nearest IK, 22 % above) |
| table, p = 2 (kingston) | 16 | 290 | 0.37 | 6.0 | 16.3 | 19.7 | 6 / 6 | |
| IK, p = 2 (kingston) | 12 | 249 | 0.35 | 2.6 | 7.3 | 7.6 | 6 / 6 | |

*Uniform* means drawing feasible assignments uniformly at random. What the run shows:

* Noise breaks the XY mixer's guarantee: half or fewer of the samples stay in the one-hot subspace.
  The errors mostly leak probability out of that subspace, though: among the feasible samples the
  optimum is 79-98 % as over-represented as with the ideal circuit, and feasibility is a free
  classical check, so post-selection recovers most of the circuit's value.
* The plan the robot would take (the lowest-cost feasible sample) was optimal on all 18 instances.
  At these sizes that is not a quantum advantage: with 4,096 shots, uniform random sampling of the
  feasible set also finds the optimum. Shots needed to see the optimum with 95 % probability
  (median): table 628 vs 3,067 uniform, IK 82 vs 191, rack 1,789 vs 646 (the rack circuit is too deep).
* p = 2 raises the ideal advantage by 44-67 % but P(optimum) on the QPU only by 5-20 %, while the
  feasible fraction drops to 35-37 %: the deeper circuit does not pay on today's hardware.
* QPU choice: on all three families the ESP ranking (kingston > fez > marrakesh) matched the
  measured P(feasible); ibm_marrakesh kept 37-54 % as many feasible samples as ibm_kingston.
* Kernel (ibm_fez, 40 pairs, 26 CZ): r = 0.994 with the exact values (mean absolute error 0.005 on
  values averaging 0.02), but the largest entry (0.32) came out at 0.24, the depolarizing shrinkage;
  readout-error mitigation from two calibration circuits barely changes it (r = 0.995, 0.25).
  A GP using hardware kernels would need this shrinkage corrected.

Before the hardware run, the same circuits on the Heron noise model (`FakeMarrakesh`, 1,024 shots)
gave P(feasible) 0.67-0.69 and r = 0.998 for the kernel; the hardware was noisier than its
snapshot model on the deeper circuits.

---

## 7. What this does and does not show

**What the three requested changes did.**

* *One dish per trip* removed the tray and its capacity constraints, which made the table-side
  QUBO easy (greedy is within 0.6 % of optimal) and moved the interesting combinatorics to the
  rack (order and blocking). It also makes the task long: a placed dish took about 3 minutes on average (171-204 s per placed dish for every configuration except MPNet's 307 s), mostly driving and waiting. Every trip is a
  separate drive through the home, so trips are where people and pets are met.
* *The home* is what dominates E1. Most lost time and most failures come from interaction,
  not from the methods being compared: the robot waits for people who stand in its route,
  re-parks when a chair pose is taken, slows for the dog that follows it while it carries
  food, and on layout 1 most configurations ran out of time waiting for a corridor to clear. Contacts while the robot was moving
  were rare (5 arm contacts at 0.06-0.38 m/s in 27 runs, none for the base); the remaining contacts are people or pets walking into a
  robot that had already stopped, which speed-and-separation monitoring cannot prevent.
* *The slower decision step* is affordable in this system because the fast loop (500 Hz
  torque control) stays classical: dishes placed, time per dish and tracking error do not
  change measurably between 100, 50 and 25 Hz, while the required separation grows by about 7 cm at 25 Hz.
  It does not, however, make room for a QPU: the measured gap between a 40 ms step and the
  fastest call (1.05 s) is a factor of 26, not 2-4. What the slower step changes is how learned components
  must be wired: a residual model that sees the measured state behaves like extra feedback
  and stops helping at 50 Hz; fed from the reference and the base IMU, it helps equally at
  all three rates.

**Where the quantum parts stand, plainly.** QAOA with an XY mixer is a correct formulation of
both QUBO families, runs on IBM hardware (where post-selecting feasible samples recovers most of
its value) and beats greedy on the rack, but an exact
classical solver handles these sizes instantly, and the IK selection's benefit did not survive
contact with the full task. The quantum-kernel GP matches an RBF GP and loses to a physics
model; at 8 qubits its kernel is already concentrated and only usable with small fitted
bandwidths. The VQC impedance policy matches a same-size MLP at 50x the training cost. None of
this is a speed-up; it is a working, measured integration of quantum subroutines into a
mobile manipulation stack, with the latency budget that decides where they can live.

**Known weaknesses found in E1 (not fixed in the reported runs).**

1. *Unreachable carry poses.* Some selected chains have no level path from the lifted grasp to
   the tucked carry pose (the grasp is on the other elbow branch). The robot detects this, sets
   the dish back down and retries from another side, but this costs one to two minutes and
   sometimes the dish. A branch-consistency constraint in the IK QUBO (not only a penalty and
   a 0.15 s planning probe) would remove it.
2. *Grip.* The grasp is a force-limited constraint (80 N, a friction grip). It keeps contact
   forces at the rack bounded, but a heavy dish can rotate in the gripper during a fast arm
   motion (in 6 of 27 runs a dish swung to about 90 deg). A rigid 400 N grip avoided that but pressed
   dishes into the rack with up to 470 N. A real gripper needs grip-force control.
3. *Deep bowls in front slots* sometimes catch the rack during the final descent (10 deg tilt,
   2-3 cm placement error, ~200 N): the lateral margin between a 14.4 cm bowl and the pegs is
   2.3 cm, close to the tracking error during the descent.
4. *Blocked routes.* The robot waits for people standing in a corridor but has no strategy to
   ask them to move or to reorder its remaining dishes around the blockage; 8 of 27 runs ended
   at the 600 s limit, most of them while waiting.

**Scope of the evaluation.** E1 has 27 runs (7 configurations at 50 Hz plus F at 100 and 25 Hz, on 3 layouts, one seed each); the proposal planned 20 layouts x 5 seeds.
One episode takes 6-20 minutes here (500 Hz physics, seven agents, real planning), so the
E1 numbers are case studies, not statistics: differences of one dish between configurations
are within run-to-run variation (the same configuration and layout gave 3/4 and 4/4 in
repeated development runs). E2-E5 have enough queries to compare methods.

**Other assumptions.** Agents are scripted (A* walkers, a reaching diner, a sink person, a
child, pets, a vacuum) and are perfectly tracked up to Gaussian noise; people walk around a
slow robot but not a fast one. The SSM uses the tracked closing speed + 0.5 m/s rather than
ISO's constant 1.6 m/s. The score networks and MPNet were trained before the final rack
geometry (lower pegs) and were not retrained. The E2 dynamic-base runs used the walker model
before its last change (walkers that keep running into the robot now pick another destination).

---

## 8. How to run

Dependencies are in [`requirements.txt`](requirements.txt), tests in [`tests/`](tests/), trained
models in [`data/`](data/) and experiment outputs in [`results/`](results/) (summary tables:
[`results/summary.md`](results/summary.md)). The scripts below are in [`scripts/`](scripts/):
[`train_scores.py`](scripts/train_scores.py), [`train_mpnet.py`](scripts/train_mpnet.py),
[`run_carry.py`](scripts/run_carry.py), [`run_e1.py`](scripts/run_e1.py),
[`run_e2.py`](scripts/run_e2.py), [`run_e3.py`](scripts/run_e3.py), [`run_e4.py`](scripts/run_e4.py),
[`run_e5.py`](scripts/run_e5.py), [`latency_budget.py`](scripts/latency_budget.py),
[`summarize.py`](scripts/summarize.py), [`make_figures.py`](scripts/make_figures.py).

```bash
pip install -r requirements.txt          # pybullet, numpy, scipy, torch, qiskit>=1.2, qiskit-aer, qiskit-ibm-runtime, matplotlib, imageio
python -m pytest tests                   # QAOA simulator vs Qiskit Statevector, XY mixer, QUBO builders

# training (already done; outputs in data/)
python scripts/train_scores.py           # score networks for the learned-manifold planner
python scripts/train_mpnet.py            # MPNet baseline
python scripts/run_carry.py collect      # residual data while carrying (50 Hz)
python scripts/run_carry.py fit          # quantum-kernel and RBF GPs

# experiments
python scripts/run_e1.py --workers 2 --layouts 0,1,3     # E1 full task, all configs at 50 Hz, F also at 100 and 25 Hz
python scripts/run_e2.py static,arm,dynamic              # E2 planning benchmark (held-out layouts 200+)
python scripts/run_e3.py                                 # E3 QAOA vs greedy/exact, penalty vs XY, IK downstream
python scripts/run_carry.py test                         # E4 carrying with each residual model at 100/50/25 Hz
python scripts/run_e4.py                                 # E4 held-out residual error, support size, concentration
python scripts/run_e5.py                                 # E5 impedance schedule (secondary)
python scripts/latency_budget.py                         # rate study: what fits in a 10/20/40 ms step
python scripts/summarize.py && python scripts/make_figures.py

# quantum circuits on IBM hardware or a noise model (E6)
python main.py --save-account                            # store the IBM API key (once; input hidden)
python main.py --dry-run                                 # offline: build, check, assign, draw, estimate
python main.py --plan                                    # the same with today's calibration (no QPU time)
python main.py                                           # the hardware study (about 2 QPU-minutes; asks first)
python main.py --retrieve                                # collect the last submission (no new QPU time)
python main.py --backend fake                            # the whole study on the three QPUs' noise models

# recorded run: saves the rendered frames and the log to results/frames_F_L1_s1_50Hz.pkl
python scripts/run_e1.py --record F:1:50 --seed 1
```

The finished recording of that run is [`figures/video_F_L1_s1_50Hz.mp4`](figures/video_F_L1_s1_50Hz.mp4).
The paper ([`paper.pdf`](../paper.pdf)) and the narrated presentation
([YouTube](https://youtu.be/JBO17fPlZsg)) are kept outside this repository, so their build
scripts are not included.

## 9. Repository map

| path | contents |
|---|---|
| [`qhome/scene.py`](qhome/scene.py) | room, furniture, dishwasher rack, dishes, layouts |
| [`qhome/agents.py`](qhome/agents.py) | people, pets, vacuum, tracker |
| [`qhome/safety.py`](qhome/safety.py) | SSM, reaction time, social margins, distances |
| [`qhome/robot.py`](qhome/robot.py), [`qhome/ur5e.py`](qhome/ur5e.py) | mobile UR5e kinematics, analytic IK, capsules, dynamics model |
| [`qhome/pbworld.py`](qhome/pbworld.py) | PyBullet world, URDF generation, grasp constraints, rendering |
| [`qhome/collision.py`](qhome/collision.py), [`qhome/geometry.py`](qhome/geometry.py) | signed-distance grid, base and arm checkers |
| [`qhome/taskplan.py`](qhome/taskplan.py), [`qhome/iksel.py`](qhome/iksel.py), [`qhome/qaoa_xy.py`](qhome/qaoa_xy.py) | QUBOs, greedy/exact/QAOA solvers |
| [`qhome/planning.py`](qhome/planning.py), [`qhome/learned.py`](qhome/learned.py), [`qhome/mpnet.py`](qhome/mpnet.py), [`qhome/planners.py`](qhome/planners.py) | planners |
| [`qhome/control.py`](qhome/control.py), [`qhome/qml.py`](qhome/qml.py), [`qhome/trajectory.py`](qhome/trajectory.py) | Slotine-Li, residual GPs, quantum kernel, slosh, trajectories |
| [`qhome/executive.py`](qhome/executive.py) | the full task: perception, safety, behaviours, metrics |
| [`scripts/`](scripts/) | training, experiments, figures |
| [`main.py`](main.py) | the IBM hardware study (E6): QPU choice by ESP, budget guard, decision-rate probes, analysis |
| [`tests/`](tests/) | [`test_qaoa_xy.py`](tests/test_qaoa_xy.py) (QAOA simulator vs Qiskit, XY mixer, QUBO builders), [`test_system.py`](tests/test_system.py) (fast checks of the one-dish-per-trip pieces) |
| [`data/`](data/) | trained score networks, MPNet weights, residual data and GPs |
| [`results/`](results/), [`figures/`](figures/) | outputs |
| [`figures/circuits/`](figures/circuits/) | every hardware circuit: block overview, logical circuit, and the transpiled circuit the QPU ran |
| [`../paper.pdf`](../paper.pdf) | the paper (outside this repository) |
| [youtu.be/JBO17fPlZsg](https://youtu.be/JBO17fPlZsg) | the narrated presentation video |
