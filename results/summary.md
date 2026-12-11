## E1 full task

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

## E1 failure and interaction events (counts over all runs of a configuration)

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

## Human-robot and pet-robot interaction (all E1 runs)

| rate | runs | min sep. adult (m) | min sep. adult_seated (m) | min sep. child (m) | min sep. dog (m) | min sep. cat (m) | min sep. vacuum (m) | time near people (s/run) | time near pets (s/run) | SSM stop time (s/run) | contacts, robot moving | contacts, agent into stopped robot |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 Hz | 3 | 0.00 | 0.35 | -0.43 | 0.11 | -0.04 | -0.00 | 76 | 132 | 74 | 1 | 5 |
| 50 Hz | 21 | -0.18 | -0.09 | -0.44 | 0.13 | -0.34 | -0.00 | 82 | 94 | 66 | 3 | 28 |
| 25 Hz | 3 | 0.05 | 0.00 | -0.35 | 0.21 | -0.13 | 0.04 | 93 | 78 | 89 | 1 | 6 |

## E2 path planning (held-out layouts)

### base_static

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

### arm_pick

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

### carry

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

### arm_random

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

### base_dynamic

| planner | episodes | reached | contacts (robot moving) | min sep. (m) | time (s) | replans | median / max latency (s) | stop time (s) |
|---|---|---|---|---|---|---|---|---|
| rrtstar | 18 | 0.94 | 0 | 0.21 | 11.4 | 0.7 | 0.06 / 0.60 | 1.1 |
| rrtc | 18 | 1.00 | 0 | 0.16 | 11.4 | 1.1 | 0.02 / 0.97 | 0.1 |
| mpnet | 18 | 0.67 | 0 | -0.05 | 9.3 | 0.4 | 0.03 / 1.89 | 0.3 |
| proposed | 18 | 0.94 | 0 | -0.00 | 12.9 | 0.9 | 0.17 / 1.00 | 0.2 |

## E3 QAOA solvers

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

## E4 residual learning during carrying (held-out runs)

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

### E4 held-out residual error (train: 5 collection runs, test: the 6th)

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

## E5 impedance schedule for placing (secondary)

| policy | params | held-out cost | mean peak force (N) | p95 peak force (N) | settling (s) | contact reached |
|---|---|---|---|---|---|---|
| fixed impedance | 0 | 5.12 | 15.0 | 18.5 | 1.08 | 0.91 |
| vqc_s0 | 54 | 5.02 | 14.6 | 16.6 | 1.32 | 0.98 |
| vqc_s1 | 54 | 4.65 | 10.9 | 13.6 | 1.19 | 0.91 |
| vqc_s2 | 54 | 5.04 | 14.7 | 16.7 | 1.31 | 0.98 |
| mlp_s0 | 56 | 3.14 | 9.6 | 13.2 | 0.83 | 1.00 |
| mlp_s1 | 56 | 4.66 | 8.5 | 11.0 | 1.32 | 0.90 |
| mlp_s2 | 56 | 4.89 | 14.8 | 16.6 | 1.28 | 1.00 |

## Rate study: latency budget of the quantum workloads

| workload | device | rep delay | circuits | QPU time (s) | latency (s) | 100 Hz | 50 Hz | 25 Hz | one dish trip (~60 s) | one table layout (offline) |
|---|---|---|---|---|---|---|---|---|---|---|
| residual GP, exact kernel vector (6 joints x 250 support points) | dedicated QPU (no queue) | default rep_delay 250 us | 1500 | 75.00 | 76.00 | no | no | no | no | yes |
| residual GP, exact kernel vector (6 joints x 250 support points) | cloud, shared (Open Plan) | default rep_delay 250 us | 1500 | 75.00 | 85.00 | no | no | no | no | yes |
| residual GP, exact kernel vector (6 joints x 250 support points) | dedicated QPU (no queue) | short rep_delay 50 us | 1500 | 15.00 | 16.00 | no | no | no | yes | yes |
| residual GP, exact kernel vector (6 joints x 250 support points) | cloud, shared (Open Plan) | short rep_delay 50 us | 1500 | 15.00 | 25.00 | no | no | no | yes | yes |
| residual GP, Nystrom with 16 inducing points per joint | dedicated QPU (no queue) | default rep_delay 250 us | 96 | 4.80 | 5.80 | no | no | no | yes | yes |
| residual GP, Nystrom with 16 inducing points per joint | cloud, shared (Open Plan) | default rep_delay 250 us | 96 | 4.80 | 14.80 | no | no | no | yes | yes |
| residual GP, Nystrom with 16 inducing points per joint | dedicated QPU (no queue) | short rep_delay 50 us | 96 | 0.96 | 1.96 | no | no | no | yes | yes |
| residual GP, Nystrom with 16 inducing points per joint | cloud, shared (Open Plan) | short rep_delay 50 us | 96 | 0.96 | 10.96 | no | no | no | yes | yes |
| VQC impedance policy (1 circuit, <Z> on 2 qubits) | dedicated QPU (no queue) | default rep_delay 250 us | 1 | 0.05 | 1.05 | no | no | no | yes | yes |
| VQC impedance policy (1 circuit, <Z> on 2 qubits) | cloud, shared (Open Plan) | default rep_delay 250 us | 1 | 0.05 | 10.05 | no | no | no | yes | yes |
| VQC impedance policy (1 circuit, <Z> on 2 qubits) | dedicated QPU (no queue) | short rep_delay 50 us | 1 | 0.01 | 1.01 | no | no | no | yes | yes |
| VQC impedance policy (1 circuit, <Z> on 2 qubits) | cloud, shared (Open Plan) | short rep_delay 50 us | 1 | 0.01 | 10.01 | no | no | no | yes | yes |
| IK-selection QAOA (1 circuit per dish, sampled) | dedicated QPU (no queue) | default rep_delay 250 us | 1 | 0.13 | 1.13 | no | no | no | yes | yes |
| IK-selection QAOA (1 circuit per dish, sampled) | cloud, shared (Open Plan) | default rep_delay 250 us | 1 | 0.13 | 10.13 | no | no | no | yes | yes |
| IK-selection QAOA (1 circuit per dish, sampled) | dedicated QPU (no queue) | short rep_delay 50 us | 1 | 0.03 | 1.03 | no | no | no | yes | yes |
| IK-selection QAOA (1 circuit per dish, sampled) | cloud, shared (Open Plan) | short rep_delay 50 us | 1 | 0.03 | 10.03 | no | no | no | yes | yes |
| task-plan QAOA (2 circuits per table layout) | dedicated QPU (no queue) | default rep_delay 250 us | 2 | 0.51 | 1.51 | no | no | no | yes | yes |
| task-plan QAOA (2 circuits per table layout) | cloud, shared (Open Plan) | default rep_delay 250 us | 2 | 0.51 | 10.51 | no | no | no | yes | yes |
| task-plan QAOA (2 circuits per table layout) | dedicated QPU (no queue) | short rep_delay 50 us | 2 | 0.10 | 1.10 | no | no | no | yes | yes |
| task-plan QAOA (2 circuits per table layout) | cloud, shared (Open Plan) | short rep_delay 50 us | 2 | 0.10 | 10.10 | no | no | no | yes | yes |
