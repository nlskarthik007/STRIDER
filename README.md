<div align="center">

<img src="assets/hero.svg" alt="STRIDER — RL_buggy_2.0 Unified LIDAR Animated Banner" width="100%" />

<br />

<img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=16&duration=2500&pause=800&color=38BDF8&center=true&vCenter=true&width=780&lines=STRIDER+%E2%80%A2+95.0%25+Held-Out+Solve+Rate+%E2%80%A2+100%25+Zero-Collision+Solves;16-Ray+360%C2%B0+Log-Scale+Planar+LIDAR+%2B+192-Unit+LSTM;Multi-Terrain+Physics%3A+Pavement%2C+Gravel%2C+Sand%2C+Mud+%26+Ice;One+Unified+Policy%3A+90%C2%B0+Mazes%2C+Hairpins%2C+Arenas+%26+Backtracking" alt="Typing Animation" />

<p>
  <img src="https://img.shields.io/badge/Agent-STRIDER_v2.0-38BDF8?style=flat-square" />
  <img src="https://img.shields.io/badge/MuJoCo-3.1%2B-0284C7?style=flat-square" />
  <img src="https://img.shields.io/badge/PyTorch-RecurrentPPO_%2B_DAgger-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Control-200Hz%20Z--Gyro%20PI-10B981?style=flat-square" />
  <img src="https://img.shields.io/badge/Sensors-16--Ray%20360%C2%B0%20LIDAR-F59E0B?style=flat-square" />
</p>

</div>

---

## Meet STRIDER

**STRIDER** (*Spatial Terrain-Responsive Intelligent Differential-drive Explorer*) is the second-generation autonomous navigation agent in **`RL_buggy_2.0`**. Built on a 16-ray 360° planar LIDAR sensor suite, a 192-unit PyTorch LSTM policy trained via Unified DAgger, and a 200 Hz leaky Z-gyro PI inner loop, STRIDER navigates unseen mazes, low-friction ice hairpins, high-drag mud chambers, and blind dead ends with **zero global map input** and **zero wall collisions**.

---

## Quantitative Highlights

<div align="center">
  <img src="assets/metrics.svg" alt="Animated Unified V2 Telemetry Dashboard" width="100%" />
</div>

<br />

| Category | Specification | Measured Value |
| :--- | :--- | :--- |
| **Held-Out Benchmark** | 40 Unseen Multi-Zone Maps (4 Families) | **95.0% (`38/40`)** (`10/10` on `ortho`, `curve`, `open`) |
| **Stress-Test Benchmark** | 80 Unseen Multi-Zone Maps (Noise ON) | **92.5% (`74/80`)** across all 4 geometry families |
| **Known-Map A\* (7×7 Hybrid)** | 40 Unseen Hybrid Arenas (`--known-map` + `km_polish`) | **100.0% (`40/40`)** • **40/40 zero-hit** |
| **All-Terrain Known vs Unknown** | 6 Terrains × 10 Fresh Unseen Seeds (`900..909`) | **60/60 (100%)** known-map vs **55/60 (91.7%)** unknown-map (**2.4× faster**) |
| **Collision Safety** | Zero-Hit Rate Across All Solved Runs | **100% (`38/38` held-out, `74/74` stress test)** |
| **Showcase Gauntlet** | 4.25 × 4.25 m 5-Terrain Dead-End Course | **50.8 s** • **0 wall hits** • **180° backtracking** |
| **Policy Interface** | Observation / Continuous Action Space | **28-dim** local vector / **Box(2)** (`v`, `ω`) at **10 Hz** |
| **Low-Level Control** | Z-Gyro PI Inner Loop / Max Linear Speed | **200 Hz** (`5 ms` RK4 tick) / **0.48 m/s** (`Kp=0.75, Ki=1.40`) |
| **Robot Kinematics** | Wheel Radius / Track Width / Max Wheel Vel | **r = 0.032 m** / **L = 0.135 m** / **22.0 rad/s** |
| **Sensor Suite** | Planar LIDAR / Cutoff / Near-Field Encoding | **16-ray 360°** (`22.5°` step) / **2.0 m** / `log1p(d/0.18)` |
| **Training Pipeline** | Expert Teacher + 10-Round Unified DAgger | **100% (`20/20`, 0-hit)** Dijkstra+LOS → **192-unit LSTM** |

---

## What Changed from `RL_Maze_Buggy` (v1.0) to STRIDER (`2.0`)

While **v1.0** solved orthogonal grid mazes (`5×5` to `7×7`) using discrete cell-by-cell moves on uniform flat terrain, **STRIDER (`RL_buggy_2.0`)** upgrades perception, control, physics, and training into a **single continuous-control policy** that generalizes across arbitrary geometries and surface frictions with zero mode routers:

| Dimension | `RL_Maze_Buggy` (v1.0) | STRIDER (`RL_buggy_2.0`) |
| :--- | :--- | :--- |
| **LIDAR Perception** | 6 forward-biased ToF rays (`1.2 m` linear) | **16-ray 360° planar LIDAR** (`2.0 m` cutoff) with **log-scale near-field encoding** (`log1p(d / 0.18)`) for 3× shoulder resolution |
| **Geometry Scope** | Orthogonal `90°` grid corridors only | **4 unified map families:** `ortho_maze`, `curve_track` (hairpins, chicanes, pinches), `open_arena` (pillars, boxes, baffles), `hybrid_arena` |
| **Terrain Physics** | Uniform flat floor friction | **5 multi-zone surfaces:** `Pavement` ($\mu=1.00$), `Gravel` ($\mu=0.65$), `Sand` ($\mu=0.50$), `Mud` ($\mu=0.35$), `Ice` ($\mu=0.08$) + quadratic drag |
| **Action & Control** | `Discrete(4)` cell steps (`0.30 m` stride) | **Continuous `(v, ω)` velocity control (`10 Hz`)** stabilized by a **200 Hz leaky Z-gyro PI yaw-rate inner loop** |
| **Spatial Memory** | Cell-stepped LSTM + cardinal flags | **28-D continuous state** with **4-sector dead-reckoned odometry visited-density memory** + 192-unit LSTM |
| **Teacher & Training** | Grid BFS imitation + PPO | **Universal Centerline Teacher** (clearance-weighted Dijkstra + LOS Pure Pursuit) + **10-Round Unified DAgger** |

---

## Live Multi-Terrain Showcase Gauntlet

STRIDER (`checkpoints/unified_lidar_v2_95pct_0hit.zip`) solving a custom **4.25 m × 4.25 m** gauntlet combining **90° maze turns**, a **blind L-shaped Euclidean-lure dead end with 180° backtracking**, a **continuous 180° low-friction Ice hairpin ($\mu = 0.08$)**, **high-drag Sand**, and an **open Mud pillar chamber**—with **0 wall hits**:

PASTE_SHOWCASE_VIDEO_HERE

---

## Architecture

STRIDER decouples **continuous high-level navigation & memory** from **high-frequency slip-compensated wheel control** into a two-tier hierarchy. Separating strategic pathing from fast yaw-rate stabilization allows one frozen LSTM policy to handle ice hairpins, mud drag, open pillar chambers, and narrow doorway re-entries without mode switching.

<div align="center">
  <img src="assets/architecture.svg" alt="Animated Unified 16-Ray LIDAR + Recurrent LSTM + Z-Gyro PI Architecture" width="100%" />
</div>

<br />

- **Local Perception (`28-Dim`):** Never receives a global map. At `10 Hz`, STRIDER fuses **16 log-scaled 360° LIDAR rays** (`log1p(d / 0.18)`, `2.0 m` cutoff), **4 noisy kinematic channels** (encoder speed, Z-gyro rate, previous `v, ω`), a **4-D ego-frame goal vector**, and a **4-sector odometry visited-density tracker**.
- **High-Level Policy (`192-Unit LSTM`):** Trained via **10-round Unified DAgger** against a `100% (0-hit)` clearance-weighted Dijkstra + LOS Pure Pursuit teacher across all four map families, outputting smooth continuous `(v, ω)` commands and using recurrent memory to backtrack out of blind dead ends.
- **Low-Level Controller (`200 Hz Leaky Z-Gyro PI`):** Runs every `5 ms` MuJoCo `RK4` tick, feeding Z-gyro yaw rate into a leaky PI loop (`Kp = 0.75`, `Ki = 1.40`) with slew-rate limiting to suppress lateral drift on ice ($\mu = 0.08$) and execute zero-radius `180°` pivots.
- **Multi-Zone Terrain Physics:** Voronoi surface patches dynamically modulate sliding/torsional/rolling friction and quadratic velocity drag across `Pavement`, `Gravel`, `Sand`, `Mud`, and `Ice` while preserving exact `0.000 m` raycast calibration.

---

## Known-Map Global Navigation (`env/known_map_planner.py`)

In addition to map-free exploration, STRIDER now supports **known-map scenarios** by pairing a reusable global planner (`KnownMapPlanner`) with the same 192-unit LSTM local controller:

- **Direct MuJoCo Map Extraction (`KnownMapPlanner.from_mujoco`):** Builds a 2D occupancy grid directly from compiled `wall_*` boxes (including rotated baffles) and cylinders—no duplicated map definitions needed.
- **Clearance-Weighted A\*:** Inflates obstacles by `robot_radius = 0.14 m` (with fallback retry for tight gaps) and uses a multi-source BFS distance-to-wall field so paths stay centered inside corridors and `0.56 m` doorways.
- **Line-of-Sight Waypoint Tracking:** Prunes paths and enforces line-of-sight on lookahead waypoints so the buggy never cuts around wall corners or U-trap tips.
- **Seamless Policy Interface (`steer_obs`):** Feeds ego-frame distance & bearing into the exact `PlanarLidarSensorSuite` observation slots (`obs[21:24]`), clears visited density (`obs[24:28] = -1.0`), and resets the LSTM hidden state on sharp reversals (`>100°`).
- **Visual Path Overlay:** Draws the planned A\* path as cyan floor markers in `--view` and `--record` modes.

### Known-Map vs Unknown-Map Benchmarks (Sensor Noise ON)

#### 40 Unseen 7×7 Multi-Terrain Hybrid Arenas (`seeds 700..739`)
| Configuration | Solve Rate | Zero-Hit Solves | Failure Seeds |
| :--- | :--- | :--- | :--- |
| Map-Free STRIDER (`95pct_0hit`) | `31/40` (`77.5%`) | `26/31` | `[704, 705, 706, 708, 712, 714, 722, 724, 733]` |
| Known-Map A\* + STRIDER (`95pct_0hit`) | `36/40` (`90.0%`) | `33/36` | `[700, 714, 718, 733]` |
| **Known-Map A\* + Polished STRIDER (`km_polish`)** | **`40/40` (`100.0%`)** | **`40/40`** | **`[]`** |
| Greedy Front-Sector Rule | `0/40` (`0.0%`) | `0/0` | all |

#### Across All 6 Terrain Conditions (`10` Fresh Unseen Seeds `900..909` per Terrain)
| Terrain | Known-Map A\* (`km_polish`) | Unknown-Map (`95pct_0hit`) | Speedup |
| :--- | :--- | :--- | :--- |
| `pavement` | `10/10` (`0-hit: 10`) · `20.9s` · `0` hits | `10/10` (`0-hit: 9`) · `47.2s` · `2` avg hits | **2.3×** |
| `gravel` | `10/10` (`0-hit: 10`) · `20.8s` · `0` hits | `7/10` (`0-hit: 6`) · `53.4s` · `1963` avg hits | **2.6×** |
| `sand` | `10/10` (`0-hit: 10`) · `20.8s` · `0` hits | `10/10` (`0-hit: 10`) · `59.1s` · `0` hits | **2.8×** |
| `ice` | `10/10` (`0-hit: 10`) · `20.9s` · `0` hits | `10/10` (`0-hit: 9`) · `47.2s` · `2` avg hits | **2.3×** |
| `mud` | `10/10` (`0-hit: 10`) · `21.7s` · `0` hits | `9/10` (`0-hit: 9`) · `53.1s` · `0` hits | **2.4×** |
| `multi_zone` | `10/10` (`0-hit: 10`) · `20.9s` · `0` hits | `9/10` (`0-hit: 9`) · `42.8s` · `0` hits | **2.0×** |
| **TOTAL** | **`60/60` (`100.0%`) · `0-hit: 60/60`** | **`55/60` (`91.7%`) · `0-hit: 52/55`** | **~2.4×** |

---

## Quick Setup & Running Guide

### 1. Clone & Create Virtual Environment
```bash
git clone https://github.com/nlskarthik007/STRIDER.git
cd STRIDER

python3 -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows PowerShell
```

### 2. Install Dependencies
Requires **Python 3.10+**:
```bash
pip install --upgrade pip
pip install mujoco gymnasium stable-baselines3 sb3-contrib torch numpy "imageio[ffmpeg]"
```

### 3. Run the Pre-Trained Unified Agent (Map-Free)
- **40-Map Held-Out Benchmark across all 4 geometry/terrain families:**
  ```bash
  python3 train_unified_v2.py --eval checkpoints/unified_lidar_v2_95pct_0hit.zip
  ```
- **Interactive 3D Viewer (`ortho_maze` | `curve_track` | `open_arena` | `hybrid_arena`):**
  ```bash
  LC_ALL=C.UTF-8 python3 train_unified_v2.py --view hybrid_arena 9803 checkpoints/unified_lidar_v2_95pct_0hit.zip
  ```

### 4. Run 7×7 Hybrid Arenas (Map-Free & Known-Map A\*)
```bash
# Headless 40-seed benchmark (map-free)
python3 eval_7x7_hybrid.py

# Headless 40-seed benchmark (known-map A* with polished checkpoint)
python3 eval_7x7_hybrid.py --known-map --ckpt checkpoints/unified_lidar_v2_km_polish.zip

# Live 3D MuJoCo viewer with cyan planned path overlay
LC_ALL=C.UTF-8 python3 eval_7x7_hybrid.py --view --known-map --ckpt checkpoints/unified_lidar_v2_km_polish.zip 714

# Record video with planned path overlay
python3 eval_7x7_hybrid.py --record --known-map --ckpt checkpoints/unified_lidar_v2_km_polish.zip 714
```

### 5. Train the Known-Map DAgger Polish Checkpoint
```bash
python3 train_known_map_polish.py
```
Fine-tunes `checkpoints/unified_lidar_v2_95pct_0hit.zip` into `checkpoints/unified_lidar_v2_km_polish.zip` using 4 DAgger rounds on disjoint training seeds (`1000..1439`) with held-out validation (`800..811`).

