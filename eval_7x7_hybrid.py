import os
import sys
import math
import time
import numpy as np

if "--record" in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import mujoco.viewer
from sb3_contrib import RecurrentPPO

from env.lidar_sensor_suite import PlanarLidarSensorSuite
from env.known_map_planner import KnownMapPlanner

ARENA_SIZE = 7.0  # 7m x 7m hybrid arena (7x7 1.0m macro-grid)

TERRAIN_SPECS = {
    "pavement": ("0.78 0.80 0.84 1", "1.00 0.005 0.0001", 0.00),
    "gravel":   ("0.60 0.46 0.34 1", "0.65 0.010 0.0200", 0.22),
    "sand":     ("0.90 0.78 0.36 1", "0.50 0.010 0.0450", 0.45),
    "ice":      ("0.16 0.48 0.78 1", "0.08 0.001 0.0001", 0.00),
    "mud":      ("0.36 0.25 0.18 1", "0.35 0.010 0.0600", 0.85),
}


class Hybrid7x7Env:
    """
    7m x 7m procedural multi-terrain hybrid arena combining:
      - Orthogonal maze corridors with cyclic loops & Euclidean-lure U-traps
      - Open obstacle chambers populated with cylinders, crates & angled baffles
      - Narrow 0.56m doorway re-entries across low-friction Ice & high-drag Mud
      - 5 Voronoi terrain zones (Pavement, Gravel, Sand, Mud, Ice)
    """

    def __init__(self, buggy_xml_path="assets/my_buggy_v2_lidar.xml", seed=700, noise_enabled=True, render_realtime=False):
        self.buggy_xml_path = buggy_xml_path
        self.seed = seed
        self.noise_enabled = noise_enabled
        self.render_realtime = render_realtime

        self.wheel_radius = 0.032
        self.track_width = 0.135
        self.max_wheel_vel = 22.0
        self.ticks_per_step = 20

        self.start_xy = (0.75, 0.75)
        self.goal_xy = (6.25, 6.25)
        self.max_diag = math.hypot(ARENA_SIZE, ARENA_SIZE)

        self.sensors = PlanarLidarSensorSuite(
            num_rays=16,
            max_range=2.0,
            wheel_radius=self.wheel_radius,
            track_width=self.track_width,
            noise_enabled=noise_enabled,
        )
        self.rng = np.random.default_rng(seed)
        self.viewer = None
        self._build_scene(seed)

    def _init_terrain_voronoi(self, rng):
        names = ["pavement", "gravel", "sand", "mud", "ice"]
        pts = []
        for zname in names:
            px = float(rng.uniform(0.8, ARENA_SIZE - 0.8))
            py = float(rng.uniform(0.8, ARENA_SIZE - 0.8))
            if math.hypot(px - self.start_xy[0], py - self.start_xy[1]) < 1.2:
                pts.append((px, py, "pavement"))
            else:
                pts.append((px, py, zname))
        self._voronoi_seeds = pts

    def get_zone(self, x: float, y: float) -> str:
        best_d, best_z = 1e9, "pavement"
        for sx, sy, zn in self._voronoi_seeds:
            d = (x - sx) ** 2 + (y - sy) ** 2
            if d < best_d:
                best_d, best_z = d, zn
        return best_z

    def _build_scene(self, seed: int):
        rng = np.random.default_rng(seed)
        self._init_terrain_voronoi(rng)

        geoms = []
        wh = 0.19
        hh = 0.5 * wh
        ht = 0.025

        def box_wall(name, x0, y0, x1, y1, rgba="0.16 0.18 0.22 1"):
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            hx = max(ht, 0.5 * abs(x1 - x0) + ht)
            hy = max(ht, 0.5 * abs(y1 - y0) + ht)
            geoms.append(
                f'<geom name="wall_{name}" type="box" pos="{cx:.4f} {cy:.4f} {hh:.4f}" '
                f'size="{hx:.4f} {hy:.4f} {hh:.4f}" rgba="{rgba}"/>'
            )

        def doorway_wall_h(name, x0, x1, y, door_x, door_w=0.56):
            if door_x - 0.5 * door_w > x0 + 0.05:
                box_wall(f"{name}_l", x0, y, door_x - 0.5 * door_w, y)
            if x1 > door_x + 0.5 * door_w + 0.05:
                box_wall(f"{name}_r", door_x + 0.5 * door_w, y, x1, y)

        def doorway_wall_v(name, x, y0, y1, door_y, door_w=0.56):
            if door_y - 0.5 * door_w > y0 + 0.05:
                box_wall(f"{name}_b", x, y0, x, door_y - 0.5 * door_w)
            if y1 > door_y + 0.5 * door_w + 0.05:
                box_wall(f"{name}_t", x, door_y + 0.5 * door_w, x, y1)

        # 14 x 14 Multi-Terrain Floor Tiles (0.50m each over 7m x 7m)
        nt = 14
        ts = ARENA_SIZE / nt
        for iy in range(nt):
            for ix in range(nt):
                cx, cy = (ix + 0.5) * ts, (iy + 0.5) * ts
                zname = self.get_zone(cx, cy)
                rgba, fric, _ = TERRAIN_SPECS[zname]
                geoms.append(
                    f'<geom name="tile_{ix}_{iy}" type="box" pos="{cx:.4f} {cy:.4f} -0.025" '
                    f'size="{0.5*ts:.4f} {0.5*ts:.4f} 0.025" rgba="{rgba}" friction="{fric}"/>'
                )

        # Outer 7m x 7m Perimeter
        box_wall("perim_s", 0.0, 0.0, ARENA_SIZE, 0.0)
        box_wall("perim_n", 0.0, ARENA_SIZE, ARENA_SIZE, ARENA_SIZE)
        box_wall("perim_w", 0.0, 0.0, 0.0, ARENA_SIZE)
        box_wall("perim_e", ARENA_SIZE, 0.0, ARENA_SIZE, ARENA_SIZE)

        # Central Hybrid Divider (3.5m) with Narrow Doorways
        d1 = float(rng.uniform(1.1, 2.5))
        d2 = float(rng.uniform(4.4, 5.9))
        d3 = float(rng.uniform(1.1, 2.5))
        d4 = float(rng.uniform(4.4, 5.9))
        doorway_wall_v("mid_v_bot", 3.5, 0.0, 3.5, door_y=d1, door_w=0.56)
        doorway_wall_v("mid_v_top", 3.5, 3.5, 7.0, door_y=d2, door_w=0.56)
        doorway_wall_h("mid_h_left", 0.0, 3.5, 3.5, door_x=d3, door_w=0.56)
        doorway_wall_h("mid_h_right", 3.5, 7.0, 3.5, door_x=d4, door_w=0.56)

        # SE Quadrant: Orthogonal Maze Corridor + Deep Euclidean-Lure U-Trap
        u_top = float(rng.uniform(2.3, 2.9))
        box_wall("se_u_w", 4.3, 0.8, 4.3, u_top)
        box_wall("se_u_n", 4.3, u_top, 6.2, u_top)
        box_wall("se_u_e", 6.2, 1.1, 6.2, u_top)
        box_wall("se_inner", 5.0, 1.5, 5.6, 1.5)

        # NW Quadrant: Angled Baffle Chicane
        yaw1 = float(rng.uniform(18.0, 34.0))
        yaw2 = float(rng.uniform(-34.0, -18.0))
        geoms.append(
            f'<geom name="wall_nw_baf_1" type="box" pos="1.45 4.85 {hh:.4f}" '
            f'euler="0 0 {yaw1:.1f}" size="0.65 {ht:.4f} {hh:.4f}" rgba="0.22 0.30 0.40 1"/>'
        )
        geoms.append(
            f'<geom name="wall_nw_baf_2" type="box" pos="2.25 5.95 {hh:.4f}" '
            f'euler="0 0 {yaw2:.1f}" size="0.65 {ht:.4f} {hh:.4f}" rgba="0.22 0.30 0.40 1"/>'
        )

        # SW & NE Quadrants: Open Obstacle & Pillar Chambers
        keep_clear = [(3.5, d1), (3.5, d2), (d3, 3.5), (d4, 3.5), self.start_xy, self.goal_xy]
        for k in range(14):
            if k % 2 == 0:
                px = float(rng.uniform(0.8, 2.9))
                py = float(rng.uniform(0.8, 2.9))
            else:
                px = float(rng.uniform(4.1, 6.2))
                py = float(rng.uniform(4.1, 6.2))
            if any(math.hypot(px - kx, py - ky) < 0.85 for kx, ky in keep_clear):
                continue
            if k % 3 == 0:
                yaw = float(rng.uniform(0, 180))
                geoms.append(
                    f'<geom name="wall_box_{k}" type="box" pos="{px:.3f} {py:.3f} {hh:.4f}" '
                    f'euler="0 0 {yaw:.1f}" size="0.20 0.14 {hh:.4f}" rgba="0.28 0.34 0.44 1"/>'
                )
            else:
                r = float(rng.uniform(0.13, 0.21))
                geoms.append(
                    f'<geom name="wall_cyl_{k}" type="cylinder" pos="{px:.3f} {py:.3f} {hh:.4f}" '
                    f'size="{r:.3f} {hh:.4f}" rgba="0.88 0.45 0.16 1"/>'
                )

        # Visual Start & Goal pads
        geoms.append(
            f'<geom name="start_pad" type="cylinder" pos="{self.start_xy[0]} {self.start_xy[1]} 0.001" '
            f'size="0.18 0.001" contype="0" conaffinity="0" rgba="0.14 0.80 0.38 0.90"/>'
        )
        geoms.append(
            f'<geom name="goal_pad" type="cylinder" pos="{self.goal_xy[0]} {self.goal_xy[1]} 0.001" '
            f'size="0.22 0.001" contype="0" conaffinity="0" rgba="0.92 0.20 0.22 0.92"/>'
        )

        scene_xml = f"""
        <mujoco model="strider_hybrid_7x7">
          <option timestep="0.005" integrator="RK4"/>
          <visual>
            <global offwidth="1280" offheight="720"/>
            <headlight ambient="0.55 0.55 0.55" diffuse="0.65 0.65 0.65"/>
          </visual>
          <worldbody>
            <light pos="3.5 3.5 9.0" dir="0 0 -1"/>
            {''.join(geoms)}
          </worldbody>
        </mujoco>
        """

        spec = mujoco.MjSpec.from_string(scene_xml)
        bot_spec = mujoco.MjSpec.from_file(self.buggy_xml_path)
        init_yaw = 0.25 * math.pi
        q_init = [math.cos(0.5 * init_yaw), 0.0, 0.0, math.sin(0.5 * init_yaw)]
        frame = spec.worldbody.add_frame(pos=[self.start_xy[0], self.start_xy[1], 0.035], quat=q_init)
        if hasattr(spec, "attach"):
            spec.attach(bot_spec, prefix="bot/", frame=frame)
        else:
            frame.attach_body(bot_spec.worldbody.first_body(), "bot/", "")

        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

        self.sensors.bind(self.model, prefix="bot/")
        self._act_l, self._act_r = 0, 1
        for i in range(self.model.nu):
            name = (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "").lower()
            if "left" in name or name.endswith("_l"):
                self._act_l = i
            elif "right" in name or name.endswith("_r"):
                self._act_r = i

        self._wall_geom_ids = set()
        self._bot_geom_ids = set()
        for g in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if name.startswith("wall_"):
                self._wall_geom_ids.add(g)
            elif name.startswith("bot/"):
                self._bot_geom_ids.add(g)

    def body_pose(self):
        bx, by = float(self.data.qpos[0]), float(self.data.qpos[1])
        w, x, y, z = self.data.qpos[3:7]
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        return bx, by, yaw

    def _count_wall_contacts(self) -> int:
        hits = 0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self._bot_geom_ids and g2 in self._wall_geom_ids) or (
                g2 in self._bot_geom_ids and g1 in self._wall_geom_ids
            ):
                hits += 1
        return hits

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.steps = 0
        self.wall_hits = 0
        self._cur_v = 0.0
        self._cur_w = 0.0
        self._w_err_int = 0.0
        self._prev_v_norm = -1.0
        self._prev_w_norm = 0.0
        self.visited_zones = set()
        self.pose_history = []

        for _ in range(10):
            mujoco.mj_step(self.model, self.data)

        bx, by, yaw = self.body_pose()
        self.sensors.reset_odom(bx, by, yaw)
        obs, _, euc_dist = self.sensors.build_obs(
            self.data, self.rng, self.goal_xy, self.max_diag, self._prev_v_norm, self._prev_w_norm
        )
        return obs, {"euc_dist": euc_dist}

    def step(self, action):
        act = np.asarray(action, dtype=np.float32).reshape(-1)
        v_norm = float(np.clip(act[0], -1.0, 1.0))
        w_norm = float(np.clip(act[1], -1.0, 1.0))

        v_cmd = 0.5 * (v_norm + 1.0) * 0.48
        w_cmd = w_norm * 2.60

        self.steps += 1
        dt = self.model.opt.timestep
        max_dv = 3.0 * dt
        max_dw = 18.0 * dt
        cur_zone = "pavement"

        for _ in range(self.ticks_per_step):
            bx, by, _ = self.body_pose()
            cur_zone = self.get_zone(bx, by)
            self.visited_zones.add(cur_zone)

            drag = TERRAIN_SPECS[cur_zone][2]
            gz = self.sensors.read_gyro_z(self.data, self.rng)
            enc_v, _ = self.sensors.read_wheel_kinematics(self.data, self.rng)
            self.sensors.update_odom(enc_v, gz, dt)

            w_err = w_cmd - gz
            self._w_err_int = float(np.clip(0.95 * self._w_err_int + w_err * dt, -0.35, 0.35))
            w_target = float(np.clip(w_cmd + 0.75 * w_err + 1.40 * self._w_err_int, -4.0, 4.0))

            self._cur_v += float(np.clip(v_cmd - self._cur_v, -max_dv, max_dv))
            self._cur_w += float(np.clip(w_target - self._cur_w, -max_dw, max_dw))

            w_l = (self._cur_v - 0.5 * self._cur_w * self.track_width) / self.wheel_radius
            w_r = (self._cur_v + 0.5 * self._cur_w * self.track_width) / self.wheel_radius
            self.data.ctrl[self._act_l] = float(np.clip(w_l, -self.max_wheel_vel, self.max_wheel_vel))
            self.data.ctrl[self._act_r] = float(np.clip(w_r, -self.max_wheel_vel, self.max_wheel_vel))

            if drag > 0.0:
                vx, vy, wz = float(self.data.qvel[0]), float(self.data.qvel[1]), float(self.data.qvel[5])
                self.data.qfrc_applied[0] = -drag * vx * (1.0 + 2.0 * abs(vx))
                self.data.qfrc_applied[1] = -drag * vy * (1.0 + 2.0 * abs(vy))
                self.data.qfrc_applied[5] = -0.08 * drag * wz
            else:
                self.data.qfrc_applied[:6] = 0.0

            if self.viewer is not None and hasattr(self.viewer, "lock"):
                with self.viewer.lock():
                    mujoco.mj_step(self.model, self.data)
            else:
                mujoco.mj_step(self.model, self.data)

            if self._count_wall_contacts() > 0:
                self.wall_hits += 1

            if self.viewer is not None:
                self.viewer.sync()
                if self.render_realtime:
                    time.sleep(dt)

        bx, by, _ = self.body_pose()
        self.pose_history.append((bx, by))
        obs, _, euc_dist = self.sensors.build_obs(
            self.data, self.rng, self.goal_xy, self.max_diag, v_norm, w_norm
        )
        self._prev_v_norm = v_norm
        self._prev_w_norm = w_norm
        at_goal = euc_dist < 0.28
        done = at_goal or (self.steps >= 1200)  # 120s max for 7m x 7m hybrid arena
        return obs, 0.0, done, False, {
            "is_success": at_goal,
            "wall_hits": self.wall_hits,
            "euc_dist": euc_dist,
            "final_xy": (bx, by),
            "zone": cur_zone,
            "zones": sorted(self.visited_zones),
        }


def greedy_front_sector_policy(obs: np.ndarray) -> np.ndarray:
    """Memoryless reactive front-sector greedy baseline."""
    log_rays = obs[:16]
    rays = 0.18 * (np.exp(log_rays * math.log(1.0 + 2.0 / 0.18)) - 1.0)
    cos_g, sin_g = float(obs[20]), float(obs[21])
    goal_ang = math.atan2(sin_g, cos_g)

    best_ang = None
    best_score = 1e9
    for idx in (12, 13, 14, 15, 0, 1, 2, 3, 4):
        ang = (idx if idx <= 8 else idx - 16) * (2.0 * math.pi / 16.0)
        d = float(rays[idx])
        if d < 0.34:
            continue
        ang_diff = abs((ang - goal_ang + math.pi) % (2.0 * math.pi) - math.pi)
        score = ang_diff - 0.22 * min(d, 1.2)
        if score < best_score:
            best_score = score
            best_ang = ang

    if best_ang is None or float(rays[0]) < 0.24:
        return np.array([-0.85, 0.95], dtype=np.float32)

    v_norm = float(np.clip(2.0 * min(float(rays[0]) / 0.85, 1.0) - 1.0, -0.4, 0.85))
    w_norm = float(np.clip(best_ang / 1.2, -1.0, 1.0))
    return np.array([v_norm, w_norm], dtype=np.float32)


def render_path_overlay(scene, path_xy, stride=3):
    """Draw planned known-map path beads directly into a MuJoCo mjvScene."""
    if not path_xy or scene is None:
        return
    rgba = np.array([0.08, 0.88, 0.96, 0.85], dtype=np.float32)
    size = np.array([0.032, 0.032, 0.008], dtype=np.float64)
    identity = np.eye(3, dtype=np.float64).flatten()
    for i in range(0, len(path_xy), stride):
        if scene.ngeom >= scene.maxgeom:
            break
        px, py = path_xy[i]
        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            size,
            np.array([px, py, 0.012], dtype=np.float64),
            identity,
            rgba,
        )
        scene.ngeom += 1


def make_known_map_planner(env: Hybrid7x7Env) -> KnownMapPlanner:
    return KnownMapPlanner.from_mujoco(
        env.model,
        env.data,
        bounds=(0.0, 0.0, ARENA_SIZE, ARENA_SIZE),
        start_xy=env.start_xy,
        goal_xy=env.goal_xy,
        resolution=0.05,
        robot_radius=0.14,
        clearance_weight=1.8,
        lookahead_dist=0.48,
        obstacle_prefix="wall_",
    )


if __name__ == "__main__":
    ckpt = "checkpoints/unified_lidar_v2_95pct_0hit.zip"
    if "--ckpt" in sys.argv:
        ci = sys.argv.index("--ckpt")
        if ci + 1 < len(sys.argv):
            ckpt = sys.argv[ci + 1]
    model = RecurrentPPO.load(ckpt)
    use_known_map = "--known-map" in sys.argv
    print(f"Loaded checkpoint: {ckpt}")

    if "--view" in sys.argv or "--record" in sys.argv:
        seed = 700
        for arg in sys.argv[1:]:
            if arg.isdigit():
                seed = int(arg)

        is_record = "--record" in sys.argv
        env = Hybrid7x7Env(seed=seed, noise_enabled=True, render_realtime=not is_record)
        obs, _ = env.reset(seed=seed)
        planner = make_known_map_planner(env) if use_known_map else None
        if planner is not None:
            print(
                f"KNOWN-MAP A* PLAN | seed={seed} | len={planner.path_length():.2f}m "
                f"| waypoints={len(planner.waypoints_xy)}"
            )
        st, ep = None, np.ones((1,), dtype=bool)

        if is_record:
            import imageio.v2 as imageio
            suffix = "_known_map" if use_known_map else ""
            out_mp4 = f"hybrid_7x7_seed{seed}{suffix}.mp4"
            renderer = mujoco.Renderer(env.model, height=720, width=1280)
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [3.5, 3.5, 0.0]
            cam.distance = 8.8
            cam.elevation = -78.0
            cam.azimuth = 90.0
            opt = mujoco.MjvOption()
            opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
            writer = imageio.get_writer(out_mp4, fps=30, codec="libx264", quality=8, pixelformat="yuv420p")
            mode_label = "KNOWN-MAP" if use_known_map else "MAP-FREE"
            print(f"RECORDING 7x7 HYBRID ARENA ({mode_label}) seed={seed} -> {out_mp4}")
            while True:
                if planner is not None:
                    bx, by, yaw = env.body_pose()
                    obs_in, reset_lstm, _ = planner.steer_obs(obs, bx, by, yaw, env.max_diag)
                    if reset_lstm:
                        ep = np.ones((1,), dtype=bool)
                else:
                    obs_in = obs
                a, st = model.predict(obs_in, state=st, episode_start=ep, deterministic=True)
                ep = np.zeros((1,), dtype=bool)
                obs, _, done, _, info = env.step(a)
                if env.steps % 2 == 0:
                    renderer.update_scene(env.data, camera=cam, scene_option=opt)
                    if planner is not None:
                        render_path_overlay(renderer.scene, planner.path_xy)
                    writer.append_data(renderer.render())
                if done:
                    print(
                        f"DONE seed={seed} | solved={info['is_success']} | time={env.steps*0.1:.1f}s "
                        f"| hits={info['wall_hits']} | dist={info['euc_dist']:.2f}m | zones={info['zones']}"
                    )
                    for _ in range(30):
                        renderer.update_scene(env.data, camera=cam, scene_option=opt)
                        if planner is not None:
                            render_path_overlay(renderer.scene, planner.path_xy)
                        writer.append_data(renderer.render())
                    break
            writer.close()
            renderer.close()
        else:
            mode_label = "KNOWN-MAP A*" if use_known_map else "MAP-FREE"
            print(f"LIVE 7x7 HYBRID ARENA ({mode_label}) | seed={seed}")
            with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
                env.viewer = viewer
                viewer.cam.lookat[:] = [3.5, 3.5, 0.0]
                viewer.cam.distance = 8.8
                viewer.cam.elevation = -78.0
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
                if planner is not None:
                    render_path_overlay(viewer.user_scn, planner.path_xy)
                while viewer.is_running():
                    if planner is not None:
                        bx, by, yaw = env.body_pose()
                        obs_in, reset_lstm, _ = planner.steer_obs(obs, bx, by, yaw, env.max_diag)
                        if reset_lstm:
                            ep = np.ones((1,), dtype=bool)
                    else:
                        obs_in = obs
                    a, st = model.predict(obs_in, state=st, episode_start=ep, deterministic=True)
                    ep = np.zeros((1,), dtype=bool)
                    obs, _, done, _, info = env.step(a)
                    if done:
                        print(
                            f"DONE seed={seed} | solved={info['is_success']} | time={env.steps*0.1:.1f}s "
                            f"| hits={info['wall_hits']} | dist={info['euc_dist']:.2f}m | zones={info['zones']}"
                        )
                        time.sleep(3.0)
                        break
            os._exit(0)
    else:
        n_seeds = 40
        start_seed = 700
        strider_ok, greedy_ok = 0, 0
        strider_0hit = 0
        failure_seeds = []

        mode_label = "KNOWN-MAP A* + STRIDER" if use_known_map else "MAP-FREE STRIDER"
        print(
            f"Benchmarking 7x7 Multi-Terrain Hybrid Arenas [{mode_label}] "
            f"({n_seeds} seeds: {start_seed}..{start_seed+n_seeds-1})..."
        )
        for s in range(start_seed, start_seed + n_seeds):
            env = Hybrid7x7Env(seed=s, noise_enabled=True, render_realtime=False)
            obs, _ = env.reset(seed=s)
            planner = make_known_map_planner(env) if use_known_map else None
            st, ep, done = None, np.ones((1,), dtype=bool), False
            while not done:
                if planner is not None:
                    bx, by, yaw = env.body_pose()
                    obs_in, reset_lstm, _ = planner.steer_obs(obs, bx, by, yaw, env.max_diag)
                    if reset_lstm:
                        ep = np.ones((1,), dtype=bool)
                else:
                    obs_in = obs
                a, st = model.predict(obs_in, state=st, episode_start=ep, deterministic=True)
                ep = np.zeros((1,), dtype=bool)
                obs, _, done, _, info_s = env.step(a)

            obs, _ = env.reset(seed=s)
            done = False
            while not done:
                a = greedy_front_sector_policy(obs)
                obs, _, done, _, info_g = env.step(a)

            if info_s["is_success"]:
                strider_ok += 1
                if info_s["wall_hits"] == 0:
                    strider_0hit += 1
            else:
                failure_seeds.append((s, info_s["final_xy"], info_s["euc_dist"], info_s["wall_hits"], info_s["zone"]))
                print(
                    f"[STRIDER FAIL] seed={s} | stuck_xy=({info_s['final_xy'][0]:.2f}, {info_s['final_xy'][1]:.2f}) "
                    f"| dist={info_s['euc_dist']:.2f}m | hits={info_s['wall_hits']} | zone={info_s['zone']} | greedy_solved={info_g['is_success']}"
                )

            if info_g["is_success"]:
                greedy_ok += 1

        print("\n" + "=" * 78)
        print(f"7x7 MULTI-TERRAIN HYBRID ARENA RESULTS ({n_seeds} unseen arenas) [{mode_label}]:")
        print(f"  {mode_label:<25}: {strider_ok}/{n_seeds} ({100.0*strider_ok/n_seeds:.1f}%) | Zero-Hit Solves: {strider_0hit}/{strider_ok}")
        print(f"  Greedy Front-Sector Rule : {greedy_ok}/{n_seeds} ({100.0*greedy_ok/n_seeds:.1f}%)")
        print(f"  Failure Seed IDs         : {[f[0] for f in failure_seeds]}")
        print("Inspect live (map-free)   : LC_ALL=C.UTF-8 python3 eval_7x7_hybrid.py --view <SEED>")
        print("Inspect live (known-map)  : LC_ALL=C.UTF-8 python3 eval_7x7_hybrid.py --view --known-map <SEED>")
        print("Record video (known-map)  : python3 eval_7x7_hybrid.py --record --known-map <SEED>")
