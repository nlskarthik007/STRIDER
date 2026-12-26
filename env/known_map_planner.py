import heapq
import math
from collections import deque
import numpy as np
import mujoco


class KnownMapPlanner:
    """
    Known-map global path planner (Occupancy Grid + Clearance-Weighted A*)
    that integrates directly with STRIDER's 28-D PlanarLidarSensorSuite
    observation vector without modifying the trained LSTM policy.

    Usage:
        planner = KnownMapPlanner.from_mujoco(
            env.model,
            env.data,
            bounds=(0.0, 0.0, 7.0, 7.0),
            start_xy=env.start_xy,
            goal_xy=env.goal_xy,
        )
        obs, reset_lstm, wp_xy = planner.steer_obs(obs, bx, by, yaw, env.max_diag)
    """

    def __init__(
        self,
        occupied: np.ndarray,
        bounds: tuple[float, float, float, float],
        resolution: float,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        robot_radius: float = 0.14,
        clearance_weight: float = 1.8,
        lookahead_dist: float = 0.45,
        terrain_cost: np.ndarray | None = None,
    ):
        self.bounds = bounds  # (xmin, ymin, xmax, ymax)
        self.xmin, self.ymin, self.xmax, self.ymax = bounds
        self.resolution = float(resolution)
        self.raw_occupied = occupied.astype(bool)
        self.ny, self.nx = self.raw_occupied.shape
        self.robot_radius = float(robot_radius)
        self.clearance_weight = float(clearance_weight)
        self.lookahead_dist = float(lookahead_dist)
        self.start_xy = (float(start_xy[0]), float(start_xy[1]))
        self.goal_xy = (float(goal_xy[0]), float(goal_xy[1]))
        self.terrain_cost = terrain_cost

        self.inflated = self._inflate_obstacles(self.raw_occupied, self.robot_radius)
        self.clearance = self._compute_clearance_cells(self.raw_occupied)

        self.grid_path: list[tuple[int, int]] = []
        self.path_xy: list[tuple[float, float]] = []
        self.waypoints_xy: list[tuple[float, float]] = []
        self._progress_idx = 0
        self._last_wp_ang: float | None = None

        self.plan(self.start_xy, self.goal_xy)

    @classmethod
    def from_mujoco(
        cls,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        bounds: tuple[float, float, float, float],
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        resolution: float = 0.05,
        robot_radius: float = 0.14,
        clearance_weight: float = 1.8,
        lookahead_dist: float = 0.45,
        obstacle_prefix: str = "wall_",
        terrain_cost_fn=None,
    ) -> "KnownMapPlanner":
        xmin, ymin, xmax, ymax = bounds
        nx = int(math.ceil((xmax - xmin) / resolution))
        ny = int(math.ceil((ymax - ymin) / resolution))

        xs = xmin + (np.arange(nx, dtype=np.float64) + 0.5) * resolution
        ys = ymin + (np.arange(ny, dtype=np.float64) + 0.5) * resolution
        gx, gy = np.meshgrid(xs, ys)  # shape (ny, nx)

        occupied = np.zeros((ny, nx), dtype=bool)

        for gid in range(model.ngeom):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if not name.startswith(obstacle_prefix):
                continue

            gtype = int(model.geom_type[gid])
            pos = data.geom_xpos[gid]
            cx, cy = float(pos[0]), float(pos[1])
            size = model.geom_size[gid]

            if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                hx, hy = float(size[0]), float(size[1])
                rmat = data.geom_xmat[gid].reshape(3, 3)
                # Project world offsets into box local X-Y axes
                dx = gx - cx
                dy = gy - cy
                lx = np.abs(dx * rmat[0, 0] + dy * rmat[1, 0])
                ly = np.abs(dx * rmat[0, 1] + dy * rmat[1, 1])
                occupied |= (lx <= hx) & (ly <= hy)
            elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                r = float(size[0])
                occupied |= ((gx - cx) ** 2 + (gy - cy) ** 2) <= (r * r)

        terrain_cost = None
        if terrain_cost_fn is not None:
            terrain_cost = np.zeros((ny, nx), dtype=np.float32)
            for iy in range(ny):
                wy = float(ys[iy])
                for ix in range(nx):
                    terrain_cost[iy, ix] = float(terrain_cost_fn(float(xs[ix]), wy))

        return cls(
            occupied=occupied,
            bounds=bounds,
            resolution=resolution,
            start_xy=start_xy,
            goal_xy=goal_xy,
            robot_radius=robot_radius,
            clearance_weight=clearance_weight,
            lookahead_dist=lookahead_dist,
            terrain_cost=terrain_cost,
        )

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        ix = int(math.floor((x - self.xmin) / self.resolution))
        iy = int(math.floor((y - self.ymin) / self.resolution))
        ix = max(0, min(self.nx - 1, ix))
        iy = max(0, min(self.ny - 1, iy))
        return ix, iy

    def grid_to_world(self, ix: int, iy: int) -> tuple[float, float]:
        return (
            self.xmin + (ix + 0.5) * self.resolution,
            self.ymin + (iy + 0.5) * self.resolution,
        )

    def _inflate_obstacles(self, occupied: np.ndarray, radius: float) -> np.ndarray:
        rad_cells = int(math.ceil(radius / self.resolution))
        if rad_cells <= 0:
            return occupied.copy()
        inflated = occupied.copy()
        r2 = (radius / self.resolution) ** 2
        oy, ox = np.where(occupied)
        for dy in range(-rad_cells, rad_cells + 1):
            for dx in range(-rad_cells, rad_cells + 1):
                if dx * dx + dy * dy > r2:
                    continue
                ny_idx = oy + dy
                nx_idx = ox + dx
                valid = (ny_idx >= 0) & (ny_idx < self.ny) & (nx_idx >= 0) & (nx_idx < self.nx)
                inflated[ny_idx[valid], nx_idx[valid]] = True
        return inflated

    def _compute_clearance_cells(self, occupied: np.ndarray) -> np.ndarray:
        """Multi-source BFS distance (in grid cells) to the nearest obstacle."""
        dist = np.full((self.ny, self.nx), np.inf, dtype=np.float32)
        q = deque()
        oy, ox = np.where(occupied)
        for iy, ix in zip(oy.tolist(), ox.tolist()):
            dist[iy, ix] = 0.0
            q.append((ix, iy))

        while q:
            x, y = q.popleft()
            nd = dist[y, x] + 1.0
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx_, ny_ = x + dx, y + dy
                if 0 <= nx_ < self.nx and 0 <= ny_ < self.ny and nd < dist[ny_, nx_]:
                    dist[ny_, nx_] = nd
                    q.append((nx_, ny_))
        return dist

    def _nearest_free_cell(self, start_cell: tuple[int, int], blocked: np.ndarray) -> tuple[int, int] | None:
        sx, sy = start_cell
        if not blocked[sy, sx]:
            return start_cell
        q = deque([start_cell])
        seen = {start_cell}
        while q:
            x, y = q.popleft()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx_, ny_ = x + dx, y + dy
                if 0 <= nx_ < self.nx and 0 <= ny_ < self.ny and (nx_, ny_) not in seen:
                    if not blocked[ny_, nx_]:
                        return (nx_, ny_)
                    seen.add((nx_, ny_))
                    q.append((nx_, ny_))
        return None

    def _astar(self, start_cell: tuple[int, int], goal_cell: tuple[int, int], blocked: np.ndarray):
        sx, sy = start_cell
        gx, gy = goal_cell

        open_heap = [(math.hypot(gx - sx, gy - sy), 0.0, sx, sy)]
        g_score = {start_cell: 0.0}
        parent = {start_cell: None}

        # Soft clearance penalty keeps path centered inside corridors & doorways
        safe_cells = 0.34 / self.resolution
        moves = [
            (1, 0, 1.0),
            (-1, 0, 1.0),
            (0, 1, 1.0),
            (0, -1, 1.0),
            (1, 1, math.sqrt(2.0)),
            (1, -1, math.sqrt(2.0)),
            (-1, 1, math.sqrt(2.0)),
            (-1, -1, math.sqrt(2.0)),
        ]

        while open_heap:
            _, cur_g, x, y = heapq.heappop(open_heap)
            if cur_g > g_score.get((x, y), np.inf) + 1e-6:
                continue
            if (x, y) == goal_cell:
                path = []
                node = goal_cell
                while node is not None:
                    path.append(node)
                    node = parent[node]
                path.reverse()
                return path

            for dx, dy, step_cost in moves:
                nx_, ny_ = x + dx, y + dy
                if not (0 <= nx_ < self.nx and 0 <= ny_ < self.ny):
                    continue
                if blocked[ny_, nx_]:
                    continue
                # Prevent diagonal corner-cutting through walls
                if dx != 0 and dy != 0 and (blocked[y, nx_] or blocked[ny_, x]):
                    continue

                clr = float(self.clearance[ny_, nx_])
                clr_pen = 0.0
                if clr < safe_cells:
                    clr_pen = self.clearance_weight * ((safe_cells - clr) / max(safe_cells, 1.0)) ** 2

                terr_pen = float(self.terrain_cost[ny_, nx_]) if self.terrain_cost is not None else 0.0
                cand_g = cur_g + step_cost * (1.0 + clr_pen + terr_pen)
                key = (nx_, ny_)
                if cand_g < g_score.get(key, np.inf):
                    g_score[key] = cand_g
                    parent[key] = (x, y)
                    h = math.hypot(gx - nx_, gy - ny_)
                    heapq.heappush(open_heap, (cand_g + h, cand_g, nx_, ny_))

        return None

    def _has_line_of_sight(self, c0: tuple[int, int], c1: tuple[int, int], blocked: np.ndarray) -> bool:
        x0, y0 = c0
        x1, y1 = c1
        steps = max(abs(x1 - x0), abs(y1 - y0)) * 2
        if steps == 0:
            return True
        for i in range(steps + 1):
            t = i / steps
            ix = int(round(x0 + t * (x1 - x0)))
            iy = int(round(y0 + t * (y1 - y0)))
            if not (0 <= ix < self.nx and 0 <= iy < self.ny) or blocked[iy, ix]:
                return False
        return True

    def _prune_path(self, grid_path: list[tuple[int, int]], blocked: np.ndarray) -> list[tuple[float, float]]:
        if not grid_path:
            return []
        pruned = [grid_path[0]]
        i = 0
        n = len(grid_path)
        while i < n - 1:
            j = n - 1
            while j > i + 1:
                if self._has_line_of_sight(grid_path[i], grid_path[j], blocked):
                    break
                j -= 1
            pruned.append(grid_path[j])
            i = j
        return [self.grid_to_world(ix, iy) for ix, iy in pruned]

    def plan(self, start_xy: tuple[float, float], goal_xy: tuple[float, float]) -> bool:
        self.start_xy = (float(start_xy[0]), float(start_xy[1]))
        self.goal_xy = (float(goal_xy[0]), float(goal_xy[1]))
        self._progress_idx = 0
        self._last_wp_ang = None

        s_cell = self.world_to_grid(*self.start_xy)
        g_cell = self.world_to_grid(*self.goal_xy)

        # Try full robot-radius inflation first; if a tight doorway blocks it, retry with smaller radius
        for radius in (self.robot_radius, max(0.09, self.robot_radius * 0.72)):
            blocked = self._inflate_obstacles(self.raw_occupied, radius)
            sc = self._nearest_free_cell(s_cell, blocked)
            gc = self._nearest_free_cell(g_cell, blocked)
            if sc is None or gc is None:
                continue
            grid_path = self._astar(sc, gc, blocked)
            if grid_path is not None:
                self.inflated = blocked
                self.grid_path = grid_path
                self.path_xy = [self.grid_to_world(ix, iy) for ix, iy in grid_path]
                self.path_xy[-1] = self.goal_xy
                self.waypoints_xy = self._prune_path(grid_path, blocked)
                self.waypoints_xy[-1] = self.goal_xy
                return True

        self.grid_path = []
        self.path_xy = [self.start_xy, self.goal_xy]
        self.waypoints_xy = [self.start_xy, self.goal_xy]
        return False

    def path_length(self) -> float:
        total = 0.0
        for i in range(1, len(self.path_xy)):
            total += math.hypot(
                self.path_xy[i][0] - self.path_xy[i - 1][0],
                self.path_xy[i][1] - self.path_xy[i - 1][1],
            )
        return total

    def get_lookahead_point(self, x: float, y: float) -> tuple[float, float]:
        if not self.path_xy:
            return self.goal_xy

        # Search locally forward from current progress index to stay monotonic along the path
        n = len(self.path_xy)
        search_end = min(n, self._progress_idx + 40)
        best_idx = self._progress_idx
        best_d2 = 1e18
        for i in range(self._progress_idx, search_end):
            px, py = self.path_xy[i]
            d2 = (px - x) ** 2 + (py - y) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_idx = i
        self._progress_idx = best_idx

        # If robot strayed far off the tracked window (e.g. ice drift), search whole path
        if math.sqrt(best_d2) > 0.65:
            for i in range(n):
                px, py = self.path_xy[i]
                d2 = (px - x) ** 2 + (py - y) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_idx = i
            self._progress_idx = best_idx

        # Walk forward along path up to lookahead_dist, keeping line-of-sight so we never cut corners
        cur_cell = self.world_to_grid(x, y)
        accum = 0.0
        target_idx = best_idx
        last_los_idx = best_idx
        while target_idx < n - 1 and accum < self.lookahead_dist:
            x0, y0 = self.path_xy[target_idx]
            x1, y1 = self.path_xy[target_idx + 1]
            accum += math.hypot(x1 - x0, y1 - y0)
            target_idx += 1
            cand_cell = self.world_to_grid(*self.path_xy[target_idx])
            if self._has_line_of_sight(cur_cell, cand_cell, self.inflated):
                last_los_idx = target_idx
            else:
                break
        # Ensure we always advance at least a bit if standing inside an inflated margin cell
        if last_los_idx == best_idx and best_idx < n - 1:
            last_los_idx = min(best_idx + 3, n - 1)
        return self.path_xy[last_los_idx]

    def steer_obs(
        self,
        obs: np.ndarray,
        x: float,
        y: float,
        yaw: float,
        max_diag: float,
    ) -> tuple[np.ndarray, bool, tuple[float, float]]:
        """
        Rewrite the goal-bearing & visited-sector slots of a 28-D PlanarLidarSensorSuite
        observation to guide STRIDER along the known-map A* path:
          obs[21]    = ego-frame distance norm [-1, 1]
          obs[22]    = cos(relative waypoint bearing)
          obs[23]    = sin(relative waypoint bearing)
          obs[24:28] = -1.0 (unvisited so memory never fights the known plan)
        """
        true_goal_dist = math.hypot(self.goal_xy[0] - x, self.goal_xy[1] - y)
        if true_goal_dist < 0.45:
            wx, wy = self.goal_xy
        else:
            wx, wy = self.get_lookahead_point(x, y)

        dx, dy = wx - x, wy - y
        wp_dist = math.hypot(dx, dy)
        world_ang = math.atan2(dy, dx)
        rel_ang = (world_ang - yaw + math.pi) % (2.0 * math.pi) - math.pi

        reset_lstm = False
        if self._last_wp_ang is not None:
            delta = abs((world_ang - self._last_wp_ang + math.pi) % (2.0 * math.pi) - math.pi)
            if delta > math.radians(100.0):
                reset_lstm = True
        self._last_wp_ang = world_ang

        # Keep distance signal non-zero during mid-route waypoints so the policy maintains cruise speed
        eff_dist = wp_dist if true_goal_dist < 0.45 else max(wp_dist, 0.55)
        euc_norm = float(np.clip((eff_dist / (max_diag + 1e-6)) * 2.0 - 1.0, -1.0, 1.0))

        out = obs.copy()
        out[21] = euc_norm
        out[22] = math.cos(rel_ang)
        out[23] = math.sin(rel_ang)
        out[24:28] = -1.0
        return out, reset_lstm, (wx, wy)
