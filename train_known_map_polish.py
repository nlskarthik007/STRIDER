import os
import sys
import math
import time
import numpy as np
import torch
import torch.nn.functional as F
from sb3_contrib import RecurrentPPO

from eval_7x7_hybrid import Hybrid7x7Env, make_known_map_planner


INIT_CKPT = "checkpoints/unified_lidar_v2_95pct_0hit.zip"
SAVE_CKPT = "checkpoints/unified_lidar_v2_km_polish.zip"


def pure_pursuit_teacher(
    planner,
    obs: np.ndarray,
    bx: float,
    by: float,
    yaw: float,
    goal_xy: tuple[float, float],
) -> np.ndarray:
    """
    Smooth centerline pure-pursuit teacher following KnownMapPlanner's
    clearance-weighted A* path, with local LIDAR side-wall repelling and
    front-obstacle braking. Outputs normalized (v_norm, w_norm) in [-1, 1].
    """
    dist_goal = math.hypot(goal_xy[0] - bx, goal_xy[1] - by)
    wx, wy = goal_xy if dist_goal < 0.45 else planner.get_lookahead_point(bx, by)

    dx, dy = wx - bx, wy - by
    world_ang = math.atan2(dy, dx)
    ang_err = (world_ang - yaw + math.pi) % (2.0 * math.pi) - math.pi

    # Decode 16-ray LIDAR from obs[0:16]
    # obs[0:16] = (log1p(d / 0.18) / log1p(2.0 / 0.18)) * 2 - 1
    log_norm = np.clip((obs[:16] + 1.0) * 0.5, 0.0, 1.0)
    rays = 0.18 * (np.expm1(log_norm * math.log1p(2.0 / 0.18)))

    front_min = float(min(rays[0], rays[1], rays[15]))
    left_min = float(min(rays[2], rays[3], rays[4]))
    right_min = float(min(rays[12], rays[13], rays[14]))

    # Gentle lateral repelling when very close to a wall or doorway jamb
    repel = 0.0
    margin = 0.24
    if left_min < margin:
        repel -= 1.6 * (margin - left_min) / margin
    if right_min < margin:
        repel += 1.6 * (margin - right_min) / margin

    w_cmd = float(np.clip(2.4 * ang_err + repel, -2.6, 2.6))

    # Forward speed scaled by heading alignment and front clearance
    align = max(0.0, math.cos(ang_err))
    if abs(ang_err) > math.radians(70.0):
        v_cmd = 0.03
    elif front_min < 0.20:
        v_cmd = 0.0
        # Back away gently if front is critically blocked
        if abs(ang_err) < math.radians(35.0):
            w_cmd = 1.8 if left_min >= right_min else -1.8
    else:
        clearance_scale = float(np.clip((front_min - 0.16) / 0.40, 0.25, 1.0))
        goal_scale = float(np.clip(dist_goal / 0.45, 0.45, 1.0)) if dist_goal < 0.45 else 1.0
        v_cmd = 0.46 * (0.25 + 0.75 * align) * clearance_scale * goal_scale

    # Inverse of Hybrid7x7Env action mapping:
    # v_cmd = 0.5 * (v_norm + 1.0) * 0.48,  w_cmd = w_norm * 2.60
    v_norm = float(np.clip(2.0 * (v_cmd / 0.48) - 1.0, -1.0, 1.0))
    w_norm = float(np.clip(w_cmd / 2.60, -1.0, 1.0))
    return np.array([v_norm, w_norm], dtype=np.float32)


def eval_seeds(model: RecurrentPPO, seeds: list[int], max_steps: int = 800):
    wins, zero_hits = 0, 0
    times, hits_list = [], []
    for s in seeds:
        env = Hybrid7x7Env(seed=s, noise_enabled=True, render_realtime=False)
        obs, _ = env.reset(seed=s)
        planner = make_known_map_planner(env)
        st, ep, done = None, np.ones((1,), dtype=bool), False
        while not done and env.steps < max_steps:
            bx, by, yaw = env.body_pose()
            obs_in, reset_lstm, _ = planner.steer_obs(obs, bx, by, yaw, env.max_diag)
            if reset_lstm:
                ep = np.ones((1,), dtype=bool)
            a, st = model.predict(obs_in, state=st, episode_start=ep, deterministic=True)
            ep = np.zeros((1,), dtype=bool)
            obs, _, done, _, info = env.step(a)
        if info["is_success"]:
            wins += 1
            times.append(env.steps * 0.1)
            if info["wall_hits"] == 0:
                zero_hits += 1
        hits_list.append(info["wall_hits"])
    avg_t = float(np.mean(times)) if times else 0.0
    return wins, zero_hits, avg_t, float(np.mean(hits_list))


def train_known_map_polish(
    init_ckpt: str = INIT_CKPT,
    save_path: str = SAVE_CKPT,
):
    assert os.path.exists(init_ckpt), f"Missing base checkpoint: {init_ckpt}"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Disjoint seed ranges (eval uses 700..739)
    val_seeds = list(range(800, 812))        # 12 held-out validation arenas
    prefill_seeds = list(range(1000, 1060))  # 60 arenas for initial buffer

    model = RecurrentPPO.load(init_ckpt)
    rng = np.random.default_rng(2029)
    device = model.device
    h_dim = model.policy.lstm_actor.hidden_size
    n_layers = model.policy.lstm_actor.num_layers

    params = [
        p
        for m in (model.policy.lstm_actor, model.policy.mlp_extractor.policy_net, model.policy.action_net)
        if m is not None
        for p in m.parameters()
    ]
    opt = torch.optim.Adam(params, lr=1.2e-4)

    t_start = time.time()
    bw, bz, bt, bh = eval_seeds(model, val_seeds)
    model.save(save_path)
    print(f"=== KNOWN-MAP A* DAGGER POLISH ({init_ckpt} -> {save_path}) ===")
    print(f"[Init Val {len(val_seeds)} arenas] solve: {bw:2d}/{len(val_seeds)} | 0-hit: {bz:2d} | avg_t: {bt:4.1f}s | avg_hits: {bh:6.1f}")

    episodes = []

    def collect_round(seeds: list[int], beta: float, max_steps: int = 550):
        wins, zero_hits = 0, 0
        model.policy.eval()
        for s in seeds:
            env = Hybrid7x7Env(seed=s, noise_enabled=True, render_realtime=False)
            obs, _ = env.reset(seed=s)
            planner = make_known_map_planner(env)
            ep_o, ep_a = [], []
            st, ep_s, done = None, np.ones((1,), dtype=bool), False
            while not done and env.steps < max_steps:
                bx, by, yaw = env.body_pose()
                obs_in, reset_lstm, _ = planner.steer_obs(obs, bx, by, yaw, env.max_diag)
                if reset_lstm:
                    ep_s = np.ones((1,), dtype=bool)
                ea = pure_pursuit_teacher(planner, obs_in, bx, by, yaw, env.goal_xy)
                sa, st = model.predict(obs_in, state=st, episode_start=ep_s, deterministic=True)
                ep_s = np.zeros((1,), dtype=bool)
                ep_o.append(obs_in)
                ep_a.append(ea)
                step_act = ea if (rng.random() < beta) else sa
                obs, _, done, _, info = env.step(step_act)
            if info["is_success"]:
                wins += 1
                if info["wall_hits"] == 0:
                    zero_hits += 1
            if len(ep_o) >= 12:
                episodes.append((np.asarray(ep_o, np.float32), np.asarray(ep_a, np.float32)))
        return wins, zero_hits

    # Pre-fill with teacher-mixed rollouts so the policy sees crisp doorway centering right away
    pw, pz = collect_round(prefill_seeds, beta=0.65)
    print(f"[Pre-fill beta=0.65] {len(episodes)} eps | rollout solve: {pw}/{len(prefill_seeds)} (0-hit: {pz})")

    rounds = [
        (0.35, 1.0e-4, 4, list(range(1100, 1140))),
        (0.18, 6.0e-5, 4, list(range(1200, 1240))),
        (0.05, 3.0e-5, 4, list(range(1300, 1340))),
        (0.00, 1.5e-5, 4, list(range(1400, 1440))),
    ]

    for r, (beta, lr, epochs, r_seeds) in enumerate(rounds):
        for pg in opt.param_groups:
            pg["lr"] = lr

        if r > 0:
            rw, rz = collect_round(r_seeds, beta=beta)
            if len(episodes) > 220:
                episodes = episodes[-220:]
        else:
            rw, rz = pw, pz
            r_seeds = prefill_seeds

        model.policy.train()
        order = np.arange(len(episodes))
        for _ in range(epochs):
            rng.shuffle(order)
            ls = 0.0
            for idx in order:
                o_np, a_np = episodes[idx]
                starts = torch.zeros(len(o_np), dtype=torch.float32, device=device)
                starts[0] = 1.0
                h0 = torch.zeros((n_layers, 1, h_dim), device=device)
                c0 = torch.zeros((n_layers, 1, h_dim), device=device)
                dist, _ = model.policy.get_distribution(
                    torch.as_tensor(o_np, device=device), (h0, c0), starts
                )
                loss = F.smooth_l1_loss(dist.distribution.mean, torch.as_tensor(a_np, device=device))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                ls += float(loss.item())

        vw, vz, vt, vh = eval_seeds(model, val_seeds)
        tag = ""
        # Select best by (solve count, zero-hit count, -avg_hits)
        if (vw, vz, -vh) > (bw, bz, -bh):
            bw, bz, bt, bh = vw, vz, vt, vh
            model.save(save_path)
            tag = " <-- NEW BEST"

        print(
            f"[R{r} beta={beta:.2f} lr={lr:.1e}] rollout: {rw:2d}/{len(r_seeds)} (0-hit: {rz:2d}) "
            f"| L1: {ls/len(episodes):.4f} | val: {vw:2d}/{len(val_seeds)} (0-hit: {vz:2d}, "
            f"t={vt:4.1f}s, hits={vh:6.1f}){tag}"
        )

    elapsed = time.time() - t_start
    print(f"\nDONE in {elapsed/60.0:.1f} min | Best Val: {bw}/{len(val_seeds)} (0-hit: {bz}) | Saved: {save_path}")


if __name__ == "__main__":
    train_known_map_polish()
