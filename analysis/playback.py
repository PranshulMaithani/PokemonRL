"""Replay a trained policy and record video + trajectory, for documentation.

Loads a checkpoint, plays N episodes in a headless emulator, records the
FULL-RESOLUTION screen (not the downscaled 72x80 the agent sees) to an mp4,
and prints the map-by-map trajectory so you can document where it went and when.

    python analysis/playback.py --checkpoint checkpoints/scratch_ppo_composite_final.pt --episodes 4

Outputs land in analysis/replays/.
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

import numpy as np
import torch
import imageio

from environment import PokemonRedEnv
from environment import ram_map
from agent.networks import PokemonPolicyNetwork

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Human-readable names for early-game map IDs (from the pokered disassembly).
MAP_NAMES = {
    0: "Pallet Town", 1: "Viridian City", 2: "Pewter City", 3: "Cerulean City",
    12: "Route 1", 13: "Route 2", 14: "Route 3", 15: "Route 4",
    40: "Oak's Lab", 38: "Red's House 1F", 39: "Red's House 2F",
    41: "Viridian Mart", 42: "Viridian School", 51: "Viridian Forest",
    59: "Pewter Gym", 58: "Pewter Mart",
}


def map_name(mid):
    return MAP_NAMES.get(mid, f"Map {mid}")


def _upscale(f, k):
    """Nearest-neighbor upscale by integer k — keeps the pixel art crisp."""
    return np.repeat(np.repeat(f, k, axis=0), k, axis=1) if k > 1 else f


def write_video(frames, path, fps=30, upscale=1):
    """Try mp4 (small); fall back to gif if ffmpeg isn't available.

    Upscaling is done one frame at a time in the writer loop so we never hold a
    whole upscaled episode in memory. Lower fps -> slower playback (more detail).
    """
    try:
        with imageio.get_writer(path, fps=fps, macro_block_size=None) as w:
            for f in frames:
                w.append_data(_upscale(f, upscale))
        return path
    except Exception as e:
        gif = os.path.splitext(path)[0] + ".gif"
        imageio.mimsave(gif, [_upscale(f, upscale) for f in frames[::2]], fps=max(fps // 2, 1))
        print(f"  (mp4 failed: {e}; wrote gif instead)")
        return gif


def run_episode(env, policy, device, deterministic, max_steps, frame_stride):
    obs, _ = env.reset()
    frames, trajectory = [], []
    prev_map = None
    for step in range(max_steps):
        screen = torch.as_tensor(obs["screen"], device=device).unsqueeze(0)
        ram = torch.as_tensor(obs["ram"], device=device).unsqueeze(0)
        action, _, _ = policy.act(screen, ram, deterministic=deterministic)
        obs, reward, terminated, truncated, info = env.step(int(action.item()))

        mid = env.pyboy.memory[ram_map.MAP_ID]
        if mid != prev_map:
            trajectory.append((step, mid, map_name(mid)))
            prev_map = mid
        if step % frame_stride == 0:
            frames.append(env.render().copy())
        if terminated or truncated:
            break
    return frames, trajectory, info


def parallel_scan(env_cfg, n_envs, policy, device, min_tiles, min_maps, scan_steps,
                  until_battle=False, target_map=None):
    """Run N envs in lockstep, recording each env's ACTION sequence (cheap ints).
    Stop the instant any env hits the target (a finished battle, or min_maps areas,
    or min_tiles tiles), and return that env's action list. Single-env replay of
    those actions reproduces the life exactly (deterministic emulator + state)."""
    import numpy as np
    from agent.training import make_vec_env

    by_maps = min_maps > 0           # which metric we rank by for the fallback
    envs = make_vec_env(env_cfg, n_envs, async_mode=True)
    obs, _ = envs.reset(seed=0)
    action_hist = [[] for _ in range(n_envs)]
    was_in_battle = np.zeros(n_envs, dtype=bool)
    best = (0, [])                   # (score, actions) of best COMPLETED episode, fallback
    winner = None

    for step in range(scan_steps):
        s = torch.as_tensor(obs["screen"], device=device)
        r = torch.as_tensor(obs["ram"], device=device)
        action, _, _ = policy.act(s, r)
        a = action.cpu().numpy()
        for i in range(n_envs):
            action_hist[i].append(int(a[i]))
        obs, reward, term, trunc, infos = envs.step(a)
        tiles = np.asarray(infos.get("visited_tiles", np.zeros(n_envs)))
        maps = np.asarray(infos.get("visited_maps", np.zeros(n_envs)))
        in_battle = np.asarray(infos.get("in_battle", np.zeros(n_envs)))
        map_ids = np.asarray(infos.get("map_id", -np.ones(n_envs)))
        # For the FALLBACK (target never hit), rank by distinct MAPS when chasing a target map
        # so "best result" = the env that got FURTHEST along the path, not just most tiles.
        score = maps if (by_maps or target_map is not None) else tiles
        target = min_maps if by_maps else min_tiles

        # Robust fallback: remember the FURTHEST-ALONG life seen so far and SNAPSHOT its action
        # history right now, so "render the best" works even when no episode formally completes
        # at the target (the old done-based tracking broke on vector-env autoreset -> empty video).
        j = int(np.argmax(score))
        if score[j] > best[0]:
            best = (int(score[j]), list(action_hist[j]))

        if target_map is not None:
            # Stop the instant any env is STANDING ON the target map -> its action
            # history is the full walk that gets there. Best for "reach Pewter (map 2)".
            at = np.where(map_ids == target_map)[0]
            if len(at):
                i = int(at[0])
                winner = list(action_hist[i])
                print(f"  scan: env {i} REACHED map {target_map} at step {step} "
                      f"({int(maps[i])} maps, {int(tiles[i])} tiles) -> stopping", flush=True)
                break
        elif until_battle:
            # Stop when an env that WAS fighting just left battle -> its action
            # history contains the full walk-up + battle.
            finished = np.where(was_in_battle & (in_battle == 0))[0]
            if len(finished):
                i = int(finished[0])
                winner = list(action_hist[i])
                print(f"  scan: env {i} finished a battle at step {step} -> stopping",
                      flush=True)
                break
            was_in_battle |= in_battle > 0
        else:
            hit = np.where(score >= target)[0]
            if len(hit):
                i = int(hit[0])
                winner = list(action_hist[i])
                print(f"  scan: env {i} hit {int(maps[i])} maps / {int(tiles[i])} tiles "
                      f"at step {step} -> stopping scan", flush=True)
                break

        done = np.logical_or(term, trunc)
        for i in range(n_envs):
            if done[i]:                       # episode reset -> clear this env's action history
                action_hist[i] = []
                was_in_battle[i] = False
        if step % 500 == 0:
            if target_map is not None:
                extra = f"envs ON map {target_map} now: {int((map_ids == target_map).sum())}"
            elif until_battle:
                extra = f"battles seen {int(was_in_battle.sum())}"
            else:
                extra = f"best done-episode {best[0]:>5}"
            print(f"  scan step {step:>6} | live max {'maps' if by_maps else 'tiles'} "
                  f"{int(score.max()):>5} | {extra}", flush=True)

    envs.close()
    if winner is None:
        print(f"  scan: target not hit; using best completed ({best[0]})", flush=True)
        winner = best[1]
    return winner


def replay_actions(env, actions, frame_stride):
    """Replay a fixed action sequence single-env, rendering full-res frames.
    Also detects battle segments (step ranges where in_battle>0) for timestamps."""
    obs, _ = env.reset()
    frames, trajectory, battles = [], [], []
    prev_map = None
    battle_start = None
    info = {}
    for step, a in enumerate(actions):
        obs, reward, terminated, truncated, info = env.step(int(a))
        mid = env.pyboy.memory[ram_map.MAP_ID]
        if mid != prev_map:
            trajectory.append((step, mid, map_name(mid)))
            prev_map = mid
        # Track battle segments.
        if info.get("in_battle", 0) > 0 and battle_start is None:
            battle_start = step
        elif info.get("in_battle", 0) == 0 and battle_start is not None:
            battles.append((battle_start, step))
            battle_start = None
        if step % frame_stride == 0:
            frames.append(env.render().copy())
        if terminated or truncated:
            break
    if battle_start is not None:
        battles.append((battle_start, len(actions)))
    return frames, trajectory, info, battles


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=20480)
    p.add_argument("--deterministic", action="store_true",
                   help="argmax actions (reproducible but can loop). Default: sample.")
    p.add_argument("--frame-stride", type=int, default=1, help="record every Nth agent-step")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--min-tiles", type=int, default=0,
                   help="only SAVE episodes that explored >= this many tiles")
    p.add_argument("--max-tries", type=int, default=0,
                   help="keep sampling episodes (up to this many) until --episodes are saved")
    p.add_argument("--parallel", type=int, default=0,
                   help="parallel-scan with N envs; stop at first env to hit the target, then render it")
    p.add_argument("--min-maps", type=int, default=0,
                   help="parallel target: stop at first env reaching this many distinct maps")
    p.add_argument("--until-battle", action="store_true",
                   help="parallel target: stop at first env to FINISH a battle, then render it")
    p.add_argument("--target-map", type=int, default=None,
                   help="parallel target: stop at first env to REACH this map id (e.g. 2 = Pewter City)")
    p.add_argument("--scan-steps", type=int, default=0,
                   help="max scan steps in parallel mode (default: 3x max-steps)")
    p.add_argument("--upscale", type=int, default=1,
                   help="integer upscale for the rendered video (e.g. 4 = 4x bigger, crisp pixels)")
    p.add_argument("--state", default=os.path.join(REPO, "roms", "start_state.state"),
                   help="save-state to start from (e.g. a Charmander state for the video)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(REPO, "analysis", "replays")
    os.makedirs(out_dir, exist_ok=True)

    env_cfg = {
        "rom_path": os.path.join(REPO, "roms", "Pokemon_Red.gb"),
        "state_path": args.state,
        "reward_fn": "composite", "frame_skip": 24, "screen_size": (72, 80),
        "stack_frames": 4, "max_steps": args.max_steps, "headless": True,
    }
    env = PokemonRedEnv(env_cfg)
    policy = PokemonPolicyNetwork(n_actions=8, stack_frames=4, ram_dim=16).to(device)
    policy.load_state_dict(torch.load(args.checkpoint, map_location=device))
    policy.eval()
    print(f"Loaded {args.checkpoint} | deterministic={args.deterministic}\n")

    # ---- Parallel-scan mode: find a winning life across N envs, then render it once ----
    if args.parallel > 0:
        scan_steps = args.scan_steps or (3 * args.max_steps)
        tgt = (f"reach map {args.target_map}" if args.target_map is not None else
               "first finished battle" if args.until_battle else
               f"{args.min_maps} maps" if args.min_maps > 0 else f"{args.min_tiles} tiles")
        print(f"Parallel scan: {args.parallel} envs, target = {tgt}, up to {scan_steps} steps...",
              flush=True)
        actions = parallel_scan(env_cfg, args.parallel, policy, device,
                                args.min_tiles, args.min_maps, scan_steps,
                                until_battle=args.until_battle, target_map=args.target_map)
        print(f"Rendering the winning life ({len(actions)} steps, {args.upscale}x)...", flush=True)
        frames, traj, info, battles = replay_actions(env, actions, args.frame_stride)
        reached = sorted({t[2] for t in traj})
        tag = f"parallel_{info.get('visited_maps', 0)}maps_{info.get('visited_tiles', 0)}tiles"
        path = write_video(frames, os.path.join(out_dir, f"{tag}.mp4"),
                           fps=args.fps, upscale=args.upscale)
        print(f"\ntiles={info.get('visited_tiles')} badges={info.get('badges')} "
              f"steps={info.get('step')}")
        print(f"maps: {', '.join(reached)}")
        # Battle timestamps in the rendered video (frame index = step/stride, time = frame/fps).
        if battles:
            print("battles in this clip (scrub the video to these times):")
            for bs, be in battles:
                t0 = (bs / args.frame_stride) / args.fps
                t1 = (be / args.frame_stride) / args.fps
                print(f"    steps {bs}-{be}  ->  video {t0:5.1f}s - {t1:5.1f}s")
        else:
            print("(no battles occurred in this life)")
        viri = "  <-- reached Viridian!" if any("Viridian" in m for m in reached) else ""
        print(f"SAVED -> {path}{viri}")
        env.close()
        return

    # Deterministic play is reproducible, so a single attempt is all there is.
    max_tries = 1 if args.deterministic else max(args.max_tries, args.episodes)

    results = []
    saved = 0
    attempt = 0
    while saved < args.episodes and attempt < max_tries:
        attempt += 1
        frames, traj, info = run_episode(
            env, policy, device, args.deterministic, args.max_steps, args.frame_stride
        )
        reached = sorted({t[2] for t in traj})
        tiles = info["visited_tiles"]
        print(f"--- Attempt {attempt} | tiles={tiles} badges={info['badges']} "
              f"steps={info['step']} | maps: {', '.join(reached)}")

        if tiles >= args.min_tiles:
            tag = f"ep{saved}_{tiles}tiles_{info['badges']}badges"
            path = write_video(frames, os.path.join(out_dir, f"{tag}.mp4"), fps=args.fps)
            results.append((saved, info, reached, traj, path))
            saved += 1
            print(f"    SAVED -> {path}")
            print("    trajectory (step -> map):")
            for s, mid, name in traj:
                print(f"        {s:>6}: {name}")
        else:
            print(f"    skipped (below --min-tiles={args.min_tiles})")
        print()

    if saved == 0:
        print(f"[!] No episode reached --min-tiles={args.min_tiles} in {attempt} tries. "
              f"Lower it or raise --max-tries.")
    env.close()
    # Quick leaderboard for documentation.
    print("=== summary (by tiles) ===")
    for ep, info, reached, traj, path in sorted(results, key=lambda r: -r[1]["visited_tiles"]):
        viri = "  <-- reached Viridian!" if any("Viridian" in m for m in reached) else ""
        print(f"  ep{ep}: {info['visited_tiles']:>5} tiles | {len(reached)} maps{viri}")


if __name__ == "__main__":
    main()
