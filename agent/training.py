"""Training loop for our from-scratch PPO, driving N parallel emulators.

The flow per "update":
  1. COLLECT: step all N envs for n_steps, storing experience in the buffer.
  2. GAE:     compute advantages + returns from the collected rewards.
  3. UPDATE:  run PPO's clipped objective for n_epochs over the rollout.
  4. LOG:     episode return, badges, exploration, the diagnostics we learned.
"""
import os
import time
import csv

import numpy as np
import torch
import gymnasium as gym

from environment import PokemonRedEnv
from environment import ram_map
from agent.networks import PokemonPolicyNetwork
from agent.ppo import PPO
from agent.memory import RolloutBuffer


def make_vec_env(env_config, n_envs, async_mode=True):
    """Build N copies of the env. Async = each on its own process/core (fast).
    Each env gets a unique env_idx so it can persist its own Go-Explore archive."""
    def make_thunk(idx):
        cfg = dict(env_config, env_idx=idx)   # per-env copy with a unique index
        def thunk():
            return PokemonRedEnv(cfg)
        return thunk
    fns = [make_thunk(i) for i in range(n_envs)]
    if async_mode:
        return gym.vector.AsyncVectorEnv(fns)
    return gym.vector.SyncVectorEnv(fns)


def info_scalar(infos, key, reduce=np.max):
    """Pull a scalar metric out of gymnasium's batched vector infos, robustly."""
    if isinstance(infos, dict) and key in infos:
        vals = np.asarray(infos[key], dtype=np.float64)
        if vals.size:
            return float(reduce(vals))
    return None


def grouped_by_origin(infos):
    """Group the live per-env stats by START AREA (where each env's life began:
    Pallet if base, or whatever cell Go-Explore branched into). Returns formatted
    lines so we can see, e.g., 'Forest-start bots: n=8, party 3.1, lvl 28, maps 16'
    next to 'Pallet-start bots: n=12, party 1.4, lvl 12, maps 7' — i.e. how the
    cohorts at each frontier are actually doing."""
    import importlib
    ram_map = importlib.import_module("environment.ram_map")
    if not (isinstance(infos, dict) and "start_map" in infos):
        return ""
    sm  = np.asarray(infos["start_map"]).astype(int)
    ps  = np.asarray(infos.get("party_size", np.zeros_like(sm))).astype(float)
    ls  = np.asarray(infos.get("level_sum",  np.zeros_like(sm))).astype(float)
    vm  = np.asarray(infos.get("visited_maps", np.zeros_like(sm))).astype(float)
    mid = np.asarray(infos.get("map_id", sm)).astype(int)
    op  = np.asarray(infos.get("max_op_level", np.zeros_like(sm))).astype(float)
    hp  = np.asarray(infos.get("hp_fraction", np.ones_like(sm))).astype(float)
    ko  = np.asarray(infos.get("blackouts", np.zeros_like(sm))).astype(float)
    from collections import Counter
    lines = []
    for area in sorted(set(sm.tolist())):
        msk = sm == area
        n = int(msk.sum())
        # "now" = the SPREAD of where this cohort currently is (top areas w/ counts), so a
        # single env that's pushed into the Forest is visible instead of masked by the mode.
        spread = ", ".join(f"{ram_map.map_name(m)}x{c}"
                           for m, c in Counter(mid[msk].tolist()).most_common(3))
        lines.append(
            f"      [{ram_map.map_name(area):<16}] n={n:<2d} | party {ps[msk].mean():.1f} "
            f"| lvl {ls[msk].mean():>3.0f} (avg {ls[msk].sum()/max(ps[msk].sum(),1e-6):.1f}) "
            f"| maps {vm[msk].mean():.1f} | maxop {op[msk].max():.0f} "
            f"| hp {hp[msk].mean()*100:.0f}% | KO {ko[msk].mean():.1f} | now: {spread}"
        )
    return "\n".join(lines)


def train(config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_envs = config.get("n_envs", 8)
    n_steps = config.get("rollout_steps", 128)
    total_steps = config.get("total_steps", 2_000_000)
    exp_name = config.get("exp_name", "scratch_ppo")

    env_config = {
        "rom_path": config["rom_path"],
        "state_path": config["state_path"],
        "reward_fn": config.get("reward_fn", "composite"),
        "frame_skip": config.get("frame_skip", 24),
        "screen_size": tuple(config.get("screen_size", (72, 80))),
        "stack_frames": config.get("stack_frames", 4),
        "max_steps": config.get("max_steps", 20480),
        "headless": True,
        # Go-Explore flags must be forwarded to the env (this was missing -> arch 0).
        "combat_mode": config.get("combat_mode", False),   # exp008: smart-combat (trainer/gym + leveling)
        "forest_assist": config.get("forest_assist", False),  # exp008: northward gradient through the Forest
        "go_explore": config.get("go_explore", False),
        "go_explore_p": config.get("go_explore_p", 0.8),
        "go_explore_cap": config.get("go_explore_cap", 400),
        "start_states": config.get("start_states"),   # multi-start (list) or None
        # Archive persistence: each env saves/loads its own archive here, so the
        # frontier + team survive --resume instead of being wiped to Pallet.
        "archive_dir": os.path.join("checkpoints", f"{exp_name}_archive"),
        "load_archive": config.get("resume", False),  # only reload on a resume
    }

    envs = make_vec_env(env_config, n_envs, async_mode=config.get("async_envs", True))
    screen_shape = (env_config["stack_frames"], *env_config["screen_size"])
    ram_dim = 16

    policy = PokemonPolicyNetwork(
        n_actions=8, stack_frames=env_config["stack_frames"], ram_dim=ram_dim
    ).to(device)
    # Optional WARM-START: load pretrained weights (a state_dict) as the starting policy, but
    # keep a FRESH optimizer + counters. Lets a curriculum run begin from an agent that already
    # knows how to move/fight instead of cold-starting random (which stalls on a strict reward).
    init_policy = config.get("init_policy")
    if init_policy and os.path.exists(init_policy):
        policy.load_state_dict(torch.load(init_policy, map_location=device))
        print(f"[init] warm-started policy from {init_policy}", flush=True)
    ppo = PPO(policy, config, device)
    buffer = RolloutBuffer(n_steps, n_envs, screen_shape, ram_dim, device)

    # --- W&B is optional; default to console + CSV so there's no login friction ---
    use_wandb = config.get("wandb", False)
    if use_wandb:
        import wandb
        wandb.init(project="pokemon-rl", name=exp_name, config=config)
    os.makedirs("logs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    resume_path = os.path.join("checkpoints", f"{exp_name}_resume.pt")

    obs, _ = envs.reset(seed=config.get("seed", 0))
    # Per-env running episode accumulators (for logging episode returns).
    ep_ret = np.zeros(n_envs, dtype=np.float64)
    ep_len = np.zeros(n_envs, dtype=np.int64)
    recent_returns, recent_lengths = [], []

    global_step = 0
    best_badges = 0
    best_ep_rew = float("-inf")
    discovered_maps = set()   # for live "reached <area>" announcements
    max_party_seen = 1        # for "caught a Pokemon!" announcements
    max_level_seen = 0
    max_events_seen = 0
    n_updates = total_steps // (n_steps * n_envs)
    start_update = 1

    # --- Resume: continue a previous run if --resume and a resume checkpoint exists ---
    resuming = config.get("resume", False) and os.path.exists(resume_path)
    if resuming:
        ckpt = torch.load(resume_path, map_location=device)
        policy.load_state_dict(ckpt["policy"])
        ppo.optimizer.load_state_dict(ckpt["optimizer"])
        best_badges = ckpt["best_badges"]
        # NOTE: deliberately DON'T restore discovered_maps / max_party_seen — we want
        # the ">> reached / CAUGHT" feed to replay FROM SCRATCH each run, so you can
        # watch the agent re-discover Pallet -> Viridian -> Forest live on every resume.
        if config.get("reset_counters", False):
            # Keep the trained brain + optimizer + (persisted) archive, but restart the
            # step/update counters at 0 -> a fresh full total_steps budget and a fresh
            # LR-anneal schedule. best_ep_rew reset too (reward scale changed).
            global_step = 0
            start_update = 1
            best_ep_rew = float("-inf")
            print(f"[resume] {exp_name}: policy KEPT, counters RESET to 0 "
                  f"(fresh {total_steps:,}-step budget)", flush=True)
        else:
            global_step = ckpt["global_step"]
            best_ep_rew = ckpt["best_ep_rew"]
            start_update = ckpt["update"] + 1
            print(f"[resume] continuing {exp_name} from update {start_update}, "
                  f"step {global_step:,} (best_ep_rew {best_ep_rew:.1f})", flush=True)

    # CSV: append when resuming (keep history), else fresh with a header.
    csv_path = os.path.join("logs", f"{exp_name}.csv")
    csv_file = open(csv_path, "a" if resuming else "w", newline="")
    csv_writer = csv.writer(csv_file)
    if not resuming:
        csv_writer.writerow(["update", "global_step", "sps", "win_rew", "ep_rew_mean", "ep_len_mean",
                             "badges", "event_flags", "max_op_level", "quest_stage_mean", "quest_stage_max",
                             "visited_tiles_max", "visited_tiles_mean", "visited_maps", "level_sum_max",
                             "party_size_mean", "avg_level", "pokedex", "archive_size",
                             "pg_loss", "vf_loss", "entropy", "approx_kl", "clip_frac"])

    start_time = time.time()
    global_step_at_start = global_step   # for an honest post-resume sps

    base_lr = config.get("lr", 2.5e-4)
    anneal_lr = config.get("anneal_lr", True)
    checkpoint_every = config.get("checkpoint_every", 100)

    for update in range(start_update, n_updates + 1):
        # Linearly decay the learning rate to 0 over training. Smaller steps late
        # keep approx_kl from drifting up as advantages grow (a '37 details' fix).
        if anneal_lr:
            lr_now = base_lr * (1.0 - (update - 1) / n_updates)
            for g in ppo.optimizer.param_groups:
                g["lr"] = lr_now

        buffer.reset()

        for _ in range(n_steps):
            screen_t = torch.as_tensor(obs["screen"], device=device)
            ram_t = torch.as_tensor(obs["ram"], device=device)
            action, log_prob, value = policy.act(screen_t, ram_t)

            a = action.cpu().numpy()
            next_obs, reward, terminated, truncated, infos = envs.step(a)

            # done for GAE = real episode end (blackout), NOT time-limit truncation.
            buffer.add(obs["screen"], obs["ram"], a,
                       log_prob.cpu().numpy(), reward, value.cpu().numpy(),
                       terminated.astype(np.float32))

            ep_ret += reward
            ep_len += 1
            done = np.logical_or(terminated, truncated)
            for i in np.where(done)[0]:
                recent_returns.append(ep_ret[i]); recent_lengths.append(ep_len[i])
                ep_ret[i] = 0.0; ep_len[i] = 0
            recent_returns = recent_returns[-100:]
            recent_lengths = recent_lengths[-100:]

            # Live ACHIEVEMENT announcements: new area, first catch, BADGE.
            step_now = global_step + n_envs
            mids = infos.get("map_id")
            starts = infos.get("start_map")
            if mids is not None:
                mids_a = np.asarray(mids).astype(int)
                starts_a = np.asarray(starts).astype(int) if starts is not None else None
                for m in np.unique(mids_a):
                    if m not in discovered_maps:
                        discovered_maps.add(int(m))
                        # Tag with WHERE the bot that got here started from (its origin),
                        # so you see the frontier handoffs: "a Viridian bot reached Forest".
                        origin = ""
                        if starts_a is not None:
                            o = int(starts_a[mids_a == m][0])
                            if o != m:
                                origin = f" (from a {ram_map.map_name(o)} start)"
                        print(f"  >> reached {ram_map.map_name(m)} (map {int(m)}){origin} "
                              f"@ step {step_now:,} [{len(discovered_maps)} areas]", flush=True)
            psz = infos.get("party_size")
            if psz is not None:
                m = int(np.asarray(psz).max())
                if m > max_party_seen:
                    max_party_seen = m
                    print(f"  >> CAUGHT A POKEMON! party size now {m} @ step {step_now:,}", flush=True)
            bdg = infos.get("badges")
            if bdg is not None:
                m = int(np.asarray(bdg).max())
                if m > best_badges:
                    best_badges = m   # update HERE (not just per-update at line ~305) so a held
                                      # badge prints ONCE, not every inner-loop step until then
                    print(f"  >> *** BADGE #{m} EARNED — A GYM IS BEATEN! *** @ step {step_now:,}",
                          flush=True)

            obs = next_obs
            global_step += n_envs

        # Bootstrap value of the state AFTER the last collected step.
        with torch.no_grad():
            screen_t = torch.as_tensor(obs["screen"], device=device)
            ram_t = torch.as_tensor(obs["ram"], device=device)
            _, last_values = policy.forward(screen_t, ram_t)
            last_values = last_values.cpu().numpy()

        advantages, returns = ppo.compute_gae(
            buffer.rewards, buffer.values, buffer.dones, last_values
        )
        stats = ppo.update(buffer, advantages, returns)

        # ---- logging ----
        sps = int((global_step - global_step_at_start) / (time.time() - start_time))
        # Always-available signal: reward an env accrued over this rollout window
        # (sum over the n_steps, averaged across envs). Populates every update,
        # unlike ep_rew_mean which needs a full episode to finish first.
        win_rew = float(buffer.rewards.sum(axis=0).mean())
        ep_rew_mean = float(np.mean(recent_returns)) if recent_returns else float("nan")
        ep_len_mean = float(np.mean(recent_lengths)) if recent_lengths else float("nan")
        badges = info_scalar(infos, "badges") or 0
        visited = info_scalar(infos, "visited_tiles", np.max) or 0   # luckiest env (inflated)
        visited_mean = info_scalar(infos, "visited_tiles", np.mean) or 0  # honest per-env avg
        maps = info_scalar(infos, "visited_maps", np.max) or 0       # distinct maps discovered
        levels = info_scalar(infos, "level_sum", np.max) or 0        # best env's party level sum
        party_size = info_scalar(infos, "party_size", np.mean) or 0  # avg # Pokemon across envs
        party_max = info_scalar(infos, "party_size", np.max) or 0    # most in any env (>1 = a catch is held)
        level_sum_mean = info_scalar(infos, "level_sum", np.mean) or 0
        avg_level = level_sum_mean / max(party_size, 1e-6)           # avg level per Pokemon
        events = info_scalar(infos, "event_flags", np.max) or 0      # story progress (max env)
        maxop = info_scalar(infos, "max_op_level", np.max) or 0      # highest opponent faced (>0 = BATTLING)
        arch = info_scalar(infos, "archive_size", np.max) or 0       # Go-Explore archive size
        quest_mean = info_scalar(infos, "quest_stage", np.mean) or 0  # avg parcel-quest progress
        quest_max = info_scalar(infos, "quest_stage", np.max) or 0    # furthest env (0-4)
        pokedex = info_scalar(infos, "pokedex") or 0
        hp_frac = info_scalar(infos, "hp_fraction", np.mean) or 0     # avg party HP across envs (heal-loop health)
        blackouts = info_scalar(infos, "blackouts", np.mean) or 0     # avg white-outs/episode (want this DROPPING)
        max_level_seen = max(max_level_seen, int(levels))
        max_events_seen = max(max_events_seen, int(events))

        if badges > best_badges:
            best_badges = badges
            torch.save(policy.state_dict(),
                       os.path.join("checkpoints", f"{exp_name}_best_{int(badges)}badges.pt"))
        # Save the BEST policy by trailing episode reward. Critical: the FINAL
        # update can degrade the policy (e.g. a late kl spike), so the last
        # weights aren't necessarily the best — this keeps the high-water mark.
        if not np.isnan(ep_rew_mean) and ep_rew_mean > best_ep_rew:
            best_ep_rew = ep_rew_mean
            torch.save(policy.state_dict(),
                       os.path.join("checkpoints", f"{exp_name}_best.pt"))
        # Periodic checkpoints so we can replay the agent at different training
        # stages (early vs late) with analysis/playback.py. Also write a full
        # RESUME checkpoint (weights + optimizer + counters) for long runs.
        if checkpoint_every and update % checkpoint_every == 0:
            torch.save(policy.state_dict(),
                       os.path.join("checkpoints", f"{exp_name}_step{global_step}.pt"))
            torch.save({
                "policy": policy.state_dict(),
                "optimizer": ppo.optimizer.state_dict(),
                "global_step": global_step,
                "update": update,
                "best_ep_rew": best_ep_rew,
                "best_badges": best_badges,
                "discovered_maps": list(discovered_maps),
            }, resume_path)

        if update % config.get("log_every", 1) == 0:
            # win_rew = reward per rollout window (always available); ep_rew = full
            # episode return (only populates when a 40960-step life truncates).
            ep_str = f"{ep_rew_mean:.0f}" if not np.isnan(ep_rew_mean) else "--"
            print(f"upd {update:>4}/{n_updates} | step {global_step:>9,} | sps {sps:>5} "
                  f"| win_rew {win_rew:6.2f} (ep {ep_str}) | badges {int(badges)} "
                  f"| events {int(events)} | maxop {int(maxop)} | maps {int(maps)} "
                  f"| party {party_size:.2f} (mx{int(party_max)}) | lvlsum {int(levels)} (avg {avg_level:.1f}) "
                  f"| hp {hp_frac*100:.0f}% | KO {blackouts:.2f} "
                  f"| tiles~{int(visited_mean)} | arch {int(arch)} "
                  f"| kl {stats['approx_kl']:.4f} | ent {stats['entropy']:.3f}")
            # Per-origin breakdown: how each start-area cohort is doing this update.
            origin_lines = grouped_by_origin(infos)
            if origin_lines:
                print(origin_lines, flush=True)
        csv_writer.writerow([update, global_step, sps, win_rew, ep_rew_mean, ep_len_mean,
                             badges, events, maxop, quest_mean, quest_max, visited, visited_mean, maps,
                             levels, party_size, avg_level, pokedex, arch, stats["pg_loss"],
                             stats["vf_loss"], stats["entropy"], stats["approx_kl"], stats["clip_frac"]])
        csv_file.flush()
        if use_wandb:
            import wandb
            wandb.log({"global_step": global_step, "sps": sps, "win_rew": win_rew,
                       "ep_rew_mean": ep_rew_mean, "badges": badges, "visited_tiles_max": visited,
                       "visited_tiles_mean": visited_mean, "visited_maps": maps,
                       "pokedex": pokedex, **stats})

    torch.save(policy.state_dict(), os.path.join("checkpoints", f"{exp_name}_final.pt"))
    csv_file.close()
    envs.close()

    # ---- Achievements summary ----
    areas = sorted(ram_map.map_name(m) for m in discovered_maps)
    print("\n" + "=" * 60)
    print(f"  ACHIEVEMENTS — {exp_name} ({global_step:,} steps)")
    print("=" * 60)
    print(f"  Badges earned ....... {best_badges}")
    print(f"  Pokemon in party .... up to {max_party_seen}")
    print(f"  Highest party level . {max_level_seen} (sum)")
    print(f"  Story event flags ... {max_events_seen}")
    print(f"  Areas discovered .... {len(discovered_maps)}")
    print(f"    {', '.join(areas)}")
    print("=" * 60)
    print(f"Done. Best model -> checkpoints/{exp_name}_best.pt | log -> {csv_path}")
