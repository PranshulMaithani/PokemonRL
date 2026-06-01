"""Run a TRAINED policy and measure WHAT IT ACTUALLY DOES — to diagnose why the team
never levels up and why combat stalls at Brock.

For each episode we track, per step: in-battle?, level-sum, party-size, map, HP. We then
report behavioral fractions (time spent in battle / walking, battles fought, levels gained,
catches, blackouts, Forest crossings, gym reached) and a COARSE reward attribution using the
env's own high-water marks (max_party / max_level_sum) + visited sets, so we can see whether
leveling reward is simply being out-competed by exploration.

Usage: diagnose_behavior.py <checkpoint.pt> [--combat] [--episodes 12]
"""
import argparse, glob, sys, os
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from environment import PokemonRedEnv, ram_map
from agent.networks import PokemonPolicyNetwork
from environment.reward_functions import map_battle as MB
from environment.reward_functions import progress as PR

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--combat", action="store_true")
ap.add_argument("--episodes", type=int, default=12)
ap.add_argument("--max-steps", type=int, default=2048)
args = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
policy = PokemonPolicyNetwork(n_actions=8, stack_frames=4, ram_dim=16).to(dev)
sd = torch.load(args.ckpt, map_location=dev)
sd = sd["policy"] if isinstance(sd, dict) and "policy" in sd else sd
policy.load_state_dict(sd); policy.eval()

cfg = dict(rom_path="roms/Pokemon_Red.gb", state_path="roms/start_state.state", reward_fn="progress",
           frame_skip=24, screen_size=(72, 80), stack_frames=4, max_steps=args.max_steps, headless=True,
           go_explore=False, start_states="roms/curriculum/*.state", combat_mode=args.combat)
env = PokemonRedEnv(cfg)

def act(obs):
    s = torch.as_tensor(obs["screen"], device=dev).unsqueeze(0)
    r = torch.as_tensor(obs["ram"], device=dev).unsqueeze(0)
    a, _, _ = policy.act(s, r, deterministic=False)
    return int(a.item())

POKECENTERS = {41, 58}
agg = dict(steps=0, in_battle=0, trainer_battle=0, wild_battle=0, battles_started=0,
           levels_gained=0.0, catches=0, blackouts=0, heals=0, forest_cross=0, reached_gym=0,
           center_entries=0, center_steps=0, lowhp_events=0, heal_after_low=0,
           total_r=0.0, catch_r=0.0, level_r=0.0, map_r=0.0, tile_r=0.0)
per_origin = {}

for ep in range(args.episodes):
    obs, _ = env.reset()
    origin = ram_map.map_name(env.start_map)
    o = per_origin.setdefault(origin, dict(eps=0, steps=0, in_batt=0, lvl_gain=0.0, catches=0, ko=0, gym=0))
    o["eps"] += 1
    prev_ib = 0; lvl0 = ram_map.read_party_levels_sum(env.pyboy); party0 = ram_map.read_party_size(env.pyboy)
    mp0 = env.max_party; mls0 = env.max_level_sum; vm0 = len(env.visited_maps); vt0 = len(env.visited_tiles)
    saw_gym = False; prev_map = env.start_map; prev_hp = ram_map.read_party_hp_fraction(env.pyboy); been_low = False
    for t in range(args.max_steps):
        a = act(obs)
        prev_mp, prev_mls, prev_vm, prev_vt = env.max_party, env.max_level_sum, len(env.visited_maps), len(env.visited_tiles)
        obs, rew, term, trunc, info = env.step(a)
        agg["steps"] += 1; o["steps"] += 1; agg["total_r"] += rew
        ib = info["in_battle"]
        if ib > 0:
            agg["in_battle"] += 1; o["in_batt"] += 1
            agg["trainer_battle"] += (ib == 2); agg["wild_battle"] += (ib == 1)
        if ib > 0 and prev_ib == 0: agg["battles_started"] += 1
        prev_ib = ib
        # coarse reward attribution via env high-water deltas
        dmp = env.max_party - prev_mp
        dmls = env.max_level_sum - prev_mls
        if dmp > 0:
            agg["catches"] += dmp; o["catches"] += dmp; agg["catch_r"] += PR.CATCH_BONUS * dmp
        elif dmls > 0:                      # level-up (not a catch step)
            agg["level_r"] += MB.LEVEL_BONUS * dmls
        nm = len(env.visited_maps) - prev_vm
        if nm > 0: agg["map_r"] += nm * (MB.NEW_MAP_BONUS + MB.DEPTH_BONUS * prev_vm)
        agg["tile_r"] += (len(env.visited_tiles) - prev_vt) * MB.PER_TILE
        if info["map_id"] == MB.GYM_MAP and not saw_gym: saw_gym = True; agg["reached_gym"] += 1; o["gym"] += 1
        # --- HEAL / CENTER behavior: does it WILLINGLY visit a center and heal? ---
        cm = info["map_id"]; hp = info["hp_fraction"]
        if cm in POKECENTERS:
            agg["center_steps"] += 1
            if prev_map not in POKECENTERS: agg["center_entries"] += 1     # walked INTO a center
        if hp < 0.30: been_low = True
        if ib == 0 and hp >= 0.99 and prev_hp < 0.9:                       # full restore out of battle = nurse heal
            agg["heals"] += 1
            if been_low: agg["heal_after_low"] += 1; been_low = False      # the heal-WHEN-low loop
        prev_map = cm; prev_hp = hp
        if term or trunc: break
    agg["levels_gained"] += (env.max_level_sum - mls0); o["lvl_gain"] += (env.max_level_sum - mls0)
    agg["blackouts"] += env.blackout_count; o["ko"] += env.blackout_count

env.close()
s = max(agg["steps"], 1)
print(f"\n===== {os.path.basename(args.ckpt)}  combat={args.combat}  ({args.episodes} eps, {agg['steps']} steps) =====")
print(f"  TIME IN BATTLE : {100*agg['in_battle']/s:.1f}%   (wild {100*agg['wild_battle']/s:.1f}% | trainer {100*agg['trainer_battle']/s:.1f}%)")
print(f"  battles started: {agg['battles_started']}  ->  {agg['battles_started']/args.episodes:.1f}/episode")
print(f"  LEVELS GAINED  : {agg['levels_gained']:.0f} total  ->  {agg['levels_gained']/args.episodes:.2f}/episode")
print(f"  catches        : {agg['catches']}   blackouts: {agg['blackouts']}   reached Brock gym: {agg['reached_gym']}/{args.episodes} eps")
print(f"  CENTER VISITS  : entered a Pokecenter {agg['center_entries']}x ({100*agg['center_steps']/s:.1f}% of steps inside one)")
print(f"  HEALS at nurse : {agg['heals']} total ({agg['heals']/args.episodes:.2f}/ep)  | of those, {agg['heal_after_low']} were AFTER dropping <30% HP (the heal-when-low loop)")
tot = max(agg["total_r"], 1e-6)
print(f"\n  REWARD ATTRIBUTION (of {agg['total_r']:.0f} total collected):")
for k in ("map_r", "catch_r", "tile_r", "level_r"):
    print(f"    {k:8s} {agg[k]:8.0f}  ({100*agg[k]/tot:5.1f}%)")
other = agg["total_r"] - sum(agg[k] for k in ("map_r","catch_r","tile_r","level_r"))
print(f"    {'other':8s} {other:8.0f}  ({100*other/tot:5.1f}%)   <- combat + milestones + heals - penalties")
print(f"\n  PER-ORIGIN:")
for org, d in sorted(per_origin.items()):
    e = max(d["eps"], 1); st = max(d["steps"], 1)
    print(f"    {org:18s} eps={d['eps']:<2d} | inBattle {100*d['in_batt']/st:4.1f}% | lvlGain {d['lvl_gain']/e:4.1f}/ep "
          f"| catch {d['catches']/e:.1f}/ep | KO {d['ko']/e:.1f}/ep | gym {d['gym']}/{d['eps']}")
