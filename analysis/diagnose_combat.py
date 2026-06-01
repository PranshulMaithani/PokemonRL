"""Diagnose the map_battle combat reward: is the damage term being farmed?
Runs random actions, samples enemy-HP at candidate addresses during battle,
and totals the reward by component. python -u analysis/diagnose_combat.py
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(__file__))))
import numpy as np
from environment import PokemonRedEnv
from environment import ram_map
from environment.ram_map import read_u16, read_in_battle, read_party_levels_sum, read_position

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
env = PokemonRedEnv({
    "rom_path": os.path.join(REPO, "roms", "Pokemon_Red.gb"),
    "state_path": os.path.join(REPO, "roms", "start_state.state"),
    "reward_fn": "map_battle", "frame_skip": 24, "screen_size": (72, 80),
    "stack_frames": 4, "max_steps": 30000, "headless": True,
})
obs, _ = env.reset()
rng = np.random.default_rng(0)

comp = {"map": 0.0, "tile": 0.0, "damage": 0.0, "win": 0.0, "level": 0.0}
prev_enemy = 0
prev_lvl = read_party_levels_sum(env.pyboy)
prev_maps = set(env.visited_maps)
prev_tiles = set(env.visited_tiles)
battle_steps = 0
samples = 0

for step in range(30000):
    a = int(rng.integers(8))
    obs, r, term, trunc, info = env.step(a)
    p = env.pyboy
    # decompose (mirror map_battle logic with instrumentation)
    inb = read_in_battle(p)
    if inb > 0:
        battle_steps += 1
        ehp6 = read_u16(p, 0xCFE6); emax = read_u16(p, 0xCFF4); elvl = p.memory[0xCFF3]
        if samples < 20:
            print(f"step {step:5d} inb {inb} | hp@CFE6={ehp6:4d} max@CFF4={emax:4d} | LVL@CFF3={elvl:4d}", flush=True)
            samples += 1
        # FIXED logic: use 0xCFE6 + sanity guards
        if 0 < emax and 0 <= ehp6 <= emax:
            if ehp6 < prev_enemy:
                comp["damage"] += 10.0 * min((prev_enemy - ehp6) / emax, 1.0)
            if ehp6 == 0 and prev_enemy > 0:
                comp["win"] += 10.0
            prev_enemy = ehp6
    else:
        prev_enemy = 0
    lvl = read_party_levels_sum(p)
    if lvl > prev_lvl:
        comp["level"] += 5.0 * (lvl - prev_lvl)
    prev_lvl = lvl
    if term or trunc:
        break

print("\nbattle_steps:", battle_steps, "/", step + 1)
print("reward by component (current CFE7 logic):")
for k, v in comp.items():
    print(f"   {k:8s}: {v:9.2f}")
env.close()
