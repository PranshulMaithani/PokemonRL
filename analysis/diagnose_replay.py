"""Live diagnostic: replay the final policy and print tile-growth as it goes.

Run UNBUFFERED so we see progress in real time:
    python -u analysis/diagnose_replay.py
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

import torch
from environment import PokemonRedEnv
from environment import ram_map
from agent.networks import PokemonPolicyNetwork

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join(REPO, "checkpoints", "scratch_ppo_composite_final.pt")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
env = PokemonRedEnv({
    "rom_path": os.path.join(REPO, "roms", "Pokemon_Red.gb"),
    "state_path": os.path.join(REPO, "roms", "start_state.state"),
    "reward_fn": "composite", "frame_skip": 24, "screen_size": (72, 80),
    "stack_frames": 4, "max_steps": 20480, "headless": True,
})
policy = PokemonPolicyNetwork(n_actions=8, stack_frames=4, ram_dim=16).to(device)
policy.load_state_dict(torch.load(CKPT, map_location=device))
policy.eval()
print("loaded", CKPT, flush=True)

obs, _ = env.reset()
total_r = 0.0
import numpy as np
action_counts = np.zeros(8, dtype=int)
for step in range(20480):
    s = torch.as_tensor(obs["screen"], device=device).unsqueeze(0)
    r = torch.as_tensor(obs["ram"], device=device).unsqueeze(0)
    action, _, _ = policy.act(s, r, deterministic=False)
    a = int(action.item())
    action_counts[a] += 1
    obs, reward, term, trunc, info = env.step(a)
    total_r += reward
    if step % 2000 == 0 or term:
        mid = env.pyboy.memory[ram_map.MAP_ID]
        print(f"step {step:>5} | tiles {info['visited_tiles']:>5} | map {mid:>3} "
              f"| in_battle {ram_map.read_in_battle(env.pyboy)} | hp {info['hp_fraction']:.2f} "
              f"| total_r {total_r:8.2f}", flush=True)
    if term or trunc:
        print("EPISODE ENDED at step", step, "terminated" if term else "truncated", flush=True)
        break

print("\nfinal tiles:", info["visited_tiles"], "| total_reward:", round(total_r, 2), flush=True)
print("action distribution (up,down,left,right,A,B,start,select):", action_counts.tolist(), flush=True)
env.close()
