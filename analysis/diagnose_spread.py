"""Decisive test: run the FINAL weights through the SAME parallel-env path that
training used (no weight updates), and watch per-env tile growth.

If tiles climb toward ~1000 like training -> single-env replay had a bug.
If tiles stall ~300 across all envs -> the saved weights are genuinely degraded.

    python -u analysis/diagnose_spread.py
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

import numpy as np
import torch
from agent.training import make_vec_env
from agent.networks import PokemonPolicyNetwork

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join(REPO, "checkpoints", "scratch_ppo_composite_final.pt")
N_ENVS, STEPS = 16, 6000

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
env_cfg = {
    "rom_path": os.path.join(REPO, "roms", "Pokemon_Red.gb"),
    "state_path": os.path.join(REPO, "roms", "start_state.state"),
    "reward_fn": "composite", "frame_skip": 24, "screen_size": (72, 80),
    "stack_frames": 4, "max_steps": 20480, "headless": True,
}
envs = make_vec_env(env_cfg, N_ENVS, async_mode=True)
policy = PokemonPolicyNetwork(n_actions=8, stack_frames=4, ram_dim=16).to(device)
policy.load_state_dict(torch.load(CKPT, map_location=device))
policy.eval()
print("loaded", CKPT, "| running", N_ENVS, "envs x", STEPS, "steps (training code path)", flush=True)

obs, _ = envs.reset(seed=0)
for step in range(STEPS):
    s = torch.as_tensor(obs["screen"], device=device)
    r = torch.as_tensor(obs["ram"], device=device)
    action, _, _ = policy.act(s, r, deterministic=False)
    obs, reward, term, trunc, infos = envs.step(action.cpu().numpy())
    if step % 1000 == 0:
        v = np.asarray(infos["visited_tiles"]) if "visited_tiles" in infos else np.zeros(N_ENVS)
        print(f"step {step:>5} | tiles per env: min {int(v.min())} mean {int(v.mean())} "
              f"max {int(v.max())}", flush=True)

v = np.asarray(infos["visited_tiles"])
print(f"\nFINAL per-env tiles: {sorted(v.astype(int).tolist())}", flush=True)
print(f"min {int(v.min())} | mean {int(v.mean())} | max {int(v.max())}", flush=True)
envs.close()
