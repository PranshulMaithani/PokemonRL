"""Throughput benchmark: measure steps/sec at several n_envs to pick the best count.
Measures the env-step + policy-inference path (the rollout, which dominates training time).
Run:  OMP_NUM_THREADS=2 python scripts/bench_throughput.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")   # keep torch from hogging cores from emulators
import sys, time
sys.path.insert(0, os.path.abspath("."))
import numpy as np
import torch
from agent.training import make_vec_env
from agent.networks import PokemonPolicyNetwork

if __name__ == "__main__":
    torch.set_num_threads(2)
    cfg = dict(rom_path="roms/Pokemon_Red.gb", state_path="roms/start_state.state",
               reward_fn="progress", frame_skip=24, screen_size=(72, 80), stack_frames=4,
               max_steps=10_000_000, headless=True, go_explore=False,
               start_states="roms/curriculum/*.state")
    pol = PokemonPolicyNetwork(n_actions=8, stack_frames=4, ram_dim=16); pol.eval()
    print("n_envs   steps/sec   (12s each)")
    print("-------  ---------")
    for N in [32, 48, 64, 96, 128]:
        envs = make_vec_env(cfg, N, async_mode=True)
        obs, _ = envs.reset()
        for _ in range(20):  # warmup
            s = torch.as_tensor(obs["screen"]); r = torch.as_tensor(obs["ram"])
            with torch.no_grad(): a, _, _ = pol.act(s, r)
            obs, *_ = envs.step(a.numpy())
        t0, steps = time.time(), 0
        while time.time() - t0 < 12:
            s = torch.as_tensor(obs["screen"]); r = torch.as_tensor(obs["ram"])
            with torch.no_grad(): a, _, _ = pol.act(s, r)
            obs, *_ = envs.step(a.numpy()); steps += N
        sps = steps / (time.time() - t0)
        print(f"{N:5d}    {sps:8.0f}", flush=True)
        envs.close()
    print("\nPick the n_envs with the highest steps/sec (often ~48-96 on a 64-core box).")
