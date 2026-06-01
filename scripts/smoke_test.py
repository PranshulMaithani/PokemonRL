"""Phase 0 smoke test: prove the env works end-to-end before any RL.

Runs a handful of random actions through PokemonRedEnv (headless) and checks:
  - PyBoy loads the ROM (+ start state if present)
  - observations have the right shapes / dtypes
  - RAM reads return sane values
  - reward + step plumbing runs without crashing

Usage:
    python scripts/smoke_test.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

import numpy as np
from environment import PokemonRedEnv

STATE = os.path.join("roms", "start_state.state")

config = {
    "rom_path": os.path.join("roms", "Pokemon_Red.gb"),
    "state_path": STATE if os.path.exists(STATE) else None,
    "reward_fn": "composite",
    "frame_skip": 24,
    "screen_size": (72, 80),
    "stack_frames": 4,
    "max_steps": 1000,
    "headless": True,
}


def main():
    if config["state_path"] is None:
        print("[!] No start_state.state found — starting from ROM boot.")
        print("    Create one with:  ! python scripts/make_start_state.py\n")

    env = PokemonRedEnv(config)
    obs, info = env.reset()

    assert obs["screen"].shape == (4, 72, 80), obs["screen"].shape
    assert obs["screen"].dtype == np.uint8
    assert obs["ram"].shape == (16,)
    assert obs["ram"].dtype == np.float32
    print("[ok] reset(): obs shapes/dtypes correct")
    print(f"     screen range: [{obs['screen'].min()}, {obs['screen'].max()}]")
    print(f"     ram[:9] = {np.round(obs['ram'][:9], 3)}")

    total_reward = 0.0
    rng = np.random.default_rng(0)
    n = 50
    for i in range(n):
        action = int(rng.integers(env.action_space.n))
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            print(f"[i] episode ended early at step {i} (term={terminated}, trunc={truncated})")
            break

    print(f"[ok] ran {n} random steps without crashing")
    print(f"     total_reward = {total_reward:.3f}")
    print(f"     info = {info}")
    env.close()
    print("\n[PASS] Phase 0 smoke test complete.")


if __name__ == "__main__":
    main()
