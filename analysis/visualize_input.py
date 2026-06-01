"""Show what the agent actually sees: native screen vs the 72x80 grayscale input,
plus its 4-frame stack. Saves PNGs to analysis/.

    python analysis/visualize_input.py
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from environment import PokemonRedEnv

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

env = PokemonRedEnv({
    "rom_path": os.path.join(REPO, "roms", "Pokemon_Red.gb"),
    "state_path": os.path.join(REPO, "roms", "start_state.state"),
    "reward_fn": "composite", "frame_skip": 24, "screen_size": (72, 80),
    "stack_frames": 4, "max_steps": 1000, "headless": True,
})
obs, _ = env.reset()
rng = np.random.default_rng(1)
for _ in range(14):                       # move around a bit so frames differ
    obs, *_ = env.step(int(rng.integers(8)))

native = env.render()                     # (144,160,3) RGB
stack = obs["screen"]                     # (4,72,80) grayscale

# Figure 1: native vs what the agent sees
fig, ax = plt.subplots(1, 2, figsize=(8, 4))
ax[0].imshow(native)
ax[0].set_title("Native screen 144x160 RGB\n(what a human sees)")
ax[0].axis("off")
ax[1].imshow(stack[-1], cmap="gray", interpolation="nearest", vmin=0, vmax=255)
ax[1].set_title("What the AGENT sees: 72x80 grayscale\n(1 of its 4 stacked frames)")
ax[1].axis("off")
plt.tight_layout()
out1 = os.path.join(REPO, "analysis", "agent_view_comparison.png")
plt.savefig(out1, dpi=130); plt.close()

# Figure 2: the 4-frame stack
fig, ax = plt.subplots(1, 4, figsize=(12, 3.2))
for i in range(4):
    ax[i].imshow(stack[i], cmap="gray", interpolation="nearest", vmin=0, vmax=255)
    ax[i].set_title(f"frame t-{3 - i}")
    ax[i].axis("off")
plt.suptitle("The agent's 4-frame stack (oldest -> newest) = its only sense of motion")
plt.tight_layout()
out2 = os.path.join(REPO, "analysis", "agent_framestack.png")
plt.savefig(out2, dpi=130); plt.close()

env.close()
print("saved:", out1)
print("saved:", out2)
