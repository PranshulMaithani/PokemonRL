"""Phase 1, Step 1: validate the ENVIRONMENT with an off-the-shelf PPO.

We are NOT trying to beat the game here. We only want to answer one question:
    "Is our env learnable and bug-free?"
If reward trends UP over a short run, the task is sound and we can confidently
go write our own PPO (Step 2). SB3 supplies a generic, battle-tested learner;
our env supplies the Pokemon-specific task + reward. They meet at the Gym API.

Run:
    python experiments/validate_sb3.py --timesteps 100000

Watch the console for `rollout/ep_rew_mean` — that's mean episode reward.
If it climbs above its starting value, the env passes validation.
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from environment import PokemonRedEnv

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Same env as our scratch-PPO will use later — that's the whole point of
# validating here: identical task, just a borrowed learner.
ENV_CONFIG = {
    "rom_path": os.path.join(REPO, "roms", "Pokemon_Red.gb"),
    "state_path": os.path.join(REPO, "roms", "start_state.state"),
    "reward_fn": "composite",
    "frame_skip": 24,
    "screen_size": (72, 80),
    "stack_frames": 4,
    # Short episodes so we get many episode-reward samples in a short run.
    "max_steps": 2048,
    "headless": True,
}


def make_env():
    # Monitor records per-episode reward/length so SB3 can log ep_rew_mean.
    return Monitor(PokemonRedEnv(ENV_CONFIG))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--progress-bar", action="store_true",
                        help="needs tqdm+rich; off by default, console logs suffice")
    args = parser.parse_args()

    # DummyVecEnv = run a single env in-process (no multiprocessing headaches on
    # Windows for a first validation; we'll parallelize for real training later).
    venv = DummyVecEnv([make_env])

    model = PPO(
        # MultiInputPolicy handles our Dict obs: a CNN for "screen" + an MLP for
        # "ram", fused automatically. SB3's CombinedExtractor does the wiring.
        policy="MultiInputPolicy",
        env=venv,
        learning_rate=2.5e-4,
        n_steps=2048,        # steps collected per policy update
        batch_size=256,
        n_epochs=4,          # how many passes over each batch of data
        gamma=0.99,          # discount factor (how much future reward counts)
        gae_lambda=0.95,     # GAE smoothing (we'll implement this ourselves later)
        clip_range=0.2,      # the "proximal" clip in PPO
        ent_coef=0.01,       # entropy bonus -> keeps exploring
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,           # print rollout stats to console
        device="cuda",
    )

    print(f"\n=== Validating env with SB3 PPO for {args.timesteps:,} steps ===")
    print("Watch `rollout/ep_rew_mean`: if it climbs, the env is learnable.\n")
    model.learn(total_timesteps=args.timesteps, progress_bar=args.progress_bar)

    out = os.path.join(REPO, "checkpoints", "sb3_validation.zip")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    model.save(out)
    print(f"\nSaved validation model -> {out}")
    venv.close()


if __name__ == "__main__":
    main()
