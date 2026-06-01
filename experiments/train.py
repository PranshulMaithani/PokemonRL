"""Launch a from-scratch PPO training run from a YAML config.

    python experiments/train.py --config experiments/configs/exp001_composite.yaml

The `if __name__ == "__main__"` guard below is REQUIRED on Windows: AsyncVectorEnv
spawns new Python processes for the parallel emulators, and each re-imports this
file. Without the guard, every child would relaunch training -> fork bomb.
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

import yaml
from agent.training import train

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--total-steps", type=int, default=None,
                        help="override total_steps (handy for a quick test run)")
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--resume", action="store_true",
                        help="continue from checkpoints/<exp>_resume.pt if it exists")
    parser.add_argument("--reset-counters", action="store_true",
                        help="on --resume, KEEP the trained policy/optimizer/archive but "
                             "reset step+update to 0 (fresh full budget, restarts LR anneal)")
    parser.add_argument("--init-policy", default=None,
                        help="warm-start: load this .pt state_dict as the initial policy "
                             "(fresh optimizer+counters). Avoids cold-start on a strict reward.")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Resolve ROM/state relative to repo root so launch directory doesn't matter.
    config["rom_path"] = os.path.join(REPO, "roms", "Pokemon_Red.gb")
    config["state_path"] = os.path.join(REPO, "roms", "start_state.state")

    if args.total_steps is not None:
        config["total_steps"] = args.total_steps
    if args.n_envs is not None:
        config["n_envs"] = args.n_envs
    if args.resume:
        config["resume"] = True
    if args.reset_counters:
        config["reset_counters"] = True
    if args.init_policy:
        config["init_policy"] = args.init_policy

    train(config)


if __name__ == "__main__":
    main()
