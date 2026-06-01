"""Reward-function registry.

Configs reference a reward by *name* (a string in YAML); the env looks it up
here. To add a new reward: write a `def my_reward(env) -> float` and register it.
"""
from environment.reward_functions.exploration import exploration_reward
from environment.reward_functions.progression import progression_reward
from environment.reward_functions.composite import composite_reward
from environment.reward_functions.map_explore import map_explore_reward
from environment.reward_functions.map_combat import map_combat_reward
from environment.reward_functions.map_battle import map_battle_reward
from environment.reward_functions.progress import progress_reward
from environment.reward_functions.guided import guided_reward

REWARD_REGISTRY = {
    "exploration": exploration_reward,
    "progression": progression_reward,
    "composite": composite_reward,
    "map_explore": map_explore_reward,
    "map_combat": map_combat_reward,
    "map_battle": map_battle_reward,
    "progress": progress_reward,
    "guided": guided_reward,
}


def get_reward_fn(name):
    if name not in REWARD_REGISTRY:
        raise KeyError(
            f"Unknown reward_fn '{name}'. Available: {list(REWARD_REGISTRY)}"
        )
    return REWARD_REGISTRY[name]
