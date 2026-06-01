"""Composite reward: balanced combination. The recommended starting point.

Blends exploration, progression, health, and Pokedex signals so the agent gets
a dense-enough learning signal while still being pulled toward story progress.
"""
from environment.ram_map import (
    read_position,
    read_badges,
    read_pokedex_count,
    read_party_hp_fraction,
)


def composite_reward(env):
    reward = 0.0

    # === Exploration (dense, small) ===
    if read_position(env.pyboy) not in env.visited_tiles:
        reward += 0.5

    # === Progression (sparse, large) ===
    current_badges = read_badges(env.pyboy)
    if current_badges > env.prev_badges:
        reward += 50.0 * (current_badges - env.prev_badges)
        env.prev_badges = current_badges

    # === Health (penalize significant HP loss) ===
    current_hp = read_party_hp_fraction(env.pyboy)
    hp_delta = current_hp - env.prev_hp_fraction
    if hp_delta < -0.1:
        reward -= 2.0 * abs(hp_delta)
    env.prev_hp_fraction = current_hp

    # === Pokedex ===
    current_pokedex = read_pokedex_count(env.pyboy)
    if current_pokedex > env.prev_pokedex:
        reward += 3.0 * (current_pokedex - env.prev_pokedex)
        env.prev_pokedex = current_pokedex

    # === Step penalty ===
    reward -= 0.005

    return reward
