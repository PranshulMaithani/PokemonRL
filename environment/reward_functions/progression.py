"""Progression reward: an agent that only cares about story progress.

Very sparse — badges and Pokedex entries are rare events. Hard to learn from
alone, which is exactly why it's an interesting contrast in the reward study.
"""
from environment.ram_map import read_badges, read_pokedex_count, read_party_hp_fraction


def progression_reward(env):
    reward = 0.0

    current_badges = read_badges(env.pyboy)
    if current_badges > env.prev_badges:
        reward += 100.0 * (current_badges - env.prev_badges)
        env.prev_badges = current_badges

    current_pokedex = read_pokedex_count(env.pyboy)
    if current_pokedex > env.prev_pokedex:
        reward += 5.0 * (current_pokedex - env.prev_pokedex)
        env.prev_pokedex = current_pokedex

    # Penalty for blacking out (whole party fainted).
    if read_party_hp_fraction(env.pyboy) <= 0.0:
        reward -= 50.0

    return reward
