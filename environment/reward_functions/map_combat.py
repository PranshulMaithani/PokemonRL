"""Map exploration + a COMBAT incentive (party level-sum).

exp002 (map_explore) reached Viridian but AVOIDED battles — the HP-loss penalty
made fighting strictly bad, so it learned to dodge grass/encounters. Here we add
a reward for the party's total level rising. Level only goes up by earning XP, and
XP only comes from WINNING battles — so this directly pays the agent to fight and
win, turning combat from "avoid" into "engage".

Built on top of the map_explore signal so we keep the directed-travel behavior.
Separate reward fn so exp002 stays intact for comparison.
"""
from environment import ram_map
from environment.ram_map import (
    read_position,
    read_badges,
    read_pokedex_count,
    read_party_hp_fraction,
    read_party_levels_sum,
)

NEW_MAP_BONUS = 20.0    # same frontier pull as map_explore
PER_TILE = 0.05
LEVEL_BONUS = 5.0       # per +1 of total party level (won a battle / gained XP)


def map_combat_reward(env):
    p = env.pyboy
    reward = 0.0

    # === Frontier (new map) + tiny within-map exploration ===
    if p.memory[ram_map.MAP_ID] not in env.visited_maps:
        reward += NEW_MAP_BONUS
    if read_position(p) not in env.visited_tiles:
        reward += PER_TILE

    # === COMBAT: reward party level-sum increases (XP from winning) ===
    level_sum = read_party_levels_sum(p)
    if level_sum > env.prev_level_sum:
        reward += LEVEL_BONUS * (level_sum - env.prev_level_sum)
    env.prev_level_sum = level_sum

    # === Progression ===
    current_badges = read_badges(p)
    if current_badges > env.prev_badges:
        reward += 50.0 * (current_badges - env.prev_badges)
        env.prev_badges = current_badges

    current_pokedex = read_pokedex_count(p)
    if current_pokedex > env.prev_pokedex:
        reward += 3.0 * (current_pokedex - env.prev_pokedex)
        env.prev_pokedex = current_pokedex

    # === Health penalty (kept, but now level gains can outweigh it) ===
    current_hp = read_party_hp_fraction(p)
    hp_delta = current_hp - env.prev_hp_fraction
    if hp_delta < -0.1:
        reward -= 2.0 * abs(hp_delta)
    env.prev_hp_fraction = current_hp

    # === Step penalty ===
    reward -= 0.005

    return reward
