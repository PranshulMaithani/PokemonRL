"""Map-based exploration: reward DISCOVERING new areas, not vacuuming tiles.

Motivation (see research_journal/exp001): the per-tile composite reward bred a
"homebody cartographer" that saturated the Pallet Town neighborhood (~600 tiles)
and diffused back from Route 1. Here we COARSEN the signal: a big bonus for
entering a never-seen map, and only a tiny per-tile term so it still traverses
*within* a map (to find exits) without obsessively filling every square.

Kept as a separate reward fn so exp001's composite baseline stays intact for
comparison. The two knobs to tune are NEW_MAP_BONUS and PER_TILE.
"""
from environment import ram_map
from environment.ram_map import (
    read_position,
    read_badges,
    read_pokedex_count,
    read_party_hp_fraction,
)

NEW_MAP_BONUS = 20.0   # entering an unseen map_id this episode (the frontier pull)
PER_TILE = 0.05        # small within-map exploration term (find exits, don't fixate)


def map_explore_reward(env):
    p = env.pyboy
    reward = 0.0

    # === Coarse frontier reward: a new MAP this episode ===
    # env records the map AFTER this call, so a freshly entered map is still absent.
    if p.memory[ram_map.MAP_ID] not in env.visited_maps:
        reward += NEW_MAP_BONUS

    # === Tiny within-map exploration term ===
    if read_position(p) not in env.visited_tiles:
        reward += PER_TILE

    # === Progression signals (same as composite) ===
    current_badges = read_badges(p)
    if current_badges > env.prev_badges:
        reward += 50.0 * (current_badges - env.prev_badges)
        env.prev_badges = current_badges

    current_pokedex = read_pokedex_count(p)
    if current_pokedex > env.prev_pokedex:
        reward += 3.0 * (current_pokedex - env.prev_pokedex)
        env.prev_pokedex = current_pokedex

    # === Health penalty ===
    current_hp = read_party_hp_fraction(p)
    hp_delta = current_hp - env.prev_hp_fraction
    if hp_delta < -0.1:
        reward -= 2.0 * abs(hp_delta)
    env.prev_hp_fraction = current_hp

    # === Step penalty ===
    reward -= 0.005

    return reward
