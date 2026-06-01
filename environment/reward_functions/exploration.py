"""Exploration reward: an agent that just wants to see the world."""
from environment.ram_map import read_position


def exploration_reward(env):
    reward = 0.0

    # +1 for every new (map_id, x, y) tile. The env adds the tile to
    # visited_tiles AFTER this call, so a freshly discovered tile is still absent.
    if read_position(env.pyboy) not in env.visited_tiles:
        reward += 1.0

    # Small per-step penalty to encourage efficiency, not dawdling.
    reward -= 0.01

    return reward
