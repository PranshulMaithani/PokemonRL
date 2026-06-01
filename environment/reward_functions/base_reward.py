"""Reward-function contract.

A reward function is just `def reward(env) -> float`, called once per env.step()
*after* the new observation is available but *before* the env records the new
tile in `env.visited_tiles`. So a reward fn can check "is the current tile new?"
via `env.pyboy`-derived position not yet in `env.visited_tiles`.

Reward fns may read and update the env's `prev_*` bookkeeping attributes
(prev_badges, prev_pokedex, prev_hp_fraction, ...) to compute deltas. They must
NOT mutate `env.visited_tiles` — the env owns that.
"""
from environment.ram_map import read_position
