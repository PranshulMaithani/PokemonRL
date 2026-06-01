"""Guided parcel quest: progress reward + step-by-step breadcrumbs to clear the
Viridian gate.

The Oak's Parcel errand is a sparse backtracking sequence the agent can't discover.
We light the path with four once-per-episode milestone bonuses (farm-proof — each
fires at most once per life), detected from RELIABLE RAM (map id + bag contents):

  1. enter the Viridian Mart            -> get the agent into the right room
  2. parcel appears in the bag (got it) -> it talked to the clerk
  3. carry parcel back into Oak's Lab    -> it made the backtrack
  4. parcel leaves the bag (delivered)  -> it talked to Oak -> Pokedex + 5 Balls +
                                           the Old Man moves -> gate OPEN

This replaces a risky "talk to any NPC" dialogue reward (uncertain RAM) with the
two interactions that actually matter, detected via the bag-item transitions.
Built on `progress` so explore + dense combat + event flags all still apply.
"""
from environment import ram_map
from environment.reward_functions.progress import progress_reward

MART_BONUS    = 20.0    # 1. reached the Mart
PARCEL_GET    = 50.0    # 2. picked up Oak's Parcel
RETURN_BONUS  = 30.0    # 3. brought it back to Oak's Lab
DELIVER_BONUS = 100.0   # 4. delivered it (gate opens)


def guided_reward(env):
    reward = progress_reward(env)   # map + dense combat + event flags (+ updates prev_*)

    p = env.pyboy
    map_id = p.memory[ram_map.MAP_ID]
    q = env.quest_milestones
    has_parcel = ram_map.read_has_item(p, ram_map.OAKS_PARCEL_ID)

    # 1. found where the parcel is
    if map_id == ram_map.VIRIDIAN_MART and "mart" not in q:
        q.add("mart"); reward += MART_BONUS
    # 2. got the parcel (bag transition: didn't have -> have)
    if has_parcel and not env.prev_has_parcel and "parcel" not in q:
        q.add("parcel"); reward += PARCEL_GET
    # 3. carried it back into Oak's Lab
    if has_parcel and map_id == ram_map.OAKS_LAB and "returned" not in q:
        q.add("returned"); reward += RETURN_BONUS
    # 4. delivered it (had it, now gone)
    if (not has_parcel and env.prev_has_parcel
            and "parcel" in q and "delivered" not in q):
        q.add("delivered"); reward += DELIVER_BONUS

    env.prev_has_parcel = has_parcel
    return reward
