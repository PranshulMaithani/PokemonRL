"""Full progression reward: map exploration + dense combat + STORY EVENT FLAGS.

Adds the key that opens gates: a bonus the first time each event flag flips on.
Event flags fire for story milestones — getting Oak's Parcel, delivering it
(-> Pokedex + 5 Poke Balls + the Old Man moves), each badge, HMs, key items. So
this finally pays the agent for the parcel errand, which exploration/combat never
did, and it generalizes to EVERY gate in the game.

Farm-proof: each flag bit is rewarded only the FIRST time it's set (env.event_seen
is the cumulative OR), so it can't be toggled for repeat reward (lesson from the
enemy-HP reward hack).

Built on map_battle so we keep the explore + (fixed) dense-combat behavior.
"""
from environment import ram_map
from environment.ram_map import read_party_hp_fraction, read_in_battle, read_party_size
from environment.reward_functions.map_battle import map_battle_reward

EVENT_BONUS = 30.0   # per newly-set event flag (between new-map +20 and badge +50)
HEAL_REWARD = 45.0   # Poke Center heal, SCALED by the HP fraction restored. Healing when
                     # CRITICAL pays ~a catch (+45*0.9); topping off a near-full party pays
                     # ~0. Teaches "heal when low, THEN fight on" — not nurse-camping.
CENTER_UNLOCK_BONUS = 50.0  # one-time PER CITY'S CENTER: actually healing (talking to the
                            # nurse) SETS THE BLACKOUT RESPAWN there, so a later faint warps you
                            # to the FURTHEST center you've used, not all the way back. Keyed by
                            # the center's map id -> auto-applies to every city, no hardcoded list.
CATCH_BONUS = 40.0   # per NEW party member. 50 over-farmed, 15 was too weak (party
                     # stalled at 1). 40 = a strong, clear pull to build a team, now
                     # that DEPTH_BONUS rewards exploring so catching can't starve it.
THROW_BONUS = 6.0    # per Poke Ball thrown — the dense "attempt" signal that teaches
                     # the catching behavior (bumped from 3 to push more catch attempts).


def progress_reward(env):
    # Exploration + dense combat + level/pokedex/blackout/step (updates env.prev_*).
    reward = map_battle_reward(env)

    # === Story event flags: reward each bit's first 0 -> 1 transition ===
    region = ram_map.read_event_flags(env.pyboy)
    seen = env.event_seen
    new_bits = 0
    for i, b in enumerate(region):
        newly = b & (~seen[i] & 0xFF)      # bits set now that we hadn't seen set
        if newly:
            new_bits += bin(newly).count("1")
            seen[i] |= b
    if new_bits:
        reward += EVENT_BONUS * new_bits

    # === Explicit CATCH reward: party reached a NEW HIGH = caught a Pokemon (on top of the
    # level-sum boost). Uses a high-water mark (env.max_party), NOT the last size, so the PC
    # can't farm it: depositing/withdrawing/releasing only moves the party between sizes it has
    # ALREADY held, never a new high, so a withdraw or catch-release loop pays exactly 0. ===
    party_size = read_party_size(env.pyboy)
    at_frontier = getattr(env, "_at_frontier", True)   # catch only at the frontier (set by map_battle)
    max_party = getattr(env, "max_party", env.prev_party_size)
    if at_frontier and party_size > max_party:
        reward += CATCH_BONUS * (party_size - max_party)
    env.max_party = max(max_party, party_size)
    env.prev_party_size = party_size

    # === Reward THROWING a Poke Ball (count drops while in battle) — the dense
    # "attempt" signal that teaches the catching behavior, not just the rare catch. ===
    ball_count = ram_map.read_item_count(env.pyboy, ram_map.POKE_BALL_ID)
    if at_frontier and read_in_battle(env.pyboy) > 0 and ball_count < env.prev_ball_count:
        reward += THROW_BONUS * (env.prev_ball_count - ball_count)
    env.prev_ball_count = ball_count

    # === Healing incentive (use the Poke Center instead of fainting) ===
    # Bonus when party HP jumps to full while OUT of battle (= a Poke Center heal),
    # SCALED by how much HP was restored. Non-exploitable:
    #  - scaled by (now - before), so topping off a near-full party pays ~0 (no camping),
    #  - needs a FULL restore out of battle (only happens at a Center -> travel cost),
    #  - needs real prior damage (only battles cost HP, which are productive).
    # The only "farm" is fight -> get hurt -> heal -> fight, which is EXACTLY the loop we
    # want: heal up, THEN go into battle, instead of fighting on to a backward blackout.
    hp = read_party_hp_fraction(env.pyboy)
    healed = read_in_battle(env.pyboy) == 0 and hp >= 0.99 and env.prev_hp_fraction < 0.9
    if healed:
        reward += HEAL_REWARD * (hp - env.prev_hp_fraction)
        # One-time bonus the FIRST time the agent heals at each city's Center (a full restore
        # out of battle only happens at a nurse). Keyed by map id, so EVERY Pokemon Center
        # unlocks its respawn exactly once per life — the agent learns to bank each city's
        # center as it advances, so a faint near Brock warps to Pewter, not back to Viridian.
        cur_map = env.pyboy.memory[ram_map.MAP_ID]
        key = f"heal_{cur_map}"
        if key not in env.map_milestones:
            env.map_milestones.add(key)
            reward += CENTER_UNLOCK_BONUS
    env.prev_hp_fraction = hp

    return reward
