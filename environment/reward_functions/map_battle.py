"""Map exploration + DENSE combat reward.

exp003 (map_combat) used a sparse level-up reward and the agent ignored it — a
sparse goal reward can't teach a skill. Here combat is rewarded DENSELY:
  - damaging the enemy (every hit that drops enemy HP) -> teaches "FIGHT & attack"
  - winning a battle (enemy faints) -> frequent concrete payoff
  - the per-step HP penalty is REMOVED (it punished fighting); only a blackout
    (whole party fainted) is penalized.
Sized so a won battle (~+10 damage + ~+10 win) ≈ finding a new map (+20), so
combat can compete with exploration instead of being ignored.

Separate reward fn so exp003 stays intact as the "sparse combat failed" result.
"""
from environment import ram_map
from environment.ram_map import (
    read_position,
    read_badges,
    read_pokedex_count,
    read_party_hp_fraction,
    read_party_size,
    read_party_levels_sum,
    read_in_battle,
    read_u16,
)

NEW_MAP_BONUS = 30.0    # base bonus for reaching ANY new area this episode
DEPTH_BONUS = 6.0       # FRONTIER REWARD: scales the new-map bonus by how DEEP you are
                        # (how many maps already crossed this life). Reaching the Forest
                        # after crossing ~14 maps pays ~30 + 6*14 = 114, vs ~36 for the
                        # 1st hop off Pallet -> pays a "good bunch" to whoever pushes the
                        # frontier, and auto-advances (no hardcoded map ids, which are
                        # unreliable). This is the "reward the ones that reach" knob.
PER_TILE = 0.05
# PWhiddy insight: reward ONLY party level-sum, no kill-reward. A dense damage/win
# reward trains the agent to FAINT wild Pokemon (KO = win) — but a fainted Pokemon
# can't be caught, so it sabotages catching. With level-sum only, catching is the
# cheapest way to gain levels (the caught mon's level adds to the sum), AND nothing
# pressures the agent to KO, so wild Pokemon stay catchable. => catching emerges.
DAMAGE_BONUS = 0.0      # OFF for WILD battles — was training it to kill instead of catch
WIN_BONUS = 0.0         # OFF for WILD battles — KO is not the only good outcome; catching is better
# ...but ON for TRAINER battles (Brock/gyms), where you CANNOT catch anyway. This gives a
# DENSE fight signal so the agent learns to actually EXECUTE and WIN gym battles — the key to
# CONSISTENTLY beating Brock instead of just occasionally stumbling into the badge.
TRAINER_DAMAGE_BONUS = 2.0
TRAINER_WIN_BONUS = 10.0
LEVEL_BONUS = 8.0       # reward per real LEVEL-UP of ANY party member (gated below so a CATCH
                        # doesn't trigger it — a catch also raises the level-sum, which made the
                        # agent hoard weak mons instead of TRAINING the team). Restored from a
                        # too-low 4 — the team is only ~lvl 10 avg, not over-levelled.
OP_LEVEL_BONUS = 2.0    # PWhiddy 'op_lvl': reward facing a new MAX opponent level. Kept low to
                        # avoid battle-camping at Route 22 (now also penalized as a dead-end).
BLACKOUT_PENALTY = 6.0  # was 1 (too weak to matter) / 30 (terrified it off battles). 6 +
                        # the flow-ratchet bleed from warping back to a shallow Center makes a
                        # faint clearly worse than retreating to heal — so the agent learns to
                        # heal BEFORE it gets that low, instead of fighting on to a blackout.
# Viridian Forest map ids (pokered): you ENTER from the south gate (50) and must EXIT
# north (47 -> Route 2 north -> Pewter). Going back out the SOUTH (51 -> 50) is the wrong
# way (back toward Viridian), so penalize it. North exit is NOT penalized — that's the goal.
FOREST_MAP = 51
FOREST_SOUTH_GATE = 50
FOREST_NORTH_GATE = 47          # exit toward Pewter -> crossing the Forest means 51 -> 47
FOREST_BACKTRACK_PENALTY = 20.0   # leaving the Forest SOUTH (51->50) — the wrong way. Heavy.
FOREST_REENTER_PENALTY  = 20.0    # going BACK into the Forest from the North Gate (47->51).
                                  # Forest is one-way: enter south, exit north, never go back in.
ENTER_FOREST_BONUS = 25.0         # one-time: reward stepping INTO the Forest from the South Gate.
SOUTH_GATE_RETREAT_PENALTY = 15.0 # penalty for backing OUT of the South Gate to Route 2 (50->13).
ROUTE_2_MAP = 13                  # Route 2 (one id for BOTH the south approach and the Pewter-side
                                  # north leg — special-cased so the north approach isn't penalized)
FOREST_NORTH_BONUS = 1.0        # forest_assist: per row of NEW northward progress inside the
                                # maze (north = LOWER Y here, verified: Y37 south -> Y3 north exit).
                                # High-water on min-Y so it can't be oscillated -> a dense
                                # breadcrumb trail pulling toward the exit + the +250 clear.
FOREST_CLEAR_BONUS = 250.0      # MASSIVE one-time reward for CLEARING the Forest (exiting
                                # north). Transition-based + once/life so it can't be farmed
                                # by bouncing the boundary -> a hard pull to cross consistently.
# Small general penalty for retreating from an OUTDOOR map (id<37 = town/route) to an
# earlier-discovered (lower-rank) one. Guarded to outdoor origins so EXITING a building
# (which you must do) is never punished.
BACKTRACK_PENALTY = 1.0       # one-time, on a backward path TRANSITION
OUTDOOR_MAX_ID = 37
FLOW_PENALTY = 0.06          # PER-STEP cost for sliding back below your DEEPEST point reached
                            # this life, x how far back. Ratchets: once you progress, regressing
                            # bleeds harder the more you'd achieved. One-way flow toward Brock.
DEAD_END_STEP_PENALTY = 0.05    # per-step cost for sitting on a dead-end map (Route 22). Was
                                # 0.2 — too harsh, it dragged whole episodes deep negative.
# One-time-per-episode bonuses for reaching VERIFIED key locations (ids confirmed once it
# actually reached Pewter). Paid once per life via env.map_milestones.
MAP_MILESTONES = {
    2:  100.0,    # Pewter City — boost the first city past the Forest
    54: 200.0,   # Pewter Gym (Brock) — reaching the first-badge gateway
}
POKECENTERS = {41, 58}      # Viridian, Pewter Pokemon Centers (extend as later cities open up).
ENTER_CENTER_BONUS = 40.0   # one-time per city's Center: pulls the agent IN to heal + set the
                            # respawn ("Pokecenter FIRST, then gym"). Pairs with the per-center
                            # heal/respawn-unlock in progress.py. Applies to every city.
GYM_MAP = 54                # Pewter Gym (Brock)
BADGE_BONUS = 300.0         # WINNING the badge = the actual goal, so it must out-reward merely
                            # REACHING the gym (200). Applies to every badge (each is a goal).
GYM_LEAVE_PENALTY = 50.0    # leaving Brock's gym while still badge-less -> you bailed without
                            # fighting him. Penalize it so envs that reach/spawn at the gym
                            # actually engage Brock instead of wandering back out.


def map_battle_reward(env):
    p = env.pyboy
    reward = 0.0

    # === Anti-backtrack seeding (FIRST step of a life) ===
    # Pre-collect every one-time reward STRICTLY shallower than where this env spawned, so
    # branching into a deep state gives ZERO incentive to backtrack for old rewards — it's
    # only ever paid for pushing FORWARD (deeper than it started). E.g. an env spawned at the
    # Forest NORTH gate has the Forest-clear pre-marked, so it can't farm +250 by re-crossing;
    # Pewter/gym (deeper) stay open, pulling it onward. An env spawned INSIDE the Forest keeps
    # the clear reward (equal rank, not strictly shallower) so it still learns the crossing.
    if env.step_count == 0:
        sd = ram_map.PATH_DEPTH.get(env.start_map, 0)   # geographic depth, not discovery-rank
        env._last_depth = sd                            # for the forward-flow penalty (buildings)
        env._max_depth = sd                             # deepest point reached this life (ratchet)
        env._respawning = False                         # True only during a white-out warp-back
        env._forest_min_y = None                        # northernmost row reached in the Forest (assist)
        for m in (FOREST_MAP, *MAP_MILESTONES):
            if ram_map.PATH_DEPTH.get(m, -1) < sd:
                env.map_milestones.add(m)

    # === Frontier exploration ===
    # "Forward" = a genuinely-new map OR a known map at/deeper than where we spawned. Reaching
    # a forward map that's NEW THIS LIFE is rewarded EVERY life (this is the pull that drags
    # envs toward the Forest), scaled by how deep this life. But backtracking to shallower maps
    # than the spawn pays nothing — no backtrack leak. PER_TILE follows the same gate.
    cur_map = p.memory[ram_map.MAP_ID]
    # "Forward" = at/deeper than the spawn by fixed GEOGRAPHIC depth (off-path maps -> None
    # -> not forward). Correct even for fixed deep spawns, where discovery-rank would lie.
    sd = ram_map.PATH_DEPTH.get(env.start_map, 0)
    cd = ram_map.PATH_DEPTH.get(cur_map)
    forward = cd is not None and cd >= sd
    # at_frontier: at/beyond the deepest point reached this life. Gates the "play" rewards
    # (catch / train / fight-XP) so they ONLY pay at the frontier — backtracking to a wild area
    # you already passed (e.g. North Gate -> Forest) earns NOTHING, killing the lure to go back.
    _cd = cd if cd is not None else getattr(env, "_last_depth", 0)
    env._at_frontier = _cd >= getattr(env, "_max_depth", _cd)
    if forward and cur_map not in env.visited_maps:
        reward += NEW_MAP_BONUS + DEPTH_BONUS * len(env.visited_maps)
    if forward and read_position(p) not in env.visited_tiles:
        reward += PER_TILE

    # === Combat (frontier-gated, so it fights FORWARD, not by backtracking to grind).
    # exp007: trainer-only, wild OFF (protect catching). COMBAT MODE (exp008, env.combat_mode):
    # boosted trainer AND wild damage/KO + op_lvl — super-strong teams get paid to fight
    # everything, while the forward-flow reward keeps exploration in the right direction. ===
    # SMART COMBAT (exp008, env.combat_mode): boost TRAINER/gym damage+KO and keep wild OFF.
    # Measured lesson: rewarding WILD KOs (the old combat mode) made the agent GRIND grass
    # (49% of time in wild battles, 1.6% vs trainers) and stall at Brock. Wild fighting still
    # happens for the LEVEL-UP reward; we just stop paying for the wild KO itself, so combat
    # effort flows to trainers and the gym — the behavior we actually want rewarded.
    combat = getattr(env, "combat_mode", False)
    ib = read_in_battle(p)
    if ib > 0 and getattr(env, "_at_frontier", True):
        dmg = (5.0 if ib == 2 else 0.0) if combat else (TRAINER_DAMAGE_BONUS if ib == 2 else DAMAGE_BONUS)
        win = (25.0 if ib == 2 else 0.0) if combat else (TRAINER_WIN_BONUS if ib == 2 else WIN_BONUS)
        if dmg or win:
            enemy_hp = read_u16(p, ram_map.ENEMY_HP)
            enemy_max = read_u16(p, ram_map.ENEMY_MAX_HP)
            if 0 < enemy_max and 0 <= enemy_hp <= enemy_max:       # sane battle data only
                if enemy_hp < env.prev_enemy_hp:                   # dealt damage
                    reward += dmg * min((env.prev_enemy_hp - enemy_hp) / enemy_max, 1.0)
                if enemy_hp == 0 and env.prev_enemy_hp > 0:        # KO'd an enemy mon
                    reward += win
                env.prev_enemy_hp = enemy_hp
        op_level = p.memory[ram_map.ENEMY_LEVEL]                   # op_lvl: face a tougher foe
        ol = 3.0 if combat else OP_LEVEL_BONUS
        if 0 < op_level <= 100 and op_level > env.max_op_level:
            reward += ol * (op_level - env.max_op_level)
            env.max_op_level = op_level
    else:
        env.prev_enemy_hp = 0                                      # stale outside a frontier battle

    # === Team leveling: reward REAL level-ups of ANY party member, but NOT catches. The
    # level-SUM jumps both when a mon levels AND when you catch one (its level adds in), which
    # made the agent hoard weak catches instead of TRAINING. A level-up keeps the party size
    # the same; a catch grows it — so gate on "party didn't grow this step" to pay only for
    # genuine training -> the agent grinds the whole team up to be strong for Brock. ===
    level_sum = read_party_levels_sum(p)
    party_size = read_party_size(p)
    max_party = getattr(env, "max_party", env.prev_party_size)
    max_ls = getattr(env, "max_level_sum", env.prev_level_sum)
    # High-water mark on level-sum: a PC release/deposit DROPS level-sum, so re-grinding back to
    # an old level is NOT a new high and pays nothing -> "level a mon, release it, repeat" can't
    # farm. A catch also raises level-sum (the caught mon's level adds in), so it's excluded by
    # the party-grew check (party above its own high-water) — only genuine TRAINING is paid.
    if level_sum > max_ls:
        if env._at_frontier and party_size <= max_party:
            lvl_bonus = 10.0 if getattr(env, "combat_mode", False) else LEVEL_BONUS  # smart-combat: stronger training pull
            reward += lvl_bonus * (level_sum - max_ls)
        env.max_level_sum = level_sum
    env.prev_level_sum = level_sum

    # === Progression: BADGE = the goal, biggest single reward ===
    current_badges = read_badges(p)
    if current_badges > env.prev_badges:
        reward += BADGE_BONUS * (current_badges - env.prev_badges)
        env.prev_badges = current_badges

    current_pokedex = read_pokedex_count(p)
    if current_pokedex > env.prev_pokedex:
        reward += 3.0 * (current_pokedex - env.prev_pokedex)
        env.prev_pokedex = current_pokedex

    # === Blackout penalty — ONCE, on the transition to fainted (episodes are
    # persistent now, so HP can be 0 for several frames during the warp-to-Center;
    # env.prev_hp_fraction is updated by progress.py each step). ===
    if (read_party_size(p) > 0 and read_party_hp_fraction(p) <= 0.0
            and getattr(env, "prev_hp_fraction", 1.0) > 0.0):
        reward -= BLACKOUT_PENALTY
        env._respawning = True   # the impending warp-back to a Center must NOT be flow-penalized
        env.blackout_count = getattr(env, "blackout_count", 0) + 1   # dashboard health metric

    prev_map = getattr(env, "prev_map", -1)

    # === CLEAR THE FOREST: massive one-time reward for exiting north (51 -> 47). This is
    # the actual crossing — works for envs that spawned INSIDE the Forest and navigated to
    # the exit. Once/life (51 used as the "cleared" marker), transition-based -> unfarmable. ===
    if prev_map == FOREST_MAP and cur_map == FOREST_NORTH_GATE and FOREST_MAP not in env.map_milestones:
        env.map_milestones.add(FOREST_MAP)
        reward += FOREST_CLEAR_BONUS

    # === FOREST NORTH GRADIENT (forest_assist, exp008): the Forest is a maze with no dense
    # signal between "entered" and the sparse +250 exit, so navigation stalls. Reward each NEW
    # minimum Y reached on map 51 = genuine northward progress toward the exit. High-water on
    # min-Y -> unfarmable (oscillating pays nothing); southward detours aren't punished here,
    # just unrewarded. Turns the crossing into a guided climb instead of a blind search. ===
    if getattr(env, "forest_assist", False) and cur_map == FOREST_MAP:
        cy = p.memory[ram_map.PLAYER_Y]
        if env._forest_min_y is None:
            env._forest_min_y = cy                       # first step in the Forest: no reward, set baseline
        elif cy < env._forest_min_y:
            reward += FOREST_NORTH_BONUS * (env._forest_min_y - cy)
            env._forest_min_y = cy

    # === Key-location milestone bonuses (Pewter City / Brock's Gym / Pewter Center), once
    # per life. Guarded by `cur_map != prev_map` so they fire only when the agent WALKS IN
    # (earned), not when Go-Explore spawns it there. The gym one is huge (drives the first
    # badge); the Center one pulls it to heal in Pewter -> respawn moves forward. ===
    if cur_map != prev_map and cur_map in MAP_MILESTONES and cur_map not in env.map_milestones:
        env.map_milestones.add(cur_map)
        reward += MAP_MILESTONES[cur_map]

    # === Pokemon Center entry (EVERY city): reward walking INTO the Center the first time this
    # life. With the scaled heal + per-center respawn-unlock (progress.py), this teaches the
    # correct city routine — duck into the Center, heal, bank the respawn — BEFORE the gym. ===
    if (cur_map in POKECENTERS and cur_map != prev_map
            and f"center_{cur_map}" not in env.map_milestones):
        env.map_milestones.add(f"center_{cur_map}")
        reward += ENTER_CENTER_BONUS

    # === Forest backtrack penalty: punish leaving the Forest the WRONG way (south, back
    # toward Viridian). A blackout warps to a Poke Center (not the south gate), so this
    # won't wrongly punish fainting. ===
    if prev_map == FOREST_MAP and cur_map == FOREST_SOUTH_GATE:
        reward -= FOREST_BACKTRACK_PENALTY

    # === Don't re-enter the Forest from the North Gate (47 -> 51) — once you've crossed, the
    # only way is onward to Pewter. Keeps the Forest a strict one-way door. ===
    if prev_map == FOREST_NORTH_GATE and cur_map == FOREST_MAP:
        reward -= FOREST_REENTER_PENALTY

    # === South Gate is one-way INTO the Forest: reward 50->51 (entering the maze, once/life),
    # penalize 50->13 (backing out south toward Route 2). ===
    if prev_map == FOREST_SOUTH_GATE and cur_map == FOREST_MAP and "entered_forest" not in env.map_milestones:
        env.map_milestones.add("entered_forest")
        reward += ENTER_FOREST_BONUS
    if prev_map == FOREST_SOUTH_GATE and cur_map == ROUTE_2_MAP:
        reward -= SOUTH_GATE_RETREAT_PENALTY

    # === General backtrack penalty: small cost for stepping to a SHALLOWER point on the
    # path (fixed GEOGRAPHIC depth, not discovery-rank — correct for any fixed deep spawn).
    # Off-path maps (None, e.g. buildings/Route 22) are skipped, so building exits and
    # side-trips are never wrongly punished; only walking back down the path chain is. ===
    pd_prev = ram_map.PATH_DEPTH.get(prev_map)
    pd_cur = ram_map.PATH_DEPTH.get(cur_map)
    if (not getattr(env, "_respawning", False)
            and pd_prev is not None and pd_cur is not None and pd_cur < pd_prev):
        reward -= BACKTRACK_PENALTY

    # === FORWARD-FLOW penalty (RATCHET): per-step cost for sliding back below the DEEPEST point
    # reached this life, scaled by how far back -> stacks the further/longer you retreat AND gets
    # heavier the more progress you'd locked in. Buildings inherit the last on-path depth, so
    # ducking into a Pokecenter/house behind you doesn't escape it. Forward = never penalized. ===
    if pd_cur is not None:
        env._last_depth = pd_cur
    cur_depth = pd_cur if pd_cur is not None else getattr(env, "_last_depth", 0)
    # Route 2 NORTH leg (after crossing to the North Gate): same map id as Route 2 south, so
    # treat it as North-Gate depth -> the final approach to Pewter isn't flagged as backward.
    if cur_map == ROUTE_2_MAP and getattr(env, "_max_depth", 0) >= ram_map.PATH_DEPTH[FOREST_NORTH_GATE]:
        cur_depth = ram_map.PATH_DEPTH[FOREST_NORTH_GATE]
    if getattr(env, "_respawning", False):
        # A white-out warped the agent BACK to a Center against its will. Don't ratchet or
        # charge any flow penalty for that involuntary teleport — hold the deepest-reached
        # marker DOWN at the (shallow) respawn so re-pushing forward is pure upside. Treat the
        # Center / black-transition screen (off-path, depth None) as depth 0; the marker
        # rebuilds on its own once the healed party walks back onto the path.
        rd = pd_cur if pd_cur is not None else 0
        env._max_depth = rd
        env._last_depth = rd
        # Warp complete once we're back on a real on-path map (route/town, depth not None)
        # with a healed party. The game routes through the Center (a None-depth building) and
        # only restores HP on arrival there, so this can't fire early at the deep faint spot.
        if pd_cur is not None and read_party_hp_fraction(p) > 0.5:
            env._respawning = False
            env._max_depth = cur_depth   # re-arm the ratchet from the (shallow) respawn point
    else:
        env._max_depth = max(getattr(env, "_max_depth", cur_depth), cur_depth)
        if cur_depth < env._max_depth:
            reward -= FLOW_PENALTY * (env._max_depth - cur_depth)

    # === Dead-end penalty: bleed reward while parked on a gated dead-end (Route 22) ===
    if cur_map in ram_map.DEAD_END_MAPS:
        reward -= DEAD_END_STEP_PENALTY

    # === Don't bail on Brock: penalize LEAVING the gym (54 -> elsewhere) while still
    # badge-less. With the +300 badge for winning, staying to fight him dominates; this
    # just stops an env from wandering into the gym and straight back out. A blackout
    # (party fainted) warps out too, but that won't happen to this over-levelled team. ===
    if (prev_map == GYM_MAP and cur_map != GYM_MAP and read_badges(p) == 0
            and not getattr(env, "_respawning", False)):   # not when a faint warped us out
        reward -= GYM_LEAVE_PENALTY

    # === Step penalty (small urgency nudge; kept low so progress stays net-POSITIVE) ===
    reward -= 0.002

    return reward
