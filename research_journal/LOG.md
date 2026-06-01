# Experiment Log (running)

One line per experiment, newest at the bottom. Detail in `expNNN_*.md`.

| exp | reward | result | key finding |
|-----|--------|--------|-------------|
| exp001 | composite (per-tile) | ~1080 tiles/ep, reached Viridian *area* | **homebody plateau** — saturates Pallet neighborhood (~600 tiles), diffuses back from Route 1. Pure per-tile reward = fidgety cartographer. |
| exp001_v2 | composite + fixes | stable, ~660 tiles/ep | fixed the **end-of-run kl collapse** (anneal_lr + target_kl + `_best.pt`). Deployed policy now matches training. |
| exp002 | map_explore (per-map) | reached **Viridian City** @154k steps, then stuck 1M+ steps | **coarsening worked** — directed travel, stopped tile-fidgeting (tiles_mean 359→263). Then **slammed into the Viridian Old-Man gate** exactly as predicted: 0 new maps for the last ~84% of the run. Spatial reward dies at the first *event* gate. |
| exp003 | map_combat (sparse level reward) | combat IGNORED (avglvl flat at 6), kept exploring | **sparse goal reward can't teach a skill** — level-up is too distant + HP penalty punished fighting, so it dodged battles. Motivated dense combat reward. |
| exp003b (v1) | map_battle (dense damage) | **REWARD HACK** — ep_rew 6428, avglvl flat, exploration abandoned | **enemy-HP address off by one** (0xCFE7=garbage 3328 vs 0xCFE6=real 13). Damage = 10×(garbage)/(real max) farmed 2800/episode even under random play. Fixed: addr→0xCFE6 + sanity guards (hp∈[0,max]); damage 2800→11. Great documented reward-hacking example. Re-running. |

## Standing infra notes
- Always deploy/replay `_best.pt`, never `_final.pt` (see exp001_v2 finding).
- Compare runs on `global_step`, not update#. Keep `n_envs` fixed across compared runs (16).
- Render a run: `python analysis/playback.py --checkpoint <ckpt> --parallel 16 --min-maps N --upscale 4 --fps 15`.

| exp003b | map_battle (dense combat, fixed) | **combat learned!** avglvl 6→8 | dense damage reward works (vs exp003 sparse=ignored). BUT over-corrected: abandoned exploration (maps→3) and BLACKS OUT (~2.5k-step episodes, whiteout) — reckless battle-addict, no healing. |
| exp004 | progress (map+combat+events) | events 7→9, stalled | pure event-flag reward didn't crack the parcel fetch-quest. |
| exp005 | guided (progress + parcel breadcrumbs) | quest_max hit 2 (grabbed parcel once!) but never delivered; avglvl 6→8 | **milestone shaping LOST to dense combat.** Agent specialized in leveling (always-available dense reward), neglected the tedious sparse quest. Found map-name bug (Viridian Mart was 42 not 41). Lesson: guided shaping can't beat a co-present dense reward for a tedious quest. |

## Decision (2026-05-30): SKIP the parcel gate via curriculum save-state
RL couldn't solve the fetch-quest (exp004/005). Keep navigation challenge, skip only
the quest: new canonical `start_state.state` = **Pallet Town AFTER delivering the
parcel** (gate open, 5 Balls in bag). Agent still learns Pallet→Viridian→(open)→
Forest→Pewter→Brock. Per-episode visited-sets reset, so exploration north is fully
rewarded. → **exp006_postgate** (reward=progress).

## exp006 pivot (2026-05-30): go PWhiddy-style for emergent catching/team-building
Key realization: dense damage/win rewards TRAIN THE AGENT TO KO wild Pokemon — but a
fainted Pokemon can't be caught, so they *sabotage* catching. PWhiddy rewarded only
party level-sum (no kill-reward); catching raises level-sum, so it emerged.
Changes:
- Combat reward = **level-sum ONLY** (DAMAGE_BONUS=0, WIN_BONUS=0, LEVEL_BONUS=10).
- **Persistent episodes**: `_check_terminated` always False — blackout warps to Poke
  Center (team intact) instead of ending the episode, so team/levels accumulate over
  one long ~2.3-game-hour life. Blackout penalty now fires once (transition-based).
Bet: catching + team-building EMERGE like PWhiddy, given enough steps. If not after a
long run, escalate to imitation learning / LLM-guidance (the "play properly" options).

## exp006 v2 (2026-05-30): align with PWhiddy's rewards to get BATTLING back
Compared our reward to PWhiddy's (event, level, heal, op_lvl, dead=-0.1, badge, explore).
Two culprits for "won't battle": (1) our blackout penalty was -30 (PWhiddy ~-0.1) —
TERRIFIED it away from grass/battles; (2) no op_lvl incentive to engage.
Changes:
- BLACKOUT_PENALTY 30 -> 1 (don't fear fainting; persistent episodes make it cheap).
- Added op_lvl reward: +5 per NEW MAX opponent level (verified ENEMY_LEVEL=0xCFF3 reads
  sane lvl-3 vs 15HP wild). Monotonic max => farm-proof; rewards FIGHTING not KILLING,
  so it doesn't sabotage catching. Dashboard now shows `maxop` (>0 = battling).
Now mirrors PWhiddy: explore + level + op_lvl + heal + small-dead + events. Bet: battles
+ catches + explores all emerge.

## Go-Explore built (2026-05-30)
exp006 (PWhiddy-style: explore+level+op_lvl+heal+small-dead, persistent episodes,
catch bonus) got: battling (maxop 16), leveling (starter L21), catching (party 1.0->
1.16, intermittent), 15 maps — but STUCK at Viridian Forest, 0 badges (can't navigate
the Forest maze to Pewter in one life from L6 Pallet). => built Go-Explore in the env
(gated by `go_explore` flag, OFF by default): archive states by cell
(map_id, badges, party_size, level_sum//10), keep best per cell, and on reset BRANCH
from a sampled archived state 80% of the time. Lets it practice the frontier directly +
keep a built-up team. Config: exp007_goexplore.yaml. Dashboard shows `arch` (archive size).
To use with the TRAINED policy: set go_explore:true in exp006 cfg + --resume (warm-start).

## Later ideas
- exp_variety: reward catching a VARIETY of species/types (now possible — has Balls).
- Revisit gate-solving with a combat-free quest-only reward, or curiosity (RND).

## exp007–011: curriculum multi-start + reward factorial (2026-05-31 → 06-01) — full detail in `exp007_011_curriculum_factorial.md`
| exp | reward | result | key finding |
|-----|--------|--------|-------------|
| exp007 | progress + PATH_DEPTH forward-flow (curriculum 60-state multi-start) | beats Brock ~73% of updates, stuck at Forest | **CONTROL.** One-way flow + frontier gate + heal-then-fight all work; Forest maze is the wall (1.2% of Forest-spawned envs reach Pewter). |
| exp008 | + combat_mode (boost WILD+trainer KO) | stalled at Brock | **wild-KO boost BACKFIRED → grass-grinding** (49.5% wild / 1.6% trainer time, 53.7% of reward). Motivated smart-combat. Superseded. |
| exp011 | smart-combat (wild-KO OFF, trainer 5/25, lvl 10) | 75% badge, **best Forest crossing 4.2%**, best win_rew | **smart-combat ~2×'s crossing** (removing wild-KO stops dawdling). Best carry-forward policy. |
| exp010 | forest-assist only (north min-Y gradient) | 79% badge, crossing 2.4% | forest-assist helps ALONE but… |
| exp009 | smart-combat + forest-assist (both) | 78% badge, crossing 2.9% | **forest-assist FAILS** (null/inconsistent main effect; hurts combined w/ combat). A Y-gradient can't solve a walled maze. |

### Decision (2026-06-01): PHASE CLOSED — reward shaping has plateaued
4×50M-step factorial: all configs a dead heat (~75% badge, can't cross Forest from far). Main
effects — **smart-combat: +crossing (robust); forest-assist: null (rejected).** The Forest maze is
a HARD-EXPLORATION problem, not a reward problem → next is **Phase 3: RND / ICM / count-based /
KNN-novelty exploration.** Bugs fixed this phase: damaged-spawn heal, white-out flow-penalty,
PC deposit/withdraw/release exploits (high-water marks), badge-log spam, +hp%/KO dashboard.

## Standing infra notes (updated)
- Render a Pewter-reaching clip: `playback.py --parallel N --target-map 2 --state <state> --upscale 4 --fps 15` (best-progress fallback if target not hit). `--target-map` + robust fallback added this phase.
- **Video caveat:** `parallel_8maps_298tiles.mp4` (Pallet start) — the agent FAINTS mid-Forest and white-outs to Viridian, so it's a faint→respawn loop, not a clean march. Clean Pewter arrival = `parallel_4maps_31tiles.mp4` (North Gate start).
- Curriculum states are HEALED to full HP (`scripts/heal_states.py`); damaged originals in `roms/curriculum_damaged_backup/`.
