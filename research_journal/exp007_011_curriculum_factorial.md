# Experiments exp007–exp011: Curriculum multi-start + reward-shaping factorial

- **Dates:** 2026-05-31 → 2026-06-01
- **Configs:** `experiments/configs/exp007_curriculum.yaml`, `exp008_combat.yaml`, `exp009_smartcombat.yaml`, `exp010_forestonly.yaml`, `exp011_combatonly.yaml`
- **Reward fn:** `progress` (= `map_battle` + events/catch/heal), with `combat_mode` and `forest_assist` flags
- **Full results:** `analysis/factorial_results.md` · parser `analysis/analyze_factorial.py`
- **Checkpoints kept local:** `exp0{07,09,10,11}_*_{best,final,resume}.pt`, `exp008_combat_best.pt`, `brock_policy.pt`
- **Goal (user-clarified):** make the AI *play correctly* — explore the right (forward) direction, catch, train, fight. Beating Brock is the **measure, not the target**.

## 1. Approach: curriculum multi-start (Go-Explore OFF)
exp006 showed a fresh PWhiddy-style agent gets stuck at Viridian Forest (can't cross the maze
from a L6 Pallet start in one life). Pivot: **60 fixed save-states** (`roms/curriculum/*.state`,
extracted pre-Brock from the exp006 Go-Explore archive) — Pallet(fresh)/Viridian/Route2/gates/
~28 Forest positions/Pewter(teamed). Each episode spawns from a random state, so the agent
practices every leg of Pallet→Brock directly. Reward built as a strict **one-way forward flow**.

## 2. Reward design (the bulk of the work)
- **PATH_DEPTH** — fixed *geographic* depth along Pallet→Brock (Pallet0→…→Forest5→NorthGate6→
  Pewter7→Gym8…), replacing discovery-rank (`ever_maps`) which was scrambled for fixed deep spawns.
- **Forward-flow ratchet** — per-step penalty `FLOW_PENALTY×(deepest_reached − current)`; forward=0,
  sliding back bleeds harder the more you'd achieved. Buildings inherit last on-path depth.
- **Frontier gate** — catch/train/fight rewards pay ONLY at `cur_depth ≥ max_depth_this_life`, so
  backtracking to a passed wild area earns nothing (killed the "grind backward" leak).
- **Forest one-way** — enter-south +25, exit-north +250, re-enter/south-exit −20, south-gate-retreat −15.
- **Anti-backtrack seeding** — deep spawns pre-collect one-time rewards shallower than spawn.
- **Heal-then-fight** — `HEAL_REWARD=45×(hp restored)` (un-farmable, scales with damage), per-city
  `CENTER_UNLOCK_BONUS=50` + `ENTER_CENTER_BONUS=40` keyed by map id (every city's Center).

## 3. Bugs found & fixed (all verified with unit tests)
1. **Damaged spawn states** — curriculum states were saved mid-adventure (Route 2 at 5% HP!),
   so agents spawned crippled → fainted → white-out backward. Fix: `scripts/heal_states.py`
   healed all 60 to full HP (backups in `roms/curriculum_damaged_backup/`).
2. **White-out warp was flow-penalized** (user caught) — a faint warps you to a shallow Center but
   `_max_depth` stayed high → flow penalty bled every step for the *involuntary* teleport. Fix:
   `_respawning` flag gates off flow/backtrack/gym-leave during the warp, snaps the ratchet down to
   the respawn, re-arms on return to a real map.
3. **PC reward exploits** (user flagged) — deposit/withdraw/release at the PC farmed catch/level
   rewards. Fix: high-water marks (`max_party`, `max_level_sum`) — PC moves can only restore a
   previously-held value, never a new high → 0 payoff (verified: withdraw +0, grind-release +0).
4. **Badge log spam** — `best_badges` checked per-step but updated per-rollout → one badge printed
   ~100×. Fix: update at the print site.
5. **Observability** — added `hp%` and `KO`/episode to the dashboard + per-cohort, so the heal loop
   is measurable. (Confirmed blackouts dropped to ~0 after the heal fixes.)

## 4. Behavioral diagnostic (`scripts/diagnose_behavior.py`) — ran the real policy
- **Leveling is NOT broken** (was about to "fix" it — measuring stopped a wrong change): 2.6 lvl/ep,
  22.6% of reward. The flat dashboard `lvlsum` was a snapshot/reset artifact.
- **exp008 (old combat_mode) backfired into WILD-GRINDING**: 49.5% of time in wild battles vs 1.6%
  trainer, 53.7% of reward from wild combat → farmed grass, stalled at Brock. → motivated *smart-combat*.
- **Agent rarely heals** (1 center visit / 12 ep) — because the fixes removed the danger (full-HP
  spawns + strong teams), AND it rarely reaches Pewter (Forest bottleneck), AND healing is a delayed
  reward behind un-rewarded navigation. Heal loop works when triggered, just rarely triggers.

## 5. THE FACTORIAL (4 × 50M steps, all warm-started from exp007_best)
2×2: **smart-combat** (wild-KO off, trainer 5/25, op_lvl 3, leveling 10) × **forest-assist**
(northward min-Y gradient through the maze). See `analysis/factorial_results.md` for tables.

**Result — all four a DEAD HEAT** on headline (~75% badge, maxop ~18, lvl ~51, hp ~60%):
- **smart-combat ROBUSTLY ~2×'d Forest crossing** (1.8→3.5%, consistent in both forest conditions) —
  removing wild-KO stops the agent dawdling in the maze. Did NOT change badge% (Brock-beating is
  dominated by Pewter-spawned envs that never cross).
- **forest-assist FAILED** (null/inconsistent) — a Y-gradient can't solve a *walled* maze; "go north"
  walks into dead-ends. **Hypothesis rejected.**
- **Forest crossing is 1–4% from inside, ~40% from the North Gate** → the maze *interior* is the wall.
- `badge%` saturated and is a low bar (needs only 1/128 Pewter-spawned envs).

## 6. Video baseline (the "before")
`analysis/replays/parallel_8maps_298tiles.mp4` (Pallet start, exp007_best, 15 fps). **CAVEAT (user
observed): the agent FAINTS mid-Forest and white-outs back to Viridian City** — so that clip is a
faint→respawn loop, not a clean Pallet→Forest march; the "8 maps / fast" is partly the warp-back.
Reliable Pewter-arrival clip = `parallel_4maps_31tiles.mp4` (from the North Gate). Added
`--target-map` + a robust best-progress fallback to `analysis/playback.py`.

## 7. Conclusion & next step
Four reward variants all converge to "beats Brock from near spawns ~75%, can't cross the Forest from
far (~1–4%)." **Reward shaping has plateaued** — vindicating the "don't thrash on rewards" lesson.
The Forest maze is a **hard-exploration** problem. → **Phase 3: intrinsic-curiosity exploration
(RND / ICM / count-based / KNN-novelty).** Carry **exp011 (combat-only)** forward as the base policy
(best crosser + win, clean smart-combat, no failed forest term).

**Phase closed 2026-06-01.** Box (Vast.ai) deleted after pulling logs + best/final/resume checkpoints.
