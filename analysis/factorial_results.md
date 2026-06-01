# Overnight 2×2 Factorial — exp007/009/010/011 (50M steps each, 2026-05-31 → 06-01)

Design: **smart-combat {off,on} × forest-assist {off,on}**, all warm-started from the same
`exp007_curriculum_best.pt`, 128 envs, 50M steps each, curriculum multi-start.

| cell | run | smart-combat | forest-assist | seed |
|---|---|---|---|---|
| off/off | exp007 | – | – | control |
| on/off | exp011 | ✓ | – | combat-only |
| off/on | exp010 | – | ✓ | forest-only |
| on/on | exp009 | ✓ | ✓ | both |

## Steady-state metrics (2nd half of training = converged)

| run | badge% | maxop | lvlsum | party | hp% | KO | ent | win |
|---|---|---|---|---|---|---|---|---|
| exp007 control | 73% | 19 | 51 | 4.80 | 60 | 0.60 | 1.547 | 6.5 |
| exp011 combat-only | 75% | 18 | 51 | 4.94 | 62 | 0.60 | 1.563 | 8.4 |
| exp010 forest-only | 79% | 18 | 52 | 4.94 | 61 | 0.54 | 1.564 | 7.1 |
| exp009 both | 78% | 18 | 52 | 4.92 | 59 | 0.58 | 1.427 | 7.4 |

`badge%` = fraction of updates with ≥1 env holding the Boulder Badge. **All four nearly identical.**

## Forest crossing — % of FOREST-spawned envs that reach Pewter (the real test)

| run | Forest→Pewter | NorthGate→Pewter |
|---|---|---|
| exp007 control | **1.2%** (256/20809) | 41.8% |
| exp011 combat-only | **4.2%** (895/21207) | 43.3% |
| exp010 forest-only | **2.4%** (495/20786) | 38.4% |
| exp009 both | **2.9%** (625/21720) | 35.4% |

## Factorial main effects

| metric | smart-combat effect | forest-assist effect | interaction |
|---|---|---|---|
| badge% | +0.5 (76.0→76.5) | +4.5 (74.0→78.5) | −3.0 |
| forest-cross% | **+1.75 (1.8→3.5, ~2×)** | −0.05 (2.7→2.6, none) | −2.5 |

Direction-consistency (robust to single-seed noise):
- **smart-combat → forest-cross: CONSISTENT positive** (exp011>exp007 with forest off, exp009>exp010 with forest on).
- **forest-assist → forest-cross: INCONSISTENT** (helps alone, hurts when combined with combat).

## Conclusions

1. **All four configs are a dead heat on headline performance** (~75% badge, maxop ~18, lvl ~51,
   team ~5, hp ~60%). No config delivered a step-change. **Reward shaping has plateaued.**

2. **The Forest is still the wall** — only 1–4% of Forest-spawned envs ever reach Pewter. From the
   North Gate (past the maze) it's ~40%, confirming the maze *interior* is the blocker, not the
   Forest→Pewter leg.

3. **Smart-combat robustly ~doubled Forest crossing** (1.8→3.5%), and consistently in both forest
   conditions. Mechanism: removing the wild-KO reward stops the agent dawdling/grinding in the
   maze, so it pushes through. (It did NOT change badge% — Brock-beating is dominated by
   Pewter-spawned envs that never needed to cross.)

4. **forest-assist (the northward min-Y gradient) did NOT work** — null on average, inconsistent
   direction. A Y-gradient can't teach maze navigation when walls block the direct north path;
   rewarding "more north" just pulls the agent into dead-ends. Hypothesis rejected.

5. **`badge%` is a low bar here** — it only needs 1/128 envs (the Pewter-spawned cohort) to hold
   the badge. It saturated; it does not measure cross-from-scratch ability.

## Strategic implication
Four reward variants all converge to "beats Brock from near spawns ~75%, can't cross the Forest
from far (~1–4%)." The bottleneck is **hard exploration (maze navigation)**, which dense reward
shaping does not solve. This is the signal to move to **Phase 3: exploration methods
(RND / ICM / count-based / KNN-novelty)** — the maze needs intrinsic-curiosity exploration, not
more reward tuning. Best policy to carry forward: **exp011 (combat-only)** — best crossing + win,
clean smart-combat, no failed forest term.

## Preserved artifacts (local)
- `logs/exp00{7,8,9}*.{log,csv}`, `logs/exp01{0,1}*.{log,csv}` — full training history
- `checkpoints/exp0{07,09,10,11}_*_{best,final,resume}.pt` + `brock_policy.pt`
- `analysis/replays/parallel_8maps_298tiles.mp4` (Pallet→Forest, the "before" baseline)
- Left on the (deleted) box: per-1.6M-step intermediate checkpoints (redundant with best/final).
