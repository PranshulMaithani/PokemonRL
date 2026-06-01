# Experiment: exp001_baseline_composite

- **Date:** 2026-05-30
- **Config:** `experiments/configs/exp001_composite.yaml`
- **Reward fn:** `composite` (exploration +0.5/tile, badges +50, HP-loss penalty, pokedex +3, step −0.005)
- **Setup:** from-scratch PPO, 16 parallel envs, 2M env-steps (976 updates), ~770 sps, RTX 3070 / Ryzen 7 5800H
- **Checkpoint:** `checkpoints/scratch_ppo_composite_final.pt`
- **Role:** baseline / control — *no combat reward*. Everything in Phase 2 is measured against this.

## 1. What I expected to happen

A no-combat-reward agent that learns to explore but won't earn a badge in 2M steps
(PWhiddy needed far more + heavier reward engineering). Success = visibly better
exploration over training + a clean, stable, readable curve. Expected exploration
reward to saturate (it can only reward *new* tiles).

## 2. What actually happened

**It learned — episode reward tripled.**
- `ep_rew_mean`: ~141 → ~450 (first valid → last). Since exploration dominates the
  reward, ~450 ≈ ~900–1000 new tiles explored per episode, up from ~280 early.
- Peak single-env episode hit **1,483 tiles** — well out of Pallet Town, up Route 1,
  into the Viridian area. Not stuck at spawn.
- `entropy`: 2.08 (=ln 8, uniform) → 1.21. Smooth decline, **no collapse**.
- `approx_kl`: drifted 0.010 → 0.028 and **spiked to 0.082** late. ⚠️ less stable late.
- `win_rew` (per-128-step window) flat/down (3.4 → 2.9) and `tiles(max)` ~flat —
  both *looked* like no progress but were misleading (see §3).

**Deterministic (argmax) play collapses to 16 tiles** — never leaves Pallet Town.

## 3. Why I think that is

- **Reward tripled but win_rew didn't:** the exploration faucet saturates *within*
  an episode (no reward for re-treading). Learning to explore *farther per life*
  raises the per-*episode* total without raising the per-*window* rate. The two
  metrics aren't in conflict — they measure different things. Lesson: **`ep_rew`
  (full-episode, mean over envs) is the trustworthy signal**; `win_rew` and the
  max-over-16-envs `tiles` line hid the real 3× gain.
- **Deterministic collapse → the agent never learned a *route*, only a *distribution*.**
  Its exploration is entirely driven by action-sampling noise. Remove the randomness
  and it paces in place. 2M steps of pure-exploration reward bought a stochastic
  "wander productively" policy, not a deterministic navigation plan. This is a
  direct consequence of the reward: nothing rewarded *committing* to a path.
- **kl drift:** constant learning rate + growing advantages late in training → bigger
  policy steps. Standard, expected, fixable.

## 4. What I'll try next

- **Fixes already applied** (in config/code, for the next run):
  - `anneal_lr: true` — decay lr→0 to stop the kl drift.
  - `target_kl: 0.02` — early-stop an update that moves the policy too far.
  - mean-tiles logging (honest per-env signal) alongside max.
  - `checkpoint_every: 100` — periodic checkpoints to replay early-vs-late agents.
- **Phase 2, experiment 1:** add a **party level-sum combat reward** (dense, RAM-truth,
  rises only when you win fights) and rerun at identical 16 envs / 2M steps. Compare
  `ep_rew` + behavior vs this baseline. Hypotheses: it starts fighting; exploration
  per life *drops* (distraction); maybe a first badge becomes reachable.
- Consider **state-novelty** reward (count `(map,x,y,events,in_battle,...)`) to beat the
  spatial blindness without the noisy-TV problem — the "novel vs PWhiddy" angle.

## Open questions touched

- **When does entropy collapse?** It *didn't* here (ended 1.21). Pure exploration reward
  seems to sustain entropy — worth contrasting with the combat-reward run.
- **Where does it get stuck?** Deterministically: immediately, in Pallet Town. The
  learned policy has no committed path; coverage is sampling-driven.
- **Does the agent learn navigation or just diffusion?** Evidence here = diffusion
  (stochastic wander), not navigation. A memory (LSTM) or path-rewarding signal may
  be needed for true navigation. (Feeds the Phase 5 LSTM question.)
