# Experiment: exp002_map_explore

- **Date:** 2026-05-30
- **Config:** `experiments/configs/exp002_map_explore.yaml`
- **Reward fn:** `map_explore` — NEW_MAP_BONUS=20/new map, PER_TILE=0.05, + badges/pokedex/HP/step (same PPO as exp001_v2: 16 envs, 2M steps, anneal_lr, target_kl=0.02)
- **Checkpoint:** `checkpoints/exp002_map_explore_best.pt`
- **Motivation:** exp001 bred a homebody that saturated Pallet Town (~600 tiles) and diffused back from Route 1. Coarsen the reward (per-MAP, not per-tile) to pull the agent toward frontiers instead of vacuuming tiles.

## 1. What I expected

Coarsening removes the incentive to fill every tile; the +20 new-map bonus pulls
it outward. Predicted it would reach Viridian (which is ungated from our start),
then hit the **Oak's Parcel / Old-Man gate** north of Viridian and stall, because
map-reward rewards *walking* and the gate needs an *event*.

## 2. What actually happened (read mid-run @ ~1.27M/2M steps)

**Both predictions confirmed.**
- Frontier (first-discovery announcements): Pallet → Route 1 → local buildings (by 5k steps) → **Viridian City @ step 154,000** → Viridian Gym / House / School / Map 33 (Viridian cluster) → **last new area @ step ~199,500**.
- **Then ZERO new maps for the next ~1,000,000+ steps.** Hard stall.
- `visited_maps` per-episode mean ~6 (peak 10); `ep_rew` flat ~23→26 (saturated — no new bonuses behind the wall).
- `tiles_mean` **dropped 359 → 263**: it stopped obsessively filling tiles and started *traveling*. The fidgeting is gone.
- Stable: `approx_kl` max 0.0176 (<0.02), entropy 1.78→1.50. The exp001_v2 fixes held.

## 3. Why

- **Coarse reward → directed travel.** Filling a known map now pays ~nothing; only a
  new map pays (+20). So the gradient finally points *out of town*, and the agent
  learned the Pallet→Route1→Viridian route (vs baseline diffusing back).
- **Stall = the Viridian gate.** North of Viridian is blocked by a scripted NPC until
  Oak's Parcel is delivered (an event chain), and map-reward gives no incentive to do
  the parcel errand. The agent explored every reachable Viridian building, exhausted
  the map bonuses, and had nothing left to chase. Spatial reward ends at the first
  event gate.

## 4. What I'll try next

- **exp003_events:** reward STORY EVENT FLAGS flipping (Oak's Parcel/Pokédex obtained,
  later badges/HMs). This incentivizes the parcel dance → Old Man moves → Route 2 →
  Viridian Forest → Pewter. Generalizes to every gate, not just this one. ("state
  novelty over RAM events" — the novel-vs-PWhiddy angle.)
- Pair with a **level-sum combat reward** (Forest/Pewter are battle-heavy; survival matters).

## Open questions touched

- *Does coarse reward beat the plateau?* **Yes** — reached Viridian, stopped fidgeting.
- *Where does spatial exploration end?* **At the first scripted/event gate** (Viridian).
  Clean dividing line between "exploration" and "progression" reward.
