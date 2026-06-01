# Pokémon Red RL

Training RL agents to play Pokémon Red from pixels + RAM. The research goal is
not "beat the game" (PWhiddy did that) but to study **how reward design shapes
the *character* of an agent's strategy**, building up to a **learned world model**
(Dreamer-style) and asking how reward shaping interacts with imagination-based RL.

## Roadmap

| Phase | What | Status |
|-------|------|--------|
| 0 | Foundation: PyBoy env + RAM map, smoke-tested | ✅ env works |
| 1 | Model-free PPO (validate with SB3, then from scratch) | ⏳ |
| 2 | Reward-shaping study + CNN interpretability | ⏳ |
| 3 | Exploration bake-off: count / RND / ICM / KNN | ⏳ |
| 4 | World model (Dreamer-style) finale | ⏳ |

## Setup (Windows + RTX 3070)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install the CUDA build of torch FIRST (default pip torch is CPU-only on Windows):
pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Place a legal `Pokemon_Red.gb` at `roms/Pokemon_Red.gb` (already done here).

### Create the training start-state (one-time, interactive)

```powershell
python scripts\make_start_state.py
```

Play through the intro, choose a starter, walk to your desired episode start,
then **close the window** — it saves `roms/start_state.state`. Every training
episode resets to this point.

### Smoke test

```powershell
python scripts\smoke_test.py
```

## Layout

- `environment/` — Gym env (`pokemon_env.py`), RAM map (`ram_map.py`), reward fns.
- `agent/` — networks, PPO, training loop (Phase 1).
- `experiments/` — YAML configs + launch script.
- `analysis/` — CNN visualization, replay, ablations.
- `research_journal/` — per-experiment notes (expected vs actual vs why vs next).

## Notes

- Built for the **PyBoy 2.x** API (`pyboy.memory[addr]`, `pyboy.screen.ndarray`,
  `window="null"`, `button_press`/`button_release`).
- ROMs / states / checkpoints / logs are git-ignored.
