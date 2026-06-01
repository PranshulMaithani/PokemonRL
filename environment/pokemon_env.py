"""Gymnasium environment wrapping PyBoy + Pokemon Red.

Written for the PyBoy 2.x API:
  - headless:        PyBoy(rom, window="null")
  - memory read:     pyboy.memory[addr]
  - screen:          pyboy.screen.ndarray  -> (144, 160, 4) RGBA uint8
  - buttons:         pyboy.button_press(name) / pyboy.button_release(name)

Observation is a Dict of {screen: stacked grayscale frames, ram: normalized vec}.
"""
import io
import os
import pickle
import random
import gymnasium as gym
import numpy as np
import cv2
from pyboy import PyBoy

from environment import ram_map
from environment.ram_map import (
    read_badges,
    read_pokedex_count,
    read_party_hp_fraction,
    read_party_size,
    read_party_levels_sum,
    read_position,
)
from environment.reward_functions import get_reward_fn

# Button names for the PyBoy 2.x press/release API.
# Index = discrete action id.
ACTION_BUTTONS = ["up", "down", "left", "right", "a", "b", "start", "select"]


class PokemonRedEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.rom_path = config["rom_path"]
        self.state_path = config.get("state_path")
        self.frame_skip = config.get("frame_skip", 24)          # ~0.4s per action
        self.screen_size = tuple(config.get("screen_size", (72, 80)))  # (H, W)
        self.stack_frames = config.get("stack_frames", 4)
        self.max_steps = config.get("max_steps", 20480)
        self.headless = config.get("headless", True)

        self.frame_shape = (self.stack_frames, *self.screen_size)
        self.ram_dim = 16

        self.observation_space = gym.spaces.Dict({
            "screen": gym.spaces.Box(
                low=0, high=255, shape=self.frame_shape, dtype=np.uint8
            ),
            "ram": gym.spaces.Box(
                low=0.0, high=1.0, shape=(self.ram_dim,), dtype=np.float32
            ),
        })
        self.action_space = gym.spaces.Discrete(len(ACTION_BUTTONS))

        # --- Go-Explore (off by default): archive states the agent reaches, and
        # start future episodes by BRANCHING from a sampled archived state instead
        # of always from the base start-state. Lets it practice the frontier (e.g.
        # the Forest->Pewter leg) directly, and keep a built-up team/levels. ---
        self.combat_mode = config.get("combat_mode", False)   # exp008: smart-combat (trainer/gym + leveling)
        self.forest_assist = config.get("forest_assist", False)  # exp008: northward gradient through the Forest maze
        self.go_explore = config.get("go_explore", False)
        self.ge_p_branch = config.get("go_explore_p", 0.8)   # P(start from archive vs base)
        self.ge_cap = config.get("go_explore_cap", 400)      # max cells before eviction
        self.archive = {}                                    # cell -> (state_bytes, score)
        self.ever_maps = {}                                  # map_id -> discovery rank (init BEFORE
                                                             # _load_archive so a load isn't wiped)
        # --- Archive PERSISTENCE: without this the archive lives only in RAM and is
        # wiped on every --resume, forcing a full re-explore from Pallet (and losing
        # the built-up team) for a whole episode. Each env saves its own archive to
        # disk and reloads it on resume, so the frontier + team survive restarts. ---
        self.env_idx = config.get("env_idx", 0)
        self.archive_dir = config.get("archive_dir")
        self.persist_archive = bool(self.go_explore and self.archive_dir)
        self._archive_save_every = config.get("archive_save_every", 8000)  # steps between saves
        self._steps_since_save = 0
        if self.persist_archive and config.get("load_archive", False):
            self._load_archive()
        # Multi-start: randomly begin each episode from one of several save-states
        # (e.g. Pallet / Viridian / Viridian Forest) so the agent practices many
        # areas — including ones it can't yet reach on its own. Falls back to the
        # single state_path if `start_states` isn't given.
        # start_states may be: a list of paths, a glob ("roms/curriculum/*.state"), a
        # directory (all *.state inside), or None (fall back to the single state_path).
        ss = config.get("start_states")
        if isinstance(ss, str):
            import glob as _glob
            start_paths = sorted(_glob.glob(ss)) or sorted(_glob.glob(os.path.join(ss, "*.state")))
        elif ss:
            start_paths = list(ss)
        else:
            start_paths = [self.state_path] if self.state_path else []
        self._start_state_bytes = [open(sp, "rb").read() for sp in start_paths]

        # Resolve reward fn from its string name (so it's YAML-configurable).
        self.reward_fn = get_reward_fn(config.get("reward_fn", "composite"))

        # Internal state (populated in reset()).
        self.pyboy = None
        self.frame_buffer = None
        self.step_count = 0
        self.visited_tiles = set()
        self.visited_maps = set()
        self.prev_badges = 0
        self.prev_pokedex = 0
        self.prev_hp_fraction = 1.0
        self.prev_level_sum = 0
        self.prev_enemy_hp = 0
        self.prev_party_size = 1
        self.prev_ball_count = 0
        self.max_op_level = 0
        self.event_seen = bytearray()   # cumulative OR of event-flag bytes seen set
        self.prev_has_parcel = False
        self.quest_milestones = set()   # which parcel-quest milestones hit this episode
        self.map_milestones = set()     # which key-location bonuses (gym/center/...) hit this episode
        self.start_map = 0              # which area this episode STARTED in (for grouped logs)
        self.prev_map = 0               # map on the PREVIOUS step (to detect map transitions)
        # self.ever_maps initialized up in the Go-Explore block (before _load_archive)

    # ------------------------------------------------------------------ #
    # Gym API
    # ------------------------------------------------------------------ #
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.pyboy is not None:
            self.pyboy.stop(save=False)

        self.pyboy = PyBoy(
            self.rom_path,
            window="null" if self.headless else "SDL2",
        )
        # Pick the starting state: a random one of the multi-start states (base),
        # or — with prob ge_p_branch when Go-Explore has an archive — a frontier state.
        state_bytes = random.choice(self._start_state_bytes) if self._start_state_bytes else None
        self._ge_branched = False
        if self.go_explore and self.archive and random.random() < self.ge_p_branch:
            cell = self._ge_sample_cell()
            state_bytes = self.archive[cell][0]
            self._ge_branched = True
        if state_bytes is not None:
            self.pyboy.load_state(io.BytesIO(state_bytes))
        elif self.state_path:
            with open(self.state_path, "rb") as f:
                self.pyboy.load_state(f)

        # Render warmup: advance a few frames so the first observation is a real
        # rendered frame (not the pre-boot black screen) regardless of entry point.
        self.pyboy.tick(self.config.get("reset_warmup_frames", 1), render=True, sound=False)

        self.step_count = 0
        self.visited_tiles = set()
        self.visited_maps = set()
        self.prev_badges = read_badges(self.pyboy)
        self.prev_pokedex = read_pokedex_count(self.pyboy)
        self.prev_hp_fraction = read_party_hp_fraction(self.pyboy)
        self.prev_level_sum = read_party_levels_sum(self.pyboy)
        self.prev_enemy_hp = 0
        self.prev_party_size = read_party_size(self.pyboy)
        # High-water marks: catch/train rewards pay only for a NEW maximum, so PC tricks
        # (deposit / withdraw / release) — which can only RESTORE a previous party size or
        # level-sum, never exceed it — can never farm them. See progress.py / map_battle.py.
        self.max_party = read_party_size(self.pyboy)
        self.max_level_sum = read_party_levels_sum(self.pyboy)
        self.prev_ball_count = ram_map.read_item_count(self.pyboy, ram_map.POKE_BALL_ID)
        self.max_op_level = 0
        self.blackout_count = 0     # white-outs (party fainted) this episode — dashboard health metric
        # Seed event_seen with flags ALREADY set at the start (don't reward those).
        self.event_seen = bytearray(ram_map.read_event_flags(self.pyboy))
        self.prev_has_parcel = ram_map.read_has_item(self.pyboy, ram_map.OAKS_PARCEL_ID)
        self.quest_milestones = set()
        self.map_milestones = set()

        # Prime the frame buffer with the first frame repeated (no black frames).
        first = self._grab_frame()
        self.frame_buffer = np.stack([first] * self.stack_frames, axis=0)

        # Record the starting tile + map. start_map = the AREA this episode began in
        # (Pallet if base, or whatever cell Go-Explore branched into) — used to group
        # the live logs by origin so we can see "Viridian-start bots vs Pallet-start bots".
        self.visited_tiles.add(read_position(self.pyboy))
        self.start_map = int(self.pyboy.memory[ram_map.MAP_ID])
        self.visited_maps.add(self.start_map)
        self.prev_map = self.start_map
        if self.start_map not in self.ever_maps:
            self.ever_maps[self.start_map] = len(self.ever_maps)

        return self._get_obs(), {}

    def step(self, action):
        # Hold the button for frame_skip frames, then release.
        # SPEED: the held frames don't need rendering (we only observe the LAST frame) and
        # sound is useless headless — skipping both is a big throughput win, and the game
        # logic/RAM still advance every frame, so behavior is identical.
        button = ACTION_BUTTONS[action]
        self.pyboy.button_press(button)
        self.pyboy.tick(self.frame_skip, render=False, sound=False)
        self.pyboy.button_release(button)
        self.pyboy.tick(1, render=True, sound=False)  # render only the frame we observe

        # Update the rolling frame stack with the newest frame.
        self.frame_buffer[:-1] = self.frame_buffer[1:]
        self.frame_buffer[-1] = self._grab_frame()

        # Reward is computed BEFORE recording the new tile/map (see base_reward.py),
        # so a reward fn can ask "is the current tile/map new this episode?".
        reward = self.reward_fn(self)   # reads self.prev_map vs current map (e.g. Forest backtrack)
        cur_map = int(self.pyboy.memory[ram_map.MAP_ID])
        self.visited_tiles.add(read_position(self.pyboy))
        self.visited_maps.add(cur_map)
        if cur_map not in self.ever_maps:            # first time THIS env ever saw this map
            self.ever_maps[cur_map] = len(self.ever_maps)   # -> its discovery depth rank
        self.prev_map = cur_map
        self.step_count += 1

        # Go-Explore: archive this state if it's a new/better cell.
        if self.go_explore:
            self._ge_archive_current()
            if self.persist_archive:
                self._steps_since_save += 1
                if self._steps_since_save >= self._archive_save_every:
                    self._save_archive()
                    self._steps_since_save = 0

        terminated = self._check_terminated()
        truncated = self.step_count >= self.max_steps

        info = {
            "badges": read_badges(self.pyboy),
            "visited_tiles": len(self.visited_tiles),
            "visited_maps": len(self.visited_maps),
            "map_id": int(self.pyboy.memory[ram_map.MAP_ID]),  # current area, for live logging
            "start_map": self.start_map,                       # area this episode STARTED in (origin)
            "branched": int(self._ge_branched),                # 1 = Go-Explore branch, 0 = base start
            "in_battle": int(ram_map.read_in_battle(self.pyboy)),  # 0 none, 1 wild, 2 trainer
            "max_op_level": self.max_op_level,               # highest opponent faced (>0 = it's battling)
            "level_sum": read_party_levels_sum(self.pyboy),  # combat progress proxy
            "party_size": read_party_size(self.pyboy),       # how many Pokemon caught/owned
            "event_flags": ram_map.read_event_flag_count(self.pyboy),  # story progress
            "quest_stage": len(self.quest_milestones),  # parcel-quest milestones hit (0-4)
            "pokedex": read_pokedex_count(self.pyboy),
            "hp_fraction": read_party_hp_fraction(self.pyboy),
            "blackouts": getattr(self, "blackout_count", 0),  # white-outs this episode (heal-loop health)
            "archive_size": len(self.archive),               # Go-Explore: # states saved
            "step": self.step_count,
        }
        return self._get_obs(), reward, terminated, truncated, info

    # ------------------------------------------------------------------ #
    # Go-Explore helpers
    # ------------------------------------------------------------------ #
    def _ge_cell(self):
        """'Where am I + key progress' key. Includes COARSE POSITION within the map,
        so progress through a single big map (e.g. crossing the Forest maze) is saved
        as distinct cells — otherwise the whole Forest is one cell and branching always
        drops the agent back at the entrance, so it never practices the exit."""
        p = self.pyboy
        # NOTE: party_size intentionally NOT in the key — it multiplied every position by
        # up to 6 (one cell per team size), bloating the archive with redundant early cells.
        # Now each position keeps just its best (highest-score = most-team) state.
        return (p.memory[ram_map.MAP_ID],
                p.memory[ram_map.PLAYER_X] // 6, p.memory[ram_map.PLAYER_Y] // 6,
                read_badges(p))

    def _ge_score(self):
        """How 'good' a state is — we keep the highest-scoring state per cell."""
        p = self.pyboy
        return (read_badges(p) * 1000 + len(self.visited_maps) * 5
                + read_party_levels_sum(p) + read_party_size(p) * 3)

    def _map_rank(self, map_id):
        """Frontier depth for branching/eviction. ONLY whitelisted overworld-path maps get
        their real discovery rank; every building / shop / dead-end is forced to 0 so envs
        are never spawned (or kept) inside a place they can only EXIT from. This is what
        stops the depth-weighting from parking agents in Museums, Marts, houses, Route 22."""
        if map_id not in ram_map.FRONTIER_MAPS:
            return 0
        return self.ever_maps.get(map_id, 0)

    def _ge_sample_cell(self):
        """Pick which archived state to branch from, balancing practice ACROSS the frontier
        maps. We pick a MAP first (weighted by depth-rank, so deeper maps get somewhat more
        but the Forest isn't crowded out by the deeper gym), then a RANDOM POSITION within
        that map. Weighting per-map (not per-cell) stops a map with many cells from hogging
        the budget, and the random-position pick preserves Go-Explore's positional diversity
        inside each map — which is exactly what teaches the Forest maze. Dead-ends/buildings
        get rank 0 (via _map_rank) so they're barely sampled."""
        by_map = {}
        for c in self.archive:
            by_map.setdefault(c[0], []).append(c)
        maps = list(by_map.keys())
        weights = [self._map_rank(m) + 1.0 for m in maps]   # per-MAP, linear depth bias
        chosen_map = random.choices(maps, weights=weights, k=1)[0]
        return random.choice(by_map[chosen_map])            # random position within that map

    def _archive_path(self):
        return os.path.join(self.archive_dir, f"archive_env{self.env_idx}.pkl")

    def _load_archive(self):
        path = self._archive_path()
        if os.path.exists(path):
            try:
                with open(path, "rb") as f:
                    data = pickle.load(f)
                if isinstance(data, dict) and "archive" in data:   # new format {archive, ever_maps}
                    self.archive = data["archive"]
                    self.ever_maps = data.get("ever_maps", {})
                else:                                              # old format: raw archive dict
                    self.archive = data
            except Exception:
                self.archive = {}

    def _save_archive(self):
        if not self.persist_archive:
            return
        try:
            os.makedirs(self.archive_dir, exist_ok=True)
            path = self._archive_path()
            tmp = path + ".tmp"
            with open(tmp, "wb") as f:
                pickle.dump({"archive": self.archive, "ever_maps": self.ever_maps},
                            f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)        # atomic swap so a crash mid-write can't corrupt it
        except Exception:
            pass

    def _ge_archive_current(self):
        cell = self._ge_cell()
        score = self._ge_score()
        cur = self.archive.get(cell)
        if cur is None or score > cur[1]:
            buf = io.BytesIO()
            self.pyboy.save_state(buf)
            self.archive[cell] = (buf.getvalue(), score)
            if len(self.archive) > self.ge_cap:        # evict the SHALLOWEST cell
                # Evict by map depth-rank first (then score), NOT score alone — otherwise
                # grinded early cells (high score) survive and the Forest/Pewter frontier
                # stepping-stones (lower score, saved mid-life) get deleted, which quietly
                # erodes exactly the cells we need to branch into. Keep the deep ones.
                worst = min(self.archive,
                            key=lambda c: (self._map_rank(c[0]), self.archive[c][1]))
                if worst != cell:
                    del self.archive[worst]

    def render(self):
        return self.pyboy.screen.ndarray[:, :, :3]

    def close(self):
        if self.persist_archive:
            self._save_archive()        # flush the latest archive on shutdown
        if self.pyboy is not None:
            self.pyboy.stop(save=False)
            self.pyboy = None

    # ------------------------------------------------------------------ #
    # Observation helpers
    # ------------------------------------------------------------------ #
    def _grab_frame(self):
        """Current screen -> downscaled grayscale uint8 of shape screen_size.

        Wrapped defensively: over millions of steps PyBoy's screen buffer can throw a
        rare PIL 'readonly' hiccup, and in an AsyncVectorEnv ONE unhandled worker error
        kills the whole 32-env run (this crashed a 34.8M-step run right after it beat
        Brock). On any glitch we reuse the last frame instead of crashing."""
        try:
            # copy=True detaches from PyBoy's (possibly read-only) live buffer.
            rgb = np.array(self.pyboy.screen.ndarray[:, :, :3], copy=True)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            # cv2.resize takes (W, H); our screen_size is (H, W).
            return cv2.resize(gray, (self.screen_size[1], self.screen_size[0]))
        except Exception:
            if self.frame_buffer is not None:
                return self.frame_buffer[-1].copy()
            return np.zeros(self.screen_size, dtype=np.uint8)

    def _get_obs(self):
        return {"screen": self.frame_buffer.copy(), "ram": self._get_ram_obs()}

    def _get_ram_obs(self):
        p = self.pyboy
        badges = read_badges(p) / 8.0
        hp_frac = read_party_hp_fraction(p)
        party_size = read_party_size(p) / 6.0
        pokedex = read_pokedex_count(p) / 151.0
        in_battle = float(ram_map.read_in_battle(p) > 0)
        map_id = p.memory[ram_map.MAP_ID] / 255.0
        x = p.memory[ram_map.PLAYER_X] / 255.0
        y = p.memory[ram_map.PLAYER_Y] / 255.0
        visited = min(len(self.visited_tiles) / 1000.0, 1.0)

        features = [
            badges, hp_frac, party_size, pokedex, in_battle,
            map_id, x, y, visited,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,  # reserved for future features
        ]
        return np.asarray(features, dtype=np.float32)

    def _check_terminated(self):
        # PERSISTENT EPISODES: in Pokemon you never truly "game over" — a blackout
        # just warps you to the last Poke Center with your (healed) team and you
        # keep playing. So we DON'T terminate on blackout; the episode runs until
        # the max_steps time limit, letting the team/levels/progress accumulate
        # across a long continuous life (PWhiddy-style). Blacking out is still
        # discouraged via the blackout reward penalty, not by ending the episode.
        return False
