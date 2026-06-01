# Pokémon Red RL Agent — Complete Project Spec
> Hand this entire document to Claude Code to get started.

---

## Project Overview

Train a Reinforcement Learning agent to play Pokémon Red from Game Boy pixels + RAM state using PPO, with the goal of beating all 8 gyms and the Elite Four. The agent sees raw screen pixels and selected RAM values, learns entirely through reward signals you design, and will develop strategies you never programmed.

This is not a tutorial replication. The scientific questions driving this project are:
1. How does reward function design shape the *character* of the agent's strategy?
2. What does the CNN actually learn to see — and does it match human intuition?
3. Can we induce human-like vs. alien-like play purely through reward shaping?

---

## Repository Structure

```
pokemon-rl/
├── environment/
│   ├── pokemon_env.py          # Core Gym wrapper around PyBoy
│   ├── ram_map.py              # Game Boy memory address constants
│   ├── reward_functions/
│   │   ├── base_reward.py      # Abstract base class
│   │   ├── exploration.py      # Tile coverage rewards
│   │   ├── progression.py      # Badge / story rewards
│   │   ├── battle.py           # Combat rewards
│   │   └── composite.py        # Weighted combination
├── agent/
│   ├── ppo.py                  # PPO implementation from scratch
│   ├── networks.py             # CNN + LSTM policy network
│   ├── memory.py               # Rollout buffer
│   └── training.py             # Training loop
├── experiments/
│   ├── configs/                # YAML experiment configs
│   │   ├── exp001_baseline.yaml
│   │   ├── exp002_dense_reward.yaml
│   │   └── exp003_sparse_reward.yaml
│   └── run_experiment.py       # Launch script
├── analysis/
│   ├── visualize_cnn.py        # Feature map visualization
│   ├── reward_ablation.py      # Compare reward functions
│   └── playback.py             # Replay saved agent runs
├── checkpoints/                # Saved model weights
├── logs/                       # W&B + local logs
├── roms/                       # Put Pokemon_Red.gb here (not committed)
├── requirements.txt
└── README.md
```

---

## Dependencies

```txt
# requirements.txt
pyboy==1.6.0
gymnasium==0.29.1
stable-baselines3==2.3.0        # Reference only — we implement PPO ourselves
torch==2.2.0
torchvision==0.17.0
numpy==1.26.0
opencv-python==4.9.0.80
wandb==0.16.0
pyyaml==6.0.1
matplotlib==3.8.0
einops==0.7.0
imageio==2.34.0                 # For saving replay GIFs
tqdm==4.66.0
```

---

## Step 1: ROM Setup

The agent needs a legal copy of `Pokemon_Red.gb`. Place it at `roms/Pokemon_Red.gb`. 

PyBoy also supports loading a save state so training always starts from the same point (e.g., right after the opening sequence). Create a save state file at `roms/start_state.state` by:
```python
from pyboy import PyBoy
pyboy = PyBoy("roms/Pokemon_Red.gb")
# manually play through the intro, name your character
# then save state:
pyboy.save_state(open("roms/start_state.state", "wb"))
```

---

## Step 2: RAM Memory Map

This is your cheat code. The Game Boy stores all game state in specific RAM addresses. Reading these directly is far more reliable than inferring state from pixels.

```python
# environment/ram_map.py

# Player position
PLAYER_X = 0xD362
PLAYER_Y = 0xD361
MAP_ID = 0xD35E                 # Which map/area the player is on

# Battle state
IN_BATTLE = 0xD057              # 0 = not in battle, 1 = wild, 2 = trainer
ENEMY_HP = 0xCFE7               # Enemy current HP (2 bytes)
ENEMY_MAX_HP = 0xCFF4
PARTY_HP = [                    # Party pokemon current HP
    0xD16C, 0xD198, 0xD1C4,
    0xD1F0, 0xD21C, 0xD248
]
PARTY_MAX_HP = [
    0xD18D, 0xD1B9, 0xD1E5,
    0xD211, 0xD23D, 0xD269
]
PARTY_SIZE = 0xD163             # Number of pokemon in party

# Progress
BADGES = 0xD356                 # Bitmask: bit 0 = Boulder Badge, etc.
POKEDEX_OWNED = 0xD2F7          # 19 bytes bitmask, one bit per pokemon
MONEY = [0xD347, 0xD348, 0xD349]  # BCD encoded

# Event flags (story progression)
# These are specific memory addresses that flip when events complete
GOT_STARTER = 0xD74B
BEAT_BROCK = 0xD755
BEAT_MISTY = 0xD75E
SS_ANNE_LEFT = 0xD803

# Useful derived values
def read_badges(pyboy):
    badge_byte = pyboy.memory[BADGES]
    return bin(badge_byte).count('1')

def read_party_hp_fraction(pyboy):
    total_hp = total_max = 0
    size = pyboy.memory[PARTY_SIZE]
    for i in range(size):
        hp = (pyboy.memory[PARTY_HP[i]] << 8) | pyboy.memory[PARTY_HP[i]+1]
        max_hp = (pyboy.memory[PARTY_MAX_HP[i]] << 8) | pyboy.memory[PARTY_MAX_HP[i]+1]
        total_hp += hp
        total_max += max_hp
    return total_hp / max(total_max, 1)

def read_pokedex_count(pyboy):
    count = 0
    for addr in range(0xD2F7, 0xD2F7 + 19):
        count += bin(pyboy.memory[addr]).count('1')
    return count
```

---

## Step 3: The Gym Environment

```python
# environment/pokemon_env.py

import gymnasium as gym
import numpy as np
from pyboy import PyBoy
from pyboy.utils import WindowEvent
import cv2
from environment.ram_map import *

class PokemonRedEnv(gym.Env):
    
    # Action space: 8 Game Boy buttons
    # 0=up, 1=down, 2=left, 3=right, 4=A, 5=B, 6=start, 7=select
    ACTIONS = [
        WindowEvent.PRESS_ARROW_UP,
        WindowEvent.PRESS_ARROW_DOWN,
        WindowEvent.PRESS_ARROW_LEFT,
        WindowEvent.PRESS_ARROW_RIGHT,
        WindowEvent.PRESS_BUTTON_A,
        WindowEvent.PRESS_BUTTON_B,
        WindowEvent.PRESS_BUTTON_START,
        WindowEvent.PRESS_BUTTON_SELECT,
    ]
    RELEASES = [
        WindowEvent.RELEASE_ARROW_UP,
        WindowEvent.RELEASE_ARROW_DOWN,
        WindowEvent.RELEASE_ARROW_LEFT,
        WindowEvent.RELEASE_ARROW_RIGHT,
        WindowEvent.RELEASE_BUTTON_A,
        WindowEvent.RELEASE_BUTTON_B,
        WindowEvent.RELEASE_BUTTON_START,
        WindowEvent.RELEASE_BUTTON_SELECT,
    ]

    def __init__(self, config):
        super().__init__()
        
        self.config = config
        self.rom_path = config["rom_path"]
        self.state_path = config["state_path"]
        self.frame_skip = config.get("frame_skip", 24)   # ~0.4s per action
        self.screen_size = config.get("screen_size", (72, 80))  # H x W (downscaled from 144x160)
        self.stack_frames = config.get("stack_frames", 4)
        self.max_steps = config.get("max_steps", 20480)
        
        # Observation: stacked grayscale frames + RAM vector
        self.frame_shape = (self.stack_frames, *self.screen_size)
        ram_dim = 16   # number of RAM features we extract (see _get_ram_obs)
        
        self.observation_space = gym.spaces.Dict({
            "screen": gym.spaces.Box(
                low=0, high=255,
                shape=self.frame_shape,
                dtype=np.uint8
            ),
            "ram": gym.spaces.Box(
                low=0, high=1,
                shape=(ram_dim,),
                dtype=np.float32
            )
        })
        self.action_space = gym.spaces.Discrete(len(self.ACTIONS))
        
        # Internal state
        self.pyboy = None
        self.frame_buffer = None
        self.step_count = 0
        self.visited_tiles = set()   # (map_id, x, y) tuples
        self.prev_badges = 0
        self.prev_pokedex = 0
        self.prev_hp_fraction = 1.0
        
        # Reward function (injected via config)
        self.reward_fn = config["reward_fn"]
        
    def reset(self, seed=None):
        if self.pyboy is not None:
            self.pyboy.stop(save=False)
        
        self.pyboy = PyBoy(
            self.rom_path,
            window_type="headless",
            game_wrapper=False
        )
        with open(self.state_path, "rb") as f:
            self.pyboy.load_state(f)
        
        self.frame_buffer = np.zeros(self.frame_shape, dtype=np.uint8)
        self.step_count = 0
        self.visited_tiles = set()
        self.prev_badges = read_badges(self.pyboy)
        self.prev_pokedex = read_pokedex_count(self.pyboy)
        self.prev_hp_fraction = read_party_hp_fraction(self.pyboy)
        
        obs = self._get_obs()
        return obs, {}
    
    def step(self, action):
        # Press button
        self.pyboy.send_input(self.ACTIONS[action])
        for _ in range(self.frame_skip):
            self.pyboy.tick()
        self.pyboy.send_input(self.RELEASES[action])
        
        obs = self._get_obs()
        reward = self.reward_fn(self)
        self.step_count += 1
        
        # Track visited tiles
        map_id = self.pyboy.memory[MAP_ID]
        x = self.pyboy.memory[PLAYER_X]
        y = self.pyboy.memory[PLAYER_Y]
        self.visited_tiles.add((map_id, x, y))
        
        terminated = self._check_terminated()
        truncated = self.step_count >= self.max_steps
        
        info = {
            "badges": read_badges(self.pyboy),
            "visited_tiles": len(self.visited_tiles),
            "pokedex": read_pokedex_count(self.pyboy),
            "step": self.step_count
        }
        
        return obs, reward, terminated, truncated, info
    
    def _get_obs(self):
        # Get current frame, convert to grayscale, resize
        screen = self.pyboy.screen.ndarray[:, :, :3]   # RGB
        gray = cv2.cvtColor(screen, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (self.screen_size[1], self.screen_size[0]))
        
        # Shift frame buffer and add new frame
        self.frame_buffer[:-1] = self.frame_buffer[1:]
        self.frame_buffer[-1] = resized
        
        return {
            "screen": self.frame_buffer.copy(),
            "ram": self._get_ram_obs()
        }
    
    def _get_ram_obs(self):
        # 16 normalized RAM features
        badges = read_badges(self.pyboy) / 8.0
        hp_frac = read_party_hp_fraction(self.pyboy)
        party_size = self.pyboy.memory[PARTY_SIZE] / 6.0
        pokedex = read_pokedex_count(self.pyboy) / 151.0
        in_battle = float(self.pyboy.memory[IN_BATTLE] > 0)
        map_id = self.pyboy.memory[MAP_ID] / 255.0
        x = self.pyboy.memory[PLAYER_X] / 255.0
        y = self.pyboy.memory[PLAYER_Y] / 255.0
        visited = min(len(self.visited_tiles) / 1000.0, 1.0)
        
        # Pad to 16 features
        features = [badges, hp_frac, party_size, pokedex, in_battle,
                    map_id, x, y, visited, 0, 0, 0, 0, 0, 0, 0]
        return np.array(features, dtype=np.float32)
    
    def _check_terminated(self):
        # Blackout: all party pokemon fainted
        hp = read_party_hp_fraction(self.pyboy)
        return hp <= 0.0
    
    def render(self):
        return self.pyboy.screen.ndarray[:, :, :3]
    
    def close(self):
        if self.pyboy:
            self.pyboy.stop(save=False)
```

---

## Step 4: Reward Functions

This is the most important part of the project. Each reward function produces a fundamentally different agent. **Run all three, compare results.**

```python
# environment/reward_functions/exploration.py
# Agent that just wants to see the world

def exploration_reward(env):
    reward = 0.0
    map_id = env.pyboy.memory[MAP_ID]
    x = env.pyboy.memory[PLAYER_X]
    y = env.pyboy.memory[PLAYER_Y]
    tile = (map_id, x, y)
    
    # +1 for every new tile visited
    if tile not in env.visited_tiles:
        reward += 1.0
    
    # Small penalty per step to encourage efficiency
    reward -= 0.01
    
    return reward


# environment/reward_functions/progression.py
# Agent that cares about story progress — very sparse

def progression_reward(env):
    reward = 0.0
    
    current_badges = read_badges(env.pyboy)
    if current_badges > env.prev_badges:
        reward += 100.0 * (current_badges - env.prev_badges)
        env.prev_badges = current_badges
    
    current_pokedex = read_pokedex_count(env.pyboy)
    if current_pokedex > env.prev_pokedex:
        reward += 5.0 * (current_pokedex - env.prev_pokedex)
        env.prev_pokedex = current_pokedex
    
    # Penalty for blacking out
    hp = read_party_hp_fraction(env.pyboy)
    if hp <= 0:
        reward -= 50.0
    
    return reward


# environment/reward_functions/composite.py
# The recommended starting point: balanced combination

def composite_reward(env):
    reward = 0.0
    
    # === Exploration component (normalized) ===
    map_id = env.pyboy.memory[MAP_ID]
    x = env.pyboy.memory[PLAYER_X]
    y = env.pyboy.memory[PLAYER_Y]
    tile = (map_id, x, y)
    if tile not in env.visited_tiles:
        reward += 0.5
    
    # === Progression component ===
    current_badges = read_badges(env.pyboy)
    if current_badges > env.prev_badges:
        reward += 50.0 * (current_badges - env.prev_badges)
        env.prev_badges = current_badges
    
    # === Health component ===
    current_hp = read_party_hp_fraction(env.pyboy)
    hp_delta = current_hp - env.prev_hp_fraction
    if hp_delta < -0.1:   # significant HP loss
        reward -= 2.0 * abs(hp_delta)
    env.prev_hp_fraction = current_hp
    
    # === Pokedex component ===
    current_pokedex = read_pokedex_count(env.pyboy)
    if current_pokedex > env.prev_pokedex:
        reward += 3.0 * (current_pokedex - env.prev_pokedex)
        env.prev_pokedex = current_pokedex
    
    # === Step penalty ===
    reward -= 0.005
    
    return reward
```

---

## Step 5: Policy Network

```python
# agent/networks.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

class PokemonCNN(nn.Module):
    """
    Processes stacked grayscale frames into a feature vector.
    Input: (batch, stack_frames, H, W) = (B, 4, 72, 80)
    Output: (batch, 512)
    """
    def __init__(self, stack_frames=4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(stack_frames, 32, kernel_size=8, stride=4),  # -> (32, 17, 19)
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),            # -> (64, 7, 8)
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),            # -> (64, 5, 6)
            nn.ReLU(),
            nn.Flatten(),
        )
        # Compute output size dynamically
        dummy = torch.zeros(1, stack_frames, 72, 80)
        cnn_out = self.conv(dummy).shape[1]
        
        self.fc = nn.Sequential(
            nn.Linear(cnn_out, 512),
            nn.ReLU()
        )
    
    def forward(self, x):
        x = x.float() / 255.0
        return self.fc(self.conv(x))


class PokemonPolicyNetwork(nn.Module):
    """
    Full actor-critic network.
    Takes screen + RAM obs, outputs action logits + value estimate.
    """
    def __init__(self, n_actions=8, stack_frames=4, ram_dim=16, hidden_size=512):
        super().__init__()
        self.cnn = PokemonCNN(stack_frames)
        
        # Fuse CNN features with RAM features
        self.fusion = nn.Sequential(
            nn.Linear(512 + ram_dim, hidden_size),
            nn.ReLU(),
        )
        
        # Optional: LSTM for memory (enable in phase 2)
        self.use_lstm = False
        self.lstm = nn.LSTMCell(hidden_size, hidden_size)
        
        # Actor head: outputs logits over actions
        self.actor = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Linear(256, n_actions)
        )
        
        # Critic head: outputs scalar value estimate
        self.critic = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for layer in self.modules():
            if isinstance(layer, (nn.Linear, nn.Conv2d)):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.zeros_(layer.bias)
        # Actor last layer: small weights for initial uniform policy
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)
    
    def forward(self, screen, ram, lstm_state=None):
        # screen: (B, stack, H, W)
        # ram: (B, ram_dim)
        cnn_features = self.cnn(screen)
        fused = self.fusion(torch.cat([cnn_features, ram], dim=-1))
        
        if self.use_lstm and lstm_state is not None:
            h, c = self.lstm(fused, lstm_state)
            features = h
            new_lstm_state = (h, c)
        else:
            features = fused
            new_lstm_state = None
        
        logits = self.actor(features)
        value = self.critic(features).squeeze(-1)
        
        return logits, value, new_lstm_state
    
    def get_action(self, screen, ram, lstm_state=None, deterministic=False):
        logits, value, new_lstm_state = self.forward(screen, ram, lstm_state)
        dist = torch.distributions.Categorical(logits=logits)
        
        if deterministic:
            action = logits.argmax(dim=-1)
        else:
            action = dist.sample()
        
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        
        return action, log_prob, entropy, value, new_lstm_state
```

---

## Step 6: PPO Implementation

```python
# agent/ppo.py

import torch
import torch.nn as nn
import numpy as np

class PPOTrainer:
    def __init__(self, policy, config):
        self.policy = policy
        self.config = config
        
        # PPO hyperparameters — understand what each does
        self.lr = config.get("lr", 2.5e-4)
        self.gamma = config.get("gamma", 0.99)       # discount factor
        self.gae_lambda = config.get("gae_lambda", 0.95)  # GAE smoothing
        self.clip_eps = config.get("clip_eps", 0.2)  # PPO clip range
        self.vf_coef = config.get("vf_coef", 0.5)   # value loss weight
        self.ent_coef = config.get("ent_coef", 0.01) # entropy bonus weight
        self.max_grad_norm = config.get("max_grad_norm", 0.5)
        self.n_epochs = config.get("n_epochs", 4)    # PPO update epochs
        self.batch_size = config.get("batch_size", 256)
        
        self.optimizer = torch.optim.Adam(
            policy.parameters(), lr=self.lr, eps=1e-5
        )
    
    def compute_gae(self, rewards, values, dones, next_value):
        """
        Generalized Advantage Estimation.
        This is the core of why PPO works well — read Schulman 2015.
        
        GAE interpolates between:
        - lambda=0: TD(0) — low variance, high bias
        - lambda=1: Monte Carlo — high variance, low bias
        lambda=0.95 is the sweet spot empirically.
        """
        T = len(rewards)
        advantages = torch.zeros(T)
        gae = 0.0
        
        for t in reversed(range(T)):
            if t == T - 1:
                next_val = next_value
                next_done = 0.0
            else:
                next_val = values[t + 1]
                next_done = dones[t + 1]
            
            # TD residual (one-step error)
            delta = rewards[t] + self.gamma * next_val * (1 - next_done) - values[t]
            
            # GAE: exponentially weighted sum of TD residuals
            gae = delta + self.gamma * self.gae_lambda * (1 - next_done) * gae
            advantages[t] = gae
        
        returns = advantages + values
        return advantages, returns
    
    def update(self, rollout):
        """
        One PPO update step on a collected rollout.
        rollout is a dict with keys: screens, rams, actions, log_probs, rewards, values, dones
        """
        screens = rollout["screens"]
        rams = rollout["rams"]
        actions = rollout["actions"]
        old_log_probs = rollout["log_probs"]
        rewards = rollout["rewards"]
        values = rollout["values"]
        dones = rollout["dones"]
        next_value = rollout["next_value"]
        
        advantages, returns = self.compute_gae(rewards, values, dones, next_value)
        
        # Normalize advantages — critical for stability
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Multiple epochs over the same data (the "proximal" in PPO)
        total_pg_loss = total_vf_loss = total_entropy = 0
        n_updates = 0
        
        indices = np.arange(len(actions))
        for epoch in range(self.n_epochs):
            np.random.shuffle(indices)
            
            for start in range(0, len(indices), self.batch_size):
                batch_idx = indices[start:start + self.batch_size]
                
                b_screens = screens[batch_idx]
                b_rams = rams[batch_idx]
                b_actions = actions[batch_idx]
                b_old_log_probs = old_log_probs[batch_idx]
                b_advantages = advantages[batch_idx]
                b_returns = returns[batch_idx]
                
                # Forward pass
                logits, new_values, _ = self.policy(b_screens, b_rams)
                dist = torch.distributions.Categorical(logits=logits)
                new_log_probs = dist.log_prob(b_actions)
                entropy = dist.entropy().mean()
                
                # Policy loss with clipping
                ratio = (new_log_probs - b_old_log_probs).exp()
                pg_loss1 = -b_advantages * ratio
                pg_loss2 = -b_advantages * ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                
                # Value loss (also clipped — important implementation detail)
                vf_loss = 0.5 * F.mse_loss(new_values, b_returns)
                
                # Total loss
                loss = pg_loss + self.vf_coef * vf_loss - self.ent_coef * entropy
                
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()
                
                total_pg_loss += pg_loss.item()
                total_vf_loss += vf_loss.item()
                total_entropy += entropy.item()
                n_updates += 1
        
        return {
            "pg_loss": total_pg_loss / n_updates,
            "vf_loss": total_vf_loss / n_updates,
            "entropy": total_entropy / n_updates,
        }
```

---

## Step 7: Training Loop

```python
# agent/training.py

import torch
import wandb
import numpy as np
from torch.multiprocessing import Pool
import imageio

def collect_rollout(env, policy, rollout_steps, device):
    """Collect rollout_steps of experience from a single environment."""
    screens, rams, actions, log_probs, rewards, values, dones = [], [], [], [], [], [], []
    
    obs, _ = env.reset() if len(screens) == 0 else (env._get_obs(), {})
    
    for _ in range(rollout_steps):
        screen = torch.tensor(obs["screen"], dtype=torch.uint8).unsqueeze(0).to(device)
        ram = torch.tensor(obs["ram"]).unsqueeze(0).to(device)
        
        with torch.no_grad():
            action, log_prob, entropy, value, _ = policy.get_action(screen, ram)
        
        next_obs, reward, terminated, truncated, info = env.step(action.item())
        done = terminated or truncated
        
        screens.append(obs["screen"])
        rams.append(obs["ram"])
        actions.append(action.item())
        log_probs.append(log_prob.item())
        rewards.append(reward)
        values.append(value.item())
        dones.append(float(done))
        
        obs = next_obs
        if done:
            obs, _ = env.reset()
    
    # Get value of next state for GAE computation
    with torch.no_grad():
        screen = torch.tensor(obs["screen"], dtype=torch.uint8).unsqueeze(0).to(device)
        ram = torch.tensor(obs["ram"]).unsqueeze(0).to(device)
        _, next_value, _ = policy(screen, ram)
    
    return {
        "screens": torch.tensor(np.array(screens), dtype=torch.uint8).to(device),
        "rams": torch.tensor(np.array(rams), dtype=torch.float32).to(device),
        "actions": torch.tensor(actions, dtype=torch.long).to(device),
        "log_probs": torch.tensor(log_probs, dtype=torch.float32).to(device),
        "rewards": torch.tensor(rewards, dtype=torch.float32).to(device),
        "values": torch.tensor(values, dtype=torch.float32).to(device),
        "dones": torch.tensor(dones, dtype=torch.float32).to(device),
        "next_value": next_value.squeeze().to(device),
        "info": info
    }


def train(config):
    wandb.init(project="pokemon-rl", config=config, name=config["exp_name"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Init environment and policy
    env = PokemonRedEnv(config)
    policy = PokemonPolicyNetwork(
        n_actions=8,
        stack_frames=config.get("stack_frames", 4),
        ram_dim=16
    ).to(device)
    trainer = PPOTrainer(policy, config)
    
    total_steps = 0
    best_badges = 0
    
    for update in range(config["n_updates"]):
        # Collect experience
        rollout = collect_rollout(env, policy, config["rollout_steps"], device)
        total_steps += config["rollout_steps"]
        
        # PPO update
        losses = trainer.update(rollout)
        
        # Logging
        info = rollout["info"]
        badges = info["badges"]
        
        wandb.log({
            "badges": badges,
            "visited_tiles": info["visited_tiles"],
            "pokedex_count": info["pokedex"],
            "total_steps": total_steps,
            "pg_loss": losses["pg_loss"],
            "vf_loss": losses["vf_loss"],
            "entropy": losses["entropy"],
            "mean_reward": rollout["rewards"].mean().item(),
        })
        
        # Save best checkpoint
        if badges > best_badges:
            best_badges = badges
            torch.save(policy.state_dict(), f"checkpoints/best_{badges}_badges.pt")
            print(f"New best: {badges} badges at step {total_steps}")
        
        if update % 100 == 0:
            print(f"Update {update} | Steps: {total_steps} | Badges: {badges} | "
                  f"Tiles: {info['visited_tiles']} | PG: {losses['pg_loss']:.4f}")
    
    env.close()
```

---

## Step 8: Experiment Configs

Run these three configs in parallel (local + cloud) and compare the agents' behavior:

```yaml
# experiments/configs/exp001_exploration_only.yaml
exp_name: "exp001_exploration_only"
rom_path: "roms/Pokemon_Red.gb"
state_path: "roms/start_state.state"
reward_fn: "exploration"
frame_skip: 24
screen_size: [72, 80]
stack_frames: 4
max_steps: 20480
rollout_steps: 512
n_updates: 10000
lr: 2.5e-4
gamma: 0.99
gae_lambda: 0.95
clip_eps: 0.2
vf_coef: 0.5
ent_coef: 0.01
batch_size: 256
n_epochs: 4

---
# experiments/configs/exp002_progression_sparse.yaml
exp_name: "exp002_progression_sparse"
reward_fn: "progression"
# ... same base config, different reward

---
# experiments/configs/exp003_composite.yaml
exp_name: "exp003_composite"
reward_fn: "composite"
# ... same base config
```

---

## Step 9: CNN Visualization (Phase 3)

After training, look inside the network:

```python
# analysis/visualize_cnn.py
# What does the agent actually see?

import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt

def visualize_feature_maps(policy, obs, layer_name="conv1"):
    """Show which parts of the screen activate which filters."""
    activations = {}
    
    def hook_fn(module, input, output):
        activations[layer_name] = output.detach()
    
    hook = policy.cnn.conv[0].register_forward_hook(hook_fn)
    
    screen = torch.tensor(obs["screen"]).unsqueeze(0).float() / 255.0
    with torch.no_grad():
        policy.cnn(screen)
    
    hook.remove()
    
    feat_maps = activations[layer_name][0]  # (32, H, W)
    fig, axes = plt.subplots(4, 8, figsize=(16, 8))
    for i, ax in enumerate(axes.flat):
        if i < feat_maps.shape[0]:
            ax.imshow(feat_maps[i].cpu().numpy(), cmap='viridis')
        ax.axis('off')
    plt.suptitle(f"Layer {layer_name} feature maps")
    plt.savefig(f"logs/feature_maps_{layer_name}.png")
    plt.show()


def grad_cam(policy, obs, action_idx):
    """
    Gradient-weighted Class Activation Mapping.
    Shows which pixels the agent was paying attention to
    when it chose a specific action.
    """
    screen = torch.tensor(obs["screen"]).unsqueeze(0).float() / 255.0
    screen.requires_grad_(True)
    
    logits, value, _ = policy(screen, torch.tensor(obs["ram"]).unsqueeze(0))
    
    # Backprop through chosen action's logit
    policy.zero_grad()
    logits[0, action_idx].backward()
    
    gradients = screen.grad[0].abs().mean(0)  # avg over channels
    heatmap = gradients.numpy()
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    
    # Overlay on original frame
    orig = obs["screen"][-1]  # last frame
    heatmap_resized = cv2.resize(heatmap, (orig.shape[1], orig.shape[0]))
    overlay = cv2.applyColorMap((heatmap_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    
    return overlay
```

---

## Project Phases & Milestones

### Phase 1 — Get it running (Week 1-2)
- [ ] PyBoy + ROM loading working
- [ ] Gym environment wrapping complete
- [ ] First training run (even if agent does nothing useful)
- [ ] W&B logging showing reward curves

### Phase 2 — Make it learn (Week 3-4)
- [ ] Agent reliably explores Pallet Town and Route 1
- [ ] Catches first Pokémon
- [ ] Beats at least one trainer battle

### Phase 3 — Reward experiments (Week 5-6)
- [ ] All three reward functions trained
- [ ] Side-by-side comparison: same env, different rewards, different agent personalities
- [ ] Document: which reward produces what behavior

### Phase 4 — First gym (Week 7-8)
- [ ] Agent reaches Pewter City
- [ ] Agent beats Brock (Boulder Badge)
- [ ] This is when it gets genuinely impressive

### Phase 5 — Go deep (Week 9-16)
Pick one of these to go deep on:
- **LSTM memory**: enable the LSTM layer, see if agent navigation improves
- **Intrinsic curiosity**: add ICM for exploration bonus — agent driven by novelty
- **CNN visualization**: systematic study of what the agent sees
- **Reward hacking documentation**: catalog every exploit the agent discovers

---

## Key Papers to Read Alongside Building

| Paper | Why | When |
|---|---|---|
| PPO (Schulman 2017) | You're implementing it | Before Phase 1 |
| GAE (Schulman 2015) | Core of your advantage computation | Before Phase 1 |
| 37 PPO Implementation Details (blog) | Avoid 80% of bugs | Before Phase 1 |
| Rainbow DQN (Hessel 2018) | Understand what PPO replaces | Phase 2 |
| ICM (Pathak 2017) | If you go the curiosity route | Phase 5 |
| Dreamer v1 (Hafner 2019) | After you finish, see where RL goes next | Phase 5 |

Links:
- PPO: https://arxiv.org/abs/1707.06347
- GAE: https://arxiv.org/abs/1506.02438
- 37 details: https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/
- ICM: https://arxiv.org/abs/1705.05363
- PWhiddy reference repo: https://github.com/PWhiddy/PokemonRedExperiments

---

## Questions to Answer in Your Research Journal

Keep a running doc. For each experiment, write:
1. What I expected to happen
2. What actually happened
3. Why I think that is
4. What I'll try next

Specific questions to investigate:
- Does exploration-reward agent or progression-reward agent reach Brock faster?
- When the agent gets stuck, *where* does it get stuck? Is it always the same tiles?
- What does the CNN's first layer learn? Does it look like edge detectors (like ImageNet CNNs) or something game-specific?
- When does entropy collapse? (Entropy = action diversity. When it drops, the agent has committed to a strategy. Is that good or bad at that point in training?)
- Does adding RAM features actually help, or does the CNN figure it out anyway?

---

## Compute Plan

| Task | Where | Est. time |
|---|---|---|
| Initial setup + debugging | Local 3070 | Week 1 |
| Quick reward experiments (1M steps) | Local 3070 | ~3-4 hrs each |
| Full training runs (10M+ steps) | Vast.ai A100 | ~$8-15 per run |
| CNN visualization + analysis | Local 3070 | Anytime |

On Vast.ai: rent an RTX 4090 (~$0.35/hr). Run 8 parallel envs. 10M steps takes roughly 20-24 hours.

---

## What Makes This Yours (Not PWhiddy's)

His project: get the agent to beat the game.
Your project: understand *how* reward design shapes agent personality and strategy.

The deliverable is not "agent beats Elite Four." The deliverable is:
> "A systematic study of how reward function design shapes emergent behavior in Pokémon Red, with CNN interpretability analysis of what the agent actually learns to see."

That's a paper abstract. If you want to write it up, it fits at venues like CoG (Conference on Games) or as a workshop paper at NeurIPS.
