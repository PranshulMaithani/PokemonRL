"""Rollout buffer: stores one rollout of experience from N parallel envs.

Shape convention: (T, N, ...) where T = rollout length, N = number of envs.
We keep screens as uint8 in CPU RAM (they're big) and only move minibatches to
the GPU during the update — this is what lets an 8GB card handle big rollouts.
"""
import numpy as np
import torch


class RolloutBuffer:
    def __init__(self, n_steps, n_envs, screen_shape, ram_dim, device):
        self.n_steps = n_steps
        self.n_envs = n_envs
        self.device = device

        T, N = n_steps, n_envs
        self.screens = np.zeros((T, N, *screen_shape), dtype=np.uint8)
        self.rams = np.zeros((T, N, ram_dim), dtype=np.float32)
        self.actions = np.zeros((T, N), dtype=np.int64)
        self.log_probs = np.zeros((T, N), dtype=np.float32)
        self.rewards = np.zeros((T, N), dtype=np.float32)
        self.values = np.zeros((T, N), dtype=np.float32)
        # done[t] = was env terminated (real episode end) AFTER taking action t?
        self.dones = np.zeros((T, N), dtype=np.float32)
        self.ptr = 0

    def add(self, screen, ram, action, log_prob, reward, value, done):
        t = self.ptr
        self.screens[t] = screen
        self.rams[t] = ram
        self.actions[t] = action
        self.log_probs[t] = log_prob
        self.rewards[t] = reward
        self.values[t] = value
        self.dones[t] = done
        self.ptr += 1

    def reset(self):
        self.ptr = 0

    def get_flat(self, advantages, returns):
        """Flatten (T, N, ...) -> (T*N, ...) tensors for minibatching.

        advantages/returns are computed by the PPO trainer (GAE) and passed in.
        Screens stay uint8 on CPU; we index + move them per-minibatch later.
        """
        def flat(x):
            return x.reshape(x.shape[0] * x.shape[1], *x.shape[2:])

        data = {
            "screens": torch.as_tensor(flat(self.screens)),                 # uint8, CPU
            "rams": torch.as_tensor(flat(self.rams)),
            "actions": torch.as_tensor(flat(self.actions)),
            "log_probs": torch.as_tensor(flat(self.log_probs)),
            "advantages": torch.as_tensor(flat(advantages)).float(),
            "returns": torch.as_tensor(flat(returns)).float(),
            "values": torch.as_tensor(flat(self.values)),
        }
        return data
