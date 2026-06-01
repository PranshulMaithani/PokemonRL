"""The policy network: a CNN that sees the screen, fused with RAM features,
splitting into an ACTOR head (action probabilities) and a CRITIC head (value).

Input  : screen (B, 4, 72, 80) uint8  +  ram (B, 16) float32
Output : action logits (B, n_actions)  +  value (B,)
"""
import numpy as np
import torch
import torch.nn as nn


class PokemonCNN(nn.Module):
    """Stacked grayscale frames -> a 512-dim feature vector.

    This is the classic 'NatureCNN' (the DQN-Atari architecture). Three conv
    layers shrink 72x80 down to a small spatial grid of rich features, then an
    MLP compresses to 512 numbers describing 'what's on screen right now'.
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
        # Figure out the flattened size by running a dummy tensor through.
        with torch.no_grad():
            dummy = torch.zeros(1, stack_frames, 72, 80)
            cnn_out = self.conv(dummy).shape[1]
        self.fc = nn.Sequential(nn.Linear(cnn_out, 512), nn.ReLU())

    def forward(self, x):
        x = x.float() / 255.0          # normalize pixels to [0,1] (we feed raw uint8)
        return self.fc(self.conv(x))


class PokemonPolicyNetwork(nn.Module):
    """Actor-critic. Shares the CNN+fusion trunk; splits into two heads."""

    def __init__(self, n_actions=8, stack_frames=4, ram_dim=16, hidden_size=512):
        super().__init__()
        self.cnn = PokemonCNN(stack_frames)

        # Fuse vision (512) with the RAM features (16) into one trunk vector.
        self.fusion = nn.Sequential(
            nn.Linear(512 + ram_dim, hidden_size),
            nn.ReLU(),
        )

        # ACTOR: trunk -> logits over the 8 buttons (a probability distribution).
        self.actor = nn.Sequential(
            nn.Linear(hidden_size, 256), nn.ReLU(),
            nn.Linear(256, n_actions),
        )
        # CRITIC: trunk -> a single scalar 'how good is this state' value.
        self.critic = nn.Sequential(
            nn.Linear(hidden_size, 256), nn.ReLU(),
            nn.Linear(256, 1),
        )
        self._init_weights()

    def _init_weights(self):
        # Orthogonal init with sqrt(2) gain is the PPO-paper default; it keeps
        # activations well-scaled through the ReLU stack.
        for layer in self.modules():
            if isinstance(layer, (nn.Linear, nn.Conv2d)):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.zeros_(layer.bias)
        # Actor's final layer gets a TINY gain so the initial policy is almost
        # uniform (max exploration at the start). Critic's final gain = 1.
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def _trunk(self, screen, ram):
        vision = self.cnn(screen)
        return self.fusion(torch.cat([vision, ram], dim=-1))

    def forward(self, screen, ram):
        features = self._trunk(screen, ram)
        logits = self.actor(features)
        value = self.critic(features).squeeze(-1)
        return logits, value

    @torch.no_grad()
    def act(self, screen, ram, deterministic=False):
        """Used during ROLLOUT collection: sample an action to play."""
        logits, value = self.forward(screen, ram)
        dist = torch.distributions.Categorical(logits=logits)
        action = logits.argmax(-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), value

    def evaluate(self, screen, ram, actions):
        """Used during the UPDATE: re-score stored actions under the CURRENT
        policy, to compute the PPO ratio + entropy. Gradients flow here."""
        logits, value = self.forward(screen, ram)
        dist = torch.distributions.Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), value
