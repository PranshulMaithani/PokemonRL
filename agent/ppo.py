"""PPO from scratch: GAE advantage estimation + the clipped surrogate objective.

This is the heart of the project. Two ideas you don't get in supervised DL:
  1. compute_gae() : turn a stream of rewards into per-step ADVANTAGES
                     (the signed "better/worse than the critic expected" signal).
  2. the CLIP      : update the policy toward high-advantage actions, but never
                     let it move too far from the policy that collected the data.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PPO:
    def __init__(self, policy, config, device):
        self.policy = policy
        self.device = device

        self.gamma = config.get("gamma", 0.99)          # discount: how much future reward counts
        self.gae_lambda = config.get("gae_lambda", 0.95)  # bias/variance knob for advantage
        self.clip_eps = config.get("clip_eps", 0.2)      # the PPO clip range
        self.vf_coef = config.get("vf_coef", 0.5)        # weight on value loss
        self.ent_coef = config.get("ent_coef", 0.01)     # weight on entropy bonus
        self.max_grad_norm = config.get("max_grad_norm", 0.5)
        self.n_epochs = config.get("n_epochs", 4)        # passes over each rollout
        self.batch_size = config.get("batch_size", 512)
        # If set, stop the update early once the policy has moved this far (in KL)
        # from the data-collecting policy — a hard safety brake on instability.
        self.target_kl = config.get("target_kl", None)

        self.optimizer = torch.optim.Adam(
            policy.parameters(), lr=config.get("lr", 2.5e-4), eps=1e-5
        )

    # ------------------------------------------------------------------ #
    # 1. ADVANTAGE estimation (GAE), vectorized over N envs.
    # ------------------------------------------------------------------ #
    def compute_gae(self, rewards, values, dones, last_values):
        """All inputs are (T, N) numpy arrays; last_values is (N,).

        Walks BACKWARD through the rollout accumulating the GAE advantage:
            delta_t = r_t + gamma * V(s_{t+1}) * (1-done) - V(s_t)   # 1-step TD error
            A_t     = delta_t + gamma * lambda * (1-done) * A_{t+1}  # smoothed sum

        - lambda=0  -> A_t = delta_t            (low variance, high bias = TD)
        - lambda=1  -> A_t = full return - V    (high variance, low bias = Monte Carlo)
        - 0.95 is the empirical sweet spot.
        The (1-done) term cuts the chain at real episode ends so reward doesn't
        leak across the boundary into a new episode.
        """
        T, N = rewards.shape
        advantages = np.zeros((T, N), dtype=np.float32)
        gae = np.zeros(N, dtype=np.float32)
        for t in reversed(range(T)):
            next_values = last_values if t == T - 1 else values[t + 1]
            not_done = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_values * not_done - values[t]
            gae = delta + self.gamma * self.gae_lambda * not_done * gae
            advantages[t] = gae
        returns = advantages + values   # what the critic should have predicted
        return advantages, returns

    # ------------------------------------------------------------------ #
    # 2. The PPO UPDATE: minibatch SGD on the clipped objective.
    # ------------------------------------------------------------------ #
    def update(self, buffer, advantages, returns):
        data = buffer.get_flat(advantages, returns)
        n = data["actions"].shape[0]

        # Normalize advantages to zero-mean/unit-std — critical for stability
        # (keeps the gradient scale consistent across rollouts).
        adv = data["advantages"]
        data["advantages"] = (adv - adv.mean()) / (adv.std() + 1e-8)

        idx = np.arange(n)
        stats = {"pg_loss": 0.0, "vf_loss": 0.0, "entropy": 0.0,
                 "approx_kl": 0.0, "clip_frac": 0.0}
        n_batches = 0

        stop_early = False
        for _ in range(self.n_epochs):
            if stop_early:
                break
            np.random.shuffle(idx)
            for start in range(0, n, self.batch_size):
                b = idx[start:start + self.batch_size]

                # Move just this minibatch to the GPU (screens are uint8 -> float in net).
                screens = data["screens"][b].to(self.device)
                rams = data["rams"][b].to(self.device)
                actions = data["actions"][b].to(self.device)
                old_log_probs = data["log_probs"][b].to(self.device)
                b_adv = data["advantages"][b].to(self.device)
                b_ret = data["returns"][b].to(self.device)

                # Re-score the stored actions under the CURRENT (updated) policy.
                new_log_probs, entropy, values = self.policy.evaluate(screens, rams, actions)

                # ratio = how much more/less likely is this action now vs at collection time.
                # = exp(log p_new - log p_old). ratio=1 means policy unchanged.
                log_ratio = new_log_probs - old_log_probs
                ratio = log_ratio.exp()

                # --- The clipped surrogate objective ---
                # Unclipped: push prob in the advantage's direction.
                # Clipped:   same, but ratio is clamped to [1-eps, 1+eps] so a single
                #            update can't move the policy too far. Taking the MAX of the
                #            two (we minimize, so max of the negatives = pessimistic)
                #            removes the incentive to blow past the clip.
                pg_loss1 = -b_adv * ratio
                pg_loss2 = -b_adv * torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Critic regression: predicted value -> actual return (MSE).
                vf_loss = 0.5 * F.mse_loss(values, b_ret)

                # Entropy bonus: reward keeping the action distribution spread out
                # (sustains exploration; we SUBTRACT it so higher entropy = lower loss).
                entropy_loss = entropy.mean()

                loss = pg_loss + self.vf_coef * vf_loss - self.ent_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                # Clip gradient norm — another stability guard.
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    # Diagnostics we learned to read: approx_kl + clip fraction.
                    approx_kl = ((ratio - 1) - log_ratio).mean()  # better KL estimator than -log_ratio
                    clip_frac = ((ratio - 1).abs() > self.clip_eps).float().mean()
                stats["pg_loss"] += pg_loss.item()
                stats["vf_loss"] += vf_loss.item()
                stats["entropy"] += entropy_loss.item()
                stats["approx_kl"] += approx_kl.item()
                stats["clip_frac"] += clip_frac.item()
                n_batches += 1

                # Hard brake: if this update has already moved the policy too far,
                # stop doing more gradient steps on stale data.
                if self.target_kl is not None and approx_kl.item() > 1.5 * self.target_kl:
                    stop_early = True
                    break

        for k in stats:
            stats[k] /= max(n_batches, 1)
        return stats
