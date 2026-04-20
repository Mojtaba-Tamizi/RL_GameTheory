import torch
import torch.optim as optim
import numpy as np

from agents.ppo_lstm import PPO_LSTM
from envs.trust_game import TrustGameEnv
from training.buffer import RolloutBuffer
from logger.trajectory_logger import TrajectoryLogger

class Trainer:
    def __init__(self, T=50, sigma=0.0):
        self.env = TrustGameEnv(T=T, sigma=sigma)
        self.model = PPO_LSTM()
        self.optimizer = optim.Adam(self.model.parameters(), lr=3e-4)

        self.gamma = 0.99
        self.eps_clip = 0.2

    def run_episode(self, logger=None):
        obs = self.env.reset()
        h = self.model.init_hidden()

        buffer = RolloutBuffer()
        actions_list = []

        for t in range(self.env.T):
            x = torch.tensor(obs, dtype=torch.float32).view(1,1,-1)

            action, log_prob, value, h = self.model.act(x, h)

            action2 = np.random.choice([0,1])  # opponent

            next_obs, (r1, _), done, _ = self.env.step((action, action2))

            buffer.add(obs, action, log_prob, r1, value.item(), done)
            actions_list.append(action)

            if logger:
                logger.log(t, obs, action, r1, h[0])

            obs = next_obs
            if done:
                break

        return buffer, actions_list

    def compute_returns_advantages(self, rewards, values, dones):
        returns = []
        G = 0
        for r, d in zip(reversed(rewards), reversed(dones)):
            if d:
                G = 0
            G = r + self.gamma * G
            returns.insert(0, G)

        returns = torch.tensor(returns, dtype=torch.float32)
        values = torch.tensor(values, dtype=torch.float32)
        advantages = returns - values
        return returns, advantages

    def update(self, buffer, ep):
        obs = torch.tensor(np.array(buffer.obs), dtype=torch.float32).view(1, -1, 1)
        actions = torch.tensor(buffer.actions).view(1, -1)

        old_log_probs = torch.stack(buffer.log_probs).detach().view(1, -1)

        returns, advantages = self.compute_returns_advantages(
            buffer.rewards, buffer.values, buffer.dones
        )

        h = self.model.init_hidden(batch_size=1)

        log_probs, values, entropy = self.model.evaluate(obs, h, actions)

        log_probs = log_probs.view(-1)
        values = values.view(-1)
        entropy = entropy.view(-1)
        old_log_probs = old_log_probs.view(-1)

        ratios = torch.exp(log_probs - old_log_probs)

        surr1 = ratios * advantages
        surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages

        policy_loss = -torch.min(surr1, surr2).mean()
        value_loss = (returns - values).pow(2).mean()
        entropy_loss = -entropy.mean()

        entropy_coef = max(0.01 * (1 - ep/2000), 0.001)

        loss = policy_loss + 0.5 * value_loss + 0.01 * entropy_loss*entropy_coef

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def train(self, episodes=500):
        for ep in range(episodes):
            logger = TrajectoryLogger()

            buffer, actions = self.run_episode(logger)
            self.update(buffer, ep)

            if ep % 20 == 0:
                print(f"Episode {ep}")

        return logger