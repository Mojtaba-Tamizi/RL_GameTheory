import torch
import torch.optim as optim
import numpy as np

from agents.ppo_lstm import PPO_LSTM
from envs.trust_game import TrustGameEnv
from training.buffer import RolloutBuffer

class Trainer:
    def __init__(self, T=15, sigma=0.0, B=2.0):
        self.env = TrustGameEnv(T=T, sigma=sigma, B=B)
        self.model1 = PPO_LSTM(input_dim=2)
        self.model2 = PPO_LSTM(input_dim=2)
        
        self.optimizer1 = optim.Adam(self.model1.parameters(), lr=3e-4)
        self.optimizer2 = optim.Adam(self.model2.parameters(), lr=3e-4)

        self.gamma = 0.99
        self.eps_clip = 0.2
        self.ppo_epochs = 5

    def run_episode(self, epsilon=0.0):
        obs1, obs2 = self.env.reset()
        h1 = self.model1.init_hidden()
        h2 = self.model2.init_hidden()

        buffer1 = RolloutBuffer()
        buffer2 = RolloutBuffer()

        for t in range(self.env.T):
            x1 = torch.tensor(obs1, dtype=torch.float32).view(1,1,-1)
            x2 = torch.tensor(obs2, dtype=torch.float32).view(1,1,-1)

            action1, log_prob1, value1, h1 = self.model1.act(x1, h1, epsilon)
            action2, log_prob2, value2, h2 = self.model2.act(x2, h2, epsilon)

            (next_obs1, next_obs2), (r1, r2), done, _ = self.env.step((action1, action2))

            buffer1.add(obs1, action1, log_prob1, r1, value1.item(), done)
            buffer2.add(obs2, action2, log_prob2, r2, value2.item(), done)

            obs1, obs2 = next_obs1, next_obs2
            if done:
                break

        return buffer1, buffer2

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

    def compute_loss(self, buffer, model):
        # Compute loss for a single episode buffer
        obs = torch.tensor(np.array(buffer.obs), dtype=torch.float32).view(1, -1, 2)
        actions = torch.tensor(buffer.actions).view(1, -1)
        old_log_probs = torch.stack(buffer.log_probs).detach().view(1, -1)

        returns, advantages = self.compute_returns_advantages(
            buffer.rewards, buffer.values, buffer.dones
        )

        h = model.init_hidden(batch_size=1)
        log_probs, values, entropy = model.evaluate(obs, h, actions)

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

        # Entropy coefficient 0.05 to encourage exploration
        loss = policy_loss + 0.5 * value_loss + 0.05 * entropy_loss
        return loss

    def train(self, episodes=20000, batch_size=32):
        epsilon_start = 0.9
        epsilon_end = 0.0
        epsilon_decay_episodes = 10000

        batch_buffer1 = []
        batch_buffer2 = []

        for ep in range(episodes):
            # Calculate epsilon
            if ep < epsilon_decay_episodes:
                epsilon = epsilon_start - (epsilon_start - epsilon_end) * (ep / epsilon_decay_episodes)
            else:
                epsilon = epsilon_end
            
            buffer1, buffer2 = self.run_episode(epsilon)
            batch_buffer1.append(buffer1)
            batch_buffer2.append(buffer2)

            # Once we collect enough episodes for a batch, update the networks
            if len(batch_buffer1) >= batch_size:
                self.optimizer1.zero_grad()
                self.optimizer2.zero_grad()

                loss1 = torch.tensor(0.0, requires_grad=True)
                loss2 = torch.tensor(0.0, requires_grad=True)

                # Accumulate loss over the batch
                for b1, b2 in zip(batch_buffer1, batch_buffer2):
                    loss1 = loss1 + self.compute_loss(b1, self.model1)
                    loss2 = loss2 + self.compute_loss(b2, self.model2)

                # Average the loss over the batch size
                loss1 = loss1 / batch_size
                loss2 = loss2 / batch_size

                loss1.backward()
                loss2.backward()

                # Clip gradients to prevent explosions
                torch.nn.utils.clip_grad_norm_(self.model1.parameters(), 0.5)
                torch.nn.utils.clip_grad_norm_(self.model2.parameters(), 0.5)

                self.optimizer1.step()
                self.optimizer2.step()

                # Clear the batch
                batch_buffer1 = []
                batch_buffer2 = []

            if ep % 500 == 0:
                print(f"Episode {ep} | Epsilon: {epsilon:.3f}")