import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np # Add numpy import

class PPO_LSTM(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=32, action_dim=2):
        super().__init__()

        self.hidden_dim = hidden_dim

        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.policy_head = nn.Linear(hidden_dim, action_dim)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, x, h):
        out, h = self.lstm(x, h)
        logits = self.policy_head(out)
        value = self.value_head(out)
        return logits, value, h

    # ADD epsilon parameter here
    def act(self, x, h, epsilon=0.0):
        logits, value, h = self.forward(x, h)
        probs = torch.softmax(logits[:, -1], dim=-1)

        # PROFESSIONAL EPSILON-GREEDY: Mix probabilities
        if epsilon > 0.0:
            uniform_probs = torch.ones_like(probs) / probs.shape[-1]
            probs = (1.0 - epsilon) * probs + epsilon * uniform_probs

        # Now sample from the mixed probabilities
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        
        # This log_prob is now mathematically correct for PPO!
        log_prob = dist.log_prob(action)

        return action.item(), log_prob, value[:, -1], h

    def evaluate(self, x, h, actions):
        logits, values, _ = self.forward(x, h)
        probs = torch.softmax(logits, dim=-1)

        dist = torch.distributions.Categorical(probs)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        return log_probs, values.squeeze(-1), entropy

    def init_hidden(self, batch_size=1):
        return (
            torch.zeros(1, batch_size, self.hidden_dim),
            torch.zeros(1, batch_size, self.hidden_dim)
        )
# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# class PPO_LSTM(nn.Module):
#     # FIX 2: input_dim is now 2 (normalized time + relationship status)
#     def __init__(self, input_dim=2, hidden_dim=32, action_dim=2):
#         super().__init__()

#         self.hidden_dim = hidden_dim

#         self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
#         self.policy_head = nn.Linear(hidden_dim, action_dim)
#         self.value_head = nn.Linear(hidden_dim, 1)

#     def forward(self, x, h):
#         out, h = self.lstm(x, h)
#         logits = self.policy_head(out)
#         value = self.value_head(out)
#         return logits, value, h

#     def act(self, x, h):
#         logits, value, h = self.forward(x, h)
#         probs = torch.softmax(logits[:, -1], dim=-1)

#         dist = torch.distributions.Categorical(probs)
#         action = dist.sample()
#         log_prob = dist.log_prob(action)

#         return action.item(), log_prob, value[:, -1], h

#     def evaluate(self, x, h, actions):
#         logits, values, _ = self.forward(x, h)
#         probs = torch.softmax(logits, dim=-1)

#         dist = torch.distributions.Categorical(probs)
#         log_probs = dist.log_prob(actions)
#         entropy = dist.entropy()

#         return log_probs, values.squeeze(-1), entropy

#     def init_hidden(self, batch_size=1):
#         return (
#             torch.zeros(1, batch_size, self.hidden_dim),
#             torch.zeros(1, batch_size, self.hidden_dim)
#         )
