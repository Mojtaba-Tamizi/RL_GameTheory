import numpy as np
import torch
from training.trainer import Trainer

def evaluate(trainer, episodes=100):
    all_actions = []

    for _ in range(episodes):
        obs = trainer.env.reset()
        h = trainer.model.init_hidden()

        actions = []

        for t in range(trainer.env.T):
            x = torch.tensor(obs, dtype=torch.float32).view(1,1,-1)

            with torch.no_grad():
                logits, _, h = trainer.model(x, h)
                probs = torch.softmax(logits[:, -1], dim=-1)

            # action = torch.argmax(probs).item()  # deterministic
            action = torch.multinomial(probs, 1).item()
            # action2 = np.random.choice([0,1])
            action2 = 0
            next_obs, _, done, _ = trainer.env.step((action, action2))

            actions.append(action)
            obs = next_obs

            if done:
                break

        all_actions.append(actions)

    return np.array(all_actions)