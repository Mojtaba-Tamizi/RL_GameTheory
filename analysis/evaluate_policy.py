import numpy as np
import torch
from training.trainer import Trainer

# def evaluate(trainer, episodes=100):
#     # We will track the PROBABILITY of cooperating (Action 0)
#     all_probs1 = []
#     all_probs2 = []

#     for _ in range(episodes):
#         obs1, obs2 = trainer.env.reset()
#         h1 = trainer.model1.init_hidden()
#         h2 = trainer.model2.init_hidden()

#         ep_probs1 = []
#         ep_probs2 = []

#         for t in range(trainer.env.T):
#             x1 = torch.tensor(obs1, dtype=torch.float32).view(1,1,-1)
#             x2 = torch.tensor(obs2, dtype=torch.float32).view(1,1,-1)

#             with torch.no_grad():
#                 logits1, _, h1 = trainer.model1(x1, h1)
#                 probs1 = torch.softmax(logits1[:, -1], dim=-1)
#                 # Get the probability of Action 0 (Loan/Repay)
#                 prob_loan = probs1[0, 0].item() 

#                 logits2, _, h2 = trainer.model2(x2, h2)
#                 probs2 = torch.softmax(logits2[:, -1], dim=-1)
#                 # Get the probability of Action 0 (Loan/Repay)
#                 prob_repay = probs2[0, 0].item()

#             (next_obs1, next_obs2), _, done, _ = trainer.env.step((torch.argmax(probs1).item(), torch.argmax(probs2).item()))

#             ep_probs1.append(prob_loan)
#             ep_probs2.append(prob_repay)
            
#             obs1, obs2 = next_obs1, next_obs2

#             if done:
#                 break

#         all_probs1.append(ep_probs1)
#         all_probs2.append(ep_probs2)

#     return np.array(all_probs1), np.array(all_probs2)


# import numpy as np
# import torch
# from training.trainer import Trainer

def evaluate(trainer, episodes=100):
    all_actions1 = []
    all_actions2 = []

    for _ in range(episodes):
        # FIX: Unpack the two separate observations
        obs1, obs2 = trainer.env.reset()
        h1 = trainer.model1.init_hidden()
        h2 = trainer.model2.init_hidden()

        ep_actions1 = []
        ep_actions2 = []

        for t in range(trainer.env.T):
            # FIX: Create separate tensors for Player 1 and Player 2
            x1 = torch.tensor(obs1, dtype=torch.float32).view(1,1,-1)
            x2 = torch.tensor(obs2, dtype=torch.float32).view(1,1,-1)

            with torch.no_grad():
                # Deterministic action for evaluation
                logits1, _, h1 = trainer.model1(x1, h1)
                probs1 = torch.softmax(logits1[:, -1], dim=-1)
                action1 = torch.argmax(probs1).item() # Deterministic

                logits2, _, h2 = trainer.model2(x2, h2)
                probs2 = torch.softmax(logits2[:, -1], dim=-1)
                action2 = torch.argmax(probs2).item() # Deterministic

            # FIX: Unpack the step outputs correctly
            (next_obs1, next_obs2), _, done, _ = trainer.env.step((action1, action2))

            ep_actions1.append(action1)
            ep_actions2.append(action2)
            
            # FIX: Update both observations
            obs1, obs2 = next_obs1, next_obs2

            if done:
                break

        all_actions1.append(ep_actions1)
        all_actions2.append(ep_actions2)

    return np.array(all_actions1), np.array(all_actions2)