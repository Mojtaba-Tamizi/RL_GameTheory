import numpy as np
import matplotlib.pyplot as plt
from analysis.evaluate_policy import evaluate
from training.trainer import Trainer

# Define the sigma values for your EGD sweep
sigma_values = [0.0, 0.5, 2.0, 5.0]
T = 15

fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
axs = axs.flatten()

for i, sigma in enumerate(sigma_values):
    print(f"\n--- Training with Sigma = {sigma} ---")
    trainer = Trainer(T=T, sigma=sigma)
    trainer.train(episodes=20000)

    # Evaluate returns probabilities directly now!
    probs1, probs2 = evaluate(trainer, episodes=200)

    # Average probability of Loaning across evaluation episodes
    bank_loan_rate = probs1.mean(axis=0)
    customer_repay_rate = probs2.mean(axis=0)

    # Plot both agents
    axs[i].plot(bank_loan_rate, color='blue', linewidth=2, label="Bank: P(Loan)")
    axs[i].plot(customer_repay_rate, color='green', linewidth=2, label="Customer: P(Repay)")

    axs[i].set_title(f"σ = {sigma}", fontsize=14)
    axs[i].set_ylim(-0.05, 1.05)
    axs[i].axhline(y=0.5, color='grey', linestyle='--', alpha=0.3) # Line at 50% probability
    axs[i].grid(True, alpha=0.3)
    axs[i].legend(fontsize=9)

fig.text(0.5, 0.04, 'Time Step', ha='center', fontsize=14)
fig.text(0.04, 0.5, 'Cooperation Probability', va='center', rotation='vertical', fontsize=14)

fig.suptitle("Figure 1: End-Game Defection vs. Temporal Noise (EGD)", fontsize=16)
plt.tight_layout(rect=[0.05, 0.05, 1, 0.96])
plt.show()


# import numpy as np
# import matplotlib.pyplot as plt
# from analysis.evaluate_policy import evaluate
# from training.trainer import Trainer

# # Define the sigma values for your EGD sweep
# sigma_values = [0.0, 0.5, 2.0, 5.0] # 5.0 acts as our "very noisy" proxy for infinity
# T = 15

# # Create a 2x2 grid of subplots, sharing x and y axes for easy comparison
# fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
# axs = axs.flatten() # Flatten the 2x2 grid into a 1D array for easy looping

# for i, sigma in enumerate(sigma_values):
#     print(f"\n--- Training with Sigma = {sigma} ---")
#     trainer = Trainer(T=T, sigma=sigma)
#     trainer.train(episodes=20000) # Keep the high episode count!

#     # Evaluate the trained models
#     actions1, actions2 = evaluate(trainer, episodes=200)

#     # Calculate Bank Loan Rate (Action 0 = Cooperate/Loan)
#     bank_loan_rate = 1 - actions1.mean(axis=0)
    
#     # Optional: Calculate Customer Repay Rate
#     customer_repay_rate = 1 - actions2.mean(axis=0)

#     # Plot the Bank curve on the specific subplot
#     axs[i].plot(bank_loan_rate, color='blue', linewidth=2, label="Bank: Loan Rate")
    
#     # Optional: Plot the Customer curve on the same subplot
#     axs[i].plot(customer_repay_rate, color='green', linewidth=2, label="Customer: Repay Rate")

#     # Formatting for each subplot
#     axs[i].set_title(f"σ = {sigma}", fontsize=14)
#     axs[i].set_ylim(-0.05, 1.05)
#     axs[i].axhline(y=0, color='grey', linestyle='--', alpha=0.5)
#     axs[i].grid(True, alpha=0.3)
#     axs[i].legend(fontsize=10) # Shows the legend if you uncomment the customer line

# # Set common X and Y labels for the whole figure (cleaner than repeating per subplot)
# fig.text(0.5, 0.04, 'Time Step', ha='center', fontsize=14)
# fig.text(0.04, 0.5, 'Cooperation Rate', va='center', rotation='vertical', fontsize=14)

# # Add a main title
# fig.suptitle("Figure 1: End-Game Defection vs. Temporal Noise (EGD)", fontsize=16)

# # Adjust layout so labels don't overlap. rect=[0, 0, 1, 0.96] makes room for the suptitle
# plt.tight_layout(rect=[0.05, 0.05, 1, 0.96]) 
# plt.show()
