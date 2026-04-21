import numpy as np
import matplotlib.pyplot as plt
from analysis.evaluate_policy import evaluate
from training.trainer import Trainer

trainer = Trainer(T=15, sigma=0.0, B=2.0)
trainer.train(episodes=20000) # Match the new training length

actions1, actions2 = evaluate(trainer, episodes=200)

bank_loan_rate = 1 - actions1.mean(axis=0)
customer_repay_rate = 1 - actions2.mean(axis=0)

plt.plot(bank_loan_rate, label="Bank: Loan Rate", linewidth=2, color='blue')
plt.plot(customer_repay_rate, label="Customer: Repay Rate", linewidth=2, color='green')

plt.xlabel("Time Step")
plt.ylabel("Cooperation Rate")
plt.title("Phase 3 Sanity Check - Bank/Loan Game (σ = 0)")
plt.ylim(-0.05, 1.05)
plt.axhline(y=0, color='grey', linestyle='--', alpha=0.5)
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()