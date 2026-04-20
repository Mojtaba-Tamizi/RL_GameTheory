import numpy as np
import matplotlib.pyplot as plt
from analysis.evaluate_policy import evaluate
from training.trainer import Trainer

trainer = Trainer(T=50, sigma=0.0)
trainer.train(episodes=2000)

actions = evaluate(trainer, episodes=200)

# 0 = cooperate → convert
coop = 1 - actions

mean_coop = coop.mean(axis=0)
print("Actions shape:", actions.shape)
print("Sample actions:", actions[:2])
plt.plot(mean_coop)
plt.xlabel("Time")
plt.ylabel("Cooperation Rate")
plt.title("Sanity Check (σ = 0)")
plt.ylim(0,1)
plt.show()