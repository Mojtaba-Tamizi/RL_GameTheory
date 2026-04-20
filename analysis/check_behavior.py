from training.trainer import Trainer

trainer = Trainer(T=50, sigma=0.0)

all_actions = []

for _ in range(50):
    _, actions = trainer.run_episode()
    all_actions.append(actions)

# average cooperation per timestep
import numpy as np

actions_array = np.array(all_actions)
coop_rate = 1 - actions_array  # assuming 0 = cooperate

mean_coop = coop_rate.mean(axis=0)

import matplotlib.pyplot as plt

plt.plot(mean_coop)
plt.xlabel("Time")
plt.ylabel("Cooperation Rate")
plt.title("Sanity Check Behavior")
plt.show()