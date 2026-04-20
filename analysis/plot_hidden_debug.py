import numpy as np
import matplotlib.pyplot as plt

data = np.load("results_sanity.npy", allow_pickle=True)

timesteps = []
hidden_values = []

for entry in data:
    t = entry["t"]
    h = entry["hidden"][0][0]  # shape fix

    timesteps.append(t)
    hidden_values.append(h[0])  # track first dimension

plt.plot(timesteps, hidden_values)
plt.xlabel("Time")
plt.ylabel("Hidden state (dim 0)")
plt.title("Hidden State Evolution")
plt.show()