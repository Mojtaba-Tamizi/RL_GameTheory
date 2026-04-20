import numpy as np

data = np.load("results_sanity.npy", allow_pickle=True)

print(f"Total steps logged: {len(data)}\n")

# Inspect first few entries
for i in range(3):
    entry = data[i]
    print(f"Step {i}")
    print("t:", entry["t"])
    print("obs:", entry["obs"])
    print("action:", entry["action"])
    print("reward:", entry["reward"])
    print("hidden shape:", entry["hidden"].shape)
    print("-"*40)

h1 = data[0]["hidden"]
h2 = data[10]["hidden"]

print("Hidden identical?", np.allclose(h1, h2))