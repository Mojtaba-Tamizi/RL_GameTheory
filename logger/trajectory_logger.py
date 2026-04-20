import numpy as np

class TrajectoryLogger:
    def __init__(self):
        self.data = []

    def log(self, t, obs, action, reward, hidden_state):
        self.data.append({
            "t": t,
            "obs": obs.copy(),
            "action": action,
            "reward": reward,
            "hidden": hidden_state.detach().cpu().numpy()
        })

    def save(self, path):
        np.save(path, self.data)