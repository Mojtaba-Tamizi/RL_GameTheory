import numpy as np

class TrustGameEnv:
    def __init__(self, T=50, sigma=0.0):
        self.T = T
        self.sigma = sigma
        self.reset()

    def reset(self):
        self.t = 0
        self.done = False
        self.trust_broken = False
        return self._get_obs()

    def _get_obs(self):
        noisy_t = self.t + np.random.normal(0, self.sigma)
        return np.array([noisy_t], dtype=np.float32)

    def step(self, actions):
        a1, a2 = actions

        # time_factor = (self.t / self.T) ** 2
        time_factor = 1 / (1 + np.exp(-10 * (self.t/self.T - 0.7)))

        if self.trust_broken:
            r1, r2 = 0.0, 0.0

        else:
            if a1 == 0:
                r1, r2 = 0.0, 0.0

            else:
                if a2 == 0:
                    r1 = 1.0 * (1 - 0.3 * time_factor)
                    r2 = 1.0 * (1 - 0.3 * time_factor)
                else:
                    r1 = 0.0
                    r2 = 1.5 + 0.5 * time_factor
                    self.trust_broken = True

        self.t += 1
        if self.t >= self.T:
            self.done = True

        return self._get_obs(), (r1, r2), self.done, {}
