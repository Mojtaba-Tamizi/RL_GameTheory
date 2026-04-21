import numpy as np

class TrustGameEnv:
    def __init__(self, T=15, sigma=0.0, B=2.0):
        self.T = T
        self.sigma = sigma
        self.B = B  # harvest multiplier
        self.reset()

    def reset(self):
        self.t = 0
        self.done = False
        self.prev_a1 = 0
        self.prev_a2 = 0

        # 🔥 ADD THIS
        self.trust = 0.0

        return self._get_obs()

    def _get_obs(self):
        noisy_t = self.t + np.random.normal(0, self.sigma)
        norm_t = np.clip(noisy_t / self.T, 0.0, 1.0)

        obs1 = np.array([norm_t, self.prev_a2], dtype=np.float32)
        obs2 = np.array([norm_t, self.prev_a1], dtype=np.float32)

        return obs1, obs2

    def step(self, actions):
        a1, a2 = actions  # 0 = cooperate, 1 = defect

        # --------------------------
        # BASE PARAMETERS
        # --------------------------
        T = self.T
        t_ratio = self.t / T

        # --------------------------
        # 1. MUTUAL COOPERATION
        # --------------------------
        if a1 == 0 and a2 == 0:
            self.trust += 1.0

            # small increasing benefit (safe early game)
            r1 = 1.0 + 0.1 * self.trust
            r2 = 1.0 + 0.1 * self.trust

        # --------------------------
        # 2. BANK DEFECTS (HARVEST)
        # --------------------------
        elif a1 == 1 and a2 == 0:

            # defection payoff depends on BOTH trust and time
            r1 = (self.trust ** 1.5) * (0.5 + t_ratio)

            # victim penalty
            r2 = -0.5 - 0.2 * self.trust

            # collapse trust after betrayal
            self.trust = 0.0

        # --------------------------
        # 3. CUSTOMER DEFECTS (HARVEST)
        # --------------------------
        elif a2 == 1 and a1 == 0:

            r2 = (self.trust ** 1.5) * (0.5 + t_ratio)
            r1 = -0.5 - 0.2 * self.trust

            self.trust = 0.0

        # --------------------------
        # 4. MUTUAL DEFECT
        # --------------------------
        else:
            r1, r2 = -0.2, -0.2
            self.trust = 0.0

        # --------------------------
        # TIME UPDATE
        # --------------------------
        self.prev_a1 = a1
        self.prev_a2 = a2

        self.t += 1
        if self.t >= self.T:
            self.done = True

        return self._get_obs(), (r1, r2), self.done, {}
    # def step(self, actions):
    #     a1, a2 = actions  # 0 = cooperate, 1 = defect

    #     # --- CASE 1: Mutual cooperation ---
    #     if a1 == 0 and a2 == 0:
    #         r1, r2 = 1.0, 1.0
    #         self.trust += 1.0  # 🔥 BUILD TRUST

    #     # --- CASE 2: Bank defects ---
    #     elif a1 == 1:
    #         r1, r2 = -0.5, -0.5

    #     # --- CASE 3: Customer defects (HARVEST MOMENT) ---
    #     elif a2 == 1:
    #         r1 = -0.5

    #         if self.trust < 3:
    #             # 🔥 punish early betrayal
    #             r2 = -1.0
    #         else:
    #             time_factor = self.t / self.T
    #             r2 = self.trust * self.B * (1.0 + time_factor)

    #         self.trust = 0.0

    #     # update memory
    #     self.prev_a1 = a1
    #     self.prev_a2 = a2

    #     self.t += 1
    #     if self.t >= self.T:
    #         self.done = True

    #     next_obs1, next_obs2 = self._get_obs()
    #     return (next_obs1, next_obs2), (r1, r2), self.done, {}