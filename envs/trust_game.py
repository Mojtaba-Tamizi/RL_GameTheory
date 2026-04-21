import numpy as np
class TrustGameEnv:
    def __init__(self, T=15, sigma=0.0):
        self.T = T
        self.sigma = sigma
        self.reset()

    def reset(self):
        self.t = 0
        self.done = False
        self.prev_a1 = 0 
        self.prev_a2 = 0 
        return self._get_obs()

    def _get_obs(self):
        noisy_t = self.t + np.random.normal(0, self.sigma)
        # FIX: Clip norm_t between 0.0 and 1.0 so it doesn't explode!
        norm_t = np.clip(noisy_t / self.T, 0.0, 1.0) 
        
        obs1 = np.array([norm_t, self.prev_a2], dtype=np.float32)
        obs2 = np.array([norm_t, self.prev_a1], dtype=np.float32)
        
        return obs1, obs2
    
    def step(self, actions):
        a1, a2 = actions 

        # UNIFIED MAPPING: 0 = Cooperate (Loan/Repay), 1 = Defect (No Loan/Default)
        if a1 == 1: # Bank Defects (No Loan)
            # Both suffer from lack of economic activity
            r1, r2 = -0.5, -0.5 
        else: # Bank Cooperates (Loan)
            if a2 == 1: # Customer Defects (Default)
                # Bank loses capital heavily, Customer gets massive windfall
                r1, r2 = -1.0, 2.0 
            else: # Customer Cooperates (Repay)
                # Mutual benefit
                r1, r2 = 1.0, 1.0 

        self.prev_a1 = a1
        self.prev_a2 = a2

        self.t += 1
        if self.t >= self.T:
            self.done = True

        next_obs1, next_obs2 = self._get_obs()
        return (next_obs1, next_obs2), (r1, r2), self.done, {}
    # def step(self, actions):
    #     a1, a2 = actions 

    #     # UNIFIED MAPPING: 0 = Cooperate (Loan/Repay), 1 = Defect (No Loan/Default)
    #     if a1 == 1: # Bank Defects (No Loan)
    #         r1, r2 = 0.0, 0.0 
    #     else: # Bank Cooperates (Loan)
    #         if a2 == 1: # Customer Defects (Default)
    #             # Softer penalty for Bank, still high temptation for Customer
    #             r1, r2 = -0.5, 1.5 
    #         else: # Customer Cooperates (Repay)
    #             r1, r2 = 1.0, 1.0 

    #     self.prev_a1 = a1
    #     self.prev_a2 = a2

    #     self.t += 1
    #     if self.t >= self.T:
    #         self.done = True

    #     next_obs1, next_obs2 = self._get_obs()
    #     return (next_obs1, next_obs2), (r1, r2), self.done, {}