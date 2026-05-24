"""baselines.py — Baseline MAC agents."""

import numpy as np
from env import N_STATES, N_ACTIONS, ACTION_LIST

class CSMACAAgent:
    """Fixed CW=128, p=12mW, always TX."""
    def __init__(self):
        self.fixed = ACTION_LIST.index((128, 12.0, 'TX'))
    def select_action(self, s, B=None, Q=None): return self.fixed
    def update(self, *a, **k): pass

class TDMAAgent:
    """TX every 4th slot at moderate power; sleeps otherwise."""
    def __init__(self):
        self.t   = 0
        self.tx  = ACTION_LIST.index((64, 6.0, 'TX'))
        self.slp = ACTION_LIST.index((32, 0.5, 'SLEEP'))
    def select_action(self, s, B=None, Q=None):
        self.t += 1
        return self.tx if self.t % 4 == 0 else self.slp
    def update(self, *a, **k): pass

class SOQLMACAgent:
    """Single-objective Q-learning, fixed α=0.50."""
    G=0.95; E0=0.5; B=0.001; EP0=1.0; EPM=0.05; EPD=0.995
    def __init__(self, seed=1):
        self.rng = np.random.default_rng(seed)
        self.Q   = np.zeros((N_STATES, N_ACTIONS))
        self.t   = 0
    def _lr(self): return self.E0/(1.0+self.B*self.t)
    def _eps(self): return max(self.EP0*(self.EPD**self.t), self.EPM)
    def select_action(self, s, B=None, Q=None):
        return int(self.rng.integers(0,N_ACTIONS)) if self.rng.random()<self._eps() else int(np.argmax(self.Q[s]))
    def update(self, s, a, rv, ns, done, **k):
        sc = 0.5*rv[0]+0.5*rv[1]
        qn = 0.0 if done else np.max(self.Q[ns])
        self.Q[s,a] += self._lr()*((sc+self.G*qn)-self.Q[s,a])
        self.t += 1