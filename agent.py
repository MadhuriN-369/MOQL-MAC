"""
agent.py — MOQL-MAC Agent
Implements Algorithm 1 (Section 4.5) exactly:
  • K=10 Q-tables, one per Chebyshev weight vector  (Eq. 14–15)
  • Three-zone adaptive scalarisation α(B,Q)         (Eq. 12–13)
  • Decaying learning rate ηt                        (Eq. 16)
  • ε-greedy exploration with global decay           (Eq. 19)
  • Online ideal-point tracking z*                   (Eq. 18)
"""

import numpy as np
from env import N_STATES, N_ACTIONS, B_MAX, Q_MAX, state_to_index


# ── Hyperparameters (Section 4.4 / 4.6) ──────────────────────────────────────
GAMMA    = 0.95     # discount factor           [4]
ETA_0    = 0.5      # initial learning rate     [24]
BETA     = 0.001    # lr decay coefficient      [24]
EPS_0    = 1.0      # initial ε                 [4,24]
EPS_MIN  = 0.05     # minimum ε                 [4,24]
EPS_DECAY= 0.995    # per-step ε multiplier     [4,24]
K        = 10       # number of weight vectors  [15]
EPS_IDEAL= 1e-6     # ideal-point stability     [15]


def _uniform_weight_vectors(k):
    """K uniformly spaced weight vectors (w1, w2) with w1+w2=1."""
    w1 = np.linspace(0.0, 1.0, k)
    return np.stack([w1, 1.0 - w1], axis=1)   # shape (K, 2)


class MOQLMACAgent:
    """
    Multi-Objective Q-Learning MAC Agent (MOQL-MAC).

    Maintains K scalar Q-tables updated via Chebyshev scalarisation.
    At runtime, selects the Q-table whose weight vector best matches
    the current application urgency u(t) = 1 − α(B,Q).
    """

    def __init__(self, seed=0):
        self.rng      = np.random.default_rng(seed)
        self.weights  = _uniform_weight_vectors(K)          # (K,2)
        # K Q-tables, each of shape (N_STATES, N_ACTIONS)
        self.Q_tables = np.zeros((K, N_STATES, N_ACTIONS), dtype=np.float64)
        self.z_star   = np.array([-1.0, -1.0], dtype=np.float64)  # ideal pt [15]
        self.t_global = 0

    # ── Three-zone weight function (Eq. 12) ───────────────────────────────────
    @staticmethod
    def three_zone_weight(B, Q):
        """
        α(B,Q) per Eq. 12:
          Critical     (B≤1)  → α=0.85  (prioritise energy)
          Delay-Urgent (Q≥4)  → α=0.15  (prioritise delay)
          Normal               → α=0.50  (balanced)
        """
        if B <= 1:
            return 0.85   # Critical zone
        elif Q >= Q_MAX:
            return 0.15   # Delay-Urgent zone
        else:
            return 0.50   # Normal zone

    # ── Best weight vector index (Eq. 15) ────────────────────────────────────
    def _select_k(self, alpha):
        u = 1.0 - alpha                   # urgency: high u → delay priority
        target = np.array([1.0 - u, u])   # desired weight direction
        dists  = np.linalg.norm(self.weights - target, axis=1)
        return int(np.argmin(dists))

    # ── Learning rate (Eq. 16) ───────────────────────────────────────────────
    def _lr(self):
        return ETA_0 / (1.0 + BETA * self.t_global)

    # ── Epsilon (Eq. 19) ─────────────────────────────────────────────────────
    def _epsilon(self):
        return max(EPS_0 * (EPS_DECAY ** self.t_global), EPS_MIN)

    # ── Action selection ─────────────────────────────────────────────────────
    def select_action(self, state_idx, B, Q):
        """ε-greedy over the active Q-table (lines 7,10 of Algorithm 1)."""
        alpha = self.three_zone_weight(B, Q)
        k_star = self._select_k(alpha)
        if self.rng.random() < self._epsilon():
            return int(self.rng.integers(0, N_ACTIONS)), k_star, alpha
        return int(np.argmax(self.Q_tables[k_star, state_idx])), k_star, alpha

    # ── Q-table update (Eqs. 14,17,18 / lines 13–15 of Algorithm 1) ─────────
    def update(self, k_star, state_idx, action_idx, reward_vec,
               next_state_idx, done):
        """
        Parameters
        ----------
        reward_vec : np.ndarray shape (2,)   [R1, R2]
        """
        # Update ideal point  (Eq. 18)
        self.z_star = np.maximum(self.z_star, reward_vec) + EPS_IDEAL

        # Chebyshev scalarisation  (Eq. 14)
        w = self.weights[k_star]
        cheb  = np.max(w * np.abs(reward_vec - self.z_star))
        g_scalar = -cheb                          # negated penalty  [15]

        # Q-learning update  (Eq. 17)
        eta = self._lr()
        q_next = 0.0 if done else np.max(self.Q_tables[k_star, next_state_idx])
        td_target = g_scalar + GAMMA * q_next
        td_error  = td_target - self.Q_tables[k_star, state_idx, action_idx]
        self.Q_tables[k_star, state_idx, action_idx] += eta * td_error

        self.t_global += 1

    # ── Greedy policy (for evaluation / Pareto front extraction) ─────────────
    def greedy_action(self, state_idx, k):
        return int(np.argmax(self.Q_tables[k, state_idx]))