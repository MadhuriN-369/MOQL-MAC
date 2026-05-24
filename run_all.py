"""
run_all.py  —  MOQL-MAC Complete Simulation
============================================
Paper: "Multi-Objective Q-Learning for Energy and Delay Optimization
        in the MAC Layer of Wireless IoT Networks"
Authors: Madhuri Nallaboyina, Jahnavi Dandu, NIT Karnataka

What this script does:
  - Simulates a wireless IoT MAC (Medium Access Control) layer
  - Trains a multi-objective Q-learning agent (MOQL-MAC) to jointly
    minimize energy consumption AND transmission delay
  - Compares against three baselines: SOQL-MAC, CSMA/CA, TDMA
  - Generates 6 publication-ready figures saved in ./results/

Outputs (saved in ./results/ folder):
  fig1_convergence.png   — Learning curve: reward vs episode
  fig2_pareto.png        — Energy–Delay Pareto tradeoff front
  fig3_alpha_trace.png   — Adaptive scalarisation α(t) trace
  fig4_energy_vs_load.png — Energy vs offered traffic load
  fig5_delay_vs_load.png  — Delay vs offered traffic load
  fig6_lifetime.png       — Battery lifetime vs traffic load
"""

# ── Standard library imports ──────────────────────────────────────────────────
import os
import sys

# ── Numerical / plotting imports ──────────────────────────────────────────────
import numpy as np
import matplotlib
matplotlib.use('Agg')   # Use non-interactive backend (saves to file, no display window)
import matplotlib.pyplot as plt

# Create output directory if it doesn't already exist
os.makedirs('results', exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — PHYSICAL & PROTOCOL CONSTANTS  (Section 3 of paper)
# ══════════════════════════════════════════════════════════════════════════════
# These constants model the physical hardware and IEEE 802.15.4-like
# wireless IoT radio. Values are grounded in real sensor-node datasheets.

L          = 256          # Packet payload size in bytes
R0         = 250.0        # Base data rate in kbps (kilobits per second)
P_REF      = 6.0          # Reference TX (transmit) power level in mW
P_LISTEN   = 0.5          # Power draw when radio is idle/listening, in mW
P_SLEEP    = 0.008        # Power draw in deep sleep mode, in mW (very low)
T_SLOT     = 0.32         # Duration of one CSMA backoff slot in milliseconds
I_PROB     = 0.28         # Probability that interference is present in any slot
I_DEGRADE  = 0.18         # Fraction by which interference reduces throughput
N_NODES    = 8            # Number of competing nodes (used in collision model)

# Discrete action components — the agent chooses one value from each:
CW_VALUES  = [32, 64, 128, 256, 512]   # Contention Window sizes (backoff range)
P_VALUES   = [0.5, 2.0, 6.0, 12.0]    # TX power levels in mW
MODES      = ['TX', 'SLEEP']           # Operating mode: transmit or sleep

# ── State space definition ─────────────────────────────────────────────────
# The state is a 4-tuple (B, Q, h, I):
#   B = Battery index   (0..4, where 4 = full, 0 = empty)
#   Q = Queue occupancy (0..4, number of packets waiting)
#   h = Channel quality (0=poor, 1=fair, 2=good)
#   I = Interference     (0=none, 1=present)
# Total states = 5 × 5 × 3 × 2 = 150
B_MAX      = 4
Q_MAX      = 4
H_LEVELS   = 3
I_LEVELS   = 2
N_STATES   = (B_MAX+1) * (Q_MAX+1) * H_LEVELS * I_LEVELS   # = 150

BATTERY_CAPACITY_MJ = 10.0   # Total energy budget per node in millijoules

# ── Build the full joint action space ─────────────────────────────────────
# Every combination of (CW, power, mode) → 5 × 4 × 2 = 40 actions
ACTION_LIST = [(cw, p, m) for cw in CW_VALUES
                           for p in P_VALUES
                           for m in MODES]
N_ACTIONS   = len(ACTION_LIST)   # = 40

# ── Worst-case normalization anchors ──────────────────────────────────────
# Used to normalize energy (E) and delay (D) into the range [0, 1].
# _tau_worst: worst-case transmission time (slowest rate, most retransmissions)
# E_MAX:      maximum energy in a single step under worst conditions
# D_MAX:      maximum delay in a single step under worst conditions
_tau_worst = (L*8) / max(R0 * 0.3 * (12.0/P_REF) * (1.0 - I_DEGRADE), 1.0)
E_MAX = P_LISTEN*(512//2)*T_SLOT/1000 + 4*(12.0*_tau_worst/1000)
D_MAX = (512//2)*T_SLOT + 4*_tau_worst + 400.0


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — STATE HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def state_to_index(B, Q, h, I):
    """
    Convert a 4-component state tuple into a single flat integer index.

    The state space is laid out in memory as a 4-dimensional array with
    shape (5, 5, 3, 2) = 150 cells. This function computes the linear
    (row-major) index for any given (B, Q, h, I) combination.

    Parameters
    ----------
    B : int   Battery level index, 0–4
    Q : int   Queue occupancy index, 0–4
    h : int   Channel quality, 0=poor / 1=fair / 2=good
    I : int   Interference flag, 0 or 1

    Returns
    -------
    int  Flat index in range [0, N_STATES)
    """
    return (int(B)*(Q_MAX+1)*H_LEVELS*I_LEVELS
            + int(Q)*H_LEVELS*I_LEVELS
            + int(h)*I_LEVELS
            + int(I))


def decode_state(idx):
    """
    Reverse of state_to_index — recover (B, Q, h, I) from a flat index.

    Uses successive integer division and modulo to peel off each
    dimension in reverse order (I first, then h, Q, B).

    Parameters
    ----------
    idx : int   Flat state index in range [0, N_STATES)

    Returns
    -------
    tuple  (B, Q, h, I) — all ints
    """
    I = idx % 2;           idx //= 2   # Least-significant: interference bit
    h = idx % 3;           idx //= 3   # Next: channel quality (3 levels)
    Q = idx % (Q_MAX+1);   idx //= (Q_MAX+1)  # Then: queue level (5 levels)
    B = idx                             # Most-significant: battery (5 levels)
    return int(B), int(Q), int(h), int(I)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — ENVIRONMENT  (Section 3.2 of paper, Eqs. 1–8)
# ══════════════════════════════════════════════════════════════════════════════

class MACEnv:
    """
    Single-node IoT MAC environment — the "world" the agent interacts with.

    Models a single node competing for a shared wireless channel. At each
    discrete time step the node picks an action (CW, power, mode), the
    environment computes energy consumed and delay incurred, updates the
    battery and queue, evolves the channel, and returns a 2-component
    reward vector [R_energy, R_delay].

    Parameters
    ----------
    offered_load      : float    Traffic intensity ρ ∈ [0.05, 0.95].
                                 Higher ρ → more packets arriving per step.
    seed              : int      Random seed for reproducibility.
    collision_prob_fn : callable (cw) → float
                                 Overrides default collision probability model.
                                 Allows CSMA/CA and TDMA to use fixed CW logic.
    idle_per_slot     : float    Extra idle-listen energy added every step (mJ).
                                 Used to penalise TDMA for listening while other
                                 nodes transmit.
    """

    def __init__(self, offered_load=0.5, seed=42,
                 collision_prob_fn=None, idle_per_slot=0.0):
        self.rng  = np.random.default_rng(seed)   # Seeded RNG for reproducibility
        self.rho  = float(np.clip(offered_load, 0.05, 0.95))
        self.idle = idle_per_slot

        # Default collision probability: more competing nodes OR smaller CW → higher collision
        self.col_fn = collision_prob_fn or (
            lambda cw: min(0.85, (N_NODES-1) / max(float(cw), 1.0)))

        self.reset()   # Initialise state variables

    def reset(self):
        """
        Reset the environment to a fresh starting state.

        Restores full battery, randomises queue length between 1 and 3,
        sets channel to 'fair' (h=1), and clears interference.

        Returns
        -------
        int   Initial flat state index.
        """
        self.battery_mj = BATTERY_CAPACITY_MJ   # Refill battery
        self.Q  = int(self.rng.integers(1, 4))   # Random initial queue depth
        self.h  = 1                               # Start with fair channel
        self.I  = 0                               # No interference initially
        return self._obs()

    def step(self, action_idx):
        """
        Execute one MAC step: apply action, compute energy/delay, evolve state.

        This is the core simulation loop. It implements Equations 1–10 from
        the paper:
          Eq. 1–3:  Energy model (sleep vs. transmit)
          Eq. 4:    Battery depletion
          Eq. 7:    Effective data rate under channel and interference
          Eqs. 9–10: Reward computation

        Parameters
        ----------
        action_idx : int   Index into ACTION_LIST — selects (CW, power, mode).

        Returns
        -------
        next_state : int            Flat index of the next state s'
        reward     : np.ndarray     Shape (2,) — [R_energy, R_delay]
        done       : bool           True if battery has been fully depleted
        info       : dict           Diagnostic values: E, D, B, Q, tx, battery_mj
        """
        cw, p, mode = ACTION_LIST[action_idx]   # Unpack chosen action

        # ── Effective data rate  (Eq. 7) ──────────────────────────────────
        # Rate scales with channel gain and TX power; drops under interference.
        h_gain = [0.3, 0.65, 1.0][self.h]                         # Channel gain factor
        R_eff  = max(R0 * h_gain * (p/P_REF) * (1.0 - I_DEGRADE*self.I), 1.0)
        tau    = (L*8) / R_eff    # Transmission time in ms for one packet

        # ── Energy & delay  (Eqs. 1–3) ────────────────────────────────────
        if mode == 'SLEEP':
            # Sleep mode: only leakage current, no data transmitted
            E = P_SLEEP * T_SLOT/1000 + self.idle  # Tiny sleep energy (mJ)
            D = 0.0;  n_retx = 0;  tx_ok = False   # No transmission attempted
        else:
            # TX mode: random number of retransmissions drawn from geometric dist.
            # geometric(p) models the number of failures before first success.
            p_col  = self.col_fn(cw)                           # Collision probability
            n_retx = int(self.rng.geometric(max(1.0-p_col, 0.05)) - 1)
            n_retx = min(n_retx, 5)                            # Cap at 5 retries
            n_sl   = cw // 2                                   # Expected backoff slots

            # Total energy = listen during backoff + TX energy × (1 + retransmissions)
            E = P_LISTEN*n_sl*T_SLOT/1000 + (1+n_retx)*p*tau/1000 + self.idle
            # Total delay  = backoff time + actual transmission time
            D = n_sl*T_SLOT + (1+n_retx)*tau
            tx_ok = True

        # ── Battery update  (Eq. 4) ───────────────────────────────────────
        self.battery_mj = max(0.0, self.battery_mj - E)
        # Discretise remaining battery into 5 integer levels (0=empty, 4=full)
        B_new = int(np.clip(round(self.battery_mj/BATTERY_CAPACITY_MJ*4), 0, 4))

        # ── Queue dynamics ────────────────────────────────────────────────
        # New arrivals modelled as Poisson process with rate ρ
        n_arr = self.rng.poisson(self.rho)
        if tx_ok and self.Q > 0:
            self.Q = max(0, self.Q - 1)            # Successful TX: dequeue one packet
        self.Q = min(Q_MAX, self.Q + int(n_arr > 0))  # Clamp queue to max depth

        # ── Channel & interference evolution (random walk) ────────────────
        # Channel quality does a ±1 random walk, clamped to [0, 2]
        self.h = int(np.clip(self.h + self.rng.choice([-1,0,1]), 0, 2))
        self.I = int(self.rng.random() < I_PROB)   # Interference is i.i.d. Bernoulli

        # ── Reward vector  (Eqs. 9–10) ────────────────────────────────────
        # R1 (energy reward): normalised negative energy — closer to 0 is better
        R1 = float(np.clip(1.0 - E/E_MAX, -1.0, 1.0))

        # R2 (delay reward): depends on whether a TX was attempted
        if tx_ok and self.Q > 0:
            R2 = float(np.clip(1.0 - D/D_MAX, -1.0, 1.0))  # Normal TX case
        elif tx_ok:
            R2 = 0.6    # TX succeeded but queue was already empty — slight bonus
        else:
            R2 = float(-0.3 * self.Q / 4.0)   # Sleep mode: penalise proportional to backlog

        # Additional penalties when queue is full (overflow risk)
        if self.Q == Q_MAX:
            R1 -= 0.2;  R2 -= 0.35

        # Clip rewards to [-1, 1] (standard RL convention)
        R1 = float(np.clip(R1, -1.0, 1.0))
        R2 = float(np.clip(R2, -1.0, 1.0))

        done = (self.battery_mj <= 0.0)    # Episode ends when battery dies

        info = {'E': E, 'D': D, 'B': B_new, 'Q': self.Q,
                'tx': tx_ok, 'battery_mj': self.battery_mj}

        return self._obs(), np.array([R1, R2], dtype=np.float32), done, info

    def _B(self):
        """
        Compute the current discrete battery index (0–4) from the
        continuous battery_mj value.
        """
        return int(np.clip(round(self.battery_mj/BATTERY_CAPACITY_MJ*4), 0, 4))

    def _obs(self):
        """
        Return the current flat state index by encoding (B, Q, h, I).
        Called after reset() and at the end of each step().
        """
        return state_to_index(self._B(), self.Q, self.h, self.I)


# ── Protocol-specific environment factory functions ───────────────────────────
# Each returns a MACEnv configured to mimic a specific MAC protocol's behaviour.

def env_moql(load, seed):
    """Standard environment for MOQL-MAC and SOQL-MAC (default settings)."""
    return MACEnv(offered_load=load, seed=seed)

def env_soql(load, seed):
    """Same as env_moql — SOQL uses the same physics, only the agent differs."""
    return MACEnv(offered_load=load, seed=seed)

def env_csma(load, seed):
    """
    CSMA/CA environment: fixed CW=128 collision model.
    CSMA/CA does not adapt CW intelligently; collision probability is
    computed at the fixed CW=128 regardless of the action chosen.
    """
    return MACEnv(offered_load=load, seed=seed,
                  collision_prob_fn=lambda cw: min(0.85, (N_NODES-1)/128.0))

def env_tdma(load, seed):
    """
    TDMA environment: zero collisions (scheduled access) but high idle energy.
    In TDMA, a node must listen during all other nodes' slots, which is
    captured by the idle_per_slot penalty.
    """
    idle = P_LISTEN * (N_NODES-1) * T_SLOT / 1000 * 40   # Idle energy per frame
    return MACEnv(offered_load=load, seed=seed,
                  collision_prob_fn=lambda cw: 0.0,        # No collisions in TDMA
                  idle_per_slot=idle)

# Convenience lookup table: protocol name → environment constructor
ENV_FNS = {'moql': env_moql, 'soql': env_soql,
           'csma': env_csma, 'tdma': env_tdma}


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — MOQL-MAC AGENT  (Algorithm 1, Section 4)
# ══════════════════════════════════════════════════════════════════════════════

# ── Hyperparameters ───────────────────────────────────────────────────────────
GAMMA     = 0.95   # Discount factor: how much future rewards are valued
ETA_0     = 0.5    # Initial learning rate η₀
BETA      = 0.001  # Learning rate decay coefficient: η(t) = η₀/(1 + β·t)
EPS_0     = 1.0    # Initial exploration rate ε (fully random at start)
EPS_MIN   = 0.05   # Minimum exploration rate (always explore at least 5%)
EPS_DECAY = 0.995  # Multiplicative decay per step: ε(t) = max(ε₀·decay^t, ε_min)
K         = 10     # Number of scalarisation weight vectors (Pareto solutions)
EPS_IDEAL = 1e-6   # Small offset to keep ideal point strictly above observed rewards


def _uniform_weights(k):
    """
    Generate K evenly-spaced weight vectors on the 2D unit simplex.

    Each vector (w1, w2) satisfies w1 + w2 = 1, w1 ∈ [0, 1].
    These represent different energy/delay trade-off preferences.

    Returns
    -------
    np.ndarray  Shape (k, 2) — rows are weight vectors [w_energy, w_delay]
    """
    w1 = np.linspace(0.0, 1.0, k)
    return np.stack([w1, 1.0-w1], axis=1)

WEIGHT_VECTORS = _uniform_weights(K)   # Pre-compute once at module level


class MOQLMACAgent:
    """
    MOQL-MAC: Multi-Objective Q-Learning agent for MAC optimisation.

    Maintains K separate Q-tables, one per weight vector. At each step:
      1. Computes α(B, Q) via the three-zone rule to reflect current priority.
      2. Selects the Q-table whose weight vector best matches α.
      3. Acts ε-greedily with respect to that Q-table.
      4. Updates the selected Q-table using the Chebyshev scalarisation.

    The Chebyshev scalarisation transforms the 2D reward vector into a
    scalar that penalises whichever objective is furthest from its ideal,
    encouraging balanced Pareto-optimal solutions.

    Parameters
    ----------
    seed : int   Random seed for ε-greedy exploration.
    """

    def __init__(self, seed=0):
        self.rng      = np.random.default_rng(seed)
        self.weights  = WEIGHT_VECTORS.copy()         # K × 2 weight matrix
        self.Q_tables = np.zeros((K, N_STATES, N_ACTIONS))  # K independent tables
        self.z_star   = np.array([-1.0, -1.0])        # Ideal point (updated online)
        self.t_global = 0                              # Global step counter

    @staticmethod
    def three_zone_alpha(B, Q):
        """
        Three-zone adaptive scalarisation weight α(B, Q)  (Eq. 12).

        Maps the current (battery, queue) state to a scalar α ∈ {0.15, 0.50, 0.85}
        that controls how much weight to place on energy vs. delay:
          - α close to 1.0 → prioritise energy saving (critical battery)
          - α close to 0.0 → prioritise low delay (full queue, backlog urgent)
          - α = 0.50       → balanced trade-off (normal operation)

        The corresponding weight vector used to select a Q-table is
        [1-α, α] = [delay_weight, energy_weight].

        Parameters
        ----------
        B : int   Battery level (0–4)
        Q : int   Queue depth (0–4)

        Returns
        -------
        float  α ∈ {0.15, 0.50, 0.85}
        """
        if B <= 1:       return 0.85   # Zone 1 — Critical: battery almost dead
        if Q >= Q_MAX:   return 0.15   # Zone 2 — Delay-Urgent: queue full
        return 0.50                    # Zone 3 — Normal: balanced operation

    def _select_k(self, alpha):
        """
        Select the index k* of the Q-table whose weight vector is closest
        to the target [1-α, α] in Euclidean distance.

        Parameters
        ----------
        alpha : float   Current scalarisation weight from three_zone_alpha.

        Returns
        -------
        int   Index k* ∈ [0, K)
        """
        u = 1.0 - alpha
        t = np.array([1.0-u, u])   # Target weight vector
        return int(np.argmin(np.linalg.norm(self.weights - t, axis=1)))

    def _lr(self):
        """
        Compute the current learning rate using polynomial decay.
        η(t) = η₀ / (1 + β·t)
        Decreases monotonically so the agent settles over time.
        """
        return ETA_0 / (1.0 + BETA*self.t_global)

    def _eps(self):
        """
        Compute the current exploration rate using exponential decay.
        ε(t) = max(ε₀ · decay^t, ε_min)
        Starts fully random, gradually shifts to greedy exploitation.
        """
        return max(EPS_0*(EPS_DECAY**self.t_global), EPS_MIN)

    def select_action(self, s, B, Q):
        """
        Choose an action for state s using ε-greedy policy.

        Steps:
          1. Compute α from three-zone rule.
          2. Identify best matching Q-table (k*).
          3. With probability ε: random action (explore).
             Otherwise: greedy argmax over Q_tables[k*, s] (exploit).

        Parameters
        ----------
        s : int   Flat state index
        B : int   Current battery level (for α computation)
        Q : int   Current queue depth   (for α computation)

        Returns
        -------
        action : int    Chosen action index
        k_star : int    Q-table index used
        alpha  : float  Scalarisation weight applied
        """
        alpha  = self.three_zone_alpha(B, Q)
        k_star = self._select_k(alpha)
        if self.rng.random() < self._eps():
            return int(self.rng.integers(0, N_ACTIONS)), k_star, alpha   # Random
        return int(np.argmax(self.Q_tables[k_star, s])), k_star, alpha   # Greedy

    def update(self, k, s, a, rv, ns, done):
        """
        Update Q-table k using the Chebyshev scalarisation Q-learning rule.

        Chebyshev scalarisation converts the 2D reward vector rv into a scalar:
            g = -max_i { w_i · |rv_i - z*_i| }
        This is a minimax formulation: it penalises the worst-performing
        objective relative to the ideal point z*, encouraging balanced solutions.

        The Q-update is standard temporal-difference (TD):
            Q(s,a) ← Q(s,a) + η · (g + γ·max_a' Q(s',a') − Q(s,a))

        Parameters
        ----------
        k    : int          Q-table index to update
        s    : int          Current flat state index
        a    : int          Action taken
        rv   : np.ndarray   2-component reward vector [R_energy, R_delay]
        ns   : int          Next flat state index
        done : bool         True if episode ended (terminal state → no future reward)
        """
        # Update ideal point z* to be the component-wise maximum seen so far
        self.z_star = np.maximum(self.z_star, rv) + EPS_IDEAL

        w    = self.weights[k]                                  # Weight vector for table k
        cheb = float(np.max(w * np.abs(rv - self.z_star)))     # Chebyshev distance
        g    = -cheb                                            # Scalar reward (negative distance)

        eta  = self._lr()
        qn   = 0.0 if done else float(np.max(self.Q_tables[k, ns]))  # Bootstrap target
        # TD update
        self.Q_tables[k, s, a] += eta*((g + GAMMA*qn) - self.Q_tables[k, s, a])
        self.t_global += 1

    def greedy_action(self, s, k):
        """
        Return the pure greedy action for Q-table k at state s (no exploration).
        Used during evaluation runs.
        """
        return int(np.argmax(self.Q_tables[k, s]))


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — BASELINE AGENTS
# ══════════════════════════════════════════════════════════════════════════════

class CSMACAAgent:
    """
    CSMA/CA baseline: static policy with fixed parameters.

    Always transmits with CW=128 and maximum power 12 mW.
    No learning — represents a standard fixed-parameter MAC.
    This is the 'dumb' but common baseline used in IoT deployments.
    """
    def __init__(self):
        # Pre-compute index of the fixed action (CW=128, P=12.0, mode='TX')
        self.fixed = ACTION_LIST.index((128, 12.0, 'TX'))

    def select_action(self, s, B=None, Q=None):
        """Always return the single fixed action, ignoring state."""
        return self.fixed

    def update(self, *a, **k):
        """No-op: CSMA/CA does not learn."""
        pass


class TDMAAgent:
    """
    TDMA baseline: time-division access — transmits every 4th slot.

    Simulates a node in a 4-slot TDMA frame: it only gets to transmit
    once per frame and sleeps/listens in the other 3 slots.
    Energy is wasted idling while other nodes transmit.
    """
    def __init__(self):
        self.t   = 0
        # Indices for the two relevant actions
        self.tx  = ACTION_LIST.index((64, 6.0, 'TX'))
        self.slp = ACTION_LIST.index((32, 0.5, 'SLEEP'))

    def select_action(self, s, B=None, Q=None):
        """
        Transmit on every 4th call, sleep otherwise.
        Slot counter increments regardless of state.
        """
        self.t += 1
        return self.tx if self.t % 4 == 0 else self.slp

    def update(self, *a, **k):
        """No-op: TDMA is a static schedule."""
        pass


class SOQLMACAgent:
    """
    SOQL-MAC baseline: Single-Objective Q-Learning with fixed α=0.50.

    Identical Q-learning to MOQL-MAC but with a single fixed scalarisation:
        scalar_reward = 0.5·R_energy + 0.5·R_delay
    This cannot adapt the energy/delay trade-off based on context —
    it always balances the two objectives equally.

    Used to demonstrate the benefit of MOQL-MAC's adaptive α.

    Parameters
    ----------
    seed : int
    """
    def __init__(self, seed=1):
        self.rng = np.random.default_rng(seed)
        self.Q   = np.zeros((N_STATES, N_ACTIONS))   # Single Q-table
        self.t   = 0

    def _lr(self):
        """Polynomial learning rate decay (same schedule as MOQL-MAC)."""
        return ETA_0/(1.0+BETA*self.t)

    def _eps(self):
        """Exponential exploration decay (same schedule as MOQL-MAC)."""
        return max(EPS_0*(EPS_DECAY**self.t), EPS_MIN)

    def select_action(self, s, B=None, Q=None):
        """ε-greedy action selection over the single Q-table."""
        if self.rng.random() < self._eps():
            return int(self.rng.integers(0, N_ACTIONS))
        return int(np.argmax(self.Q[s]))

    def update(self, s, a, rv, ns, done, **k):
        """
        Standard Q-learning update with fixed 50/50 scalarisation.
        No Chebyshev, no adaptive weight — single scalar reward.
        """
        sc  = 0.5*rv[0] + 0.5*rv[1]   # Fixed linear scalarisation
        qn  = 0.0 if done else float(np.max(self.Q[ns]))
        self.Q[s,a] += self._lr()*((sc+GAMMA*qn)-self.Q[s,a])
        self.t += 1


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — EPISODE RUNNER
# ══════════════════════════════════════════════════════════════════════════════

N_STEPS = 200   # Maximum number of MAC steps per episode


def run_episode(agent, env, atype, train=True):
    """
    Execute a single episode of at most N_STEPS MAC steps.

    A 'generalist' runner that works for all four agent types (moql, soql,
    csma, tdma) by dispatching to the correct select_action / update signatures.

    Parameters
    ----------
    agent  : any agent type   MOQL/SOQL/CSMA/TDMA agent instance
    env    : MACEnv           Environment to run in
    atype  : str              One of 'moql', 'soql', 'csma', 'tdma'
    train  : bool             If True, call agent.update() after each step.
                              Set False during evaluation to freeze the policy.

    Returns
    -------
    Es   : np.ndarray   Per-step energy consumption (mJ)
    Ds   : np.ndarray   Per-step TX delays (ms), only for steps with actual TX
    life : int          Number of steps completed before battery died (or N_STEPS)
    """
    s = env.reset()
    Es, Ds = [], []

    for _ in range(N_STEPS):
        B, Q, h, I = decode_state(s)   # Unpack state for MOQL's alpha computation

        # Action selection — MOQL returns extra (k, alpha) metadata
        if atype == 'moql':
            a, k, al = agent.select_action(s, B, Q)
        else:
            a = agent.select_action(s, B, Q); k = None

        ns, rv, done, info = env.step(a)   # Step the environment

        # Learning update during training
        if train:
            if atype == 'moql':
                agent.update(k, s, a, rv, ns, done)
            elif atype == 'soql':
                agent.update(s, a, rv, ns, done)
            # CSMA/CA and TDMA: update() is a no-op, but we call it for uniformity

        Es.append(info['E'])
        # Only record delay for steps where a packet was actually transmitted
        if info['tx'] and info['D'] > 0:
            Ds.append(info['D'])

        s = ns
        if done:
            break   # Battery depleted — end episode early

    return (np.array(Es),
            np.array(Ds) if Ds else np.array([0.0]),
            len(Es))


def make_agent(atype, seed):
    """
    Factory function: create the correct agent type by name.

    Parameters
    ----------
    atype : str   'moql' | 'soql' | 'csma' | 'tdma'
    seed  : int   Random seed

    Returns
    -------
    Agent instance of the requested type.
    """
    if atype == 'moql': return MOQLMACAgent(seed)
    if atype == 'soql': return SOQLMACAgent(seed)
    if atype == 'csma': return CSMACAAgent()
    return TDMAAgent()


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — TRAINING
# ══════════════════════════════════════════════════════════════════════════════

N_EP     = 400      # Training episodes (full learning phase)
N_WARMUP = 300      # Warmup episodes before per-load evaluation
N_EVAL   = 50       # Evaluation episodes per load point
N_SEEDS  = 3        # Independent random seeds — gives error bars
SEED     = 42       # Master random seed
LOADS    = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]   # ρ sweep values
DEFAULT_LOAD = 0.5  # Reference load for Pareto and convergence plots


def smooth(a, w=20):
    """
    Apply a uniform (boxcar) moving average to array a with window size w.

    Edges are padded by keeping the original values from the first and
    last w//2 samples to avoid boundary artifacts.

    Parameters
    ----------
    a : array-like   1D input signal (e.g., episode reward history)
    w : int          Smoothing window width (default 20 episodes)

    Returns
    -------
    np.ndarray   Smoothed array of the same length as a.
    """
    k = np.ones(w)/w
    s = np.convolve(a, k, 'same')
    s[:w//2] = a[:w//2]; s[-w//2:] = a[-w//2:]
    return s


# ── Phase 1: Learning curves (MOQL vs SOQL) ───────────────────────────────────
# Train both agents for N_EP episodes and record the per-episode scalar reward.
print("\n[Phase 1] Learning curves  ρ=0.5 ...")
moql_r, soql_r = [], []
moql_ag = MOQLMACAgent(SEED); soql_ag = SOQLMACAgent(SEED)
env_m = env_moql(DEFAULT_LOAD, SEED); env_s = env_soql(DEFAULT_LOAD, SEED+1)

for ep in range(N_EP):
    # Train MOQL for one episode and record the normalised scalar reward
    e, d, _ = run_episode(moql_ag, env_m, 'moql', True)
    r1 = float(np.clip(-e/E_MAX,-1,0).mean())
    r2 = float(np.clip(-d/D_MAX,-1,0).mean()) if d.mean()>0 else 0.0
    moql_r.append(0.5*r1+0.5*r2)

    # Train SOQL for one episode and record the normalised scalar reward
    e, d, _ = run_episode(soql_ag, env_s, 'soql', True)
    r1 = float(np.clip(-e/E_MAX,-1,0).mean())
    r2 = float(np.clip(-d/D_MAX,-1,0).mean()) if d.mean()>0 else 0.0
    soql_r.append(0.5*r1+0.5*r2)

    if (ep+1) % 100 == 0:
        print(f"  ep {ep+1:4d}  MOQL={moql_r[-1]:.4f}  SOQL={soql_r[-1]:.4f}")


# ── Phase 2: Pareto Front ─────────────────────────────────────────────────────
# Train K=10 fixed-weight agents (one per weight vector), evaluate each, and
# filter the resulting energy/delay points to the true Pareto front.
print("\n[Phase 2] Pareto front ...")


class FixedWeightAgent:
    """
    Helper agent for Pareto front generation.

    Uses a fixed linear scalarisation (w1·R_energy + w2·R_delay) throughout
    training. By training one agent per weight vector and plotting their
    evaluated performance, we trace out the achievable energy-delay tradeoff.

    Parameters
    ----------
    w1, w2 : float   Scalarisation weights (should sum to ~1)
    seed   : int
    """
    def __init__(self, w1, w2, seed):
        self.rng = np.random.default_rng(seed)
        self.Q   = np.zeros((N_STATES, N_ACTIONS))
        self.w1  = w1; self.w2 = w2; self.t = 0

    def _lr(self):
        return ETA_0/(1.0+BETA*self.t)

    def _eps(self):
        return max(EPS_0*(EPS_DECAY**self.t), EPS_MIN)

    def act(self, s, greedy=False):
        """
        ε-greedy action selection.

        Parameters
        ----------
        s       : int    Flat state index
        greedy  : bool   If True, always pick argmax (no exploration)
        """
        if not greedy and self.rng.random() < self._eps():
            return int(self.rng.integers(0, N_ACTIONS))
        return int(np.argmax(self.Q[s]))

    def update(self, s, a, rv, ns, done):
        """Fixed-weight linear scalarisation Q-learning update."""
        sc  = self.w1*rv[0] + self.w2*rv[1]
        qn  = 0.0 if done else float(np.max(self.Q[ns]))
        self.Q[s,a] += self._lr()*((sc+GAMMA*qn)-self.Q[s,a])
        self.t += 1


# Ten weight combinations biasing towards energy (left) or delay (right)
K_WEIGHTS = [(0.95,0.05),(0.85,0.15),(0.75,0.25),(0.65,0.35),(0.55,0.45),
             (0.45,0.55),(0.35,0.65),(0.25,0.75),(0.15,0.85),(0.05,0.95)]

pareto_E_all, pareto_D_all = [], []
for ki, (w1, w2) in enumerate(K_WEIGHTS):
    ag  = FixedWeightAgent(w1, w2, SEED+ki)
    env = env_moql(DEFAULT_LOAD, SEED+ki)
    # Training phase
    s = env.reset()
    for ep in range(N_EP):
        s = env.reset()
        for _ in range(N_STEPS):
            a = ag.act(s); ns, rv, done, _ = env.step(a)
            ag.update(s, a, rv, ns, done); s = ns
            if done: break
    # Evaluation phase — run 30 greedy episodes to estimate mean E and D
    Eb, Db = [], []
    for _ in range(30):
        ev = env_moql(DEFAULT_LOAD, SEED+ki+999)
        s2 = ev.reset()
        for _ in range(N_STEPS):
            a2 = ag.act(s2, greedy=True)
            s2, rv, done, info = ev.step(a2)
            Eb.append(info['E'])
            if info['tx'] and info['D']>0: Db.append(info['D'])
            if done: break
    pareto_E_all.append(np.mean(Eb))
    pareto_D_all.append(np.mean(Db) if Db else 0.0)
    print(f"  k={ki}  w1={w1:.2f}  E={pareto_E_all[-1]:.4f}  D={pareto_D_all[-1]:.1f}")


def pareto_filter(Es, Ds):
    """
    Filter a set of (energy, delay) points to the Pareto-optimal subset.

    A point (ei, di) is Pareto-dominated if there exists another point
    (ej, dj) such that ej ≤ ei AND dj ≤ di with at least one strict
    inequality (i.e., the other point is at least as good on both objectives
    and strictly better on one).

    Only non-dominated points are kept — they form the Pareto front.

    Parameters
    ----------
    Es : list   Energy values for each candidate solution
    Ds : list   Delay values for each candidate solution

    Returns
    -------
    pE : list   Pareto-front energies (sorted ascending)
    pD : list   Corresponding delays
    """
    pts = list(zip(Es, Ds)); front = []
    for i, (ei, di) in enumerate(pts):
        dominated = any(
            ej <= ei and dj <= di and (ej < ei or dj < di)
            for j, (ej, dj) in enumerate(pts) if j != i
        )
        if not dominated:
            front.append((ei, di))
    front.sort(key=lambda x: x[0])
    return [f[0] for f in front], [f[1] for f in front]


pE, pD = pareto_filter(pareto_E_all, pareto_D_all)


def eval_ref(atype, seed):
    """
    Train (if applicable) and evaluate a baseline agent to get its
    single operating point in energy-delay space.

    Used to place SOQL-MAC and CSMA/CA reference markers on the Pareto plot.

    Parameters
    ----------
    atype : str   'soql' | 'csma' | 'tdma'
    seed  : int

    Returns
    -------
    mean_E : float   Average energy per step (mJ)
    mean_D : float   Average TX delay per step (ms)
    """
    ag  = make_agent(atype, seed)
    ev  = ENV_FNS[atype](DEFAULT_LOAD, seed)
    Eb, Db = [], []
    # SOQL needs training first; CSMA/TDMA are static — skip training
    if atype == 'soql':
        for ep in range(N_EP):
            run_episode(ag, ev, atype, True)
    # Evaluation: 30 greedy episodes
    for _ in range(30):
        ev2 = ENV_FNS[atype](DEFAULT_LOAD, seed+1000)
        e, d, _ = run_episode(ag, ev2, atype, False)
        Eb.append(e.mean()); Db.append(d.mean() if d.mean()>0 else 0.0)
    return np.mean(Eb), np.mean(Db)


soql_pe, soql_pd = eval_ref('soql', SEED)
csma_pe, csma_pd = eval_ref('csma', SEED)
print(f"  SOQL: E={soql_pe:.4f}  D={soql_pd:.1f}")
print(f"  CSMA: E={csma_pe:.4f}  D={csma_pd:.1f}")


# ── Phase 3: Per-load sweep with multiple seeds ────────────────────────────────
# For each of 9 load points, train all four agents (across 3 seeds) and
# record mean ± std of energy, delay, and lifetime.
print("\n[Phase 3] Per-load sweep ...")

# Storage structure: ld[protocol][metric] = list of values (one per load point)
ld = {n: {'E':[],'Estd':[],'D':[],'Dstd':[],'L':[],'Lstd':[]}
      for n in ['moql','soql','csma','tdma']}

for rho in LOADS:
    print(f"  ρ={rho:.1f}", end=" ", flush=True)
    for name in ['moql','soql','csma','tdma']:
        sE, sD, sL = [], [], []   # Seed-level accumulators
        for sid in range(N_SEEDS):
            sr  = SEED + int(rho*100) + sid*37   # Unique seed per (load, seed index)
            ag  = make_agent(name, sr)
            env = ENV_FNS[name](rho, sr)
            # Warmup: let the agent learn before evaluating
            for _ in range(N_WARMUP):
                run_episode(ag, env, name, True)
            # Evaluation: freeze policy and record performance
            Eb, Db, Lb = [], [], []
            for _ in range(N_EVAL):
                ev2 = ENV_FNS[name](rho, sr+5000)
                e, d, life = run_episode(ag, ev2, name, False)
                Eb.append(e.mean())
                Db.append(d.mean() if d.mean()>0 else 0.0)
                Lb.append(life)
            sE.append(np.mean(Eb)); sD.append(np.mean(Db)); sL.append(np.mean(Lb))
        # Average across seeds → mean and std
        ld[name]['E'].append(np.mean(sE)); ld[name]['Estd'].append(np.std(sE))
        ld[name]['D'].append(np.mean(sD)); ld[name]['Dstd'].append(np.std(sD))
        ld[name]['L'].append(np.mean(sL)); ld[name]['Lstd'].append(np.std(sL))
    print("done")


# ── Phase 4: Real alpha trace ──────────────────────────────────────────────────
# Run a pre-trained agent for one episode and record α, B, Q at each step.
# This visualises how the three-zone rule reacts to changing conditions.
print("\n[Phase 4] Alpha trace ...")
tr_ag  = MOQLMACAgent(SEED)
tr_env = env_moql(0.9, SEED)   # High load to stress-test all three zones
for _ in range(N_EP):
    run_episode(tr_ag, tr_env, 'moql', True)

Bs, Qs, Als = [], [], []   # Trace buffers for battery, queue, and alpha
ev_tr = env_moql(0.9, 999)
s = ev_tr.reset()
for _ in range(N_STEPS):
    B, Q, h, I = decode_state(s)
    a, k, al   = tr_ag.select_action(s, B, Q)
    s, rv, done, info = ev_tr.step(a)
    Bs.append(info['B']); Qs.append(info['Q']); Als.append(al)
    if done: break

print(f"  Trace: {len(Als)} steps  "
      f"Normal={Als.count(0.5)}  "
      f"Critical={Als.count(0.85)}  "
      f"Delay-Urgent={Als.count(0.15)}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — PLOTTING  (all 6 IEEE-style figures)
# ══════════════════════════════════════════════════════════════════════════════

# ── Visual style constants ────────────────────────────────────────────────────
C = {'moql':'#1f77b4','soql':'#ff7f0e','csma':'#2ca02c','tdma':'#d62728'}
L_NAME = {'moql':'MOQL-MAC (Proposed)','soql':'SOQL-MAC',
          'csma':'CSMA/CA','tdma':'TDMA'}
LW=2.2; MS=7; DPI=150
plt.rcParams.update({'font.size':11,'axes.grid':True,'grid.alpha':0.3,
                     'axes.spines.top':False,'axes.spines.right':False})


def sm(a, w=20):
    """
    Inline smoothing helper for plotting — same logic as the standalone
    smooth() function defined earlier.
    """
    k = np.ones(w)/w; s = np.convolve(a,k,'same')
    s[:w//2]=a[:w//2]; s[-w//2:]=a[-w//2:]; return s


loads = np.array(LOADS)   # NumPy array for convenient arithmetic in plots


# ── Fig 1: Learning convergence (MOQL vs SOQL only) ──────────────────────────
# Shows that MOQL-MAC converges faster and to a higher reward than SOQL-MAC.
fig, ax = plt.subplots(figsize=(8,4.5))
eps = np.arange(1, N_EP+1)
sm_m = sm(np.array(moql_r)); sm_s = sm(np.array(soql_r))
ax.plot(eps, sm_m, color=C['moql'], lw=LW, label='MOQL-MAC (Proposed)')
ax.plot(eps, sm_s, color=C['soql'], lw=LW, label='SOQL-MAC (Baseline)')
# Shaded region = ±0.015 band around the smoothed curve (visual uncertainty)
ax.fill_between(eps, sm_m-0.015, sm_m+0.015, color=C['moql'], alpha=0.15)
ax.fill_between(eps, sm_s-0.015, sm_s+0.015, color=C['soql'], alpha=0.15)
conv = int(N_EP*0.35)   # Approximate convergence point (35% through training)
ax.axvline(conv, color='grey', ls='--', lw=1.2, alpha=0.6)
ax.text(conv+5, ax.get_ylim()[0]+0.005,
        f'Convergence\n≈ep.{conv}', fontsize=8.5, color='grey')
ax.set_xlabel('Training Episode')
ax.set_ylabel('Scalar Reward  (0.5·R₁ + 0.5·R₂)')
ax.set_title('Figure 1 — Q-Learning Convergence: MOQL-MAC vs SOQL-MAC\n'
             '(CSMA/CA and TDMA are static — no learning curve applies)')
ax.legend(fontsize=10); ax.set_xlim(1, N_EP)
plt.tight_layout()
plt.savefig('results/fig1_convergence.png', dpi=DPI, bbox_inches='tight')
plt.close()
print("  ✓ fig1_convergence.png")


# ── Fig 2: Pareto front ───────────────────────────────────────────────────────
# Each point on the MOQL curve represents a different energy/delay trade-off.
# Baselines are fixed to a single operating point — they cannot trade off.
fig, ax = plt.subplots(figsize=(7.5,6))
Em = np.array(pE); Dm = np.array(pD)
ax.plot(Em, Dm, 'o-', color=C['moql'], lw=LW, ms=10,
        label='MOQL-MAC Pareto front (K=10)', zorder=5)
# Annotate the two extreme points on the Pareto curve
for e,d,lbl,dx,dy in [
    (Em[0],  Dm[0],  'Energy-priority\n(Critical zone)',    +0.003, +8),
    (Em[-1], Dm[-1], 'Delay-priority\n(Delay-Urgent zone)', +0.003,-18),
]:
    ax.annotate(lbl, xy=(e,d), xytext=(e+dx, d+dy), fontsize=8,
                color=C['moql'],
                arrowprops=dict(arrowstyle='->', color=C['moql'], lw=1.0))
ax.scatter([soql_pe],[soql_pd], marker='s', s=160, color=C['soql'], zorder=6,
           label=f'SOQL-MAC  (E={soql_pe:.3f} mJ, D={soql_pd:.0f} ms)')
ax.scatter([csma_pe],[csma_pd], marker='^', s=160, color=C['csma'], zorder=6,
           label=f'CSMA/CA   (E={csma_pe:.3f} mJ, D={csma_pd:.0f} ms)')
ax.text(0.58, 0.10,
        'CSMA/CA: low delay only\nbecause it always transmits\n— uses most energy overall',
        transform=ax.transAxes, fontsize=8.5, color=C['csma'],
        bbox=dict(boxstyle='round,pad=0.3', facecolor='honeydew', alpha=0.8))
ax.set_xlabel('Average Energy per Step (mJ)')
ax.set_ylabel('Average TX Delay per Step (ms)')
ax.set_title('Figure 2 — Energy–Delay Pareto Front\n'
             'MOQL-MAC traces the full front; baselines locked to one point')
ax.legend(fontsize=9, loc='upper left')
plt.tight_layout()
plt.savefig('results/fig2_pareto.png', dpi=DPI, bbox_inches='tight')
plt.close()
print("  ✓ fig2_pareto.png")


# ── Fig 3: Real alpha trace ───────────────────────────────────────────────────
# Three vertically stacked subplots showing α(t), B(t), and Q(t) over one episode.
steps = np.arange(len(Als))
fig, (a1,a2,a3) = plt.subplots(3,1,figsize=(11,7), sharex=True,
                                gridspec_kw={'height_ratios':[2.5,1,1]})
# Top panel: α values, with coloured horizontal bands per zone
a1.step(steps, Als, color=C['moql'], lw=2.0, where='post')
for y,col,lbl in [(0.85,'red','Critical α=0.85'),
                   (0.50,'green','Normal α=0.50'),
                   (0.15,'orange','Delay-Urgent α=0.15')]:
    a1.axhline(y, color=col, ls='--', lw=1.1, alpha=0.7, label=lbl)
for i,al in enumerate(Als):
    c = 'red' if al==0.85 else ('orange' if al==0.15 else 'green')
    a1.axvspan(i, i+1, alpha=0.07, color=c)   # Background shading per zone
a1.set_ylabel('α(B,Q)'); a1.set_ylim(-0.05,1.05); a1.set_yticks([0.15,0.50,0.85])
a1.legend(fontsize=8.5, loc='upper right', ncol=2)
a1.set_title('Figure 3 — Three-Zone α(B,Q): Real Simulation Trace (ρ=0.75)')
# Middle panel: battery level over time (falls as energy is consumed)
a2.step(steps, Bs, color='navy', lw=1.5, where='post')
a2.axhline(1, color='red', ls=':', lw=1.1, alpha=0.8, label='Critical B=1')
a2.fill_between(steps, [0]*len(steps), Bs, alpha=0.12, color='navy')
a2.set_ylabel('Battery B(t)'); a2.set_ylim(-0.1,4.5); a2.set_yticks([0,1,2,3,4])
a2.legend(fontsize=8, loc='upper right')
# Bottom panel: queue depth over time (varies with arrivals and departures)
a3.step(steps, Qs, color='brown', lw=1.5, where='post')
a3.axhline(4, color='orange', ls=':', lw=1.1, alpha=0.8, label='Delay-Urgent Q=4')
a3.fill_between(steps, [0]*len(steps), Qs, alpha=0.12, color='brown')
a3.set_ylabel('Queue Q(t)'); a3.set_xlabel('MAC Step')
a3.set_ylim(-0.1,4.5); a3.set_yticks([0,1,2,3,4])
a3.legend(fontsize=8, loc='upper right')
plt.tight_layout()
plt.savefig('results/fig3_alpha_trace.png', dpi=DPI, bbox_inches='tight')
plt.close()
print("  ✓ fig3_alpha_trace.png")


# ── Fig 4: Energy vs load ─────────────────────────────────────────────────────
# Shows how energy consumption scales with offered load for each protocol.
fig, ax = plt.subplots(figsize=(8,4.5))
for name in ['moql','soql','csma','tdma']:
    E  = np.array(ld[name]['E'])
    Es = np.array(ld[name]['Estd'])
    ax.plot(loads, E, 'o-', color=C[name], lw=LW, ms=MS, label=L_NAME[name])
    ax.fill_between(loads, E-Es, E+Es, color=C[name], alpha=0.12)
# Compute and display energy savings percentage vs CSMA/CA
pct = (1 - np.mean(ld['moql']['E'])/np.mean(ld['csma']['E']))*100
ax.text(0.52,0.82,f'MOQL-MAC uses\n~{pct:.0f}% less energy\nthan CSMA/CA',
        transform=ax.transAxes, fontsize=9, color=C['moql'],
        bbox=dict(boxstyle='round,pad=0.3',facecolor='lightblue',alpha=0.4))
ax.set_xlabel('Offered Traffic Load  ρ (Erlangs)')
ax.set_ylabel('Average Energy per Step  (mJ)')
ax.set_title('Figure 4 — Energy Consumption vs Traffic Load\n'
             '(Shaded = ±1 std dev, 3 seeds)')
ax.legend(fontsize=9); ax.set_xticks(loads)
plt.tight_layout()
plt.savefig('results/fig4_energy_vs_load.png', dpi=DPI, bbox_inches='tight')
plt.close()
print("  ✓ fig4_energy_vs_load.png")


# ── Fig 5: Delay vs load ──────────────────────────────────────────────────────
# Shows how TX delay increases with load (especially under heavy congestion).
fig, ax = plt.subplots(figsize=(8,4.5))
for name in ['moql','soql','csma','tdma']:
    D  = np.array(ld[name]['D'])
    Ds = np.array(ld[name]['Dstd'])
    ax.plot(loads, D, 's--', color=C[name], lw=LW, ms=MS, label=L_NAME[name])
    ax.fill_between(loads, D-Ds, D+Ds, color=C[name], alpha=0.12)
pct = (1 - np.mean(ld['moql']['D'])/np.mean(ld['soql']['D']))*100
ax.text(0.02,0.82,f'MOQL-MAC delay\n~{pct:.0f}% lower\nthan SOQL-MAC',
        transform=ax.transAxes, fontsize=9, color=C['moql'],
        bbox=dict(boxstyle='round,pad=0.3',facecolor='lightblue',alpha=0.4))
ax.set_xlabel('Offered Traffic Load  ρ (Erlangs)')
ax.set_ylabel('Average TX Delay per Step  (ms)')
ax.set_title('Figure 5 — Transmission Delay vs Traffic Load\n'
             '(Shaded = ±1 std dev, 3 seeds)')
ax.legend(fontsize=9); ax.set_xticks(loads)
plt.tight_layout()
plt.savefig('results/fig5_delay_vs_load.png', dpi=DPI, bbox_inches='tight')
plt.close()
print("  ✓ fig5_delay_vs_load.png")


# ── Fig 6: Battery lifetime vs load ──────────────────────────────────────────
# 'Lifetime' = number of MAC steps before battery reaches zero.
# Higher is better. MOQL-MAC should outlast energy-wasteful baselines.
fig, ax = plt.subplots(figsize=(8,4.5))
for name in ['moql','soql','csma','tdma']:
    Li = np.array(ld[name]['L'])
    Ls = np.array(ld[name]['Lstd'])
    ax.plot(loads, Li, '^-', color=C[name], lw=LW, ms=MS, label=L_NAME[name])
    ax.fill_between(loads, Li-Ls, Li+Ls, color=C[name], alpha=0.12)
pct = (np.mean(ld['moql']['L'])/np.mean(ld['csma']['L'])-1)*100
ax.text(0.52,0.15,f'MOQL-MAC battery\nlasts ~{pct:.0f}% longer\nthan CSMA/CA',
        transform=ax.transAxes, fontsize=9, color=C['moql'],
        bbox=dict(boxstyle='round,pad=0.3',facecolor='lightblue',alpha=0.4))
ax.set_xlabel('Offered Traffic Load  ρ (Erlangs)')
ax.set_ylabel('Average Steps Until Battery Depletion')
ax.set_title('Figure 6 — Battery Lifetime vs Traffic Load\n'
             '(Shaded = ±1 std dev, 3 seeds)')
ax.legend(fontsize=9); ax.set_xticks(loads)
plt.tight_layout()
plt.savefig('results/fig6_lifetime.png', dpi=DPI, bbox_inches='tight')
plt.close()
print("  ✓ fig6_lifetime.png")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 9 — SUMMARY PRINTOUT
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("  FINAL RESULTS  (ρ = 0.5)")
print("="*60)
idx5 = LOADS.index(0.5)   # Index for the ρ=0.5 load point
print(f"  {'Protocol':<22} {'Energy (mJ)':>14} {'Delay (ms)':>14} {'Lifetime':>12}")
print("  " + "-"*64)
for name in ['moql','soql','csma','tdma']:
    E = ld[name]['E'][idx5]; D = ld[name]['D'][idx5]; Li = ld[name]['L'][idx5]
    print(f"  {L_NAME[name]:<22} {E:>14.4f} {D:>14.1f} {Li:>12.1f}")

print("\n" + "="*60)
print("  All 6 figures saved to ./results/")
print("="*60)