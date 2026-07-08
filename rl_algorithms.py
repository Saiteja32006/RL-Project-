"""
rl_algorithms.py
================
Assignment 2 — Model-Free Prediction & Control
Robot Vacuum RL Environment + All 6 Required Algorithms

Algorithms : Monte Carlo | TD(0) | TD(lambda) | GLIE | SARSA | SARSA(lambda)
Author     : Sai Teja Ala | S20230010011 | IIIT Sri City

Usage (import in GUI):
    from rl_algorithms import RobotVacuumEnv, AGENTS, get_q, run_episode

Standalone (train + plot learning curves):
    python rl_algorithms.py
"""

import numpy as np
import random

# ══════════════════════════════════════════════════════════════════
#  ENVIRONMENT  (Assignment 1 Robot Vacuum, extended for Assign 2)
#  State  : (row, col, frozenset_of_remaining_dirt)
#  Actions: 0=UP  1=DOWN  2=LEFT  3=RIGHT  4=CLEAN
#  Rewards: +10 clean dirt | -1 move | -5 hit wall
#           +50 all dirt done | -2 useless clean
# ══════════════════════════════════════════════════════════════════

DIRT_POSITIONS = [(0, 2), (1, 4), (3, 1), (4, 3)]
MAX_STEPS_PER_EPISODE = 1500   # safety cap prevents infinite loops


class RobotVacuumEnv:
    N_ACTIONS = 5
    ACT_ARROW = {0: "^", 1: "v", 2: "<", 3: ">", 4: "o"}
    ACT_NAME  = {0: "Up", 1: "Down", 2: "Left", 3: "Right", 4: "Clean"}

    def __init__(self, size=5):
        self.size          = size
        self.start         = (0, 0)
        self._initial_dirt = set(DIRT_POSITIONS)

    def reset(self):
        self.pos  = self.start
        self.dirt = set(self._initial_dirt)
        return self._obs()

    def _obs(self):
        return (self.pos[0], self.pos[1], frozenset(self.dirt))

    def step(self, action):
        x, y = self.pos
        prev  = (x, y)
        if   action == 0: x = max(x - 1, 0)
        elif action == 1: x = min(x + 1, self.size - 1)
        elif action == 2: y = max(y - 1, 0)
        elif action == 3: y = min(y + 1, self.size - 1)

        hit_wall        = (action in range(4)) and ((x, y) == prev)
        self.pos        = (x, y)
        reward, cleaned = -1, False

        if hit_wall:
            reward = -5
        elif action == 4:
            if self.pos in self.dirt:
                self.dirt.discard(self.pos)
                reward, cleaned = 10, True
            else:
                reward = -2

        done = (len(self.dirt) == 0)
        if done:
            reward += 50
        return self._obs(), reward, done, cleaned


# ══════════════════════════════════════════════════════════════════
#  SHARED HELPERS  (reused by every algorithm and the GUI)
# ══════════════════════════════════════════════════════════════════

def get_q(Q, state, action):
    """Q-value lookup; defaults to 0.0 for unseen (state, action)."""
    return Q.get((state, action), 0.0)


def eps_greedy(Q, state, epsilon, n=5):
    """Epsilon-greedy action selection over n actions."""
    if random.random() < epsilon:
        return random.randint(0, n - 1)
    return int(np.argmax([get_q(Q, state, a) for a in range(n)]))


def run_episode(agent, env):
    """
    Run one complete episode. Shared by GUI and standalone training.
    Returns (total_reward, steps_taken).
    MAX_STEPS_PER_EPISODE cap prevents infinite loops with untrained agents.
    """
    obs   = env.reset()
    agent.reset_episode()
    total, steps = 0, 0

    while steps < MAX_STEPS_PER_EPISODE:
        action                    = agent.choose(obs)
        next_obs, reward, done, _ = env.step(action)
        agent.update(obs, action, reward, next_obs, done)
        obs    = next_obs
        total += reward
        steps += 1
        if done:
            break

    agent.on_episode_end()
    return total, steps


# ══════════════════════════════════════════════════════════════════
#  BASE AGENT  — shared state and interface for all 6 algorithms
# ══════════════════════════════════════════════════════════════════

class BaseAgent:
    name    = "Base"
    alpha   = 0.1   # learning rate
    gamma   = 0.9   # discount factor
    epsilon = 0.1   # exploration rate  (GLIE overrides this per episode)
    lmbda   = 0.8   # trace decay       (TD-lambda / SARSA-lambda only)

    def __init__(self):
        self.Q       = {}   # action-value table  {(state, action): float}
        self.episode = 0    # episode counter used by GLIE for epsilon decay
        self.reset_episode()

    def reset_episode(self):
        """Override to initialise episode-level buffers / traces."""
        pass

    def choose(self, state):
        return eps_greedy(self.Q, state, self.epsilon)

    def update(self, state, action, reward, next_state, done):
        raise NotImplementedError

    def on_episode_end(self):
        self.episode += 1


# ══════════════════════════════════════════════════════════════════
#  1. MONTE CARLO  (first-visit MC prediction + control)
#     Update: end of episode | Bias: zero | Variance: high
# ══════════════════════════════════════════════════════════════════

class MonteCarloAgent(BaseAgent):
    name = "Monte Carlo"

    def __init__(self):
        super().__init__()
        self.returns = {}   # {(s,a): list of observed returns G}
        self._buf    = []   # episode buffer: [(state, action, reward), ...]

    def reset_episode(self):
        self._buf = []

    def update(self, state, action, reward, next_state, done):
        self._buf.append((state, action, reward))   # buffer only; Q updated at end

    def on_episode_end(self):
        G, visited = 0.0, set()
        for s, a, r in reversed(self._buf):         # backward pass
            G = r + self.gamma * G
            if (s, a) not in visited:               # first-visit condition
                visited.add((s, a))
                self.returns.setdefault((s, a), []).append(G)
                self.Q[(s, a)] = float(np.mean(self.returns[(s, a)]))
        self._buf = []
        super().on_episode_end()


# ══════════════════════════════════════════════════════════════════
#  2. TD(0)  (one-step temporal-difference prediction)
#     Update: every step | Bias: some | Variance: medium
# ══════════════════════════════════════════════════════════════════

class TD0Agent(BaseAgent):
    name = "TD(0)"

    def __init__(self):
        super().__init__()
        self.V = {}   # state-value table for prediction

    def _v(self, s):
        return self.V.get(s, 0.0)

    def update(self, state, action, reward, next_state, done):
        g = 1 - int(done)
        # V prediction: V(s) <- V(s) + alpha * [r + gamma*V(s') - V(s)]
        self.V[state] = self._v(state) + self.alpha * (
            reward + self.gamma * self._v(next_state) * g - self._v(state))
        # Q control via SARSA-style one-step update
        na  = eps_greedy(self.Q, next_state, self.epsilon)
        td  = reward + self.gamma * get_q(self.Q, next_state, na) * g \
              - get_q(self.Q, state, action)
        self.Q[(state, action)] = get_q(self.Q, state, action) + self.alpha * td


# ══════════════════════════════════════════════════════════════════
#  3. TD(lambda)  (eligibility traces — backward view)
#     lambda=0 => TD(0)  |  lambda=1 => MC
#     Update: every step | Bias: partial | Variance: medium-low
# ══════════════════════════════════════════════════════════════════

class TDLambdaAgent(BaseAgent):
    name = "TD(lambda)"

    def __init__(self):
        self.V = {}
        super().__init__()

    def reset_episode(self):
        self.E_v = {}   # eligibility traces for V(s)
        self.E_q = {}   # eligibility traces for Q(s,a)

    def _v(self, s):
        return self.V.get(s, 0.0)

    def _decay_all(self, traces):
        """Multiply every trace by gamma*lambda (called after each step)."""
        factor = self.gamma * self.lmbda
        for k in list(traces):
            traces[k] *= factor

    def update(self, state, action, reward, next_state, done):
        g = 1 - int(done)

        # --- V prediction with eligibility traces ---
        dv = reward + self.gamma * self._v(next_state) * g - self._v(state)
        self.E_v[state] = self.E_v.get(state, 0.0) + 1.0
        for s in list(self.E_v):
            self.V[s] = self._v(s) + self.alpha * dv * self.E_v[s]
        self._decay_all(self.E_v)

        # --- Q control with eligibility traces ---
        na  = eps_greedy(self.Q, next_state, self.epsilon)
        dq  = reward + self.gamma * get_q(self.Q, next_state, na) * g \
              - get_q(self.Q, state, action)
        self.E_q[(state, action)] = self.E_q.get((state, action), 0.0) + 1.0
        for k in list(self.E_q):
            self.Q[k] = get_q(self.Q, k[0], k[1]) + self.alpha * dq * self.E_q[k]
        self._decay_all(self.E_q)


# ══════════════════════════════════════════════════════════════════
#  4. GLIE  (Greedy in the Limit with Infinite Exploration)
#     epsilon_k = 1/k  — two GLIE conditions guarantee convergence to Q*:
#       (1) every (s,a) visited infinitely often  (epsilon > 0 always)
#       (2) policy becomes greedy in the limit     (epsilon_k -> 0)
# ══════════════════════════════════════════════════════════════════

class GLIEAgent(BaseAgent):
    name = "GLIE"

    def __init__(self):
        super().__init__()
        self.returns = {}
        self._buf    = []

    def reset_episode(self):
        self._buf = []

    def choose(self, state):
        # epsilon decays as 1/k — the defining GLIE property
        return eps_greedy(self.Q, state, 1.0 / (self.episode + 1))

    def current_epsilon(self):
        return 1.0 / (self.episode + 1)

    def update(self, state, action, reward, next_state, done):
        self._buf.append((state, action, reward))

    def on_episode_end(self):
        # First-visit MC update (identical to MonteCarloAgent)
        # GLIE convergence guarantee comes solely from the epsilon schedule
        G, visited = 0.0, set()
        for s, a, r in reversed(self._buf):
            G = r + self.gamma * G
            if (s, a) not in visited:
                visited.add((s, a))
                self.returns.setdefault((s, a), []).append(G)
                self.Q[(s, a)] = float(np.mean(self.returns[(s, a)]))
        self._buf = []
        super().on_episode_end()


# ══════════════════════════════════════════════════════════════════
#  5. SARSA  (on-policy TD control)
#     Q(S,A) <- Q(S,A) + alpha * [R + gamma*Q(S',A') - Q(S,A)]
#     A' chosen by the SAME epsilon-greedy policy (on-policy)
# ══════════════════════════════════════════════════════════════════

class SARSAAgent(BaseAgent):
    name = "SARSA"

    def update(self, state, action, reward, next_state, done):
        na  = eps_greedy(self.Q, next_state, self.epsilon)
        td  = reward + self.gamma * get_q(self.Q, next_state, na) * (1 - int(done)) \
              - get_q(self.Q, state, action)
        self.Q[(state, action)] = get_q(self.Q, state, action) + self.alpha * td


# ══════════════════════════════════════════════════════════════════
#  6. SARSA(lambda)  (on-policy TD control + eligibility traces)
#     lambda=0 => SARSA  |  lambda=1 => MC SARSA
#     Fastest convergence: traces propagate credit across full trajectory
# ══════════════════════════════════════════════════════════════════

class SARSALambdaAgent(BaseAgent):
    name = "SARSA(lambda)"

    def reset_episode(self):
        self.E = {}   # eligibility traces on Q(s,a)

    def update(self, state, action, reward, next_state, done):
        na    = eps_greedy(self.Q, next_state, self.epsilon)
        delta = reward + self.gamma * get_q(self.Q, next_state, na) * (1 - int(done)) \
                - get_q(self.Q, state, action)
        self.E[(state, action)] = self.E.get((state, action), 0.0) + 1.0
        for k in list(self.E):
            self.Q[k]  = get_q(self.Q, k[0], k[1]) + self.alpha * delta * self.E[k]
            self.E[k] *= self.gamma * self.lmbda


# ══════════════════════════════════════════════════════════════════
#  AGENT REGISTRY  (matches assignment requirement order)
# ══════════════════════════════════════════════════════════════════

AGENTS = [
    MonteCarloAgent,
    TD0Agent,
    TDLambdaAgent,
    GLIEAgent,
    SARSAAgent,
    SARSALambdaAgent,
]


# ══════════════════════════════════════════════════════════════════
#  STANDALONE: python rl_algorithms.py  =>  trains all + plots
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    env      = RobotVacuumEnv()
    EPISODES = 500
    results  = {}
    COLORS   = {
        "Monte Carlo":   "#ff6b6b",
        "TD(0)":         "#ffd93d",
        "TD(lambda)":    "#74b9ff",
        "GLIE":          "#55efc4",
        "SARSA":         "#a29bfe",
        "SARSA(lambda)": "#fd79a8",
    }

    for AgentCls in AGENTS:
        agent   = AgentCls()
        rewards = []
        print(f"Training {agent.name:20s}...", end=" ", flush=True)
        for _ in range(EPISODES):
            total, _ = run_episode(agent, env)
            rewards.append(total)
        results[agent.name] = rewards
        print(f"last-50 avg = {np.mean(rewards[-50:]):+.1f}")

    plt.figure(figsize=(11, 6))
    plt.style.use("dark_background")
    for name, rews in results.items():
        plt.plot(rews, label=name, color=COLORS.get(name), alpha=0.85)
    plt.xlabel("Episodes", fontsize=12)
    plt.ylabel("Total Reward", fontsize=12)
    plt.title("Learning Curves — Robot Vacuum RL (Assignment 2)\n"
              "Sai Teja Ala | S20230010011 | IIIT Sri City", fontsize=13)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig("learning_curves_A2.png", dpi=150)
    plt.show()

    print(f"\n{'Algorithm':<22} {'Last-50 Avg':>12} {'Best Episode':>14}")
    print("-" * 50)
    for name, rews in results.items():
        print(f"{name:<22} {np.mean(rews[-50:]):>12.1f} {max(rews):>14.1f}")
    print("\nDone. Saved learning_curves_A2.png")