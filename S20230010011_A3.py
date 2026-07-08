"""
RL Comparison: Function Approximation + Policy Gradient Methods
Robot Vacuum 5x5 Environment
Algorithms:
  Function Approximation:
    1. Monte Carlo with FA (Semi-gradient MC)
    2. TD(0) with FA (Semi-gradient TD / SARSA)
    3. Least Squares TD (LSTD)
  Policy Gradient:
    4. REINFORCE
    5. Actor-Critic (with FA)
"""

import os
import numpy as np
import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════
#  COLOUR PALETTE
# ══════════════════════════════════════════════════════════════════
BG    = "#0d1b2a"
PANEL = "#112240"
CARD  = "#1a2f4a"
TEXT  = "#e6f1ff"
MUTED = "#8892b0"

ALG_COLORS = {
    "FA Monte Carlo": "#ff6b6b",
    "FA TD(0)":       "#ffd93d",
    "LSTD":           "#74b9ff",
    "REINFORCE":      "#64ffda",
    "Actor-Critic":   "#a29bfe",
}

# ══════════════════════════════════════════════════════════════════
#  ENVIRONMENT  — Robot Vacuum 5x5
# ══════════════════════════════════════════════════════════════════
DIRT_POSITIONS = [(0, 2), (1, 4), (3, 1), (4, 3)]
N_ACTIONS = 5


class RobotVacuumEnv:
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
        if   action == 0: x = max(x - 1, 0)
        elif action == 1: x = min(x + 1, self.size - 1)
        elif action == 2: y = max(y - 1, 0)
        elif action == 3: y = min(y + 1, self.size - 1)
        hit_wall = (action in (0, 1, 2, 3)) and ((x, y) == self.pos)
        self.pos = (x, y)

        reward = -1
        if hit_wall:
            reward = -5
        if action == 4 and self.pos in self.dirt:
            self.dirt.discard(self.pos)
            reward = 10
        if action == 4 and self.pos not in self._initial_dirt:
            reward = -2
        done = len(self.dirt) == 0
        if done:
            reward += 50
        return self._obs(), reward, done


# ══════════════════════════════════════════════════════════════════
#  FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════
N_DIRT        = len(DIRT_POSITIONS)
FEATURE_DIM   = 2 + N_DIRT               # [row, col, d0..d3]  (6-dim)
FEATURE_DIM_QA = FEATURE_DIM * N_ACTIONS  # 30-dim for Q(s,a)


def state_features(obs):
    """6-dim feature vector for a state observation."""
    row, col, dirt_set = obs
    phi = np.zeros(FEATURE_DIM, dtype=np.float32)
    phi[0] = row / 4.0
    phi[1] = col / 4.0
    for i, pos in enumerate(DIRT_POSITIONS):
        phi[2 + i] = 1.0 if pos in dirt_set else 0.0
    return phi


def state_action_features(obs, action):
    """30-dim feature vector for (state, action) pair."""
    row, col, dirt_set = obs
    phi = np.zeros(FEATURE_DIM_QA, dtype=np.float32)
    offset = action * FEATURE_DIM
    phi[offset]     = row / 4.0
    phi[offset + 1] = col / 4.0
    for i, pos in enumerate(DIRT_POSITIONS):
        phi[offset + 2 + i] = 1.0 if pos in dirt_set else 0.0
    return phi


def policy_features(obs):
    """Same as state_features — used for policy gradient methods."""
    return state_features(obs)


# ══════════════════════════════════════════════════════════════════
#  SHARED HELPERS
# ══════════════════════════════════════════════════════════════════
def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


def eps_greedy_fa(w, obs, epsilon):
    """epsilon-greedy using linear FA for Q(s,a)."""
    if random.random() < epsilon:
        return random.randint(0, N_ACTIONS - 1)
    q_vals = np.array([w @ state_action_features(obs, a) for a in range(N_ACTIONS)])
    return int(np.argmax(q_vals))


# ══════════════════════════════════════════════════════════════════
#  1. FUNCTION APPROXIMATION — MONTE CARLO CONTROL (Semi-gradient)
# ══════════════════════════════════════════════════════════════════
class FAMonteCarlo:
    """First-visit MC control with linear function approximation."""
    name    = "FA Monte Carlo"
    alpha   = 0.01
    gamma   = 0.99
    epsilon = 0.10

    def __init__(self):
        self.w = np.zeros(FEATURE_DIM_QA, dtype=np.float64)

    def choose(self, obs):
        return eps_greedy_fa(self.w, obs, self.epsilon)

    def run_episode(self, env):
        obs     = env.reset()
        traj    = []
        done    = False
        total_r = 0
        steps   = 0

        while not done and steps < 300:
            a = self.choose(obs)
            next_obs, r, done = env.step(a)
            traj.append((obs, a, r))
            obs      = next_obs
            total_r += r
            steps   += 1

        # Backward pass: first-visit MC update
        G = 0.0
        visited = set()
        for obs_t, a_t, r_t in reversed(traj):
            G = r_t + self.gamma * G
            key = (obs_t, a_t)
            if key not in visited:
                visited.add(key)
                phi   = state_action_features(obs_t, a_t)
                q_hat = self.w @ phi
                self.w += self.alpha * (G - q_hat) * phi

        return total_r, steps


# ══════════════════════════════════════════════════════════════════
#  2. FUNCTION APPROXIMATION — TD(0) CONTROL (Semi-gradient SARSA)
# ══════════════════════════════════════════════════════════════════
class FATDControl:
    """Semi-gradient SARSA with linear FA."""
    name    = "FA TD(0)"
    alpha   = 0.01
    gamma   = 0.99
    epsilon = 0.10

    def __init__(self):
        self.w = np.zeros(FEATURE_DIM_QA, dtype=np.float64)

    def q(self, obs, a):
        return float(self.w @ state_action_features(obs, a))

    def choose(self, obs):
        return eps_greedy_fa(self.w, obs, self.epsilon)

    def run_episode(self, env):
        obs     = env.reset()
        a       = self.choose(obs)
        done    = False
        total_r = 0
        steps   = 0

        while not done and steps < 300:
            next_obs, r, done = env.step(a)
            next_a = self.choose(next_obs)

            phi      = state_action_features(obs, a)
            phi_next = state_action_features(next_obs, next_a)
            q_cur    = self.w @ phi
            q_next   = 0.0 if done else (self.w @ phi_next)
            td_error = r + self.gamma * q_next - q_cur
            self.w  += self.alpha * td_error * phi

            obs      = next_obs
            a        = next_a
            total_r += r
            steps   += 1

        return total_r, steps


# ══════════════════════════════════════════════════════════════════
#  3. LEAST SQUARES TD  (LSTD / LSPI)
# ══════════════════════════════════════════════════════════════════
class LSTDAgent:
    """
    Least-Squares TD for policy evaluation.
    Uses epsilon-greedy policy over estimated Q; re-solves LSTD every episode
    using an experience replay buffer (batch LSTD).
    """
    name    = "LSTD"
    gamma   = 0.99
    epsilon = 0.10
    reg     = 1e-3

    def __init__(self):
        self.d   = FEATURE_DIM_QA
        self.w   = np.zeros(self.d, dtype=np.float64)
        self.buf = []

    def q(self, obs, a):
        return float(self.w @ state_action_features(obs, a))

    def choose(self, obs):
        if random.random() < self.epsilon:
            return random.randint(0, N_ACTIONS - 1)
        return int(np.argmax([self.q(obs, a) for a in range(N_ACTIONS)]))

    def _solve_lstd(self):
        n = len(self.buf)
        if n < self.d:
            return
        rows, rhs = [], []
        for phi, r, phi_next, done in self.buf:
            rows.append(phi - self.gamma * (0.0 if done else phi_next))
            rhs.append(r)
        A   = np.array(rows, dtype=np.float64)
        b   = np.array(rhs,  dtype=np.float64)
        ATA = A.T @ A + self.reg * np.eye(self.d)
        ATb = A.T @ b
        try:
            self.w = np.linalg.solve(ATA, ATb)
        except np.linalg.LinAlgError:
            self.w, _, _, _ = np.linalg.lstsq(ATA, ATb, rcond=None)

    def run_episode(self, env):
        obs     = env.reset()
        done    = False
        total_r = 0
        steps   = 0

        while not done and steps < 300:
            a                  = self.choose(obs)
            next_obs, r, done  = env.step(a)
            phi                = state_action_features(obs, a)
            next_a             = self.choose(next_obs)
            phi_next           = state_action_features(next_obs, next_a)
            self.buf.append((phi.copy(), r, phi_next.copy(), done))
            obs      = next_obs
            total_r += r
            steps   += 1

        if len(self.buf) > 5000:
            self.buf = self.buf[-5000:]
        self._solve_lstd()
        return total_r, steps


# ══════════════════════════════════════════════════════════════════
#  4. REINFORCE  (Monte Carlo Policy Gradient)
# ══════════════════════════════════════════════════════════════════
class REINFORCE:
    """Vanilla REINFORCE with linear softmax policy."""
    name  = "REINFORCE"
    alpha = 0.005
    gamma = 0.99

    def __init__(self):
        self.theta = np.zeros((N_ACTIONS, FEATURE_DIM), dtype=np.float64)

    def action_probs(self, obs):
        phi    = policy_features(obs)
        logits = self.theta @ phi
        return softmax(logits)

    def choose(self, obs):
        probs = self.action_probs(obs)
        return int(np.random.choice(N_ACTIONS, p=probs))

    def run_episode(self, env):
        obs     = env.reset()
        traj    = []
        done    = False
        total_r = 0
        steps   = 0

        while not done and steps < 300:
            probs = self.action_probs(obs)
            a     = int(np.random.choice(N_ACTIONS, p=probs))
            next_obs, r, done = env.step(a)
            traj.append((obs, a, r, probs))
            obs      = next_obs
            total_r += r
            steps   += 1

        G = 0.0
        returns = []
        for _, _, r, _ in reversed(traj):
            G = r + self.gamma * G
            returns.insert(0, G)

        ret_arr = np.array(returns, dtype=np.float64)
        if ret_arr.std() > 1e-8:
            ret_arr = (ret_arr - ret_arr.mean()) / (ret_arr.std() + 1e-8)

        for (obs_t, a_t, _, probs_t), G_t in zip(traj, ret_arr):
            phi = policy_features(obs_t)
            for a in range(N_ACTIONS):
                indicator = 1.0 if a == a_t else 0.0
                self.theta[a] += self.alpha * G_t * (indicator - probs_t[a]) * phi

        return total_r, steps


# ══════════════════════════════════════════════════════════════════
#  5. ACTOR-CRITIC  (with linear FA)
# ══════════════════════════════════════════════════════════════════
class ActorCritic:
    """
    One-step Actor-Critic:
      Critic: linear V(s) = w . phi(s)
      Actor:  linear softmax policy theta[a] . phi(s)
    """
    name         = "Actor-Critic"
    alpha_actor  = 0.005
    alpha_critic = 0.05
    gamma        = 0.99

    def __init__(self):
        self.theta = np.zeros((N_ACTIONS, FEATURE_DIM), dtype=np.float64)
        self.w     = np.zeros(FEATURE_DIM, dtype=np.float64)

    def v(self, obs):
        return float(self.w @ state_features(obs))

    def action_probs(self, obs):
        phi    = policy_features(obs)
        logits = self.theta @ phi
        return softmax(logits)

    def choose(self, obs):
        probs = self.action_probs(obs)
        return int(np.random.choice(N_ACTIONS, p=probs))

    def run_episode(self, env):
        obs     = env.reset()
        done    = False
        total_r = 0
        steps   = 0
        I       = 1.0

        while not done and steps < 300:
            probs = self.action_probs(obs)
            a     = int(np.random.choice(N_ACTIONS, p=probs))
            next_obs, r, done = env.step(a)

            phi      = state_features(obs)
            phi_next = state_features(next_obs)
            v_cur    = self.w @ phi
            v_next   = 0.0 if done else (self.w @ phi_next)
            delta    = r + self.gamma * v_next - v_cur

            self.w += self.alpha_critic * I * delta * phi
            for a2 in range(N_ACTIONS):
                indicator = 1.0 if a2 == a else 0.0
                self.theta[a2] += self.alpha_actor * I * delta * (indicator - probs[a2]) * phi

            I       *= self.gamma
            obs      = next_obs
            total_r += r
            steps   += 1

        return total_r, steps


# ══════════════════════════════════════════════════════════════════
#  TRAINING RUNNER
# ══════════════════════════════════════════════════════════════════
def train(agent_cls, n_episodes=500, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    env   = RobotVacuumEnv()
    agent = agent_cls()
    rewards, steps_log = [], []
    for _ in range(n_episodes):
        r, s = agent.run_episode(env)
        rewards.append(r)
        steps_log.append(s)
    return np.array(rewards), np.array(steps_log)


def smooth(arr, w=20):
    if len(arr) < w:
        return arr
    return np.convolve(arr, np.ones(w) / w, mode="valid")


# ══════════════════════════════════════════════════════════════════
#  PLOTTING
# ══════════════════════════════════════════════════════════════════
def plot_comparison(results, n_episodes=500, out_dir=None):
    if out_dir is None:
        out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "rl_comparison.png")

    agents = list(results.keys())
    colors = [ALG_COLORS[a] for a in agents]

    fig = plt.figure(figsize=(20, 14), facecolor=BG)
    fig.suptitle(
        "RL Algorithm Comparison — Robot Vacuum 5x5\n"
        "Function Approximation  &  Policy Gradient Methods",
        color=TEXT, fontsize=16, fontweight="bold", y=0.98,
        fontfamily="monospace"
    )

    gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.55, wspace=0.35,
                           left=0.06, right=0.97, top=0.92, bottom=0.06)

    # Rows 0-1: individual episode reward per algorithm
    positions = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]
    for idx, (name, (rews, _)) in enumerate(results.items()):
        row_i, col_i = positions[idx]
        ax = fig.add_subplot(gs[row_i, col_i])
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=MUTED, labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor(CARD)
        eps = np.arange(len(rews))
        ax.plot(eps, rews, color=colors[idx], alpha=0.20, linewidth=0.8)
        sm = smooth(rews, 20)
        ax.plot(np.arange(len(sm)) + 10, sm, color=colors[idx], linewidth=2.0, label="MA-20")
        ax.axhline(0, color=MUTED, linewidth=0.6, linestyle="--")
        ax.set_title(name, color=colors[idx], fontsize=10, fontfamily="monospace", fontweight="bold")
        ax.set_xlabel("Episode", color=MUTED, fontsize=7, fontfamily="monospace")
        ax.set_ylabel("Total Reward", color=MUTED, fontsize=7, fontfamily="monospace")
        ax.legend(fontsize=6, facecolor=CARD, labelcolor=MUTED, edgecolor=CARD)

    # Row 2: All algorithms reward overlay
    ax_all = fig.add_subplot(gs[2, :2])
    ax_all.set_facecolor(PANEL)
    ax_all.tick_params(colors=MUTED, labelsize=7)
    for spine in ax_all.spines.values():
        spine.set_edgecolor(CARD)
    for idx, (name, (rews, _)) in enumerate(results.items()):
        sm = smooth(rews, 20)
        ax_all.plot(np.arange(len(sm)) + 10, sm, color=colors[idx], linewidth=2.0, label=name)
    ax_all.axhline(0, color=MUTED, linewidth=0.6, linestyle="--")
    ax_all.set_title("Reward Convergence — All Algorithms", color=TEXT, fontsize=10,
                     fontfamily="monospace", fontweight="bold")
    ax_all.set_xlabel("Episode", color=MUTED, fontsize=8, fontfamily="monospace")
    ax_all.set_ylabel("Smoothed Reward (MA-20)", color=MUTED, fontsize=8, fontfamily="monospace")
    ax_all.legend(fontsize=8, facecolor=CARD, labelcolor=TEXT, edgecolor=CARD, loc="lower right")

    # Steps per episode
    ax_steps = fig.add_subplot(gs[2, 2])
    ax_steps.set_facecolor(PANEL)
    ax_steps.tick_params(colors=MUTED, labelsize=7)
    for spine in ax_steps.spines.values():
        spine.set_edgecolor(CARD)
    for idx, (name, (_, stp)) in enumerate(results.items()):
        sm = smooth(stp, 20)
        ax_steps.plot(np.arange(len(sm)) + 10, sm, color=colors[idx], linewidth=1.8, label=name)
    ax_steps.set_title("Steps per Episode", color=TEXT, fontsize=10, fontfamily="monospace", fontweight="bold")
    ax_steps.set_xlabel("Episode", color=MUTED, fontsize=8, fontfamily="monospace")
    ax_steps.set_ylabel("Steps (MA-20)", color=MUTED, fontsize=8, fontfamily="monospace")
    ax_steps.legend(fontsize=7, facecolor=CARD, labelcolor=TEXT, edgecolor=CARD)

    # Final 100-ep reward bar chart
    ax_bar = fig.add_subplot(gs[3, 0])
    ax_bar.set_facecolor(PANEL)
    ax_bar.tick_params(colors=MUTED, labelsize=7)
    for spine in ax_bar.spines.values():
        spine.set_edgecolor(CARD)
    final_means = [np.mean(results[a][0][-100:]) for a in agents]
    final_stds  = [np.std(results[a][0][-100:])  for a in agents]
    bars = ax_bar.bar(agents, final_means, color=colors, alpha=0.85, edgecolor=CARD, linewidth=0.8)
    ax_bar.errorbar(agents, final_means, yerr=final_stds, fmt="none", color=TEXT, capsize=4, linewidth=1)
    for bar, v in zip(bars, final_means):
        ax_bar.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + (2 if v >= 0 else -8),
                    f"{v:.1f}", ha="center", va="bottom",
                    color=TEXT, fontsize=7, fontfamily="monospace")
    ax_bar.set_title("Mean Reward — Last 100 Episodes", color=TEXT, fontsize=9,
                     fontfamily="monospace", fontweight="bold")
    ax_bar.set_ylabel("Reward", color=MUTED, fontsize=8, fontfamily="monospace")
    ax_bar.axhline(0, color=MUTED, linewidth=0.6, linestyle="--")
    ax_bar.set_xticklabels(agents, rotation=20, ha="right", color=MUTED,
                           fontsize=6.5, fontfamily="monospace")

    # Convergence speed
    ax_conv = fig.add_subplot(gs[3, 1])
    ax_conv.set_facecolor(PANEL)
    ax_conv.tick_params(colors=MUTED, labelsize=7)
    for spine in ax_conv.spines.values():
        spine.set_edgecolor(CARD)
    conv_eps = []
    for name in agents:
        rews = results[name][0]
        sm   = smooth(rews, 20)
        crossing = next((i for i, v in enumerate(sm) if v > 0), len(sm))
        conv_eps.append(crossing + 10)
    bars2 = ax_conv.bar(agents, conv_eps, color=colors, alpha=0.85, edgecolor=CARD, linewidth=0.8)
    for bar, v in zip(bars2, conv_eps):
        ax_conv.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                     f"ep{v}", ha="center", va="bottom",
                     color=TEXT, fontsize=7, fontfamily="monospace")
    ax_conv.set_title("Episodes to Positive Reward\n(MA-20 crosses 0)", color=TEXT, fontsize=9,
                      fontfamily="monospace", fontweight="bold")
    ax_conv.set_ylabel("Episode", color=MUTED, fontsize=8, fontfamily="monospace")
    ax_conv.set_xticklabels(agents, rotation=20, ha="right", color=MUTED,
                            fontsize=6.5, fontfamily="monospace")

    # Summary table
    ax_tbl = fig.add_subplot(gs[3, 2])
    ax_tbl.set_facecolor(PANEL)
    ax_tbl.axis("off")
    col_labels = ["Algorithm", "Avg(last 100)", "Best Ep", "Conv Ep"]
    table_data = []
    for i, name in enumerate(agents):
        rews = results[name][0]
        table_data.append([name, f"{np.mean(rews[-100:]):+.1f}",
                           f"{np.max(rews):+.1f}", f"{conv_eps[i]}"])
    tbl = ax_tbl.table(cellText=table_data, colLabels=col_labels,
                       cellLoc="center", loc="center", bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    for (row, col), cell in tbl.get_celld().items():
        cell.set_facecolor(CARD if row > 0 else PANEL)
        cell.set_edgecolor(CARD)
        if row == 0:
            cell.set_text_props(color="#ccd6f6", fontfamily="monospace",
                                fontweight="bold", fontsize=8)
        else:
            cell.set_text_props(color=colors[row - 1] if col == 0 else TEXT,
                                fontfamily="monospace", fontsize=7.5)
    ax_tbl.set_title("Summary Statistics", color=TEXT, fontsize=9,
                     fontfamily="monospace", fontweight="bold", pad=6)

    fig.text(0.5, 0.01,
             "Sai Teja Ala | S20230010011  —  "
             "FA Monte Carlo · FA TD(0) · LSTD · REINFORCE · Actor-Critic",
             ha="center", color=MUTED, fontsize=8, fontfamily="monospace")

    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"✓ Saved:  {out_path}")
    plt.close()


# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    N_EPISODES = 500
    SEED       = 42

    AGENT_CLASSES = [FAMonteCarlo, FATDControl, LSTDAgent, REINFORCE, ActorCritic]

    results = {}
    for cls in AGENT_CLASSES:
        print(f"Training {cls.name} ...", end=" ", flush=True)
        rews, stps = train(cls, n_episodes=N_EPISODES, seed=SEED)
        results[cls.name] = (rews, stps)
        print(f"done  |  mean(last100) = {np.mean(rews[-100:]):+.1f}")

    print("\nGenerating comparison plot ...")
    plot_comparison(results, n_episodes=N_EPISODES)
    print("All done!")