# Model-Free Reinforcement Learning — Robot Vacuum GridWorld

> **Course:** Reinforcement Learning | IIIT Sri City
> **Author:** Sai Teja Ala (S20230010011)

A from-scratch implementation and interactive comparison of **6 model-free RL algorithms** on a custom Robot Vacuum environment — covering both **prediction** (estimating how good a policy is) and **control** (finding the optimal policy).

---

## The Environment

A 5×5 GridWorld where a robot vacuum must locate and clean 4 dirt cells with no prior knowledge of the environment's transition dynamics or reward function.

```
┌─────────────────────────┐
│  S  .  D  .  .          │   S  = Start (0,0)
│  .  .  .  .  D          │   D  = Dirt cell
│  .  .  .  .  .          │   .  = Empty cell
│  .  D  .  .  .          │
│  .  .  .  D  .          │
└─────────────────────────┘
Dirt positions: (0,2) (1,4) (3,1) (4,3)
```

| Property | Value |
|---|---|
| State space | 25 positions × 2⁴ dirt configs = **400 states** |
| Actions | UP, DOWN, LEFT, RIGHT, CLEAN (5 total) |
| Discount γ | 0.9 |
| Episode end | All 4 dirt cells cleaned |

**Reward structure:**

| Event | Reward |
|---|---|
| Successful CLEAN | +10 |
| All dirt cleaned (bonus) | +50 |
| Movement step | −1 |
| Hit wall | −5 |
| CLEAN on empty cell | −2 |

---

## Algorithms Implemented

All 6 algorithms are implemented from scratch as tabular methods (Q-values stored in Python dictionaries).

### Prediction (estimate V(s) under a fixed policy)

| # | Algorithm | Update | Bias | Variance |
|---|---|---|---|---|
| 1 | **Monte Carlo** (First-Visit) | End of episode | Zero | High |
| 2 | **TD(0)** | Every step | Some | Medium |
| 3 | **TD(λ)** with eligibility traces | Every step | Some | Med-Low |

### Control (learn optimal policy)

| # | Algorithm | Update | Key property |
|---|---|---|---|
| 4 | **GLIE** (Monte Carlo) | End of episode | Provably converges to Q* via εₖ = 1/k |
| 5 | **SARSA** | Every step | On-policy, safe, lower variance |
| 6 | **SARSA(λ)** | Every step | Fastest convergence; traces on Q(s,a) |

---

## Key Results

**SARSA(λ) converges fastest** because eligibility traces propagate reward credit backward through the entire trajectory — critical in this environment where reward signals (+10, +50) are sparse across long action sequences.

**Monte Carlo is slowest** here: early random episodes take thousands of steps, leading to high-variance return estimates that require many episodes to stabilize.

**GLIE** trades speed for a theoretical guarantee: εₖ = 1/k satisfies the GLIE conditions (infinite exploration + greedy in the limit), ensuring convergence to the true optimal Q*.

Comparison against the Assignment 1 Dynamic Programming baseline:
- DP (Value Iteration): converged in 8 iterations, **optimal value = 60.0**, 12-step cleaning path
- Model-free RL: approaches the same optimum over hundreds–thousands of episodes, without any model

| Algorithm | Update timing | Convergence speed |
|---|---|---|
| Monte Carlo | Episode | Slow |
| TD(0) | Step | Medium |
| TD(λ) | Step | Medium-Fast |
| GLIE | Episode | Slow (proven optimal) |
| SARSA | Step | Fast |
| SARSA(λ) | Step | **Fastest** |

---

## Project Structure

```
RL-Project/
├── gridworld_vacuum_gui.py   # Main file — environment + all 6 agents + Tkinter GUI
├── requirements.txt
└── README.md
```

The environment, agents, and training loop are all in `gridworld_vacuum_gui.py`. Run with GUI for interactive comparison, or use the standalone `__main__` block for headless training.

---

## Setup & Run

```bash
# Clone
git clone https://github.com/Saiteja32006/RL-Project-.git
cd RL-Project-

# Install dependencies (miniconda recommended)
conda create -n rl-vacuum python=3.10
conda activate rl-vacuum
pip install -r requirements.txt

# Run the interactive GUI
python gridworld_vacuum_gui.py

# Or run headless (prints last-50-episode avg reward for each agent)
python -c "
from gridworld_vacuum_gui import *
env = RobotVacuumEnv()
agents = [MonteCarloAgent(), TD0Agent(), TDLambdaAgent(),
          GLIEAgent(), SARSAAgent(), SARSALambdaAgent()]
for agent in agents:
    rewards = [run_episode(agent, env)[0] for _ in range(500)]
    print(f'{agent.name:15s} | Last 50 avg: {sum(rewards[-50:])/50:.1f}')
"
```

**Dependencies:** `numpy`, `matplotlib`, `pandas`, `tkinter` (included with standard Python/miniconda)

---

## GUI Features

The Tkinter GUI provides:
- **Live GridWorld visualisation** — watch the agent navigate and clean in real time
- **Learning curve plots** — reward and steps-per-episode across training
- **Hyperparameter sliders** — adjust α (learning rate), γ (discount), ε (exploration), λ (trace decay) live
- **Side-by-side agent comparison** — run all 6 algorithms and compare convergence in one session

---

## Algorithm Equations

**Monte Carlo return:**
```
G_t = R_{t+1} + γ·R_{t+2} + γ²·R_{t+3} + ...
Q(s,a) ← average of all observed G_t for (s,a)
```

**TD(0) update:**
```
δ = R + γ·V(S') − V(S)
V(S) ← V(S) + α·δ
```

**Eligibility trace (TD(λ) / SARSA(λ)):**
```
E(s) ← γ·λ·E(s)      (decay all traces)
E(Sₜ) ← E(Sₜ) + 1    (increment current state)
V(s) ← V(s) + α·δ·E(s)   (update all states)
```

**GLIE epsilon schedule:**
```
εₖ = 1/k   (episode k)
```

**SARSA update:**
```
Q(S,A) ← Q(S,A) + α·[R + γ·Q(S',A') − Q(S,A)]
(A' is the actual next action taken, not the greedy one)
```

---

## Design Notes

- **Tabular representation:** Q-values in `dict[(state, action)] → float`; default 0.0 for unseen pairs
- **State encoding:** `(row, col, frozenset_of_remaining_dirt)` — hashable, exact
- **Softmax not needed:** all algorithms use ε-greedy; GLIE decays ε automatically
- **Scaling note:** 400 states × 5 actions = 2,000 (s,a) pairs — tabular methods work well here. Larger grids or more dirt cells would require function approximation (DQN)

---

*IIIT Sri City | Reinforcement Learning Course | 2025–26*
