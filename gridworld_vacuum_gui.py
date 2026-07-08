"""
Robot Vacuum RL — Assignment 2 (Extension of Assignment 1)
Model-Free Prediction & Control
Algorithms: Monte Carlo, TD(0), TD(λ), GLIE, SARSA, SARSA(λ)
Author: Sai Teja Ala | S20230010011 | IIIT Sri City
"""

import tkinter as tk
from tkinter import ttk
import numpy as np
import random
import threading
import time

# ══════════════════════════════════════════════════════════════════
#  COLOUR PALETTE
# ══════════════════════════════════════════════════════════════════
BG        = "#0d1b2a"
PANEL     = "#112240"
CARD      = "#1a2f4a"
BORDER    = "#1e3a5f"
ACCENT    = "#64ffda"
ACCENT2   = "#ccd6f6"
MUTED     = "#8892b0"
TEXT      = "#e6f1ff"

C_EMPTY   = "#0f2137"
C_DIRT    = "#7a4a28"
C_CLEANED = "#1a3d2b"
C_AGENT   = "#64ffda"
C_START   = "#0f3460"

ALG_COLORS = {
    "Monte Carlo": "#ff6b6b",
    "TD(0)":       "#ffd93d",
    "TD(lambda)":  "#74b9ff",
    "GLIE":        "#55efc4",
    "SARSA":       "#a29bfe",
    "SARSA(lambda)": "#fd79a8",
}

# ══════════════════════════════════════════════════════════════════
#  ENVIRONMENT  — Robot Vacuum 5x5  (Assign-1 extended for Assign-2)
#  State : (row, col, frozenset_remaining_dirt)
#  Actions: 0=UP 1=DOWN 2=LEFT 3=RIGHT 4=CLEAN
#  Rewards: +10 clean dirt | -1 move | -5 wall | +50 all done | -2 useless clean
# ══════════════════════════════════════════════════════════════════
DIRT_POSITIONS = [(0, 2), (1, 4), (3, 1), (4, 3)]

class RobotVacuumEnv:
    N_ACTIONS  = 5
    ACT_SYMBOL = {0: "up", 1: "dn", 2: "lt", 3: "rt", 4: "cl"}
    ACT_ARROW  = {0: "↑",  1: "↓",  2: "←",  3: "→",  4: "⊙"}
    ACT_NAME   = {0: "Up", 1: "Down", 2: "Left", 3: "Right", 4: "Clean"}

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
        prev = (x, y)
        if   action == 0: x = max(x - 1, 0)
        elif action == 1: x = min(x + 1, self.size - 1)
        elif action == 2: y = max(y - 1, 0)
        elif action == 3: y = min(y + 1, self.size - 1)
        hit_wall = (action in range(4)) and ((x, y) == prev)
        self.pos = (x, y)

        reward  = -1
        cleaned = False
        if hit_wall:
            reward = -5
        elif action == 4:
            if self.pos in self.dirt:
                self.dirt.discard(self.pos)
                reward  = 10
                cleaned = True
            else:
                reward = -2

        done = (len(self.dirt) == 0)
        if done:
            reward += 50
        return self._obs(), reward, done, cleaned


# ══════════════════════════════════════════════════════════════════
#  Q-TABLE HELPERS
# ══════════════════════════════════════════════════════════════════
def get_q(Q, state, action):
    return Q.get((state, action), 0.0)

def eps_greedy(Q, state, epsilon, n=5):
    if random.random() < epsilon:
        return random.randint(0, n - 1)
    return int(np.argmax([get_q(Q, state, a) for a in range(n)]))


# ══════════════════════════════════════════════════════════════════
#  BASE AGENT
# ══════════════════════════════════════════════════════════════════
class BaseAgent:
    name    = "Base"
    alpha   = 0.1
    gamma   = 0.9
    epsilon = 0.1
    lmbda   = 0.8

    def __init__(self):
        self.Q       = {}
        self.episode = 0
        self.reset_episode()

    def reset_episode(self):
        pass

    def choose(self, state):
        return eps_greedy(self.Q, state, self.epsilon)

    def update(self, state, action, reward, next_state, done):
        raise NotImplementedError

    def on_episode_end(self):
        self.episode += 1


# ══════════════════════════════════════════════════════════════════
#  1. MONTE CARLO  (first-visit every-visit MC prediction+control)
# ══════════════════════════════════════════════════════════════════
class MonteCarloAgent(BaseAgent):
    name = "Monte Carlo"

    def __init__(self):
        super().__init__()
        self.returns = {}
        self._buf    = []

    def reset_episode(self):
        self._buf = []

    def update(self, state, action, reward, next_state, done):
        self._buf.append((state, action, reward))

    def on_episode_end(self):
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
#  2. TD(0)  (one-step TD prediction)
# ══════════════════════════════════════════════════════════════════
class TD0Agent(BaseAgent):
    name = "TD(0)"

    def __init__(self):
        super().__init__()
        self.V = {}

    def _v(self, s):
        return self.V.get(s, 0.0)

    def update(self, state, action, reward, next_state, done):
        target = reward + self.gamma * self._v(next_state) * (1 - int(done))
        self.V[state] = self._v(state) + self.alpha * (target - self._v(state))
        na = eps_greedy(self.Q, next_state, self.epsilon)
        td = reward + self.gamma * get_q(self.Q, next_state, na) * (1-int(done)) \
             - get_q(self.Q, state, action)
        self.Q[(state, action)] = get_q(self.Q, state, action) + self.alpha * td


# ══════════════════════════════════════════════════════════════════
#  3. TD(lambda)  (eligibility traces, backward view)
# ══════════════════════════════════════════════════════════════════
class TDLambdaAgent(BaseAgent):
    name = "TD(lambda)"

    def __init__(self):
        self.V = {}
        super().__init__()

    def reset_episode(self):
        self.E_v = {}
        self.E_q = {}

    def _v(self, s):
        return self.V.get(s, 0.0)

    def update(self, state, action, reward, next_state, done):
        g, l = self.gamma, self.lmbda
        dv = reward + g * self._v(next_state) * (1-int(done)) - self._v(state)
        self.E_v[state] = self.E_v.get(state, 0.0) + 1.0
        for s in list(self.E_v):
            self.V[s]    = self._v(s) + self.alpha * dv * self.E_v[s]
            self.E_v[s] *= g * l
        na = eps_greedy(self.Q, next_state, self.epsilon)
        dq = reward + g * get_q(self.Q, next_state, na) * (1-int(done)) \
             - get_q(self.Q, state, action)
        self.E_q[(state, action)] = self.E_q.get((state, action), 0.0) + 1.0
        for k in list(self.E_q):
            self.Q[k]    = get_q(self.Q, k[0], k[1]) + self.alpha * dq * self.E_q[k]
            self.E_q[k] *= g * l


# ══════════════════════════════════════════════════════════════════
#  4. GLIE  (Greedy in Limit with Infinite Exploration)
#     e_k = 1/k  →  full exploration early, greedy at convergence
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
        eps = 1.0 / (self.episode + 1)
        return eps_greedy(self.Q, state, eps)

    def current_epsilon(self):
        return 1.0 / (self.episode + 1)

    def update(self, state, action, reward, next_state, done):
        self._buf.append((state, action, reward))

    def on_episode_end(self):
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
# ══════════════════════════════════════════════════════════════════
class SARSAAgent(BaseAgent):
    name = "SARSA"

    def update(self, state, action, reward, next_state, done):
        na  = eps_greedy(self.Q, next_state, self.epsilon)
        td  = reward + self.gamma * get_q(self.Q, next_state, na) * (1-int(done)) \
              - get_q(self.Q, state, action)
        self.Q[(state, action)] = get_q(self.Q, state, action) + self.alpha * td


# ══════════════════════════════════════════════════════════════════
#  6. SARSA(lambda)  (on-policy TD control with eligibility traces)
# ══════════════════════════════════════════════════════════════════
class SARSALambdaAgent(BaseAgent):
    name = "SARSA(lambda)"

    def reset_episode(self):
        self.E = {}

    def update(self, state, action, reward, next_state, done):
        na    = eps_greedy(self.Q, next_state, self.epsilon)
        delta = reward + self.gamma * get_q(self.Q, next_state, na) * (1-int(done)) \
                - get_q(self.Q, state, action)
        self.E[(state, action)] = self.E.get((state, action), 0.0) + 1.0
        for k in list(self.E):
            self.Q[k]  = get_q(self.Q, k[0], k[1]) + self.alpha * delta * self.E[k]
            self.E[k] *= self.gamma * self.lmbda


AGENTS = [MonteCarloAgent, TD0Agent, TDLambdaAgent,
          GLIEAgent, SARSAAgent, SARSALambdaAgent]


# ══════════════════════════════════════════════════════════════════
#  ALGORITHM TAB
# ══════════════════════════════════════════════════════════════════
class AlgoTab(tk.Frame):
    CELL    = 76
    PAD     = 5
    BASE_DT = 0.18   # sleep per step at 1x

    def __init__(self, master, agent_cls, speed_var, **kw):
        super().__init__(master, bg=BG, **kw)
        self.agent_cls = agent_cls
        self.agent     = agent_cls()
        self.env       = RobotVacuumEnv()
        self.color     = ALG_COLORS[self.agent.name]
        self.speed_var = speed_var

        self._obs      = self.env.reset()
        self._action   = 0
        self.episode   = 0
        self.step_n    = 0
        self.ep_reward = 0
        self.rewards_h = []
        self.steps_h   = []
        self.running   = False
        self.paused    = False
        self._stop     = False
        self._thread   = None

        self._build()
        self.after(80, self._redraw)

    # ── BUILD ────────────────────────────────────────────────────
    def _build(self):
        # left: grid
        left = tk.Frame(self, bg=BG)
        left.pack(side="left", padx=(10, 6), pady=10)

        n   = self.env.size
        csz = n * self.CELL + (n + 1) * self.PAD
        self.canvas = tk.Canvas(left, width=csz, height=csz,
                                bg=PANEL, highlightthickness=2,
                                highlightbackground=self.color)
        self.canvas.pack()

        leg = tk.Frame(left, bg=BG)
        leg.pack(fill="x", pady=(5, 0))
        for sym, col, lbl in [("■", C_AGENT, "Robot"), ("■", C_DIRT, "Dirt"),
                               ("■", C_CLEANED, "Cleaned"), ("■", C_START, "Start")]:
            tk.Label(leg, text=sym, fg=col, bg=BG, font=("Courier New", 11)).pack(side="left")
            tk.Label(leg, text=f" {lbl}  ", fg=MUTED, bg=BG, font=("Courier New", 8)).pack(side="left")

        # right: controls
        right = tk.Frame(self, bg=BG)
        right.pack(side="left", fill="both", expand=True, padx=(0, 10), pady=10)

        # header with algo name
        hdr = tk.Frame(right, bg=CARD, pady=5, padx=10,
                       highlightthickness=1, highlightbackground=self.color)
        hdr.pack(fill="x", pady=(0, 6))
        tk.Label(hdr, text=self.agent.name, font=("Courier New", 14, "bold"),
                 fg=self.color, bg=CARD).pack(side="left")
        self.lbl_eps_info = tk.Label(hdr, text="", fg=MUTED, bg=CARD,
                                     font=("Courier New", 9))
        self.lbl_eps_info.pack(side="right")

        # stat boxes
        sf = tk.Frame(right, bg=BG)
        sf.pack(fill="x", pady=(0, 6))
        self.s_ep   = self._statbox(sf, "Episodes")
        self.s_step = self._statbox(sf, "Steps")
        self.s_rew  = self._statbox(sf, "Ep Reward")
        self.s_dirt = self._statbox(sf, "Dirt Left")
        self.s_act  = self._statbox(sf, "Action")

        # hyperparams
        hp = self._section(right, "Hyperparameters")
        hp.pack(fill="x", pady=(0, 5))
        self.v_alpha   = self._slider(hp, "alpha (a)", 0.01, 1.0, 0.1)
        self.v_gamma   = self._slider(hp, "gamma (g)", 0.1,  1.0, 0.9)
        self.v_epsilon = None
        self.v_lambda  = None
        if self.agent.name != "GLIE":
            self.v_epsilon = self._slider(hp, "epsilon (e)", 0.01, 0.5, 0.1)
        if self.agent.name in ("TD(lambda)", "SARSA(lambda)"):
            self.v_lambda  = self._slider(hp, "lambda (l)", 0.0, 1.0, 0.8)

        # buttons
        bf = tk.Frame(right, bg=BG)
        bf.pack(fill="x", pady=(0, 6))
        self.btn_run   = self._btn(bf, "Run",    ACCENT,    self._run)
        self.btn_pause = self._btn(bf, "Pause",  ACCENT2,   self._pause)
        self.btn_step  = self._btn(bf, "Step",   "#ffd93d", self._step_once)
        self.btn_reset = self._btn(bf, "Reset",  "#ff6b6b", self._reset)
        for b in (self.btn_run, self.btn_pause, self.btn_step, self.btn_reset):
            b.pack(side="left", padx=3)

        # reward chart
        rc = self._section(right, "Episode Reward (last 80)")
        rc.pack(fill="x", pady=(0, 5))
        self.chart = tk.Canvas(rc, bg=CARD, height=110, highlightthickness=0)
        self.chart.pack(fill="x", padx=4, pady=4)

        # Q-value table
        qc = self._section(right, "Q-values at Robot State")
        qc.pack(fill="x")
        self.q_lbls = {}
        qf = tk.Frame(qc, bg=CARD)
        qf.pack(fill="x", padx=6, pady=4)
        for idx, (a, arr, nm) in enumerate([(0,"↑","Up"),(1,"↓","Down"),
                                             (2,"←","Left"),(3,"→","Right"),
                                             (4,"⊙","Clean")]):
            r, c = divmod(idx, 3)
            tk.Label(qf, text=f"{arr} {nm}", fg=MUTED, bg=CARD,
                     font=("Courier New", 9), width=9, anchor="w"
                     ).grid(row=r, column=c*2,   sticky="w", padx=3, pady=1)
            lbl = tk.Label(qf, text="0.000", fg=self.color,
                           font=("Courier New", 9, "bold"), bg=CARD, width=7)
            lbl.grid(row=r, column=c*2+1, sticky="w")
            self.q_lbls[a] = lbl

    # ── HELPERS ──────────────────────────────────────────────────
    def _section(self, parent, title):
        f = tk.Frame(parent, bg=CARD, highlightthickness=1,
                     highlightbackground=BORDER)
        tk.Label(f, text=title, fg=self.color, bg=CARD,
                 font=("Courier New", 9, "bold"),
                 anchor="w", padx=8, pady=2).pack(fill="x")
        tk.Frame(f, bg=BORDER, height=1).pack(fill="x")
        return f

    def _statbox(self, parent, label):
        box = tk.Frame(parent, bg=CARD, padx=7, pady=5,
                       highlightthickness=1, highlightbackground=BORDER)
        box.pack(side="left", expand=True, fill="x", padx=2)
        tk.Label(box, text=label, fg=MUTED, bg=CARD,
                 font=("Courier New", 7)).pack()
        lbl = tk.Label(box, text="0", fg=TEXT, bg=CARD,
                       font=("Courier New", 11, "bold"))
        lbl.pack()
        return lbl

    def _slider(self, parent, label, mn, mx, val):
        var = tk.DoubleVar(value=val)
        row = tk.Frame(parent, bg=CARD)
        row.pack(fill="x", padx=8, pady=1)
        tk.Label(row, text=label, fg=MUTED, bg=CARD,
                 font=("Courier New", 9), width=13, anchor="w").pack(side="left")
        tk.Scale(row, from_=mn, to=mx, resolution=0.01, orient="horizontal",
                 variable=var, bg=CARD, fg=self.color, troughcolor=BORDER,
                 highlightthickness=0, length=115, showvalue=False).pack(side="left")
        tk.Label(row, textvariable=var, fg=TEXT, bg=CARD,
                 font=("Courier New", 9), width=5).pack(side="left")
        return var

    def _btn(self, parent, text, fg, cmd):
        return tk.Button(parent, text=text, fg=fg, bg=PANEL,
                         font=("Courier New", 9, "bold"),
                         activebackground=BORDER, activeforeground=fg,
                         relief="flat", cursor="hand2", padx=9, pady=4,
                         command=cmd, highlightthickness=1,
                         highlightbackground=fg)

    # ── DRAWING ──────────────────────────────────────────────────
    def _redraw(self):
        self.canvas.delete("all")
        n = self.env.size
        C, P = self.CELL, self.PAD
        rx, ry, dirt_set = self._obs

        for i in range(n):
            for j in range(n):
                x1 = P + j * (C + P)
                y1 = P + i * (C + P)
                x2, y2 = x1 + C, y1 + C
                pos = (i, j)

                if pos == (rx, ry):               bg = C_AGENT
                elif pos in dirt_set:              bg = C_DIRT
                elif pos in self.env._initial_dirt: bg = C_CLEANED
                elif pos == self.env.start:        bg = C_START
                else:                              bg = C_EMPTY

                self.canvas.create_rectangle(x1, y1, x2, y2,
                                             fill=bg, outline=BORDER, width=1)
                self.canvas.create_text(x1+4, y1+4, text=f"({i},{j})",
                                        anchor="nw", fill=MUTED,
                                        font=("Courier New", 6))

                if pos == (rx, ry):
                    self.canvas.create_text(x1+C//2, y1+C//2,
                                            text="[R]", fill=BG,
                                            font=("Courier New", 13, "bold"))
                elif pos in dirt_set:
                    self.canvas.create_text(x1+C//2, y1+C//2,
                                            text="*", fill="#ffcc80",
                                            font=("Courier New", 22, "bold"))
                elif pos in self.env._initial_dirt:
                    self.canvas.create_text(x1+C//2, y1+C//2,
                                            text="OK", fill=ACCENT,
                                            font=("Courier New", 12, "bold"))
                elif pos == self.env.start and pos != (rx, ry):
                    self.canvas.create_text(x1+C//2, y1+C//2,
                                            text="S", fill=ACCENT2,
                                            font=("Courier New", 11, "bold"))

                # best-Q arrow
                if pos != (rx, ry):
                    key_s = (i, j, frozenset(dirt_set))
                    best  = int(np.argmax([get_q(self.agent.Q, key_s, a) for a in range(5)]))
                    self.canvas.create_text(x2-7, y2-7,
                                            text=RobotVacuumEnv.ACT_ARROW[best],
                                            fill=MUTED, font=("Courier New", 10))

        # stat labels
        self.s_ep.config(text=str(self.episode))
        self.s_step.config(text=str(self.step_n))
        self.s_rew.config(text=str(self.ep_reward),
                          fg="#4ecca3" if self.ep_reward >= 0 else "#ff6b6b")
        self.s_dirt.config(text=str(len(self.env.dirt)))
        self.s_act.config(text=RobotVacuumEnv.ACT_ARROW.get(self._action, "-"))

        if self.agent.name == "GLIE":
            cur_eps = 1.0 / (self.agent.episode + 1)
            self.lbl_eps_info.config(text=f"epsilon=1/k={cur_eps:.4f}")
        elif self.v_epsilon:
            self.lbl_eps_info.config(text=f"epsilon={self.v_epsilon.get():.2f}")

        best_q = max(get_q(self.agent.Q, self._obs, a) for a in range(5))
        for a in range(5):
            q = get_q(self.agent.Q, self._obs, a)
            self.q_lbls[a].config(text=f"{q:+.3f}",
                                  fg=self.color if q == best_q else ACCENT2)

    def _draw_chart(self):
        c = self.chart
        c.delete("all")
        w = c.winfo_width()  or 340
        h = c.winfo_height() or 110
        data = self.rewards_h[-80:]
        if len(data) < 2:
            return
        mn, mx = min(data), max(data)
        rng = (mx - mn) if mx != mn else 1

        def px(i): return 12 + i * (w - 24) / (len(data) - 1)
        def py(v): return h - 8 - (v - mn) / rng * (h - 18)

        if mn < 0 < mx:
            zy = py(0)
            c.create_line(12, zy, w-12, zy, fill=BORDER, dash=(3,3))

        for i in range(len(data) - 1):
            x0, y0 = px(i),   py(data[i])
            x1, y1 = px(i+1), py(data[i+1])
            c.create_line(x0, y0, x1, y1, fill=self.color, width=2)
            c.create_polygon(x0, y0, x1, y1, x1, h-8, x0, h-8,
                             fill=self.color, outline="", stipple="gray25")

        lx, ly = px(len(data)-1), py(data[-1])
        c.create_oval(lx-4, ly-4, lx+4, ly+4, fill=self.color, outline="")
        c.create_text(lx, ly-11, text=str(data[-1]), fill=TEXT,
                      font=("Courier New", 7))
        c.create_text(12,   h-3, text=f"ep {self.episode-len(data)+1}",
                      anchor="w", fill=MUTED, font=("Courier New", 7))
        c.create_text(w-12, h-3, text=f"ep {self.episode}",
                      anchor="e", fill=MUTED, font=("Courier New", 7))
        if data:
            c.create_text(w//2, 6,
                          text=f"best:{max(data)}  avg:{int(np.mean(data))}",
                          fill=MUTED, font=("Courier New", 7))

    # ── TRAINING ─────────────────────────────────────────────────
    def _sync_params(self):
        self.agent.alpha = self.v_alpha.get()
        self.agent.gamma = self.v_gamma.get()
        if self.v_epsilon:
            self.agent.epsilon = self.v_epsilon.get()
        if self.v_lambda:
            self.agent.lmbda = self.v_lambda.get()

    def _sleep(self):
        speed = max(float(self.speed_var.get()), 1.0)
        time.sleep(self.BASE_DT / speed)

    def _run_episode(self):
        self._sync_params()
        obs            = self.env.reset()
        self._obs      = obs
        self.step_n    = 0
        self.ep_reward = 0
        self.agent.reset_episode()
        done = False

        while not done and not self._stop:
            while self.paused and not self._stop:
                time.sleep(0.03)
            action       = self.agent.choose(obs)
            self._action = action
            next_obs, reward, done, _ = self.env.step(action)
            self.agent.update(obs, action, reward, next_obs, done)
            obs            = next_obs
            self._obs      = obs
            self.step_n   += 1
            self.ep_reward += reward
            self.after(0, self._redraw)
            self._sleep()

        self.agent.on_episode_end()
        self.episode += 1
        self.rewards_h.append(self.ep_reward)
        self.steps_h.append(self.step_n)
        self.after(0, self._draw_chart)

    def _loop(self):
        self._stop = False
        while self.running and not self._stop:
            self._run_episode()
            time.sleep(0.03)
        self.running = False

    # ── BUTTONS ──────────────────────────────────────────────────
    def _run(self):
        if self.running:
            return
        self.running = True
        self.paused  = False
        self._stop   = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self.btn_run.config(fg=MUTED)

    def _pause(self):
        if not self.running:
            return
        self.paused = not self.paused
        self.btn_pause.config(text="Resume" if self.paused else "Pause")

    def _step_once(self):
        if self.running:
            return
        self._sync_params()
        action       = self.agent.choose(self._obs)
        self._action = action
        next_obs, reward, done, _ = self.env.step(action)
        self.agent.update(self._obs, action, reward, next_obs, done)
        self._obs       = next_obs
        self.step_n    += 1
        self.ep_reward += reward
        if done:
            self.agent.on_episode_end()
            self.episode  += 1
            self.rewards_h.append(self.ep_reward)
            self.steps_h.append(self.step_n)
            self._draw_chart()
            self._obs      = self.env.reset()
            self.step_n    = 0
            self.ep_reward = 0
            self.agent.reset_episode()
        self._redraw()

    def _reset(self):
        self.running   = False
        self._stop     = True
        self.paused    = False
        self.episode   = 0
        self.step_n    = 0
        self.ep_reward = 0
        self.rewards_h = []
        self.steps_h   = []
        self.agent     = self.agent_cls()
        self._obs      = self.env.reset()
        self._action   = 0
        self.btn_run.config(fg=ACCENT)
        self.btn_pause.config(text="Pause", fg=ACCENT2)
        self.after(0, self._redraw)
        self.after(0, self._draw_chart)

    def stop(self):
        self.running = False
        self._stop   = True


# ══════════════════════════════════════════════════════════════════
#  MAIN WINDOW
# ══════════════════════════════════════════════════════════════════
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Robot Vacuum RL  —  Assignment 2  |  Model-Free Prediction & Control")
        self.configure(bg=BG)
        self.resizable(True, True)
        self._build()

    def _build(self):
        # header
        hdr = tk.Frame(self, bg=BG, pady=8)
        hdr.pack(fill="x", padx=16)
        tk.Label(hdr, text="Robot Vacuum",
                 font=("Courier New", 18, "bold"),
                 fg=ACCENT, bg=BG).pack(side="left")
        tk.Label(hdr, text="  Model-Free RL  |  Assignment 2  |  IIIT Sri City",
                 font=("Courier New", 10), fg=MUTED, bg=BG).pack(side="left")
        tk.Label(hdr, text="Sai Teja Ala  |  S20230010011",
                 font=("Courier New", 9), fg=MUTED, bg=BG).pack(side="right")

        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", padx=16)

        # speed control bar  (shared across all tabs)
        spd = tk.Frame(self, bg=PANEL, pady=6)
        spd.pack(fill="x", padx=16, pady=(6, 0))

        tk.Label(spd, text="Training Speed:",
                 font=("Courier New", 10, "bold"),
                 fg=ACCENT, bg=PANEL).pack(side="left", padx=(10, 8))

        self.speed_var = tk.DoubleVar(value=4.0)

        # preset buttons  2x … 40x
        for label, val in [("2x",2),("4x",4),("8x",8),("16x",16),("32x",32),("40x",40)]:
            tk.Button(spd, text=label, fg=ACCENT, bg=CARD,
                      font=("Courier New", 9, "bold"),
                      activebackground=BORDER, activeforeground=ACCENT,
                      relief="flat", cursor="hand2", padx=6, pady=2,
                      command=lambda v=val: self.speed_var.set(v),
                      highlightthickness=1, highlightbackground=BORDER
                      ).pack(side="left", padx=2)

        tk.Scale(spd, from_=2, to=40, resolution=1, orient="horizontal",
                 variable=self.speed_var,
                 bg=PANEL, fg=ACCENT, troughcolor=BORDER,
                 highlightthickness=0, length=180, showvalue=False
                 ).pack(side="left", padx=(8, 2))

        self._spd_lbl = tk.Label(spd, text="4x", fg=TEXT, bg=PANEL,
                                  font=("Courier New", 11, "bold"), width=4)
        self._spd_lbl.pack(side="left")
        self.speed_var.trace_add("write", self._on_speed)

        tk.Label(spd,
                 text="  Rewards:  +10 clean dirt  |  +50 all done  "
                      "|  -1 move  |  -5 wall  |  -2 useless clean",
                 font=("Courier New", 8), fg=MUTED, bg=PANEL
                 ).pack(side="right", padx=10)

        # notebook
        style = ttk.Style(self)
        style.theme_use("default")
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab",
                        background=PANEL, foreground=MUTED,
                        font=("Courier New", 10, "bold"),
                        padding=[14, 6], borderwidth=0)
        style.map("TNotebook.Tab",
                  background=[("selected", CARD)],
                  foreground=[("selected", ACCENT)])

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=10, pady=8)

        self.tabs = []
        for AgCls in AGENTS:
            tab = AlgoTab(nb, AgCls, self.speed_var)
            nb.add(tab, text=f"  {AgCls.name}  ")
            self.tabs.append(tab)

        # status bar
        sbar = tk.Frame(self, bg=PANEL, pady=3)
        sbar.pack(fill="x", side="bottom")
        tk.Label(sbar,
                 text="Run | Pause/Resume | Step (manual) | Reset    "
                      "State=(row,col,dirt_frozenset)    "
                      "GLIE: epsilon=1/k -> greedy at convergence (proven optimal)",
                 font=("Courier New", 8), fg=MUTED, bg=PANEL).pack()

    def _on_speed(self, *_):
        self._spd_lbl.config(text=f"{int(self.speed_var.get())}x")

    def _on_close(self):
        for t in self.tabs:
            t.stop()
        self.destroy()


# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = App()
    app.protocol("WM_DELETE_WINDOW", app._on_close)
    app.mainloop()