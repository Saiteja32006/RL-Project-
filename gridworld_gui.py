import tkinter as tk
from tkinter import ttk
import numpy as np
import random
import threading
import time
import copy

# ══════════════════════════════════════════════════════════════════
#  COLOUR PALETTE
# ══════════════════════════════════════════════════════════════════
BG         = "#0d1b2a"
PANEL      = "#112240"
CARD       = "#1a2f4a"
BORDER     = "#1e3a5f"
ACCENT     = "#64ffda"
ACCENT2    = "#ccd6f6"
MUTED      = "#8892b0"
TEXT       = "#e6f1ff"

C_EMPTY    = "#112240"
C_DIRT     = "#8B5E3C"
C_CLEANED  = "#1e3d2f"
C_AGENT    = "#64ffda"
C_OBSTACLE = "#2d3a4a"
C_START    = "#0f3460"

ALG_COLORS = {
    "Monte Carlo":  "#ff6b6b",
    "TD(0)":        "#ffd93d",
    "TD(λ)":        "#74b9ff",
    "SARSA":        "#64ffda",
    "SARSA(λ)":     "#a29bfe",
    "Q-Learning":   "#fd79a8",
}

# ══════════════════════════════════════════════════════════════════
#  ENVIRONMENT  — Robot Vacuum 5×5
# ══════════════════════════════════════════════════════════════════
DIRT_POSITIONS = [(0,2),(1,4),(3,1),(4,3)]   # 4 fixed dirt cells

class RobotVacuumEnv:
    ACTIONS     = [0, 1, 2, 3, 4]   # UP DOWN LEFT RIGHT CLEAN
    ACT_SYMBOL  = {0:"↑", 1:"↓", 2:"←", 3:"→", 4:"🧹"}
    ACT_NAME    = {0:"Up", 1:"Down", 2:"Left", 3:"Right", 4:"Clean"}

    def __init__(self, size=5):
        self.size  = size
        self.start = (0, 0)
        self._initial_dirt = set(DIRT_POSITIONS)

    # state = (robot_row, robot_col, frozenset_of_remaining_dirt)
    def reset(self):
        self.pos  = self.start
        self.dirt = set(self._initial_dirt)
        return self._obs()

    def _obs(self):
        return (self.pos[0], self.pos[1], frozenset(self.dirt))

    def step(self, action):
        x, y = self.pos

        if action == 0: x = max(x-1, 0)
        elif action == 1: x = min(x+1, self.size-1)
        elif action == 2: y = max(y-1, 0)
        elif action == 3: y = min(y+1, self.size-1)
        # action 4 = CLEAN (stay in place)

        hit_wall = (action in (0,1,2,3)) and ((x,y) == self.pos)
        self.pos = (x, y)

        reward = -1   # step cost
        if hit_wall:
            reward = -5

        cleaned = False
        if action == 4 and self.pos in self.dirt:
            self.dirt.discard(self.pos)
            reward   = 10
            cleaned  = True

        if action == 4 and self.pos not in self._initial_dirt:
            reward = -2   # useless clean

        done = len(self.dirt) == 0
        if done:
            reward += 50   # bonus for finishing

        return self._obs(), reward, done, cleaned

    def all_states(self):
        """Enumerate a simplified (pos) state space for value-based methods."""
        states = []
        for i in range(self.size):
            for j in range(self.size):
                states.append((i,j))
        return states


# ══════════════════════════════════════════════════════════════════
#  ALGORITHMS
# ══════════════════════════════════════════════════════════════════
def make_Q():
    return {}

def get_q(Q, state, action, default=0.0):
    return Q.get((state, action), default)

def eps_greedy(Q, state, epsilon, n_actions=5):
    if random.random() < epsilon:
        return random.randint(0, n_actions-1)
    vals = [get_q(Q, state, a) for a in range(n_actions)]
    return int(np.argmax(vals))


class BaseAgent:
    name     = "Base"
    alpha    = 0.1
    gamma    = 0.9
    epsilon  = 0.1
    lmbda    = 0.8

    def __init__(self):
        self.Q = make_Q()
        self.reset_episode()

    def reset_episode(self):
        pass

    def choose(self, state):
        return eps_greedy(self.Q, state, self.epsilon)

    def update(self, *args, **kwargs):
        raise NotImplementedError

    def on_episode_end(self):
        pass


# ── Monte Carlo (first-visit, every episode) ──────────────────────
class MonteCarloAgent(BaseAgent):
    name = "Monte Carlo"

    def __init__(self):
        super().__init__()
        self.returns = {}
        self._ep_buffer = []

    def reset_episode(self):
        self._ep_buffer = []

    def choose(self, state):
        return eps_greedy(self.Q, state, self.epsilon)

    def update(self, state, action, reward, next_state, done):
        self._ep_buffer.append((state, action, reward))

    def on_episode_end(self):
        G = 0
        visited = set()
        for s, a, r in reversed(self._ep_buffer):
            G = r + self.gamma * G
            if (s, a) not in visited:
                visited.add((s, a))
                key = (s, a)
                if key not in self.returns:
                    self.returns[key] = []
                self.returns[key].append(G)
                self.Q[key] = float(np.mean(self.returns[key]))
        self._ep_buffer = []


# ── TD(0) ─────────────────────────────────────────────────────────
class TD0Agent(BaseAgent):
    name = "TD(0)"

    def __init__(self):
        super().__init__()
        self.V = {}

    def get_v(self, s):
        return self.V.get(s, 0.0)

    def update(self, state, action, reward, next_state, done):
        # TD(0) prediction: update V; for control use one-step Q-update
        target = reward + self.gamma * self.get_v(next_state) * (1 - int(done))
        self.V[state] = self.get_v(state) + self.alpha * (target - self.get_v(state))
        # Also maintain Q for action selection (use SARSA-style update)
        na = eps_greedy(self.Q, next_state, self.epsilon)
        td = reward + self.gamma * get_q(self.Q, next_state, na) * (1-int(done)) \
             - get_q(self.Q, state, action)
        self.Q[(state, action)] = get_q(self.Q, state, action) + self.alpha * td


# ── TD(λ) ─────────────────────────────────────────────────────────
class TDLambdaAgent(BaseAgent):
    name = "TD(λ)"

    def reset_episode(self):
        self.E = {}   # eligibility traces for V
        self.V = getattr(self, 'V', {})

    def get_v(self, s):
        return self.V.get(s, 0.0)

    def update(self, state, action, reward, next_state, done):
        delta = reward + self.gamma * self.get_v(next_state) * (1-int(done)) \
                - self.get_v(state)
        self.E[state] = self.E.get(state, 0.0) + 1.0
        # update all visited states
        for s in list(self.E.keys()):
            self.V[s] = self.get_v(s) + self.alpha * delta * self.E[s]
            self.E[s] *= self.gamma * self.lmbda
        # Q for control
        na = eps_greedy(self.Q, next_state, self.epsilon)
        td = reward + self.gamma * get_q(self.Q, next_state, na) * (1-int(done)) \
             - get_q(self.Q, state, action)
        self.Q[(state, action)] = get_q(self.Q, state, action) + self.alpha * td


# ── SARSA ─────────────────────────────────────────────────────────
class SARSAAgent(BaseAgent):
    name = "SARSA"

    def update(self, state, action, reward, next_state, done):
        na  = eps_greedy(self.Q, next_state, self.epsilon)
        td  = reward + self.gamma * get_q(self.Q, next_state, na) * (1-int(done)) \
              - get_q(self.Q, state, action)
        self.Q[(state, action)] = get_q(self.Q, state, action) + self.alpha * td


# ── SARSA(λ) ──────────────────────────────────────────────────────
class SARSALambdaAgent(BaseAgent):
    name = "SARSA(λ)"

    def reset_episode(self):
        self.E = {}

    def update(self, state, action, reward, next_state, done):
        na    = eps_greedy(self.Q, next_state, self.epsilon)
        delta = reward + self.gamma * get_q(self.Q, next_state, na) * (1-int(done)) \
                - get_q(self.Q, state, action)
        self.E[(state, action)] = self.E.get((state, action), 0.0) + 1.0
        for k in list(self.E.keys()):
            self.Q[k] = get_q(self.Q, k[0], k[1]) + self.alpha * delta * self.E[k]
            self.E[k] *= self.gamma * self.lmbda


# ── Q-Learning ────────────────────────────────────────────────────
class QLearningAgent(BaseAgent):
    name = "Q-Learning"

    def update(self, state, action, reward, next_state, done):
        best_next = max(get_q(self.Q, next_state, a) for a in range(5))
        td = reward + self.gamma * best_next * (1-int(done)) \
             - get_q(self.Q, state, action)
        self.Q[(state, action)] = get_q(self.Q, state, action) + self.alpha * td


AGENTS = [MonteCarloAgent, TD0Agent, TDLambdaAgent,
          SARSAAgent, SARSALambdaAgent, QLearningAgent]


# ══════════════════════════════════════════════════════════════════
#  SINGLE ALGORITHM TAB
# ══════════════════════════════════════════════════════════════════
class AlgoTab(tk.Frame):
    CELL = 80
    PAD  = 5
    SPEED_MULT = 4    # 4× speed

    def __init__(self, master, agent_cls, **kw):
        super().__init__(master, bg=BG, **kw)
        self.agent      = agent_cls()
        self.env        = RobotVacuumEnv()
        self.color      = ALG_COLORS[self.agent.name]

        # runtime state
        self._obs       = self.env.reset()
        self._action    = self.agent.choose(self._obs)
        self.episode    = 0
        self.step_n     = 0
        self.ep_reward  = 0
        self.total_steps= 0
        self.rewards_h  = []   # per-episode reward
        self.running    = False
        self.paused     = False
        self._stop      = False
        self._thread    = None

        self._build()
        self._redraw()

    # ── BUILD UI ─────────────────────────────────────────────────

    def _build(self):
        # ── left: grid + legend ──
        left = tk.Frame(self, bg=BG)
        left.pack(side="left", padx=(12,8), pady=12)

        n    = self.env.size
        csz  = n * self.CELL + (n+1)*self.PAD
        self.canvas = tk.Canvas(left, width=csz, height=csz,
                                bg=PANEL, highlightthickness=1,
                                highlightbackground=BORDER)
        self.canvas.pack()

        leg = tk.Frame(left, bg=BG)
        leg.pack(fill="x", pady=(6,0))
        for sym, col, txt in [
            ("■", C_AGENT,   "Robot"),
            ("■", C_DIRT,    "Dirt"),
            ("■", C_CLEANED, "Cleaned"),
            ("■", C_START,   "Start"),
        ]:
            tk.Label(leg, text=sym, fg=col, bg=BG,
                     font=("Courier New",12)).pack(side="left")
            tk.Label(leg, text=f" {txt}  ", fg=MUTED, bg=BG,
                     font=("Courier New",8)).pack(side="left")

        # ── right: stats + controls + chart ──
        right = tk.Frame(self, bg=BG)
        right.pack(side="left", fill="both", expand=True, padx=(0,12), pady=12)

        # algo header
        hdr = tk.Frame(right, bg=CARD, pady=6, padx=10,
                       highlightthickness=1, highlightbackground=self.color)
        hdr.pack(fill="x", pady=(0,8))
        tk.Label(hdr, text=self.agent.name,
                 font=("Courier New",15,"bold"),
                 fg=self.color, bg=CARD).pack(side="left")
        tk.Label(hdr, text=" | Robot Vacuum  5×5",
                 font=("Courier New",10), fg=MUTED, bg=CARD).pack(side="left")

        # stats row
        stats = tk.Frame(right, bg=BG)
        stats.pack(fill="x", pady=(0,8))
        self.s_ep    = self._stat(stats, "Episodes")
        self.s_step  = self._stat(stats, "Steps/Ep")
        self.s_rew   = self._stat(stats, "Ep Reward")
        self.s_dirt  = self._stat(stats, "Dirt Left")
        self.s_act   = self._stat(stats, "Action")

        # hyperparams
        hp = self._section(right, "Hyperparameters")
        hp.pack(fill="x", pady=(0,6))
        self.v_alpha   = self._slider(hp, "α alpha",   0.01, 1.0, self.agent.alpha)
        self.v_gamma   = self._slider(hp, "γ gamma",   0.1,  1.0, self.agent.gamma)
        self.v_epsilon = self._slider(hp, "ε epsilon", 0.01, 0.5, self.agent.epsilon)
        if hasattr(self.agent, 'lmbda'):
            self.v_lambda = self._slider(hp, "λ lambda", 0.0, 1.0, self.agent.lmbda)

        # buttons
        bf = tk.Frame(right, bg=BG)
        bf.pack(fill="x", pady=(0,8))
        self.btn_run   = self._btn(bf,"▶ Run",    ACCENT,  self._run)
        self.btn_pause = self._btn(bf,"⏸ Pause",  ACCENT2, self._pause)
        self.btn_step  = self._btn(bf,"⏭ Step",   "#ffd93d",self._step_once)
        self.btn_reset = self._btn(bf,"↺ Reset",  "#ff6b6b",self._reset)
        for b in (self.btn_run,self.btn_pause,self.btn_step,self.btn_reset):
            b.pack(side="left", padx=3)

        # reward chart
        chart_sec = self._section(right, "Episode Reward History")
        chart_sec.pack(fill="both", expand=True)
        self.chart = tk.Canvas(chart_sec, bg=CARD, height=120,
                               highlightthickness=0)
        self.chart.pack(fill="both", expand=True, padx=4, pady=4)

        # Q-value mini table
        qsec = self._section(right, "Q-values at Robot Position")
        qsec.pack(fill="x", pady=(6,0))
        self.q_lbls = {}
        qf = tk.Frame(qsec, bg=CARD)
        qf.pack(fill="x", padx=6, pady=4)
        for idx, (a, sym, nm) in enumerate([(0,"↑","Up"),(1,"↓","Down"),
                                             (2,"←","Left"),(3,"→","Right"),
                                             (4,"🧹","Clean")]):
            tk.Label(qf, text=f"{sym} {nm}", fg=MUTED, bg=CARD,
                     font=("Courier New",9), width=9, anchor="w"
                     ).grid(row=idx//3, column=(idx%3)*2, sticky="w", padx=4, pady=1)
            lbl = tk.Label(qf, text="0.000", fg=self.color,
                           font=("Courier New",9,"bold"), bg=CARD, width=7)
            lbl.grid(row=idx//3, column=(idx%3)*2+1, sticky="w")
            self.q_lbls[a] = lbl

    # ── HELPERS ─────────────────────────────────────────────────

    def _section(self, parent, title):
        f = tk.Frame(parent, bg=CARD, highlightthickness=1,
                     highlightbackground=BORDER)
        tk.Label(f, text=title, fg=self.color, bg=CARD,
                 font=("Courier New",9,"bold"), anchor="w",
                 padx=8, pady=3).pack(fill="x")
        tk.Frame(f, bg=BORDER, height=1).pack(fill="x")
        return f

    def _stat(self, parent, label):
        box = tk.Frame(parent, bg=CARD, padx=10, pady=6,
                       highlightthickness=1, highlightbackground=BORDER)
        box.pack(side="left", expand=True, fill="x", padx=3)
        tk.Label(box, text=label, fg=MUTED, bg=CARD,
                 font=("Courier New",8)).pack()
        lbl = tk.Label(box, text="—", fg=TEXT, bg=CARD,
                       font=("Courier New",11,"bold"))
        lbl.pack()
        return lbl

    def _slider(self, parent, label, mn, mx, val):
        var = tk.DoubleVar(value=val)
        row = tk.Frame(parent, bg=CARD)
        row.pack(fill="x", padx=8, pady=2)
        tk.Label(row, text=label, fg=MUTED, bg=CARD,
                 font=("Courier New",9), width=11, anchor="w").pack(side="left")
        tk.Scale(row, from_=mn, to=mx, resolution=0.01, orient="horizontal",
                 variable=var, bg=CARD, fg=self.color, troughcolor=BORDER,
                 highlightthickness=0, length=130,
                 showvalue=False).pack(side="left")
        tk.Label(row, textvariable=var, fg=TEXT, bg=CARD,
                 font=("Courier New",9), width=5).pack(side="left")
        return var

    def _btn(self, parent, text, fg, cmd):
        return tk.Button(parent, text=text, fg=fg, bg=PANEL,
                         font=("Courier New",9,"bold"),
                         activebackground=BORDER, activeforeground=fg,
                         relief="flat", cursor="hand2", padx=8, pady=4,
                         command=cmd, highlightthickness=1,
                         highlightbackground=fg)

    # ── DRAWING ─────────────────────────────────────────────────

    def _redraw(self):
        self.canvas.delete("all")
        n = self.env.size
        C, P = self.CELL, self.PAD
        rx, ry, dirt_set = self._obs

        for i in range(n):
            for j in range(n):
                x1 = P + j*(C+P)
                y1 = P + i*(C+P)
                x2, y2 = x1+C, y1+C
                pos = (i,j)

                if pos == (rx,ry):
                    bg = C_AGENT
                elif pos in dirt_set:
                    bg = C_DIRT
                elif pos in self.env._initial_dirt:
                    bg = C_CLEANED   # cleaned dirt cell
                elif pos == self.env.start:
                    bg = C_START
                else:
                    bg = C_EMPTY

                self.canvas.create_rectangle(x1,y1,x2,y2,
                                             fill=bg, outline=BORDER, width=1)
                # coord label
                self.canvas.create_text(x1+5, y1+5, text=f"({i},{j})",
                                        anchor="nw", fill=MUTED,
                                        font=("Courier New",6))
                # dirt icon
                if pos in dirt_set:
                    self.canvas.create_text(x1+C//2, y1+C//2,
                                            text="💩", font=("Segoe UI Emoji",18))
                elif pos == (rx,ry):
                    self.canvas.create_text(x1+C//2, y1+C//2,
                                            text="🤖", font=("Segoe UI Emoji",22))
                elif pos in self.env._initial_dirt and pos not in dirt_set:
                    self.canvas.create_text(x1+C//2, y1+C//2,
                                            text="✓", fill=ACCENT,
                                            font=("Courier New",16,"bold"))

                # best action arrow
                if pos != (rx,ry):
                    obs_for_arrow = (i, j, frozenset(dirt_set))
                    best = int(np.argmax([get_q(self.agent.Q, obs_for_arrow, a)
                                          for a in range(5)]))
                    sym  = RobotVacuumEnv.ACT_SYMBOL[best]
                    self.canvas.create_text(x2-8, y2-8, text=sym,
                                            fill=MUTED,
                                            font=("Courier New",11))

        # update stat labels
        self.s_ep.config(text=str(self.episode))
        self.s_step.config(text=str(self.step_n))
        rc = "#4ecca3" if self.ep_reward >= 0 else "#ff6b6b"
        self.s_rew.config(text=str(self.ep_reward), fg=rc)
        self.s_dirt.config(text=str(len(self.env.dirt)))
        act_sym = RobotVacuumEnv.ACT_SYMBOL.get(self._action, "—")
        self.s_act.config(text=act_sym)

        # Q-value table
        pos_state = self._obs
        best_q = max(get_q(self.agent.Q, pos_state, a) for a in range(5))
        for a in range(5):
            q   = get_q(self.agent.Q, pos_state, a)
            col = self.color if q == best_q else ACCENT2
            self.q_lbls[a].config(text=f"{q:+.3f}", fg=col)

    def _draw_chart(self):
        c  = self.chart
        c.delete("all")
        w  = c.winfo_width()  or 300
        h  = c.winfo_height() or 120
        data = self.rewards_h[-60:]
        if len(data) < 2:
            return

        mn, mx = min(data), max(data)
        rng = (mx - mn) if mx != mn else 1
        pts = []
        for i, v in enumerate(data):
            px = 10 + i * (w-20)/(len(data)-1)
            py = h - 10 - (v-mn)/rng*(h-20)
            pts.append((px, py))

        # zero line
        zero_y = h - 10 - (0 - mn)/rng*(h-20)
        c.create_line(10, zero_y, w-10, zero_y,
                      fill=BORDER, dash=(4,3), width=1)

        # sparkline
        for i in range(len(pts)-1):
            c.create_line(*pts[i], *pts[i+1],
                          fill=self.color, width=2, smooth=True)

        # last value dot + label
        lx, ly = pts[-1]
        c.create_oval(lx-3, ly-3, lx+3, ly+3,
                      fill=self.color, outline="")
        c.create_text(lx, ly-10, text=str(self.rewards_h[-1]),
                      fill=TEXT, font=("Courier New",7))

        # axis labels
        c.create_text(10, h-4, text=f"ep:{self.episode-len(data)+1}",
                      anchor="w", fill=MUTED, font=("Courier New",7))
        c.create_text(w-10, h-4, text=f"ep:{self.episode}",
                      anchor="e", fill=MUTED, font=("Courier New",7))

    # ── TRAINING ─────────────────────────────────────────────────

    def _sync_params(self):
        self.agent.alpha   = self.v_alpha.get()
        self.agent.gamma   = self.v_gamma.get()
        self.agent.epsilon = self.v_epsilon.get()
        if hasattr(self, 'v_lambda'):
            self.agent.lmbda = self.v_lambda.get()

    def _run_episode(self):
        """Run one full episode; returns total reward."""
        self._sync_params()
        obs = self.env.reset()
        self._obs    = obs
        self.step_n  = 0
        self.ep_reward = 0
        self.agent.reset_episode()
        done = False

        while not done and not self._stop:
            while self.paused and not self._stop:
                time.sleep(0.03)

            action = self.agent.choose(obs)
            self._action = action
            next_obs, reward, done, cleaned = self.env.step(action)
            self.agent.update(obs, action, reward, next_obs, done)

            obs            = next_obs
            self._obs      = obs
            self.step_n   += 1
            self.ep_reward += reward

            self.after(0, self._redraw)
            time.sleep(0.05 / self.SPEED_MULT)   # 4× speed

        self.agent.on_episode_end()
        self.episode += 1
        self.rewards_h.append(self.ep_reward)
        self.after(0, self._draw_chart)

    def _loop(self):
        self._stop = False
        while self.running and not self._stop:
            self._run_episode()
            time.sleep(0.05)
        self.running = False

    # ── BUTTON CALLBACKS ─────────────────────────────────────────

    def _run(self):
        if self.running:
            return
        self.running = True
        self.paused  = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self.btn_run.config(fg=MUTED)

    def _pause(self):
        if not self.running:
            return
        self.paused = not self.paused
        self.btn_pause.config(
            text="▶ Resume" if self.paused else "⏸ Pause")

    def _step_once(self):
        if self.running:
            return
        self._sync_params()
        action = self.agent.choose(self._obs)
        self._action = action
        next_obs, reward, done, _ = self.env.step(action)
        self.agent.update(self._obs, action, reward, next_obs, done)
        self._obs       = next_obs
        self.step_n    += 1
        self.ep_reward += reward
        if done:
            self.agent.on_episode_end()
            self.episode += 1
            self.rewards_h.append(self.ep_reward)
            self._draw_chart()
            self._obs      = self.env.reset()
            self.step_n    = 0
            self.ep_reward = 0
            self.agent.reset_episode()
        self._redraw()

    def _reset(self):
        self.running = False
        self._stop   = True
        self.paused  = False
        self.episode = 0
        self.step_n  = 0
        self.ep_reward = 0
        self.rewards_h = []
        self.agent.__init__()
        self._obs    = self.env.reset()
        self._action = 0
        self.btn_run.config(fg=ACCENT)
        self.btn_pause.config(text="⏸ Pause", fg=ACCENT2)
        self._redraw()
        self._draw_chart()

    def stop(self):
        self.running = False
        self._stop   = True


# ══════════════════════════════════════════════════════════════════
#  MAIN WINDOW
# ══════════════════════════════════════════════════════════════════
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Robot Vacuum RL — 6 Algorithm Visualiser")
        self.configure(bg=BG)
        self.resizable(True, True)
        self._build()

    def _build(self):
        # ── header ──
        hdr = tk.Frame(self, bg=BG, pady=10)
        hdr.pack(fill="x", padx=20)
        tk.Label(hdr, text="🤖  Robot Vacuum",
                 font=("Courier New",20,"bold"),
                 fg=ACCENT, bg=BG).pack(side="left")
        tk.Label(hdr, text="  RL Environment — 6 Algorithms  |  4× Speed",
                 font=("Courier New",11), fg=MUTED, bg=BG).pack(side="left")
        tk.Label(hdr, text="Sai Teja Ala | S20230010011",
                 font=("Courier New",9), fg=MUTED, bg=BG).pack(side="right")

        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", padx=20)

        # ── notebook ──
        style = ttk.Style(self)
        style.theme_use("default")
        style.configure("TNotebook",
                        background=BG, borderwidth=0)
        style.configure("TNotebook.Tab",
                        background=PANEL, foreground=MUTED,
                        font=("Courier New",10,"bold"),
                        padding=[12,6], borderwidth=0)
        style.map("TNotebook.Tab",
                  background=[("selected", CARD)],
                  foreground=[("selected", ACCENT)])

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=10, pady=10)

        self.tabs = []
        for AgCls in AGENTS:
            tab = AlgoTab(nb, AgCls)
            col = ALG_COLORS[AgCls.name]
            nb.add(tab, text=f"  {AgCls.name}  ")
            self.tabs.append(tab)

        # colour the tab indicators
        self._style_tabs(nb, style)

        # status bar
        bar = tk.Frame(self, bg=PANEL, pady=4)
        bar.pack(fill="x", side="bottom")
        tk.Label(bar,
                 text="▶ Run  |  ⏸ Pause  |  ⏭ Step-through  |  ↺ Reset   "
                      "Reward: +10 clean  −1 move  −5 wall  +50 all done",
                 font=("Courier New",8), fg=MUTED, bg=PANEL).pack()

    def _style_tabs(self, nb, style):
        # We can't set per-tab colors in ttk easily, so we use a post-config trick
        pass

    def _on_close(self):
        for t in self.tabs:
            t.stop()
        self.destroy()


# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = App()
    app.protocol("WM_DELETE_WINDOW", app._on_close)
    app.mainloop()